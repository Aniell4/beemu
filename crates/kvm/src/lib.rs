//! Hardware virtualisation through `/dev/kvm`.
//!
//! The guest's instructions run on the real CPU under VT-x. What this crate
//! provides is the part that is still ours: the memory the guest sees, and the
//! handling of every exit back to userspace. Devices, firmware and interrupt
//! routing stay in beemu's own crates — KVM is the execution engine, not the
//! machine.
//!
//! Nothing here comes from another VMM. The ioctl numbers and structure
//! layouts are the kernel's published ABI (see [`ioctl`]), in the same
//! category as any other syscall.
//!
//! # Why this exists alongside the interpreter and the JIT
//!
//! It is faster than either by an order of magnitude, and it can never be the
//! reference. Instructions execute on silicon, so a run is not reproducible,
//! the deterministic differential cannot be used against it, and the guest
//! sees the host's real CPUID and timing unless every leaf is masked. The
//! software backends stay the definition of correct behaviour; this one is
//! for speed on an x86 host.

pub mod ioctl;
pub mod machine;
pub mod vfio;

use ioctl::*;
use std::io;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};

/// Guest physical addresses KVM needs for structures of its own: a task state
/// segment and an identity-mapped page table, both used to emulate real mode
/// on Intel parts without unrestricted guest support.
///
/// These are not the guest's memory and must not overlap any region given to
/// it. They were once placed at 0x90000 — inside conventional memory, which
/// the memory map declares usable — so the kernel allocated there while KVM
/// wrote its own structures over the top. The guest reached early process
/// creation and then failed to allocate anything, which is what corrupted low
/// memory looks like from inside.
///
/// They sit above any RAM the machine has and below 4 GiB, which is where
/// every VMM puts them for the same reason — and below the sixteen megabytes
/// of flash that end at 4 GiB. The TSS was at fffbd000, inside the flash, and
/// the UEFI firmware's very first fetch at fffffff0 shut the machine down
/// before executing anything: the part could not be mapped as one slot over
/// a range the kernel had already claimed.
const TSS_ADDR: u64 = 0xFEFF_D000;
const IDENTITY_MAP_ADDR: u64 = 0xFEFF_C000;

/// A thin `ioctl` wrapper that turns the kernel's -1 into an `io::Error`.
///
/// # Safety
/// `arg` must be valid for the request: a pointer request needs a pointer to
/// a live, correctly sized structure.
unsafe fn ioctl(fd: RawFd, request: u64, arg: u64) -> io::Result<i32> {
    // SAFETY: the caller guarantees `arg` matches `request`.
    let r = unsafe { libc::ioctl(fd, request as libc::c_ulong, arg) };
    if r < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(r)
    }
}

/// An open handle to the KVM subsystem.
pub struct Kvm {
    fd: OwnedFd,
    /// Size of the per-vCPU shared `kvm_run` mapping.
    vcpu_mmap_size: usize,
}

impl Kvm {
    /// Open `/dev/kvm` and check the ABI is the one this code was written to.
    pub fn open() -> io::Result<Self> {
        // SAFETY: a plain open of a character device.
        let fd = unsafe { libc::open(c"/dev/kvm".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a fresh, owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };

        // SAFETY: KVM_GET_API_VERSION takes no argument.
        let version = unsafe { ioctl(fd.as_raw_fd(), KVM_GET_API_VERSION, 0)? };
        if version != 12 {
            return Err(io::Error::other(format!(
                "unexpected KVM API version {version} (this code targets 12)"
            )));
        }

        // SAFETY: KVM_GET_VCPU_MMAP_SIZE takes no argument.
        let vcpu_mmap_size = unsafe { ioctl(fd.as_raw_fd(), KVM_GET_VCPU_MMAP_SIZE, 0)? } as usize;

        let me = Self { fd, vcpu_mmap_size };
        for (cap, name) in [
            (KVM_CAP_USER_MEMORY, "user memory regions"),
            (KVM_CAP_IRQCHIP, "in-kernel irqchip"),
        ] {
            if me.check_extension(cap)? == 0 {
                return Err(io::Error::other(format!("KVM lacks {name}")));
            }
        }
        Ok(me)
    }

    /// The CPUID leaves this kernel is willing to let a guest see.
    ///
    /// A vCPU is created with no CPUID at all: the guest asks what processor
    /// it is running on and is told almost nothing, which a modern kernel
    /// reads as an i486 and refuses to boot on. Every VMM must supply this.
    ///
    /// The host's set is taken as the starting point. Presenting a coherent
    /// machine rather than this host's is a separate matter — the leaves are
    /// where a guest looks first to tell whether it is in a VM, and shaping
    /// them belongs with the rest of the machine profile.
    pub fn supported_cpuid(&self) -> io::Result<Vec<KvmCpuidEntry2>> {
        const MAX: usize = 128;
        // The structure is a header followed by that many entries.
        let mut buf = vec![0u8; 8 + MAX * std::mem::size_of::<KvmCpuidEntry2>()];
        buf[0..4].copy_from_slice(&(MAX as u32).to_le_bytes());
        // SAFETY: the request reads `nent` and fills in that many entries;
        // the buffer is sized for them.
        unsafe {
            ioctl(
                self.fd.as_raw_fd(),
                KVM_GET_SUPPORTED_CPUID,
                buf.as_mut_ptr() as u64,
            )?
        };
        let n = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n.min(MAX) {
            let at = 8 + i * std::mem::size_of::<KvmCpuidEntry2>();
            // SAFETY: within the buffer, and the bytes are a structure the
            // kernel just wrote.
            out.push(unsafe {
                std::ptr::read_unaligned(buf.as_ptr().add(at) as *const KvmCpuidEntry2)
            });
        }
        Ok(out)
    }

    /// Ask whether an optional capability is present.
    pub fn check_extension(&self, cap: u64) -> io::Result<i32> {
        // SAFETY: KVM_CHECK_EXTENSION takes the capability number by value.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_CHECK_EXTENSION, cap) }
    }

    /// Create a virtual machine.
    pub fn create_vm(&self) -> io::Result<Vm> {
        // SAFETY: KVM_CREATE_VM takes the machine type by value; 0 is the
        // default for x86.
        let fd = unsafe { ioctl(self.fd.as_raw_fd(), KVM_CREATE_VM, 0)? };
        // SAFETY: a fresh, owned descriptor from the kernel.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };

        // Both of these are required before a vCPU may run in real mode on
        // Intel hardware without unrestricted guest support, and harmless
        // where it is supported. They must be set before any vCPU is created.
        // SAFETY: KVM_SET_TSS_ADDR takes the address by value.
        unsafe { ioctl(fd.as_raw_fd(), KVM_SET_TSS_ADDR, TSS_ADDR)? };
        let ident = IDENTITY_MAP_ADDR;
        // SAFETY: KVM_SET_IDENTITY_MAP_ADDR takes a pointer to a u64.
        unsafe {
            ioctl(
                fd.as_raw_fd(),
                KVM_SET_IDENTITY_MAP_ADDR,
                &ident as *const u64 as u64,
            )?
        };

        Ok(Vm {
            fd: std::rc::Rc::new(fd),
            vcpu_mmap_size: self.vcpu_mmap_size,
            slots: 0,
            split: false,
        })
    }
}

/// A virtual machine: its memory map and its vCPUs.
pub struct Vm {
    fd: std::rc::Rc<OwnedFd>,
    vcpu_mmap_size: usize,
    slots: u32,
    /// The I/O APIC and PIC are userspace's: no route may name them.
    split: bool,
}

/// The routing table KVM starts with — lines 0 to 15 to both the PIC and the
/// IOAPIC pin of the same number, 16 to 23 to the IOAPIC alone — followed by
/// the given message-signalled routes. With a split irqchip there are no
/// kernel controllers to name, and the table is the messages alone.
fn routing_table(msi: &[(u32, u64, u32)], legacy: bool) -> Vec<KvmIrqRoutingEntry> {
    let mut t = Vec::new();
    let pin = |gsi: u32, chip: u32, pin: u32| KvmIrqRoutingEntry {
        gsi,
        kind: KVM_IRQ_ROUTING_IRQCHIP,
        u: [chip, pin, 0, 0, 0, 0, 0, 0],
        ..Default::default()
    };
    for gsi in (0..24).filter(|_| legacy) {
        t.push(pin(gsi, KVM_IRQCHIP_IOAPIC, gsi));
        if gsi < 16 {
            let chip = if gsi < 8 { KVM_IRQCHIP_PIC_MASTER } else { KVM_IRQCHIP_PIC_SLAVE };
            t.push(pin(gsi, chip, gsi % 8));
        }
    }
    for &(gsi, address, data) in msi {
        t.push(KvmIrqRoutingEntry {
            gsi,
            kind: KVM_IRQ_ROUTING_MSI,
            u: [address as u32, (address >> 32) as u32, data, 0, 0, 0, 0, 0],
            ..Default::default()
        });
    }
    t
}

#[cfg(test)]
mod routing_tests {
    use super::*;

    /// The default routes are KVM's own, so routing an MSI changes nothing
    /// about the legacy lines.
    #[test]
    fn the_table_keeps_every_legacy_line() {
        let t = routing_table(&[(24, 0xFEE0_0000, 0x41)], true);
        assert_eq!(t.len(), 24 + 16 + 1);
        let ioapic = |g: u32| t.iter().any(|e| e.gsi == g && e.u[0] == KVM_IRQCHIP_IOAPIC && e.u[1] == g);
        assert!((0..24).all(ioapic), "every line to its IOAPIC pin");
        assert!(t.iter().any(|e| e.gsi == 9 && e.u[0] == KVM_IRQCHIP_PIC_SLAVE && e.u[1] == 1));
        let m = t.last().unwrap();
        assert_eq!((m.gsi, m.kind, m.u[0], m.u[2]), (24, KVM_IRQ_ROUTING_MSI, 0xFEE0_0000, 0x41));
    }
}

/// A handle that can raise interrupt lines on this machine's in-kernel
/// controller, shareable with the device models that need to.
///
/// beemu's devices raise interrupts through beemu's own PIC. Under hardware
/// virtualisation the kernel owns the controller — the guest's reads and
/// writes of ports 0x20 and 0xA0 never reach userspace at all — so a raise
/// has to be forwarded to it instead. This is what does the forwarding.
#[derive(Clone)]
pub struct IrqHandle(std::rc::Rc<OwnedFd>);

/// Replace the whole interrupt routing table.
fn set_gsi_routes(fd: RawFd, entries: &[KvmIrqRoutingEntry]) -> io::Result<()> {
    let mut buf = vec![0u8; 8 + std::mem::size_of_val(entries)];
    buf[..4].copy_from_slice(&(entries.len() as u32).to_ne_bytes());
    for (i, e) in entries.iter().enumerate() {
        let at = 8 + i * std::mem::size_of::<KvmIrqRoutingEntry>();
        // SAFETY: a plain-old-data structure copied into a byte buffer of
        // the right size.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                e as *const _ as *const u8,
                std::mem::size_of::<KvmIrqRoutingEntry>(),
            )
        };
        buf[at..at + bytes.len()].copy_from_slice(bytes);
    }
    // SAFETY: the request takes the header followed by its entries.
    unsafe { ioctl(fd, KVM_SET_GSI_ROUTING, buf.as_ptr() as u64)? };
    Ok(())
}

impl IrqHandle {
    /// Deliver a message-signalled interrupt now, as a device's write to the
    /// interrupt window would. `address` carries the destination's high bits
    /// in its upper half (see `Vm::create_split_irqchip`).
    pub fn signal_msi(&self, address: u64, data: u32) -> io::Result<()> {
        let msi = KvmMsi {
            address_lo: address as u32,
            address_hi: (address >> 32) as u32,
            data,
            ..KvmMsi::default()
        };
        // SAFETY: the request reads this structure.
        unsafe { ioctl(self.0.as_raw_fd(), KVM_SIGNAL_MSI, &msi as *const _ as u64)? };
        Ok(())
    }

    /// With a split irqchip: replace the routing table with `msi` alone, as
    /// (gsi, address, data). Routes on GSIs 0 to 23 stand for the I/O
    /// APIC's pins; the kernel exits on the EOI of any level-triggered
    /// vector they name.
    pub fn set_split_routes(&self, msi: &[(u32, u64, u32)]) -> io::Result<()> {
        set_gsi_routes(self.0.as_raw_fd(), &routing_table(msi, false))
    }

    /// Pulse a legacy interrupt line: up, then down.
    ///
    /// The devices that use this model edge-triggered interrupts — a raise is
    /// an event, not a level they later clear — so the line is lowered
    /// immediately, which is what the kernel's controller expects for one.
    /// Drive a line to a level and leave it there.
    ///
    /// A device on a shared, level-triggered line holds it until its own
    /// status register says it has been serviced. Pulsing such a line loses
    /// interrupts: the kernel's controller will not redeliver while the
    /// previous one is unacknowledged, and by the time it is, a pulse is over.
    pub fn set_level(&self, irq: u32, level: bool) -> io::Result<()> {
        let l = KvmIrqLevel {
            irq,
            level: u32::from(level),
        };
        // SAFETY: the request takes a pointer to this structure.
        unsafe { ioctl(self.0.as_raw_fd(), KVM_IRQ_LINE, &l as *const _ as u64)? };
        Ok(())
    }

    /// What one of the kernel's two interrupt controllers is holding:
    /// `(requested, masked, in service, level-triggered)`, a bit per line,
    /// and then the vector its first line is delivered on.
    /// `chip` is 0 for the master and 1 for the slave.
    ///
    /// The controller is in the kernel, so a guest going round an interrupt
    /// handler for ever makes no exit and shows nothing here but a fixed
    /// instruction pointer. This is the only way to see which line it is.
    pub fn pic_state(&self, chip: u32) -> io::Result<(u8, u8, u8, u8, u8)> {
        // `struct kvm_irqchip`: the chip's number, padding, then a 512-byte
        // union whose first member for these chips is `struct kvm_pic_state`.
        let mut raw = [0u8; 520];
        raw[..4].copy_from_slice(&chip.to_ne_bytes());
        // SAFETY: the request reads and fills exactly this structure.
        unsafe { ioctl(self.0.as_raw_fd(), KVM_GET_IRQCHIP, raw.as_mut_ptr() as u64)? };
        // last_irr, irr, imr, isr, priority_add, irq_base, ... and elcr
        // fourteen bytes in.
        Ok((raw[8 + 1], raw[8 + 2], raw[8 + 3], raw[8 + 14], raw[8 + 5]))
    }

    /// The kernel's I/O APIC: its pending lines, a bit per pin, and the 24
    /// redirection entries as the guest last wrote them, with the
    /// remote-IRR and delivery-status bits the kernel keeps in them.
    ///
    /// The kernel refuses this request from any process but the one that
    /// made the machine, so a stuck line cannot be looked at from outside.
    pub fn ioapic_state(&self) -> io::Result<(u32, [u64; 24])> {
        const KVM_IRQCHIP_IOAPIC: u32 = 2;
        let mut raw = [0u8; 520];
        raw[..4].copy_from_slice(&KVM_IRQCHIP_IOAPIC.to_ne_bytes());
        // SAFETY: the request reads and fills exactly this structure.
        unsafe { ioctl(self.0.as_raw_fd(), KVM_GET_IRQCHIP, raw.as_mut_ptr() as u64)? };
        // `struct kvm_ioapic_state`: base address, ioregsel, id, irr,
        // padding, then the table.
        let state = &raw[8..];
        let irr = u32::from_ne_bytes(state[16..20].try_into().unwrap());
        let mut table = [0u64; 24];
        for (i, e) in table.iter_mut().enumerate() {
            let at = 24 + 8 * i;
            *e = u64::from_ne_bytes(state[at..at + 8].try_into().unwrap());
        }
        Ok((irr, table))
    }

    pub fn pulse(&self, irq: u32) -> io::Result<()> {
        for level in [1u32, 0] {
            let l = KvmIrqLevel { irq, level };
            // SAFETY: the request takes a pointer to this structure.
            unsafe { ioctl(self.0.as_raw_fd(), KVM_IRQ_LINE, &l as *const _ as u64)? };
        }
        Ok(())
    }
}

impl Vm {
    /// Give the guest a window of host memory as physical RAM.
    ///
    /// # Safety
    /// `host_addr` must be page-aligned, at least `size` bytes long, and must
    /// remain mapped and untouched by anything that assumes exclusive access
    /// for as long as the guest can run — the guest writes it directly, with
    /// no notification to us.
    pub unsafe fn set_user_memory_region(
        &mut self,
        guest_phys: u64,
        size: u64,
        host_addr: *mut u8,
    ) -> io::Result<u32> {
        // SAFETY: the caller's promise, passed on.
        unsafe { self.map_region(guest_phys, size, host_addr, 0) }
    }

    /// Map host memory into the guest as something the guest can read and
    /// execute but not write: a flash part. A store to it leaves the guest as
    /// an MMIO write, which is what a store to a flash chip that has not been
    /// put in its programming mode amounts to.
    ///
    /// # Safety
    /// As for [`Vm::set_user_memory_region`].
    pub unsafe fn set_readonly_memory_region(
        &mut self,
        guest_phys: u64,
        size: u64,
        host_addr: *mut u8,
    ) -> io::Result<u32> {
        // SAFETY: the caller's promise, passed on.
        unsafe { self.map_region(guest_phys, size, host_addr, KVM_MEM_READONLY) }
    }

    unsafe fn map_region(
        &mut self,
        guest_phys: u64,
        size: u64,
        host_addr: *mut u8,
        flags: u32,
    ) -> io::Result<u32> {
        let slot = self.slots;
        let region = KvmUserspaceMemoryRegion {
            slot,
            flags,
            guest_phys_addr: guest_phys,
            memory_size: size,
            userspace_addr: host_addr as u64,
        };
        // SAFETY: the request takes a pointer to this structure, and the
        // caller has promised the mapping it describes.
        unsafe {
            ioctl(
                self.fd.as_raw_fd(),
                KVM_SET_USER_MEMORY_REGION,
                &region as *const _ as u64,
            )?
        };
        self.slots += 1;
        Ok(slot)
    }

    /// Put host memory at `guest_phys` in a slot of its own, returning the
    /// slot so it can be moved or removed: a passed-through device's BAR,
    /// which the guest may place somewhere else.
    ///
    /// # Safety
    /// As for [`Vm::set_user_memory_region`].
    pub unsafe fn map_device_memory(
        &mut self,
        guest_phys: u64,
        size: u64,
        host_addr: *mut u8,
    ) -> io::Result<u32> {
        // SAFETY: the caller's promise, passed on.
        unsafe { self.map_region(guest_phys, size, host_addr, 0) }
    }

    /// Move a slot made by [`Vm::map_device_memory`] to `guest_phys`, or
    /// remove it with a size of zero.
    ///
    /// # Safety
    /// As for [`Vm::set_user_memory_region`].
    pub unsafe fn move_slot(
        &mut self,
        slot: u32,
        guest_phys: u64,
        size: u64,
        host_addr: *mut u8,
    ) -> io::Result<()> {
        // A slot cannot be moved in one step: it is removed (a size of zero),
        // then made again where it now belongs.
        let set = |gpa: u64, len: u64| -> io::Result<()> {
            let region = KvmUserspaceMemoryRegion {
                slot,
                flags: 0,
                guest_phys_addr: gpa,
                memory_size: len,
                userspace_addr: host_addr as u64,
            };
            // SAFETY: as in `map_region`.
            unsafe {
                ioctl(self.fd.as_raw_fd(), KVM_SET_USER_MEMORY_REGION, &region as *const _ as u64)?
            };
            Ok(())
        };
        set(0, 0)?;
        if size > 0 {
            set(guest_phys, size)?;
        }
        Ok(())
    }

    /// Have `fd` raise `gsi` when signalled. With `resample`, the line is
    /// level-triggered: KVM holds it until the guest acknowledges the
    /// interrupt, then signals `resample` so the device can raise it again.
    pub fn irqfd(&self, fd: RawFd, gsi: u32, resample: Option<RawFd>) -> io::Result<()> {
        let irqfd = KvmIrqfd {
            fd: fd as u32,
            gsi,
            flags: if resample.is_some() { KVM_IRQFD_FLAG_RESAMPLE } else { 0 },
            resamplefd: resample.unwrap_or(0) as u32,
            pad: [0; 16],
        };
        // SAFETY: the request takes a pointer to this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_IRQFD, &irqfd as *const _ as u64)? };
        Ok(())
    }

    /// Replace the interrupt routing table with the default one — every
    /// legacy line to its PIC and IOAPIC pins, as KVM sets it up — plus
    /// `msi`: GSIs that deliver a message-signalled interrupt, as (gsi,
    /// address, data).
    ///
    /// The whole table is replaced at once, which is why the default routes
    /// are written out here: leaving them out would disconnect every legacy
    /// interrupt the moment one MSI was routed.
    pub fn set_msi_routes(&self, msi: &[(u32, u64, u32)]) -> io::Result<()> {
        set_gsi_routes(self.fd.as_raw_fd(), &routing_table(msi, !self.split))
    }

    /// Keep the local APICs in the kernel and leave the I/O APIC and PIC to
    /// userspace, with the I/O APIC's 24 pins reserved as GSIs 0 to 23.
    /// Must come before any vCPU is created.
    ///
    /// The kernel's I/O APIC cannot carry what interrupt remapping needs: it
    /// reads every redirection entry in the compatibility format, and it is a
    /// version 0x11 part with no EOI register, where the chipset's is 0x20.
    /// Windows' hypervisor would not enable remapping on it, and without
    /// remapping there is no DMA protection and no VBS.
    pub fn create_split_irqchip(&mut self) -> io::Result<()> {
        let cap = KvmEnableCap {
            cap: KVM_CAP_SPLIT_IRQCHIP,
            args: [24, 0, 0, 0],
            ..KvmEnableCap::default()
        };
        // SAFETY: the request takes a pointer to this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_ENABLE_CAP, &cap as *const _ as u64)? };
        self.split = true;
        // x2APIC destinations in full. A remapped interrupt can name any
        // 32-bit APIC identifier, and xAPIC's eight bits cannot carry it.
        let cap = KvmEnableCap {
            cap: KVM_CAP_X2APIC_API,
            args: [
                KVM_X2APIC_API_USE_32BIT_IDS | KVM_X2APIC_API_DISABLE_BROADCAST_QUIRK,
                0,
                0,
                0,
            ],
            ..KvmEnableCap::default()
        };
        // SAFETY: as above.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_ENABLE_CAP, &cap as *const _ as u64)? };
        Ok(())
    }

    /// Create the in-kernel PIC and IOAPIC.
    ///
    /// Whether to use these or beemu's own device models is the central
    /// question for this backend: the in-kernel chips are far faster, because
    /// an interrupt costs no exit to userspace, but they are the kernel's
    /// models rather than ours, with the kernel's fingerprints.
    pub fn create_irqchip(&self) -> io::Result<()> {
        // SAFETY: KVM_CREATE_IRQCHIP takes no argument.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_CREATE_IRQCHIP, 0)? };
        Ok(())
    }

    /// Create the in-kernel PIT.
    pub fn create_pit(&self) -> io::Result<()> {
        let cfg = KvmPitConfig::default();
        // SAFETY: the request takes a pointer to this structure.
        unsafe {
            ioctl(
                self.fd.as_raw_fd(),
                KVM_CREATE_PIT2,
                &cfg as *const _ as u64,
            )?
        };
        Ok(())
    }

    /// Let the guest execute `MONITOR` and `MWAIT` on the processor. Must be
    /// asked for before the first vCPU exists.
    ///
    /// Intercepted, the kernel completes `MWAIT` as a no-op: the guest is
    /// told (CPUID shows the processor's own MONITOR bit) that it can wait
    /// for a write to an address, and the wait returns at once, every time.
    /// A probe that arms a monitor and times the wait against a second
    /// processor's write saw 32 early returns in 32.
    ///
    /// What it costs the host: a vCPU waiting in `MWAIT` is, to the host's
    /// scheduler, a thread that is running. Windows' hypervisor idles this
    /// machine's processors with `HLT`, which still blocks the thread, so
    /// that is paid only by a guest that waits with `MWAIT` itself.
    pub fn let_guest_mwait(&self) -> io::Result<()> {
        // SAFETY: KVM_CHECK_EXTENSION takes the capability number by value.
        let allowed = unsafe {
            ioctl(self.fd.as_raw_fd(), KVM_CHECK_EXTENSION, u64::from(KVM_CAP_X86_DISABLE_EXITS))?
        };
        if allowed as u64 & KVM_X86_DISABLE_EXITS_MWAIT == 0 {
            return Err(io::Error::other("this host cannot leave MWAIT to a guest"));
        }
        let cap = KvmEnableCap {
            cap: KVM_CAP_X86_DISABLE_EXITS,
            args: [KVM_X86_DISABLE_EXITS_MWAIT, 0, 0, 0],
            ..KvmEnableCap::default()
        };
        // SAFETY: the request takes a pointer to this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_ENABLE_CAP, &cap as *const _ as u64)? };
        Ok(())
    }

    /// Route accesses to model-specific registers the kernel has no model of
    /// out to userspace, instead of the kernel faulting the guest on its own.
    ///
    /// The registers involved are the chipset's — power limits, platform
    /// identification, things only the machine's owner can answer for. The
    /// kernel's default of refusing them is the wrong default for a machine
    /// pretending to be real hardware: real firmware-era software reads these
    /// and expects numbers, not faults.
    pub fn route_unknown_msrs_to_userspace(&self) -> io::Result<()> {
        let cap = KvmEnableCap {
            cap: KVM_CAP_X86_USER_SPACE_MSR as u32,
            args: [KVM_MSR_EXIT_REASON_UNKNOWN | KVM_MSR_EXIT_REASON_FILTER, 0, 0, 0],
            ..KvmEnableCap::default()
        };
        // SAFETY: the request takes a pointer to this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_ENABLE_CAP, &cap as *const _ as u64)? };

        // Two whole ranges are taken back: the paravirtual registers the
        // kernel answers even with no paravirtual CPUID leaf shown, and the
        // Xen hypercall register. Inside the architectural low range only the
        // registers the machine models are taken; everything else stays with
        // the kernel.
        //
        // The bitmaps are built here and outlive the call. Their length is
        // rounded to a whole `long`, which is how the kernel copies them.
        //
        // The branch-record registers are the exception among the modelled
        // ones. Held here they are storage: `DEBUGCTL` reads back what was
        // written and the processor never hears of it, so branch
        // single-stepping traps on every instruction and the branch stack
        // stays empty. A host module that can give the guest the
        // processor's own (scripts/host-kvm, `lab_debugctl_raw`) is left to.
        //
        // The performance counters likewise. Held here they were registers
        // that kept what was written and never counted: a fixed counter
        // programmed and read back after a million instructions said zero.
        // The kernel's virtual PMU counts.
        let kernel_keeps = kernel_keeps_branch_records();
        let kernel_counts = kernel_counts_for_the_guest();
        let kernel_clocks = kernel_answers_aperf_mperf();
        let mut low = vec![0xFFu8; 0x1000 / 8];
        for &msr in MSRS_ANSWERED_HERE.iter().filter(|&&m| {
            m < 0x1000
                && !(kernel_keeps && is_branch_record_msr(m))
                && !(kernel_counts && is_performance_counter_msr(m))
                && !(kernel_clocks && matches!(m, 0xE7 | 0xE8))
        }) {
            low[(msr / 8) as usize] &= !(1u8 << (msr % 8));
        }
        static PARAVIRT: [u8; 0x100 / 8] = [0; 0x100 / 8];
        static XEN: [u8; 8] = [0; 8];

        let mut filter = KvmMsrFilter::default();
        filter.ranges[0] = KvmMsrFilterRange {
            flags: KVM_MSR_FILTER_READ | KVM_MSR_FILTER_WRITE,
            nmsrs: 0x1000,
            base: 0,
            _pad: 0,
            bitmap: low.as_ptr(),
        };
        filter.ranges[1] = KvmMsrFilterRange {
            flags: KVM_MSR_FILTER_READ | KVM_MSR_FILTER_WRITE,
            nmsrs: PARAVIRT.len() as u32 * 8,
            base: 0x4B56_4D00,
            _pad: 0,
            bitmap: PARAVIRT.as_ptr(),
        };
        filter.ranges[2] = KvmMsrFilterRange {
            flags: KVM_MSR_FILTER_READ | KVM_MSR_FILTER_WRITE,
            nmsrs: 1,
            base: XEN_HYPERCALL_MSR,
            _pad: 0,
            bitmap: XEN.as_ptr(),
        };
        // SAFETY: the request takes a pointer to this structure, whose
        // bitmap pointers outlive the call.
        let _ = unsafe {
            ioctl(self.fd.as_raw_fd(), KVM_X86_SET_MSR_FILTER, &filter as *const _ as u64)
        };
        Ok(())
    }

    /// Make `VMCALL` and `VMMCALL` fault, as they do on a processor no
    /// hypervisor is running under.
    ///
    /// Left to itself the kernel answers both. `VMCALL` from an application
    /// returns an error code in `rax` and carries on; `VMMCALL`, the other
    /// vendor's, has the kernel rewrite it into `VMCALL` in the guest's own
    /// code — which for code in a read-only page surfaces as an access
    /// violation. A program that runs either under an exception handler
    /// learns it is in a virtual machine, and which one: VMAware reported
    /// "KVM interception". Here the rewriting is turned off, so `VMMCALL`
    /// raises the invalid-opcode fault it does natively, and `VMCALL` is
    /// handed out to be refused the same way ([`Vcpu::refuse_hypercall`]).
    ///
    /// Each half is skipped on a kernel without it, and says so.
    pub fn fault_hypercalls(&self) -> io::Result<()> {
        // SAFETY: KVM_CHECK_EXTENSION takes the capability number by value.
        let quirks = unsafe { ioctl(self.fd.as_raw_fd(), KVM_CHECK_EXTENSION, KVM_CAP_DISABLE_QUIRKS2) }?;
        if quirks as u64 & KVM_X86_QUIRK_FIX_HYPERCALL_INSN == 0 {
            return Err(io::Error::other("the kernel cannot stop rewriting VMMCALL"));
        }
        let cap = KvmEnableCap {
            cap: KVM_CAP_DISABLE_QUIRKS2 as u32,
            args: [KVM_X86_QUIRK_FIX_HYPERCALL_INSN, 0, 0, 0],
            ..KvmEnableCap::default()
        };
        // SAFETY: the request takes a pointer to this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_ENABLE_CAP, &cap as *const _ as u64)? };

        // SAFETY: as above.
        let xen = unsafe { ioctl(self.fd.as_raw_fd(), KVM_CHECK_EXTENSION, KVM_CAP_XEN_HVM) }?;
        if xen as u32 & KVM_XEN_HVM_CONFIG_INTERCEPT_HCALL == 0 {
            return Err(io::Error::other("the kernel cannot hand VMCALL out"));
        }
        let config = KvmXenHvmConfig {
            flags: KVM_XEN_HVM_CONFIG_INTERCEPT_HCALL,
            msr: XEN_HYPERCALL_MSR,
            blob_addr_32: 0,
            blob_addr_64: 0,
            blob_size_32: 0,
            blob_size_64: 0,
            pad: [0; 30],
        };
        // SAFETY: the request takes a pointer to this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_XEN_HVM_CONFIG, &config as *const _ as u64)? };
        Ok(())
    }

    /// Raise or lower a legacy interrupt line on the in-kernel irqchip.
    pub fn set_irq_line(&self, irq: u32, level: bool) -> io::Result<()> {
        let l = KvmIrqLevel {
            irq,
            level: level as u32,
        };
        // SAFETY: the request takes a pointer to this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_IRQ_LINE, &l as *const _ as u64)? };
        Ok(())
    }

    /// A handle for raising interrupt lines, shareable with device models.
    pub fn irq_handle(&self) -> IrqHandle {
        IrqHandle(self.fd.clone())
    }

    /// Create a virtual CPU.
    pub fn create_vcpu(&self, id: u32) -> io::Result<Vcpu> {
        // SAFETY: KVM_CREATE_VCPU takes the vCPU id by value.
        let fd = unsafe { ioctl(self.fd.as_raw_fd(), KVM_CREATE_VCPU, id as u64)? };
        // SAFETY: a fresh, owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };

        // The kernel shares the exit-description page with us by mapping it.
        // SAFETY: mapping the size the kernel told us, on the vCPU's own fd.
        let run = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                self.vcpu_mmap_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if run == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Vcpu {
            fd,
            run: run.cast::<u8>(),
            run_size: self.vcpu_mmap_size,
        })
    }
}

/// A virtual CPU, and the shared page describing why it last stopped.
pub struct Vcpu {
    fd: OwnedFd,
    run: *mut u8,
    run_size: usize,
}

// SAFETY: the shared page belongs to this vCPU and to nothing else, and the
// vCPU is used from one thread at a time — moving it moves the only handle
// to the page with it. The second processor onwards are made on the machine's
// thread and then handed to threads of their own to run on.
unsafe impl Send for Vcpu {}

impl Vcpu {
    /// Make [`VcpuWaker::wake`] able to interrupt this vCPU without losing
    /// wakeups. Call from the thread that will run it.
    ///
    /// The signal is blocked on this thread and handed to KVM, which unblocks
    /// it for exactly the span the guest is executing and restores the mask on
    /// the way out. That handover is the whole point: a signal delivered while
    /// the run loop is between guest entries — servicing a device, drawing,
    /// draining the wire — runs a handler that does nothing and is then gone,
    /// and the thread proceeds into the guest and stays there until the next
    /// periodic wakeup. Blocked instead, it stays pending and is delivered the
    /// instant the guest is entered, which turns it back into the immediate
    /// return it was meant to be.
    pub fn allow_wakeups(&self) -> io::Result<()> {
        extern "C" fn on_wake(_: libc::c_int) {}

        // SAFETY: the handler is async-signal-safe: it has no body. The masks
        // are live, correctly sized structures for the calls they are given
        // to, and the ioctl argument is the layout the request documents.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_wake as extern "C" fn(libc::c_int) as usize;
            // Deliberately not SA_RESTART: the return is the point.
            sa.sa_flags = 0;
            if libc::sigaction(WAKE_SIGNAL, &sa, std::ptr::null_mut()) < 0 {
                return Err(io::Error::last_os_error());
            }

            let mut wake_only: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut wake_only);
            libc::sigaddset(&mut wake_only, WAKE_SIGNAL);
            if libc::pthread_sigmask(libc::SIG_BLOCK, &wake_only, std::ptr::null_mut()) != 0 {
                return Err(io::Error::last_os_error());
            }

            // What the mask should be *inside* the guest: whatever it is now,
            // less the one signal that is allowed to cut the guest short.
            let mut in_guest: libc::sigset_t = std::mem::zeroed();
            if libc::pthread_sigmask(libc::SIG_SETMASK, std::ptr::null(), &mut in_guest) != 0 {
                return Err(io::Error::last_os_error());
            }
            libc::sigdelset(&mut in_guest, WAKE_SIGNAL);

            let mut arg = [0u8; 4 + KERNEL_SIGSET_LEN];
            arg[0..4].copy_from_slice(&(KERNEL_SIGSET_LEN as u32).to_le_bytes());
            // The C library's set is larger than the kernel's, but the low
            // eight bytes are the same sixty-four signals in the same order.
            std::ptr::copy_nonoverlapping(
                &in_guest as *const libc::sigset_t as *const u8,
                arg[4..].as_mut_ptr(),
                KERNEL_SIGSET_LEN,
            );
            ioctl(
                self.fd.as_raw_fd(),
                KVM_SET_SIGNAL_MASK,
                arg.as_ptr() as u64,
            )?;
        }
        Ok(())
    }

    /// Consume any wake signal left pending by an interrupted entry.
    ///
    /// The signal is blocked on this thread, which is what stops a wakeup
    /// being lost — but it also means its handler never runs, so the kernel
    /// holds it pending indefinitely. KVM unblocks it for the guest, finds it
    /// already pending, and returns straight back out. Left undrained it turns
    /// every subsequent entry into an instant return and the guest never
    /// executes another instruction.
    fn drain_wake_signal(&self) {
        // SAFETY: a zero timeout makes this a non-blocking check of this
        // thread's pending set, and both structures are live and owned here.
        unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, WAKE_SIGNAL);
            let now = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            while libc::sigtimedwait(&set, std::ptr::null_mut(), &now) > 0 {}
        }
    }

    /// Enter the guest. Returns when the guest exits to userspace.
    pub fn run(&mut self) -> io::Result<Exit> {
        // SAFETY: KVM_RUN takes no argument.
        match unsafe { ioctl(self.fd.as_raw_fd(), KVM_RUN, 0) } {
            Ok(_) => {}
            // A signal arrived. That is how the outside world takes the CPU
            // back from a guest that would otherwise never return — one that
            // has halted, or is simply running. The exit description belongs
            // to the *previous* exit and must not be read as if it were new.
            Err(e) if e.raw_os_error() == Some(libc::EINTR) => {
                self.drain_wake_signal();
                return Ok(Exit::Interrupted);
            }
            // A processor that has not been started yet. The kernel holds it
            // until something happens to it — the INIT and SIPI another
            // processor sends to start it — and then hands back "try again"
            // rather than running it, so that the next entry starts it in the
            // state the startup message gave it. Taken for a failure, every
            // processor but the first stopped the moment the machine began.
            Err(e) if e.raw_os_error() == Some(libc::EAGAIN) => return Ok(Exit::Interrupted),
            Err(e) => return Err(e),
        }
        Ok(self.exit())
    }

    /// Read a field out of the shared `kvm_run` page.
    fn field<T: Copy>(&self, off: usize) -> T {
        debug_assert!(off + std::mem::size_of::<T>() <= self.run_size);
        // SAFETY: within the mapping the kernel gave us, and every field read
        // this way is a plain integer the kernel wrote.
        unsafe { self.run.add(off).cast::<T>().read_unaligned() }
    }

    fn set_field<T: Copy>(&mut self, off: usize, v: T) {
        debug_assert!(off + std::mem::size_of::<T>() <= self.run_size);
        // SAFETY: as `field`.
        unsafe { self.run.add(off).cast::<T>().write_unaligned(v) }
    }

    /// Describe why the guest last left.
    fn exit(&self) -> Exit {
        let reason: u32 = self.field(run::EXIT_REASON);
        let u = run::UNION;
        match reason {
            KVM_EXIT_IO => Exit::Io {
                out: self.field::<u8>(u + run::IO_DIRECTION) == KVM_EXIT_IO_OUT,
                size: self.field::<u8>(u + run::IO_SIZE),
                port: self.field::<u16>(u + run::IO_PORT),
                count: self.field::<u32>(u + run::IO_COUNT),
                data_offset: self.field::<u64>(u + run::IO_DATA_OFFSET),
            },
            KVM_EXIT_MMIO => Exit::Mmio {
                addr: self.field::<u64>(u + run::MMIO_PHYS_ADDR),
                len: self.field::<u32>(u + run::MMIO_LEN),
                write: self.field::<u8>(u + run::MMIO_IS_WRITE) != 0,
            },
            KVM_EXIT_HLT => Exit::Hlt,
            KVM_EXIT_IOAPIC_EOI => Exit::IoapicEoi {
                vector: self.field::<u8>(u),
            },
            KVM_EXIT_SHUTDOWN => Exit::Shutdown,
            KVM_EXIT_IRQ_WINDOW_OPEN => Exit::IrqWindowOpen,
            KVM_EXIT_FAIL_ENTRY => Exit::FailEntry,
            KVM_EXIT_INTERNAL_ERROR => Exit::InternalError,
            KVM_EXIT_UNKNOWN => Exit::Unknown,
            KVM_EXIT_X86_RDMSR => Exit::Rdmsr {
                index: self.field(u + run::MSR_INDEX),
            },
            KVM_EXIT_X86_WRMSR => Exit::Wrmsr {
                index: self.field(u + run::MSR_INDEX),
                data: self.field(u + run::MSR_DATA),
            },
            KVM_EXIT_XEN if self.field::<u32>(u + run::XEN_TYPE) == KVM_EXIT_XEN_HCALL => {
                Exit::Hypercall {
                    cpl: self.field(u + run::XEN_HCALL_CPL),
                }
            }
            other => Exit::Other(other),
        }
    }

    /// Answer the MSR access the last exit reported.
    ///
    /// For a read, `Some(value)` is what the register holds; `None` means the
    /// register does not exist and the guest gets the fault the hardware
    /// would give it. Written into the shared page, where the kernel reads it
    /// on the next entry.
    pub fn complete_msr(&mut self, value: Option<u64>) {
        let u = run::UNION;
        match value {
            Some(v) => {
                self.set_field::<u8>(u + run::MSR_ERROR, 0);
                self.set_field::<u64>(u + run::MSR_DATA, v);
            }
            None => self.set_field::<u8>(u + run::MSR_ERROR, 1),
        }
    }

    /// The bytes a PIO exit is transferring, at the offset the kernel named.
    ///
    /// # Safety
    /// Only valid immediately after a [`Exit::Io`], with that exit's
    /// `data_offset` and a length of `size * count`.
    pub unsafe fn io_data(&mut self, data_offset: u64, len: usize) -> &mut [u8] {
        debug_assert!(data_offset as usize + len <= self.run_size);
        // SAFETY: the kernel placed the buffer inside the shared page and the
        // caller passes back the offset and length it announced.
        unsafe { std::slice::from_raw_parts_mut(self.run.add(data_offset as usize), len) }
    }

    /// The bytes an MMIO exit is transferring.
    ///
    /// # Safety
    /// Only valid immediately after a [`Exit::Mmio`], with that exit's `len`.
    pub unsafe fn mmio_data(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= 8);
        // SAFETY: an eight-byte inline buffer in the exit union.
        unsafe { std::slice::from_raw_parts_mut(self.run.add(run::UNION + run::MMIO_DATA), len) }
    }

    /// Whether the guest can take an interrupt right now.
    pub fn ready_for_interrupt(&self) -> bool {
        self.field::<u8>(run::READY_FOR_INTERRUPT_INJECTION) != 0
            && self.field::<u8>(run::IF_FLAG) != 0
    }

    /// Ask to be told when the guest can take an interrupt.
    pub fn request_interrupt_window(&mut self, want: bool) {
        self.set_field::<u8>(run::REQUEST_INTERRUPT_WINDOW, want as u8);
    }

    /// Deliver a hardware interrupt vector directly, for use when the PIC is
    /// beemu's rather than the kernel's.
    pub fn interrupt(&self, vector: u32) -> io::Result<()> {
        // SAFETY: the request takes a pointer to the vector.
        unsafe {
            ioctl(
                self.fd.as_raw_fd(),
                KVM_INTERRUPT,
                &vector as *const u32 as u64,
            )?
        };
        Ok(())
    }

    /// Tell the guest what processor it is running on.
    ///
    /// Without this the guest sees an almost empty CPUID and a modern kernel
    /// stops with "requires an x86-64 CPU, but only detected an i486".
    pub fn set_cpuid2(&self, entries: &[KvmCpuidEntry2]) -> io::Result<()> {
        let mut buf = vec![0u8; 8 + std::mem::size_of_val(entries)];
        buf[0..4].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for (i, e) in entries.iter().enumerate() {
            let at = 8 + i * std::mem::size_of::<KvmCpuidEntry2>();
            // SAFETY: within the buffer, writing a plain-data structure.
            unsafe {
                std::ptr::write_unaligned(buf.as_mut_ptr().add(at) as *mut KvmCpuidEntry2, *e)
            };
        }
        // SAFETY: the request reads the header and that many entries.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_SET_CPUID2, buf.as_ptr() as u64)? };
        Ok(())
    }

    /// Give the processor the machine-check capabilities this family has:
    /// sixteen banks and corrected-error interrupts (CMCI), with its local
    /// APIC's CMCI entry.
    ///
    /// Left to the kernel's default there was no CMCI, and so no CMCI entry
    /// in the local APIC. In xAPIC mode Windows' write to it was a store the
    /// kernel ignored; once interrupt remapping let Windows switch to x2APIC
    /// mode the same write became WRMSR 0x82F, which faulted, and the machine
    /// reset a second into every boot.
    pub fn setup_machine_check(&self) -> io::Result<()> {
        const BANKS: u64 = 16;
        const CMCI_P: u64 = 1 << 10;
        let cap = BANKS | CMCI_P;
        // SAFETY: the request reads one u64.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_X86_SETUP_MCE, &cap as *const u64 as u64)? };
        Ok(())
    }

    /// Lock IA32_FEATURE_CONTROL with VMX enabled outside SMX, as firmware
    /// does on a board with virtualization switched on. Call it after
    /// [`Vcpu::set_cpuid2`]: the kernel only accepts the VMX bit once the
    /// processor it describes has VMX.
    ///
    /// The kernel must hold this value, not the machine. Its `VMXON` checks
    /// its own copy, so a value answered from userspace reads as enabled
    /// while `VMXON` would still fault. Left at zero, Windows logs
    /// "Hypervisor launch failed; Either VMX not present or not enabled in
    /// BIOS".
    pub fn enable_vmx(&self) -> io::Result<()> {
        const IA32_FEATURE_CONTROL: u32 = 0x3A;
        const LOCKED_VMX_OUTSIDE_SMX: u64 = 0x5;
        self.set_msrs(&[(IA32_FEATURE_CONTROL, LOCKED_VMX_OUTSIDE_SMX)])
    }

    /// Read one register the kernel keeps itself.
    pub fn get_msr(&self, index: u32) -> io::Result<u64> {
        let mut buf = [0u8; 8 + 16];
        buf[0..4].copy_from_slice(&1u32.to_le_bytes());
        buf[8..12].copy_from_slice(&index.to_le_bytes());
        // SAFETY: the request reads the header and fills the one entry.
        let read = unsafe { ioctl(self.fd.as_raw_fd(), KVM_GET_MSRS, buf.as_mut_ptr() as u64)? };
        if read != 1 {
            return Err(io::Error::other(format!("the kernel has no MSR {index:#x}")));
        }
        Ok(u64::from_le_bytes(buf[16..24].try_into().unwrap()))
    }

    /// Stop offering a nested hypervisor APIC virtualization: APIC-register
    /// virtualization, virtual-interrupt delivery, and the posted interrupts
    /// that need them. The kernel takes a narrowed capability register from
    /// userspace, never a widened one.
    ///
    /// With nested MBEC offered, Windows' hypervisor turns APIC
    /// virtualization on for the root partition, and the kernel's nested
    /// APICv then wedges a processor: Windows stopped with
    /// DPC_WATCHDOG_VIOLATION a few minutes after logon. Proxmox reported the
    /// same freezes with MBEC and VBS on 7.2, and the same cure. MBEC itself
    /// is the large win and stays.
    pub fn hide_nested_apicv(&self) -> io::Result<()> {
        const PROCBASED_CTLS2: u32 = 0x48B;
        const TRUE_PINBASED_CTLS: u32 = 0x48D;
        // Allowed-1 settings are the high half.
        const APIC_REGISTER_VIRT: u64 = 1 << (32 + 8);
        const VIRTUAL_INTR_DELIVERY: u64 = 1 << (32 + 9);
        const POSTED_INTERRUPTS: u64 = 1 << (32 + 7);
        let secondary = self.get_msr(PROCBASED_CTLS2)?;
        let pin = self.get_msr(TRUE_PINBASED_CTLS)?;
        self.set_msrs(&[
            (PROCBASED_CTLS2, secondary & !(APIC_REGISTER_VIRT | VIRTUAL_INTR_DELIVERY)),
            (TRUE_PINBASED_CTLS, pin & !POSTED_INTERRUPTS),
        ])
    }

    /// Write registers the kernel keeps itself, as `(index, value)` pairs.
    /// Fails unless the kernel took every one: it stops at the first it
    /// refuses and reports how many it got through.
    pub fn set_msrs(&self, entries: &[(u32, u64)]) -> io::Result<()> {
        // `struct kvm_msrs`: count and padding, then 16-byte entries of
        // index, reserved and data.
        let mut buf = vec![0u8; 8 + 16 * entries.len()];
        buf[0..4].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for (i, &(index, data)) in entries.iter().enumerate() {
            let at = 8 + 16 * i;
            buf[at..at + 4].copy_from_slice(&index.to_le_bytes());
            buf[at + 8..at + 16].copy_from_slice(&data.to_le_bytes());
        }
        // SAFETY: the request reads the header and that many entries.
        let written = unsafe { ioctl(self.fd.as_raw_fd(), KVM_SET_MSRS, buf.as_ptr() as u64)? };
        match entries.get(written as usize) {
            None => Ok(()),
            Some(&(index, data)) => {
                Err(io::Error::other(format!("the kernel refused MSR {index:#x} = {data:#x}")))
            }
        }
    }

    /// Answer the `VMCALL` the last exit reported the way a processor with no
    /// hypervisor under it does: an invalid-opcode fault at the instruction,
    /// with every register as it was.
    ///
    /// The kernel finishes a handed-out hypercall itself on the next entry —
    /// it puts a result in `rax` and steps past the instruction — and a fault
    /// injected before that would be delivered after the step, pointing at
    /// the next instruction. So the entry is made first with an immediate
    /// exit, which completes the hypercall without running the guest, and
    /// then the registers are put back and the fault raised. Any single-step
    /// trap the step queued is replaced too: an instruction that faults does
    /// not complete, and is not stepped over.
    pub fn refuse_hypercall(&mut self) -> io::Result<()> {
        let before = self.regs()?;
        self.set_field::<u8>(run::IMMEDIATE_EXIT, 1);
        // SAFETY: KVM_RUN takes no argument.
        let entered = unsafe { ioctl(self.fd.as_raw_fd(), KVM_RUN, 0) };
        self.set_field::<u8>(run::IMMEDIATE_EXIT, 0);
        match entered {
            Err(e) if e.raw_os_error() == Some(libc::EINTR) => {}
            Ok(_) => return Err(io::Error::other("the guest ran past an immediate exit")),
            Err(e) => return Err(e),
        }
        self.set_regs(&before)?;
        let mut events = KvmVcpuEvents::default();
        // SAFETY: the request writes into this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_GET_VCPU_EVENTS, &mut events as *mut _ as u64)? };
        events.exception_injected = 1;
        events.exception_pending = 0;
        events.exception_nr = UD_VECTOR;
        events.exception_has_error_code = 0;
        events.exception_error_code = 0;
        events.exception_has_payload = 0;
        events.exception_payload = 0;
        // SAFETY: the request reads from this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_SET_VCPU_EVENTS, &events as *const _ as u64)? };
        Ok(())
    }

    pub fn regs(&self) -> io::Result<KvmRegs> {
        let mut r = KvmRegs::default();
        // SAFETY: the request writes into this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_GET_REGS, &mut r as *mut _ as u64)? };
        Ok(r)
    }

    pub fn set_regs(&self, r: &KvmRegs) -> io::Result<()> {
        // SAFETY: the request reads from this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_SET_REGS, r as *const _ as u64)? };
        Ok(())
    }

    pub fn sregs(&self) -> io::Result<KvmSregs> {
        let mut s = KvmSregs::default();
        // SAFETY: the request writes into this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_GET_SREGS, &mut s as *mut _ as u64)? };
        Ok(s)
    }

    pub fn set_sregs(&self, s: &KvmSregs) -> io::Result<()> {
        // SAFETY: the request reads from this structure.
        unsafe { ioctl(self.fd.as_raw_fd(), KVM_SET_SREGS, s as *const _ as u64)? };
        Ok(())
    }
}

impl Drop for Vcpu {
    fn drop(&mut self) {
        // SAFETY: unmapping exactly what was mapped in `create_vcpu`.
        unsafe { libc::munmap(self.run.cast(), self.run_size) };
    }
}

/// Why the guest left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Exit {
    /// Port I/O. The data lives in the shared page at `data_offset`.
    Io {
        out: bool,
        size: u8,
        port: u16,
        count: u32,
        data_offset: u64,
    },
    /// An access to guest physical memory that is not RAM.
    Mmio { addr: u64, len: u32, write: bool },
    Hlt,
    Shutdown,
    IrqWindowOpen,
    FailEntry,
    InternalError,
    /// KVM_EXIT_UNKNOWN: a hardware exit the kernel could not classify.
    Unknown,
    /// The guest read a model-specific register the kernel has no model of.
    /// Answer with [`Vcpu::complete_msr`] before re-entering.
    Rdmsr { index: u32 },
    /// The same, for a write. The data is what the guest tried to store.
    Wrmsr { index: u32, data: u64 },
    /// The guest ran `VMCALL`, at privilege level `cpl`. Answer with
    /// [`Vcpu::refuse_hypercall`] before re-entering.
    Hypercall { cpl: u32 },
    /// With the I/O APIC in userspace: the guest acknowledged a
    /// level-triggered interrupt whose vector an I/O APIC route names. The
    /// I/O APIC clears that pin's remote IRR, as it does on a broadcast EOI.
    IoapicEoi { vector: u8 },
    /// A signal took the CPU back before the guest stopped for a reason of
    /// its own. Nothing happened; the caller may look around and re-enter.
    Interrupted,
    Other(u32),
}

/// A handle that pulls a vCPU out of `KVM_RUN` from another thread.
///
/// Hardware does not wait to be asked. A frame lands on the wire, the card
/// raises its interrupt, and the processor leaves what it was doing to deal
/// with it. A device that is instead serviced once per turn of the run loop
/// answers at the run loop's pace rather than the wire's — with a hundred
/// millisecond wakeup that is a hundred millisecond ping, on a link where the
/// two ends are the same machine.
///
/// This is a targeted wakeup, not the periodic one: see [`WAKE_SIGNAL`] for
/// why it uses a signal of its own, and [`Vcpu::allow_wakeups`], which must be
/// called on the vCPU's thread before a wakeup can be relied on to arrive.
/// The signal that pulls a vCPU out of its guest.
///
/// Not `SIGALRM`: that one is the process-wide periodic wakeup, delivered by
/// an interval timer to whichever thread will take it. This one is aimed at a
/// specific thread and is blocked everywhere it is not wanted, which is what
/// makes the handover in [`Vcpu::allow_wakeups`] work.
pub const WAKE_SIGNAL: libc::c_int = libc::SIGUSR1;

static WAKES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy)]
pub struct VcpuWaker(libc::pthread_t);

// SAFETY: a thread handle is an opaque id, and `pthread_kill` is specified to
// be safe to call from any thread.
unsafe impl Send for VcpuWaker {}
unsafe impl Sync for VcpuWaker {}

impl VcpuWaker {
    /// Make a waker for the calling thread, which must be the one that runs
    /// the vCPU.
    pub fn for_current_thread() -> Self {
        // SAFETY: takes no arguments and cannot fail.
        Self(unsafe { libc::pthread_self() })
    }

    /// How many times a vCPU has been pulled out of its guest this way, so
    /// that a device serviced by a waker can be told apart from one serviced
    /// by the periodic wakeup it was meant to replace.
    pub fn wakes() -> u64 {
        WAKES.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Interrupt the vCPU so the run loop gets control.
    ///
    /// Only reliable once [`Vcpu::allow_wakeups`] has been called on the
    /// target thread; without it a signal that arrives while the thread is
    /// outside the guest is discarded.
    pub fn wake(&self) {
        WAKES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the thread is alive for as long as the machine is, and the
        // signal has a handler that does nothing beyond causing the return.
        unsafe {
            libc::pthread_kill(self.0, WAKE_SIGNAL);
        }
    }

    /// Wake the vCPU whenever `fd` has something to read.
    ///
    /// The returned handle is the watcher, which parks itself after each
    /// wakeup and must be unparked once the descriptor has been drained.
    /// Without that handshake it would wake the vCPU again immediately, since
    /// a descriptor with unread data stays readable — the park is how the
    /// watcher is told the run loop has caught up.
    ///
    /// The watcher deliberately does no reading of its own: what arrives has
    /// to be written into guest memory, and guest memory belongs to the thread
    /// running the machine.
    pub fn wake_on_readable(self, fd: RawFd) -> io::Result<std::thread::Thread> {
        let handle = std::thread::Builder::new()
            .name("beemu-wake".into())
            .spawn(move || {
                loop {
                    let mut p = libc::pollfd {
                        fd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: one descriptor, which outlives this thread.
                    let r = unsafe { libc::poll(&mut p, 1, -1) };
                    if r < 0 && io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                        return;
                    }
                    self.wake();
                    std::thread::park();
                }
            })?;
        Ok(handle.thread().clone())
    }
}

/// Arrange for a signal to interrupt `KVM_RUN` periodically.
///
/// Without this a VMM has no way back from a guest that does not exit: one
/// that has halted waiting for an interrupt, or one simply running. The
/// handler does nothing — its only job is to exist, so the kernel returns
/// `EINTR` rather than restarting the call.
///
/// # Safety
/// Installs a process-wide signal handler and interval timer. Call once.
pub unsafe fn interrupt_periodically(micros: i64) -> io::Result<()> {
    extern "C" fn on_alarm(_: libc::c_int) {}

    // SAFETY: `on_alarm` is async-signal-safe — it does nothing at all.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_alarm as extern "C" fn(libc::c_int) as usize;
        // Deliberately not SA_RESTART: the point is to *not* restart the
        // ioctl, so that the run loop gets control back.
        sa.sa_flags = 0;
        if libc::sigaction(libc::SIGALRM, &sa, std::ptr::null_mut()) < 0 {
            return Err(io::Error::last_os_error());
        }

        let it = libc::itimerval {
            it_interval: libc::timeval {
                tv_sec: 0,
                tv_usec: micros,
            },
            it_value: libc::timeval {
                tv_sec: 0,
                tv_usec: micros,
            },
        };
        if libc::setitimer(libc::ITIMER_REAL, &it, std::ptr::null_mut()) < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Stop the periodic wakeup [`interrupt_periodically`] started.
///
/// For a process about to replace itself. An interval timer survives `exec`
/// and a signal handler does not, so the timer left running delivers its next
/// `SIGALRM` to a program that has not yet installed anything to catch it —
/// and the default action for that signal is to die. A machine restarted by
/// its guest lasted a tenth of a second: Windows' installer copied its files,
/// asked for the restart, and the process exited 142 with nothing on the
/// screen and nothing in the log.
pub fn stop_periodic_interrupt() {
    // SAFETY: disarming a timer touches no memory but the argument.
    unsafe {
        let off: libc::itimerval = std::mem::zeroed();
        libc::setitimer(libc::ITIMER_REAL, &off, std::ptr::null_mut());
    }
}

/// Name this process `name` in the process table.
///
/// A machine its guest restarts replaces itself through `/proc/self/exe`,
/// and the kernel names a process for the file it executed: the restarted
/// machine was called `exe`. Nothing that looked for `beemu` found it —
/// including the check meant to stop a second machine starting on the same
/// disk while the first was still installing to it.
pub fn set_process_name(name: &str) {
    let mut buf = [0u8; 16];
    let n = name.len().min(15);
    buf[..n].copy_from_slice(&name.as_bytes()[..n]);
    // SAFETY: PR_SET_NAME reads a NUL-terminated string of at most sixteen
    // bytes, which `buf` is.
    unsafe {
        libc::prctl(libc::PR_SET_NAME, buf.as_ptr() as libc::c_ulong, 0, 0, 0);
    }
}

/// Which host processor each of the guest's runs on, when they are pinned.
static PINS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();

fn stay_on(cpus: &[usize]) {
    // SAFETY: a set built here and passed with its own size, for the
    // calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// How many processors the host has running, whatever this thread is
/// allowed on.
///
/// Not `available_parallelism`, which counts the ones this thread may use.
/// A machine its guest restarts is run again in the same process, and the
/// thread that does it is the one that ran the first guest processor — on
/// the one host processor it was pinned to. Counted that way the host had
/// one processor, the restarted machine was given one, and a Windows
/// installed on twenty came up on one and stopped with
/// DPC_WATCHDOG_VIOLATION a minute or two into every boot that followed a
/// restart.
pub fn host_processors() -> usize {
    // SAFETY: takes a constant and returns a count, or -1.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    usize::try_from(n).ok().filter(|&n| n > 0).unwrap_or(1)
}

/// Let the calling thread run on any of the host's processors again: undo
/// what a pinned thread hands on to the program run in its place.
pub fn roam() {
    let all: Vec<usize> = (0..host_processors()).collect();
    stay_on(&all);
}

/// Give each of `cpus` guest processors a host processor of its own, and
/// keep everything else this process runs off those. Says what it did, or
/// why it could not.
///
/// The guest is told its processors come in pairs sharing a core, and is
/// given pairs that really do: it schedules on that belief. Left to the
/// host, a guest processor moved between host ones several thousand times a
/// second, shared a core with whatever the host put beside it, and was
/// taken off altogether whenever a browser on the host wanted its turn —
/// and a game in the guest showed each of those as a frame come late.
///
/// The host's first cores are the ones left over, for the host and for
/// this process's own threads (the window, the disks, the sound): they are
/// where the host's interrupts go by default.
///
/// To be called on the first thread, before any other is made: threads
/// take the set of the thread that makes them, which from here on is the
/// left-over cores. Each guest processor's thread then calls
/// [`pin_processor`].
pub fn plan_pinning(cpus: u32) -> Result<String, String> {
    let host = host_processors();
    let mut cores: Vec<Vec<usize>> = Vec::new();
    for c in 0..host {
        let list = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"))
            .map_err(|e| format!("cannot read the host's processor layout ({e})"))?;
        let mut pair: Vec<usize> = list.trim().split([',', '-']).filter_map(|v| v.parse().ok()).collect();
        pair.sort_unstable();
        if !cores.contains(&pair) {
            cores.push(pair);
        }
    }
    cores.sort();
    let wanted = cpus as usize;
    if cores.iter().any(|c| c.len() != 2) || wanted % 2 != 0 {
        return Err("processors are pinned in pairs sharing a core, which needs an even count and a host with two threads a core".into());
    }
    let spare = cores
        .len()
        .checked_sub(wanted / 2)
        .ok_or_else(|| format!("{wanted} guest processors are more than the host's {} cores hold", cores.len()))?;
    let map: Vec<usize> = cores[spare..].iter().flatten().copied().collect();
    let rest: Vec<usize> = cores[..spare].iter().flatten().copied().collect();
    // A guest given every core — which it must be, to have as many as the
    // processor it is told it runs on has — leaves none over: its
    // processors still each get their own, and the rest of this process
    // goes wherever the host puts it.
    let said = if rest.is_empty() {
        format!("guest processors pinned to host {map:?}; no core is left over for anything else")
    } else {
        stay_on(&rest);
        format!("guest processors pinned to host {map:?}; everything else on {rest:?}")
    };
    let _ = PINS.set(map);
    Ok(said)
}

/// Put the calling thread, which runs guest processor `cpu`, on the host
/// processor planned for it, if any were.
pub fn pin_processor(cpu: u32) {
    if let Some(&host) = PINS.get().and_then(|m| m.get(cpu as usize)) {
        stay_on(&[host]);
    }
}

/// Page-aligned guest RAM.
///
/// KVM requires the host address of a memory region to be page-aligned, and
/// requires it to stay put — so this owns an allocation made for the purpose
/// rather than borrowing a `Vec`, whose alignment is one byte and whose buffer
/// moves when it grows.
pub struct GuestMemory {
    ptr: *mut u8,
    len: usize,
}

impl GuestMemory {
    pub fn new(len: usize) -> io::Result<Self> {
        const LARGE: usize = 2 << 20;
        let len = (len + 0xFFF) & !0xFFF;
        // Room to start on a two-megabyte boundary; see below.
        let span = len + LARGE;
        // SAFETY: an anonymous private mapping of our own.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let base = p as usize;
        let start = (base + LARGE - 1) & !(LARGE - 1);
        // SAFETY: the two ends of the mapping made just above, outside what
        // is kept; and then the kept part.
        unsafe {
            if start > base {
                libc::munmap(p, start - base);
            }
            let end = start + len;
            if base + span > end {
                libc::munmap(end as *mut libc::c_void, base + span - end);
            }
            // Ask for two-megabyte pages. Hosts commonly give them only to
            // mappings that ask, and without them every guest page is mapped
            // singly in the processor's second set of page tables: eight
            // gigabytes of guest memory showed not one large page behind it,
            // and a guest that runs a hypervisor of its own walks three sets
            // of tables for one address. The kernel maps a large page for
            // the guest only where the guest's address and this one agree in
            // their low twenty-one bits, which is what starting on a
            // boundary is for: guest memory begins at zero. Advice only:
            // refused, the machine runs as it did.
            libc::madvise(start as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
        }
        Ok(Self {
            ptr: start as *mut u8,
            len,
        })
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The whole of guest RAM as a slice.
    ///
    /// # Safety
    /// The guest may be writing this concurrently on another thread; the
    /// caller must know the vCPU is not running, or accept a torn read.
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: our own mapping, of this length.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// # Safety
    /// As [`Self::as_slice`].
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut_slice(&self) -> &mut [u8] {
        // SAFETY: our own mapping, of this length.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for GuestMemory {
    fn drop(&mut self) {
        // SAFETY: unmapping exactly what we mapped.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

// SAFETY: the mapping is owned by this value and its address is stable; the
// synchronisation of guest writes against host reads is the caller's, and is
// documented on the accessors.
unsafe impl Send for GuestMemory {}
