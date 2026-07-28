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
/// every VMM puts them for the same reason.
const TSS_ADDR: u64 = 0xFFFB_D000;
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
        })
    }
}

/// A virtual machine: its memory map and its vCPUs.
pub struct Vm {
    fd: std::rc::Rc<OwnedFd>,
    vcpu_mmap_size: usize,
    slots: u32,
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

impl IrqHandle {
    /// Pulse a legacy interrupt line: up, then down.
    ///
    /// The devices that use this model edge-triggered interrupts — a raise is
    /// an event, not a level they later clear — so the line is lowered
    /// immediately, which is what the kernel's controller expects for one.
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
        let slot = self.slots;
        let region = KvmUserspaceMemoryRegion {
            slot,
            flags: 0,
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

impl Vcpu {
    /// Enter the guest. Returns when the guest exits to userspace.
    pub fn run(&mut self) -> io::Result<Exit> {
        // SAFETY: KVM_RUN takes no argument.
        match unsafe { ioctl(self.fd.as_raw_fd(), KVM_RUN, 0) } {
            Ok(_) => {}
            // A signal arrived. That is how the outside world takes the CPU
            // back from a guest that would otherwise never return — one that
            // has halted, or is simply running. The exit description belongs
            // to the *previous* exit and must not be read as if it were new.
            Err(e) if e.raw_os_error() == Some(libc::EINTR) => return Ok(Exit::Interrupted),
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
            KVM_EXIT_SHUTDOWN => Exit::Shutdown,
            KVM_EXIT_IRQ_WINDOW_OPEN => Exit::IrqWindowOpen,
            KVM_EXIT_FAIL_ENTRY => Exit::FailEntry,
            KVM_EXIT_INTERNAL_ERROR => Exit::InternalError,
            KVM_EXIT_UNKNOWN => Exit::Unknown,
            other => Exit::Other(other),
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
    /// A signal took the CPU back before the guest stopped for a reason of
    /// its own. Nothing happened; the caller may look around and re-enter.
    Interrupted,
    Other(u32),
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
        let len = (len + 0xFFF) & !0xFFF;
        // SAFETY: an anonymous private mapping of our own.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: p.cast(),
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
