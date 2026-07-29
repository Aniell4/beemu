//! Running a beemu machine on hardware: the loop that turns guest exits into
//! calls on beemu's own devices.
//!
//! The division of labour is the whole point. KVM executes instructions and
//! resolves guest page tables; it never sees a device. Every port and every
//! MMIO address the guest touches comes back here and is answered by the same
//! [`Bus`] and [`PioBus`] the interpreter uses, so the machine the guest sees
//! is beemu's regardless of what is executing it.

use crate::ioctl::KvmSregs;
use crate::{Exit, GuestMemory, Vcpu, Vm};
use beemu_mem::{Bus, PioBus};
use std::io;

/// Why the machine loop returned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stop {
    /// The guest executed HLT and no interrupt is pending.
    Halted,
    /// The guest triple-faulted or asked to power off.
    Shutdown,
    /// The instruction budget ran out.
    Budget,
    /// KVM could not enter the guest, or failed inside it.
    Failed(&'static str),
}

/// A vCPU bound to a bus, run until something needs the caller's attention.
pub struct Machine {
    pub vcpu: Vcpu,
    /// Exits serviced, which is the number that decides how fast this is.
    /// Every one is a round trip out of the guest and back.
    pub pio_exits: u64,
    pub mmio_exits: u64,
    pub halts: u64,
}

impl Machine {
    pub fn new(vcpu: Vcpu) -> Self {
        Self {
            vcpu,
            pio_exits: 0,
            mmio_exits: 0,
            halts: 0,
        }
    }

    /// Run until the guest halts, stops, or `max_exits` have been serviced.
    ///
    /// The budget is what keeps the caller's timers and UI alive: without it a
    /// guest that never touches a device would never come back.
    pub fn run(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        max_exits: u64,
        serviced: &mut dyn FnMut(&mut dyn Bus),
    ) -> io::Result<Stop> {
        for _ in 0..max_exits {
            match self.vcpu.run()? {
                Exit::Io {
                    out,
                    size,
                    port,
                    count,
                    data_offset,
                } => {
                    self.pio_exits += 1;
                    self.service_pio(pio, out, size, port, count, data_offset);
                    serviced(bus);
                }
                Exit::Mmio { addr, len, write } => {
                    self.mmio_exits += 1;
                    self.service_mmio(bus, addr, len, write);
                    serviced(bus);
                }
                Exit::Hlt => {
                    self.halts += 1;
                    return Ok(Stop::Halted);
                }
                Exit::Shutdown => return Ok(Stop::Shutdown),
                // The guest can take an interrupt now. The caller injects on
                // its next pass; nothing to do but go round again.
                Exit::IrqWindowOpen => {}
                // A signal took the CPU back. Hand control to the caller so
                // it can draw, deliver input and decide whether to re-enter.
                Exit::Interrupted => return Ok(Stop::Budget),
                Exit::FailEntry => return Ok(Stop::Failed("KVM could not enter the guest")),
                Exit::InternalError => return Ok(Stop::Failed("KVM internal error")),
                Exit::Other(_) | Exit::Unknown => {
                    return Ok(Stop::Failed("unhandled KVM exit"))
                }
            }
        }
        Ok(Stop::Budget)
    }

    /// A port access, answered by beemu's PIO map.
    ///
    /// `count` is the repeat count of a string instruction: KVM coalesces
    /// `rep outsb` into one exit carrying many bytes, which is exactly why
    /// this is fast — the guest's whole transfer costs a single round trip.
    fn service_pio(
        &mut self,
        pio: &mut dyn PioBus,
        out: bool,
        size: u8,
        port: u16,
        count: u32,
        data_offset: u64,
    ) {
        let stride = size as usize;
        let total = stride * count as usize;
        // SAFETY: immediately after the IO exit that named this offset and
        // these dimensions.
        let data = unsafe { self.vcpu.io_data(data_offset, total) };
        for i in 0..count as usize {
            let slot = &mut data[i * stride..(i + 1) * stride];
            if out {
                match size {
                    1 => pio.pio_write8(port, slot[0]),
                    2 => pio.pio_write16(port, u16::from_le_bytes([slot[0], slot[1]])),
                    _ => pio.pio_write32(
                        port,
                        u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]),
                    ),
                }
            } else {
                match size {
                    1 => slot[0] = pio.pio_read8(port),
                    2 => slot.copy_from_slice(&pio.pio_read16(port).to_le_bytes()),
                    _ => slot.copy_from_slice(&pio.pio_read32(port).to_le_bytes()),
                }
            }
        }
    }

    /// An access to something that is not RAM, answered by beemu's bus.
    fn service_mmio(&mut self, bus: &mut dyn Bus, addr: u64, len: u32, write: bool) {
        // SAFETY: immediately after the MMIO exit that named this length.
        let data = unsafe { self.vcpu.mmio_data(len as usize) };
        if write {
            match len {
                1 => bus.write8(addr, data[0]),
                2 => bus.write16(addr, u16::from_le_bytes([data[0], data[1]])),
                4 => bus.write32(addr, u32::from_le_bytes([data[0], data[1], data[2], data[3]])),
                _ => bus.write_bytes(addr, &data[..len as usize]),
            }
        } else {
            match len {
                1 => data[0] = bus.read8(addr),
                2 => data[..2].copy_from_slice(&bus.read16(addr).to_le_bytes()),
                4 => data[..4].copy_from_slice(&bus.read32(addr).to_le_bytes()),
                _ => {
                    let mut tmp = [0u8; 8];
                    bus.read_bytes(addr, &mut tmp[..len as usize]);
                    data[..len as usize].copy_from_slice(&tmp[..len as usize]);
                }
            }
        }
    }
}

/// Put a vCPU where a machine is at power-on: real mode, executing the reset
/// vector at `f000:fff0`, exactly as the silicon would.
///
/// beemu's firmware lives at the top of the low megabyte and takes it from
/// there, so the guest reaches ISOLINUX and the kernel through our own boot
/// path rather than anything the kernel provides.
pub fn reset_vcpu(vcpu: &Vcpu) -> io::Result<()> {
    let mut sregs = vcpu.sregs()?;
    for seg in [
        &mut sregs.ds,
        &mut sregs.es,
        &mut sregs.fs,
        &mut sregs.gs,
        &mut sregs.ss,
    ] {
        seg.base = 0;
        seg.limit = 0xFFFF;
        seg.selector = 0;
        seg.present = 1;
        seg.type_ = 3;
        seg.s = 1;
        seg.db = 0;
        seg.g = 0;
        seg.l = 0;
        seg.dpl = 0;
        seg.unusable = 0;
    }
    // The reset vector: CS has selector f000 but a base of ffff0000, so the
    // first fetch is at fffffff0. Real firmware is aliased there; ours lives
    // in the low megabyte, so the base is f0000 and execution starts at
    // ffff into it — the classic 16-byte-from-the-top entry point.
    sregs.cs.base = 0xF_0000;
    sregs.cs.selector = 0xF000;
    sregs.cs.limit = 0xFFFF;
    sregs.cs.present = 1;
    sregs.cs.type_ = 11;
    sregs.cs.s = 1;
    sregs.cs.db = 0;
    sregs.cs.g = 0;
    sregs.cs.l = 0;
    sregs.cs.dpl = 0;
    sregs.cs.unusable = 0;

    sregs.cr0 = 0x6000_0010; // CD | NW | ET, protection off
    sregs.cr2 = 0;
    sregs.cr3 = 0;
    sregs.cr4 = 0;
    sregs.efer = 0;
    vcpu.set_sregs(&sregs)?;

    vcpu.set_regs(&crate::ioctl::KvmRegs {
        rip: 0xFFF0,
        rflags: 0x2,
        ..Default::default()
    })?;
    Ok(())
}

/// Hand the guest its RAM.
///
/// Two regions, not one: the guest physical address space has a hole from
/// 0xA0000 to 0xFFFFF where the VGA window and firmware live. Mapping RAM
/// across it would make those addresses plain memory and the devices behind
/// them unreachable — the guest would write the framebuffer and nothing would
/// appear.
pub fn map_guest_ram(vm: &mut Vm, mem: &GuestMemory, hole: std::ops::Range<u64>) -> io::Result<()> {
    let len = mem.len() as u64;
    // SAFETY: the mapping outlives the VM; the caller owns it.
    unsafe {
        vm.set_user_memory_region(0, hole.start, mem.as_ptr())?;
        if len > hole.end {
            vm.set_user_memory_region(
                hole.end,
                len - hole.end,
                mem.as_ptr().add(hole.end as usize),
            )?;
        }
    }
    Ok(())
}

/// Read the guest's mode out of its segment registers, for diagnostics.
pub fn mode_of(sregs: &KvmSregs) -> &'static str {
    if sregs.efer & (1 << 10) != 0 {
        "long"
    } else if sregs.cr0 & 1 != 0 {
        "protected"
    } else {
        "real"
    }
}
