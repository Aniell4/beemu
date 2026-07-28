//! Running beemu's machine on hardware.
//!
//! The devices, the firmware and the boot path are the ones the interpreter
//! uses. What changes is who executes instructions: KVM does, and everything
//! it cannot answer itself comes back here.
//!
//! # How the BIOS survives being on real silicon
//!
//! beemu's BIOS is Rust that inspects `INT n` before the guest's IVT sees it.
//! The interpreter can do that; hardware cannot. Under KVM the guest really
//! executes `INT n`, vectors through the IVT, and lands on whatever we put
//! there — so the stub has to be something that leaves the guest.
//!
//! Each vector's stub is a write to an otherwise unused port:
//!
//! ```text
//!   f000:(n*4)   e6 b2   out 0xB2, al
//!                cf      iret
//! ```
//!
//! The vector is not written anywhere: it is recovered from where the guest
//! was. RIP after the `out` is `n*4 + 2`, so `n = (rip - 2) / 4`. The handler
//! then rewrites the guest's registers and lets the `iret` return to the
//! caller, which is exactly what the interpreter's version does.

use beemu_cpu::regs::{Regs, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP};
use beemu_kvm::ioctl::{KvmRegs, KvmSegment};
use beemu_kvm::machine::{map_guest_ram, reset_vcpu, Machine, Stop};
use beemu_kvm::{Exit, GuestMemory, Kvm};
use beemu_mem::{Bus, PioBus};
use std::io;

/// The port a BIOS stub writes to leave the guest. Unused by any device
/// beemu models; on real hardware it is the SMI command port, which is the
/// same idea — firmware asking for attention.
pub const BIOS_TRAP_PORT: u16 = 0xB2;

/// Where the BIOS stubs live: `f000:0000`, four bytes per vector.
pub const STUB_SEG: u64 = 0xF_0000;

/// Fill the IVT with stubs that trap to us, and write the stubs themselves.
///
/// The layout matches the interpreter's, so ISOLINUX — which reads the IVT to
/// find handler addresses and then calls them directly rather than through
/// `INT` — finds code at the address it expects either way.
pub fn install_bios_stubs(bus: &mut dyn Bus) {
    for vec in 0..256u32 {
        let stub_ip = (vec * 4) as u16;
        let ivt = (vec * 4) as u64;
        bus.write16(ivt, stub_ip);
        bus.write16(ivt + 2, 0xF000);

        let at = STUB_SEG + stub_ip as u64;
        bus.write8(at, 0xE6); // out imm8, al
        bus.write8(at + 1, BIOS_TRAP_PORT as u8);
        bus.write8(at + 2, 0xCF); // iret
        bus.write8(at + 3, 0x90); // nop, so the four bytes are defined
    }
}

/// Copy KVM's register file into beemu's.
///
/// The orders differ: KVM lists rax, rbx, rcx, rdx; x86's encoding — which
/// beemu's `gpr` array follows — is rax, rcx, rdx, rbx. Getting this wrong
/// swaps two registers silently, so it is written out field by field rather
/// than looped.
fn to_beemu(k: &KvmRegs, s: &beemu_kvm::ioctl::KvmSregs, r: &mut Regs) {
    r.gpr[RAX] = k.rax;
    r.gpr[RCX] = k.rcx;
    r.gpr[RDX] = k.rdx;
    r.gpr[RBX] = k.rbx;
    r.gpr[RSP] = k.rsp;
    r.gpr[RBP] = k.rbp;
    r.gpr[RSI] = k.rsi;
    r.gpr[RDI] = k.rdi;
    r.gpr[8..16].copy_from_slice(&[
        k.r8, k.r9, k.r10, k.r11, k.r12, k.r13, k.r14, k.r15,
    ]);
    r.rip = k.rip;
    r.rflags = k.rflags;
    r.set_seg_base(0, s.es.base);
    r.set_seg_base(1, s.cs.base);
    r.set_seg_base(2, s.ss.base);
    r.set_seg_base(3, s.ds.base);
    r.set_seg_sel(0, s.es.selector);
    r.set_seg_sel(1, s.cs.selector);
    r.set_seg_sel(2, s.ss.selector);
    r.set_seg_sel(3, s.ds.selector);
}

/// And back again, for the fields a BIOS call is allowed to change.
fn from_beemu(r: &Regs, k: &mut KvmRegs) {
    k.rax = r.gpr[RAX];
    k.rcx = r.gpr[RCX];
    k.rdx = r.gpr[RDX];
    k.rbx = r.gpr[RBX];
    k.rsp = r.gpr[RSP];
    k.rbp = r.gpr[RBP];
    k.rsi = r.gpr[RSI];
    k.rdi = r.gpr[RDI];
    k.r8 = r.gpr[8];
    k.r9 = r.gpr[9];
    k.r10 = r.gpr[10];
    k.r11 = r.gpr[11];
    k.r12 = r.gpr[12];
    k.r13 = r.gpr[13];
    k.r14 = r.gpr[14];
    k.r15 = r.gpr[15];
    k.rflags = r.rflags;
}

/// A real-mode segment descriptor as KVM wants it.
pub fn real_seg(selector: u16, code: bool) -> KvmSegment {
    KvmSegment {
        base: (selector as u64) << 4,
        limit: 0xFFFF,
        selector,
        type_: if code { 11 } else { 3 },
        present: 1,
        dpl: 0,
        db: 0,
        s: 1,
        l: 0,
        g: 0,
        avl: 0,
        unusable: 0,
        padding: 0,
    }
}

/// Everything needed to run the guest on hardware.
pub struct KvmMachine {
    pub machine: Machine,
    /// Guest RAM, mapped into the VM. Held here because unmapping it while
    /// the guest can run would be a use-after-free inside the kernel.
    pub _mem: GuestMemory,
    pub _vm: beemu_kvm::Vm,
    pub bios_calls: u64,
}

/// Bring up a VM: memory, the in-kernel interrupt controllers, one vCPU at
/// the reset vector.
///
/// The in-kernel PIC, IOAPIC and PIT are used deliberately. They are the
/// reason hardware virtualisation is fast: a timer tick and its acknowledgement
/// cost no exit to userspace at all, where beemu's own models would cost
/// several per tick. It is also the one place this backend is visibly not
/// beemu's machine, which is why the software backends remain the reference.
pub fn boot(ram_bytes: usize, hole: std::ops::Range<u64>) -> io::Result<(KvmMachine, *mut u8)> {
    let kvm = Kvm::open()?;
    let mut vm = kvm.create_vm()?;
    vm.create_irqchip()?;
    vm.create_pit()?;

    let mem = GuestMemory::new(ram_bytes)?;
    let ram_ptr = mem.as_ptr();
    map_guest_ram(&mut vm, &mem, hole)?;

    let vcpu = vm.create_vcpu(0)?;
    reset_vcpu(&vcpu)?;

    Ok((
        KvmMachine {
            machine: Machine::new(vcpu),
            _mem: mem,
            _vm: vm,
            bios_calls: 0,
        },
        ram_ptr,
    ))
}

impl KvmMachine {
    /// Run until the guest halts, stops, or the exit budget runs out —
    /// servicing devices, and BIOS calls, as they come.
    pub fn run(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        bios: &mut dyn beemu_cpu::backend::BiosHandler,
        max_exits: u64,
    ) -> io::Result<Stop> {
        for _ in 0..max_exits {
            match self.machine.vcpu.run()? {
                Exit::Io {
                    out,
                    size,
                    port,
                    count,
                    data_offset,
                } if out && port == BIOS_TRAP_PORT => {
                    self.bios_calls += 1;
                    self.service_bios(bus, pio, bios)?;
                    let _ = (size, count, data_offset);
                }
                Exit::Io {
                    out,
                    size,
                    port,
                    count,
                    data_offset,
                } => {
                    self.machine.pio_exits += 1;
                    let stride = size as usize;
                    let total = stride * count as usize;
                    // SAFETY: immediately after the exit that named these.
                    let data = unsafe { self.machine.vcpu.io_data(data_offset, total) };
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
                Exit::Mmio { addr, len, write } => {
                    self.machine.mmio_exits += 1;
                    // SAFETY: immediately after the MMIO exit.
                    let data = unsafe { self.machine.vcpu.mmio_data(len as usize) };
                    if write {
                        match len {
                            1 => bus.write8(addr, data[0]),
                            2 => bus.write16(addr, u16::from_le_bytes([data[0], data[1]])),
                            4 => bus.write32(
                                addr,
                                u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
                            ),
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
                Exit::Hlt => {
                    self.machine.halts += 1;
                    return Ok(Stop::Halted);
                }
                Exit::Shutdown => return Ok(Stop::Shutdown),
                Exit::IrqWindowOpen => {}
                Exit::FailEntry => return Ok(Stop::Failed("KVM could not enter the guest")),
                Exit::InternalError => return Ok(Stop::Failed("KVM internal error")),
                Exit::Other(_) | Exit::Unknown => return Ok(Stop::Failed("unhandled KVM exit")),
            }
        }
        Ok(Stop::Budget)
    }

    /// A BIOS call: recover the vector from where the guest is, hand it to
    /// the same Rust services the interpreter uses, and write back whatever
    /// they changed.
    fn service_bios(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        bios: &mut dyn beemu_cpu::backend::BiosHandler,
    ) -> io::Result<()> {
        let mut k = self.machine.vcpu.regs()?;
        let s = self.machine.vcpu.sregs()?;
        // RIP is just past the two-byte `out`, and the stub for vector n sits
        // at n*4 within the segment.
        let vector = ((k.rip.wrapping_sub(2)) / 4) as u8;

        let mut r = Regs::default();
        to_beemu(&k, &s, &mut r);
        bios.handle_int(vector, bus, pio, &mut r);
        from_beemu(&r, &mut k);
        self.machine.vcpu.set_regs(&k)?;
        Ok(())
    }
}
