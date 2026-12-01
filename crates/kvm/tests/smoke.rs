//! Does the ABI in `ioctl.rs` actually drive real hardware?
//!
//! These run guest code on the CPU. They are skipped, not failed, where
//! `/dev/kvm` is absent or unreadable — a machine without virtualisation, or
//! a user outside the `kvm` group, is not a broken build.

use beemu_kvm::ioctl::{KvmRegs, KvmSregs};
use beemu_kvm::{Exit, GuestMemory, Kvm};

fn kvm_or_skip() -> Option<Kvm> {
    match Kvm::open() {
        Ok(k) => Some(k),
        Err(e) => {
            eprintln!("skipping: /dev/kvm unavailable ({e})");
            None
        }
    }
}

/// Put the vCPU into flat 16-bit real mode at `cs:ip = 0:0x1000`, which is
/// where the guest code in these tests is loaded.
fn real_mode_at(sregs: &mut KvmSregs) {
    for seg in [
        &mut sregs.cs,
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
        seg.type_ = 3; // data, read/write, accessed
        seg.s = 1;
        seg.db = 0;
        seg.g = 0;
        seg.l = 0;
        seg.dpl = 0;
        seg.unusable = 0;
    }
    sregs.cs.type_ = 11; // code, execute/read, accessed
    sregs.cs.selector = 0;
    sregs.cs.base = 0;
}

/// The whole path at once: create a VM, give it memory, run real-mode code on
/// the physical CPU, and catch the port write it makes.
#[test]
fn a_guest_runs_on_the_real_cpu_and_exits_to_us() {
    let Some(kvm) = kvm_or_skip() else { return };
    let mut vm = kvm.create_vm().expect("create vm");

    let mem = GuestMemory::new(1 << 20).expect("guest memory");
    // SAFETY: the mapping outlives the VM, and nothing else writes it while
    // the vCPU runs.
    unsafe {
        vm.set_user_memory_region(0, mem.len() as u64, mem.as_ptr())
            .expect("map memory");
    }

    // mov al, 0x2A ; out 0xF1, al ; hlt
    let code: &[u8] = &[0xB0, 0x2A, 0xE6, 0xF1, 0xF4];
    // SAFETY: the vCPU is not running yet.
    unsafe { mem.as_mut_slice()[0x1000..0x1000 + code.len()].copy_from_slice(code) };

    let mut vcpu = vm.create_vcpu(0).expect("create vcpu");
    let mut sregs = vcpu.sregs().expect("get sregs");
    real_mode_at(&mut sregs);
    vcpu.set_sregs(&sregs).expect("set sregs");
    vcpu.set_regs(&KvmRegs {
        rip: 0x1000,
        rflags: 0x2, // bit 1 is reserved and must be set
        ..Default::default()
    })
    .expect("set regs");

    // The port write.
    match vcpu.run().expect("run") {
        Exit::Io {
            out,
            size,
            port,
            count,
            data_offset,
        } => {
            assert!(out, "the guest wrote");
            assert_eq!(port, 0xF1);
            assert_eq!(size, 1);
            assert_eq!(count, 1);
            // SAFETY: immediately after the IO exit that named this offset.
            let data = unsafe { vcpu.io_data(data_offset, 1) };
            assert_eq!(data[0], 0x2A, "the byte the guest computed");
        }
        other => panic!("expected a port write, got {other:?}"),
    }

    // And then the halt.
    assert_eq!(vcpu.run().expect("run"), Exit::Hlt);
}

/// Run `instruction` at 0x1003 in real mode, with an invalid-opcode handler
/// that halts, in a VM whose hypercalls fault. Returns the address the fault
/// said it was raised at, and `rax` and `rip` when the guest halted.
fn hypercall_outcome(instruction: [u8; 3]) -> Option<(u16, u64, u64)> {
    let kvm = kvm_or_skip()?;
    let mut vm = kvm.create_vm().expect("create vm");
    vm.fault_hypercalls().expect("hypercalls made to fault");
    let mem = GuestMemory::new(1 << 20).expect("guest memory");
    // SAFETY: as above.
    unsafe {
        vm.set_user_memory_region(0, mem.len() as u64, mem.as_ptr())
            .expect("map memory");
    }
    // SAFETY: the vCPU is not running yet.
    let m = unsafe { mem.as_mut_slice() };
    // Vector 6, invalid opcode, at 0:0x2000; the handler only halts.
    m[0x18..0x1C].copy_from_slice(&[0x00, 0x20, 0x00, 0x00]);
    m[0x2000] = 0xF4;
    // mov ax, 0x1234 ; <instruction> ; hlt
    m[0x1000..0x1003].copy_from_slice(&[0xB8, 0x34, 0x12]);
    m[0x1003..0x1006].copy_from_slice(&instruction);
    m[0x1006] = 0xF4;

    let mut vcpu = vm.create_vcpu(0).expect("create vcpu");
    let mut sregs = vcpu.sregs().expect("get sregs");
    real_mode_at(&mut sregs);
    vcpu.set_sregs(&sregs).expect("set sregs");
    vcpu.set_regs(&KvmRegs {
        rip: 0x1000,
        rsp: 0x8000,
        rflags: 0x2,
        ..Default::default()
    })
    .expect("set regs");

    loop {
        match vcpu.run().expect("run") {
            Exit::Hypercall { .. } => vcpu.refuse_hypercall().expect("refuse"),
            Exit::Hlt => break,
            other => panic!("expected a fault and a halt, got {other:?}"),
        }
    }
    let regs = vcpu.regs().expect("regs");
    // A real-mode fault pushes flags, cs and ip: ip is on top.
    // SAFETY: the vCPU has stopped.
    let m = unsafe { mem.as_mut_slice() };
    let ip = u16::from_le_bytes([m[0x7FFA], m[0x7FFB]]);
    Some((ip, regs.rax, regs.rip))
}

/// `VMCALL` raises the invalid-opcode fault it raises on a processor with no
/// hypervisor under it, at the instruction, touching nothing.
#[test]
fn vmcall_faults_as_on_bare_metal() {
    let Some((ip, rax, rip)) = hypercall_outcome([0x0F, 0x01, 0xC1]) else { return };
    assert_eq!(rip, 0x2001, "the handler ran");
    assert_eq!(ip, 0x1003, "the fault names the instruction, not the next one");
    assert_eq!(rax, 0x1234, "no hypercall result written");
}

/// And `VMMCALL`, the other vendor's, which the kernel would otherwise
/// rewrite into `VMCALL` in the guest's own code.
#[test]
fn vmmcall_faults_and_is_not_rewritten() {
    let Some((ip, rax, rip)) = hypercall_outcome([0x0F, 0x01, 0xD9]) else { return };
    assert_eq!(rip, 0x2001, "the handler ran");
    assert_eq!(ip, 0x1003);
    assert_eq!(rax, 0x1234);
}

/// An access outside mapped RAM comes back as MMIO for us to service — which
/// is how every emulated device will be reached.
#[test]
fn an_unmapped_access_becomes_an_mmio_exit() {
    let Some(kvm) = kvm_or_skip() else { return };
    let mut vm = kvm.create_vm().expect("create vm");

    // Half a megabyte, so that 0xF0000 is above it and not RAM. The first
    // version of this test mapped a full megabyte and the store landed in
    // plain memory — the guest was right, the test was wrong.
    let mem = GuestMemory::new(0x8_0000).expect("guest memory");
    // SAFETY: as above.
    unsafe {
        vm.set_user_memory_region(0, mem.len() as u64, mem.as_ptr())
            .expect("map memory");
    }

    // mov ax, 0xF000 ; mov ds, ax ; mov word [0x0000], 0x1234 ; hlt
    // ds:0 is 0xF0000, above the RAM we mapped, so the store exits.
    let code: &[u8] = &[
        0xB8, 0x00, 0xF0, // mov ax, 0xF000
        0x8E, 0xD8, // mov ds, ax
        0xC7, 0x06, 0x00, 0x00, 0x34, 0x12, // mov word [0], 0x1234
        0xF4, // hlt
    ];
    // SAFETY: the vCPU is not running yet.
    unsafe { mem.as_mut_slice()[0x1000..0x1000 + code.len()].copy_from_slice(code) };

    let mut vcpu = vm.create_vcpu(0).expect("create vcpu");
    let mut sregs = vcpu.sregs().expect("get sregs");
    real_mode_at(&mut sregs);
    vcpu.set_sregs(&sregs).expect("set sregs");
    vcpu.set_regs(&KvmRegs {
        rip: 0x1000,
        rflags: 0x2,
        ..Default::default()
    })
    .expect("set regs");

    match vcpu.run().expect("run") {
        Exit::Mmio { addr, len, write } => {
            assert_eq!(addr, 0xF_0000, "the linear address of the store");
            assert_eq!(len, 2);
            assert!(write);
            // SAFETY: immediately after the MMIO exit.
            let data = unsafe { vcpu.mmio_data(2) };
            assert_eq!(u16::from_le_bytes([data[0], data[1]]), 0x1234);
        }
        other => panic!("expected an MMIO write, got {other:?}"),
    }
}
