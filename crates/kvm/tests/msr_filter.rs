//! The MSR filter really takes the registers it names away from the kernel.
//!
//! The machine's model of these registers is only reachable if the kernel
//! stops answering them. Before the filter, `RDMSR 0x4B564D00` completed
//! inside the kernel and a reserved register read succeeded — both say
//! "hypervisor" to a guest. The test drives the access and checks that it
//! reaches userspace.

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

fn flat_16(sregs: &mut KvmSregs) {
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
        seg.type_ = 3;
        seg.s = 1;
    }
    sregs.cs.type_ = 11;
}

/// Run `code` at 0x1000 in flat real mode with `rcx` set, and return the
/// first exit.
fn run_with_rcx(code: &[u8], rcx: u64) -> Option<Exit> {
    let kvm = kvm_or_skip()?;
    let mut vm = kvm.create_vm().ok()?;
    vm.route_unknown_msrs_to_userspace().expect("msr filter installs");
    let mem = GuestMemory::new(1 << 20).ok()?;
    // SAFETY: the mapping outlives the VM, and the vCPU is not running yet.
    unsafe { vm.set_user_memory_region(0, mem.len() as u64, mem.as_ptr()).ok()? };
    // SAFETY: as above.
    unsafe { mem.as_mut_slice()[0x1000..0x1000 + code.len()].copy_from_slice(code) };
    let mut vcpu = vm.create_vcpu(0).ok()?;
    let mut s = vcpu.sregs().ok()?;
    flat_16(&mut s);
    vcpu.set_sregs(&s).ok()?;
    vcpu.set_regs(&KvmRegs {
        rip: 0x1000,
        rcx,
        rflags: 0x2,
        ..Default::default()
    })
    .ok()?;
    vcpu.run().ok()
}

/// The Linux KVM wall-clock register: a bare processor has no handler and
/// faults; the kernel answers it unless it is filtered.
#[test]
fn the_kvm_wall_clock_register_reaches_userspace() {
    let Some(exit) = run_with_rcx(&[0x0F, 0x32, 0xF4], 0x4B56_4D00) else { return };
    match exit {
        Exit::Rdmsr { index } => assert_eq!(index, 0x4B56_4D00),
        other => panic!("expected an RDMSR exit, got {other:?}"),
    }
}

/// `DEBUGCTL` is a register the stock kernel knows and answers wrongly: it
/// takes the branch bits and drops them. There it has to reach the machine,
/// which at least stores it. A host module that hands the bits to the
/// processor keeps the register, and the machine must not take it away:
/// stored here, branch single-stepping and the branch records do nothing.
#[test]
fn debugctl_goes_to_whoever_can_honour_it() {
    // mov eax, 3; wrmsr (rcx = 0x1D9, edx = 0)
    let Some(exit) = run_with_rcx(&[0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x30, 0xF4], 0x1D9)
    else {
        return;
    };
    if beemu_kvm::ioctl::kernel_keeps_branch_records() {
        assert!(matches!(exit, Exit::Hlt), "expected the kernel to keep it, got {exit:?}");
        return;
    }
    match exit {
        Exit::Wrmsr { index, data } => {
            assert_eq!(index, 0x1D9);
            assert_eq!(data, 3);
        }
        other => panic!("expected a WRMSR exit, got {other:?}"),
    }
}

/// A register the filter does not name still goes to the kernel: the local
/// APIC base is architectural, and interrupting every access to it would be
/// needless.
#[test]
fn an_architectural_register_stays_in_the_kernel() {
    let Some(exit) = run_with_rcx(&[0x0F, 0x32, 0xF4], 0x1B) else { return };
    assert!(matches!(exit, Exit::Hlt), "expected the kernel to answer, got {exit:?}");
}
