//! A guest's CPUID is paid for out of the guest's own clock.
//!
//! The check is the one every hypervisor detector uses: two CPUIDs with the
//! RDTSC reads placed between them, against two CPUIDs with the reads
//! together. The difference is the CPUID round trip. KVM answers CPUID
//! itself, so without compensation the whole exit shows up in the guest's
//! TSC and the ratio collapses to the hypervisor's cost.

use beemu_kvm::ioctl::KvmRegs;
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

/// `cpuid; rdtsc; cpuid; rdtsc` when `between` is true, else both CPUIDs
/// first. The TSC pair is accumulated in ESI:EDI and stored at 0x2000.
fn sequence(between: bool) -> Vec<u8> {
    let mut c = vec![
        0x66, 0x31, 0xF6, // xor esi, esi
        0x66, 0x31, 0xFF, // xor edi, edi
        0xC7, 0x06, 0x10, 0x20, 0x20, 0x00, // mov word [0x2010], 32
    ];
    let body = if between {
        vec![
            0x0F, 0xA2, // cpuid
            0x0F, 0x31, // rdtsc
            0x66, 0x50, // push eax
            0x66, 0x52, // push edx
            0x0F, 0xA2, // cpuid
            0x0F, 0x31, // rdtsc
            0x66, 0x5D, // pop ebp
            0x66, 0x5B, // pop ebx
            0x66, 0x29, 0xD8, // sub eax, ebx
            0x66, 0x29, 0xEA, // sub edx, ebp
        ]
    } else {
        vec![
            0x0F, 0xA2, // cpuid
            0x0F, 0xA2, // cpuid
            0x0F, 0x31, // rdtsc
            0x66, 0x50, // push eax
            0x66, 0x52, // push edx
            0x0F, 0x31, // rdtsc
            0x66, 0x5D, // pop ebp
            0x66, 0x5B, // pop ebx
            0x66, 0x29, 0xD8, // sub eax, ebx
            0x66, 0x29, 0xEA, // sub edx, ebp
        ]
    };
    let body_len = body.len();
    c.extend_from_slice(&body);
    c.extend_from_slice(&[
        0x66, 0x01, 0xC6, // add esi, eax
        0x66, 0x01, 0xD7, // add edi, edx
        0xFF, 0x0E, 0x10, 0x20, // dec word [0x2010]
        0x0F, 0x85, 0x00, 0x00, // jnz (patched below)
        0x66, 0x89, 0x36, 0x00, 0x20, // mov [0x2000], esi
        0x66, 0x89, 0x3E, 0x04, 0x20, // mov [0x2004], edi
        0xF4, // hlt
    ]);
    // `jnz` is relative to the byte after itself, and the loop body starts
    // after the twelve-byte prologue.
    const PROLOGUE: usize = 12;
    let jnz_at = PROLOGUE + body_len + 6 + 4;
    let back = PROLOGUE as i32 - (jnz_at as i32 + 4);
    c[jnz_at + 2..jnz_at + 4].copy_from_slice(&(back as i16).to_le_bytes());
    c
}

fn run(code: &[u8]) -> Option<u64> {
    let kvm = kvm_or_skip()?;
    let mut vm = kvm.create_vm().ok()?;
    let mem = GuestMemory::new(1 << 20).ok()?;
    // SAFETY: the mapping outlives the VM, and nothing else writes it.
    unsafe { vm.set_user_memory_region(0, mem.len() as u64, mem.as_ptr()).ok()? };
    let mut vcpu = vm.create_vcpu(0).ok()?;
    let leaves = kvm.supported_cpuid().ok()?;
    vcpu.set_cpuid2(&leaves).ok()?;
    // SAFETY: as above; the vCPU has not run.
    unsafe {
        let m = mem.as_mut_slice();
        m[0x1000..0x1000 + code.len()].copy_from_slice(code);
    }
    let mut s = vcpu.sregs().ok()?;
    for seg in [&mut s.cs, &mut s.ds, &mut s.es, &mut s.fs, &mut s.gs, &mut s.ss] {
        seg.base = 0;
        seg.limit = 0xFFFF;
        seg.selector = 0;
        seg.present = 1;
        seg.type_ = 3;
        seg.s = 1;
    }
    s.cs.type_ = 11;
    vcpu.set_sregs(&s).ok()?;
    vcpu.set_regs(&KvmRegs {
        rip: 0x1000,
        rsp: 0x8000,
        rflags: 0x2,
        ..Default::default()
    })
    .ok()?;
    loop {
        match vcpu.run().ok()? {
            Exit::Hlt => break,
            Exit::Hypercall { .. } => vcpu.refuse_hypercall().ok()?,
            _ => {}
        }
    }
    // SAFETY: the vCPU has stopped; nothing else borrows the memory.
    let m = unsafe { mem.as_slice() };
    let lo = u32::from_le_bytes(m[0x2000..0x2004].try_into().ok()?);
    let hi = u32::from_le_bytes(m[0x2004..0x2008].try_into().ok()?);
    Some(u64::from(lo) | (u64::from(hi) << 32))
}

/// Whether the host's KVM module is compensating at all.
///
/// It is a switch on the module, for every guest on the host at once, and it
/// is off whenever a guest that runs a hypervisor of its own is up: there the
/// compensation over-corrects, and that guest's clock ran at more than twice
/// the wall's. So the test does not turn it on — that would be done to
/// whatever machine is running beside it — and with it off there is nothing
/// here to test. It failed instead, every time a Windows guest was up, which
/// taught nothing and hid whatever failed after it.
fn compensating() -> bool {
    std::fs::read_to_string("/sys/module/kvm_intel/parameters/lab_cpuid_compensate")
        .is_ok_and(|v| v.trim() == "Y")
}

#[test]
fn cpuid_is_not_paid_for_out_of_the_guest_clock() {
    if !compensating() {
        eprintln!("skipping: the host's KVM is not compensating CPUID (lab_cpuid_compensate)");
        return;
    }
    let Some(a) = run(&sequence(true)) else { return };
    let Some(b) = run(&sequence(false)) else { return };
    let ratio = a as f64 / b.max(1) as f64;
    eprintln!("cpuid/rdtsc round trip: between={a} together={b} ratio={ratio:.1}");
    // Bare metal is near one. An uncompensated hypervisor is in the hundreds.
    assert!(ratio < 10.0, "CPUID round trip is visible in the clock: {ratio:.1}x");
}
