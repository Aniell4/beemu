//! Differential checking: prove a fast path computes what the interpreter does.
//!
//! A JIT's characteristic bug is not a crash. It is a wrong encoding that
//! computes a wrong value in some register, which the guest then carries for a
//! million instructions before dying somewhere unrelated. By the time anything
//! looks wrong, the cause is long gone.
//!
//! So the machine can be asked to record a fingerprint of its architectural
//! state every N instructions. Run the same boot twice — once with the fast
//! path, once without — and the first differing fingerprint brackets the bug
//! to N instructions, with the interpreter's answer to hand as the truth.
//!
//! This works for any change that is supposed to be transparent, not just the
//! JIT: the emulator is deterministic, so two runs of the same image must
//! produce identical traces.
//!
//! `BEEMU_STATEHASH=<n>` turns it on, printing one line per N instructions:
//!
//! ```text
//! STATEHASH 4000000 a1b2c3d4e5f60718
//! ```

use crate::regs::Regs;

/// Fingerprint the architectural state a fast path is allowed to affect.
///
/// The general-purpose registers, RIP and RFLAGS — everything an instruction
/// can write without going through a device. Segment and control registers are
/// included because a mistranslated far jump or CR write is exactly the kind of
/// thing worth catching early.
pub fn state_hash(r: &Regs) -> u64 {
    // FNV-1a. Not a cryptographic hash — it only has to make a difference
    // visible, and it has to be cheap enough to run inside the execution loop.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    };
    for g in r.gpr.iter() {
        mix(*g);
    }
    mix(r.rip);
    // The trap and resume flags change under single-stepping and debug
    // tooling without meaning the guest computed anything different.
    mix(r.rflags & !(crate::regs::TF | crate::regs::RF));
    mix(r.seg.cs as u64);
    mix(r.seg.ss as u64);
    mix(r.seg.ds as u64);
    mix(r.cr0);
    mix(r.cr3);
    mix(r.cr4);
    h
}

/// How often to fingerprint, from `BEEMU_STATEHASH`. Zero means never.
pub fn interval_from_env() -> u64 {
    std::env::var("BEEMU_STATEHASH")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The point of the thing: a different register value must be visible.
    #[test]
    fn a_changed_register_changes_the_fingerprint() {
        let a = Regs::default();
        let mut b = a;
        b.gpr[crate::regs::R11] = 1;
        assert_ne!(state_hash(&a), state_hash(&b));
    }

    /// Every general-purpose register has to be covered — a hash that missed
    /// one would hide exactly the bug it exists to find.
    #[test]
    fn every_general_purpose_register_is_covered() {
        let base = Regs::default();
        for i in 0..16 {
            let mut r = base;
            r.gpr[i] = 0xDEAD_BEEF;
            assert_ne!(
                state_hash(&base),
                state_hash(&r),
                "register {i} is not in the fingerprint"
            );
        }
    }

    /// RIP, flags and the control registers too.
    #[test]
    fn control_state_is_covered() {
        let base = Regs::default();
        type Mutate = fn(&mut Regs);
        let checks: [(&str, Mutate); 5] = [
            ("rip", |r| r.rip = 1),
            ("rflags", |r| r.rflags |= crate::regs::CF),
            ("cr0", |r| r.cr0 = 1),
            ("cr3", |r| r.cr3 = 0x1000),
            ("cs", |r| r.seg.cs = 8),
        ];
        for (name, f) in checks {
            let mut r = base;
            f(&mut r);
            assert_ne!(state_hash(&base), state_hash(&r), "{name} is not covered");
        }
    }

    /// Single-stepping flips TF and RF without the guest having computed
    /// anything different, so they must not show up as a divergence.
    #[test]
    fn debug_only_flags_do_not_count_as_divergence() {
        let base = Regs::default();
        let mut r = base;
        r.rflags |= crate::regs::TF | crate::regs::RF;
        assert_eq!(state_hash(&base), state_hash(&r));
    }

    /// Identical state must fingerprint identically, or every comparison is
    /// noise.
    #[test]
    fn identical_state_fingerprints_identically() {
        let a = Regs::default();
        let b = a;
        assert_eq!(state_hash(&a), state_hash(&b));
    }
}
