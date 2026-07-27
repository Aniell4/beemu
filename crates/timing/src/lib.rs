//! Virtual clock and TSC model.
//!
//! Everything the guest can use to measure time derives from one source: real
//! elapsed wall-clock time (`std::time::Instant`).
//!
//! - **TSC**: wall-clock time scaled to the profile CPU's nominal invariant-TSC
//!   frequency.
//! - **Device timers** (PIT, HPET, LAPIC timer): ticked from the same wall-clock
//!   elapsed time, so they fire at the correct rate regardless of how fast the
//!   interpreter runs.
//!
//! Keeping both on one base is what makes the guest's own cross-checks work:
//! Linux calibrates the TSC *against* the PIT, so when the TSC advanced per
//! retired instruction (as it used to) the two disagreed by orders of magnitude
//! and the calibration loop never converged. A TSC that ticks once per
//! instruction is also an obvious virtual-machine tell, because it makes
//! instruction timing perfectly uniform and independent of real time.

use std::time::Instant;

/// Nominal invariant-TSC frequency in Hz for the emulated CPU (Coffee Lake
/// i7-8700 class, 3.2 GHz base). The guest measures this rate through its own
/// calibration, so it should match the advertised machine profile.
pub const TSC_HZ: u64 = 3_200_000_000;

/// Modelled cycles per retired instruction in deterministic mode. Picked so the
/// TSC advances at a believable fraction of [`TSC_HZ`] relative to the guest's
/// own work while staying perfectly reproducible run to run.
const DET_CPI: u64 = 8;

/// A monotonically advancing virtual time source.
pub struct VirtualClock {
    /// Wall-clock anchor. Both the TSC and the device timers derive from this.
    base: Instant,
    /// Guest instructions retired. Drives the TSC in deterministic mode; kept for
    /// diagnostics otherwise.
    instructions_retired: u64,
    /// When set (via `BEEMU_DET_TSC`), the TSC is derived from the retired
    /// instruction count instead of wall-clock time, so a boot replays
    /// identically. The kernel learns its TSC frequency from CPUID leaf 0x15, so
    /// it no longer needs the TSC to track real time — this only affects the
    /// absolute rate of `udelay`-style spins, which stay bounded either way.
    deterministic: bool,
}

impl VirtualClock {
    pub fn new() -> Self {
        Self {
            base: Instant::now(),
            instructions_retired: 0,
            deterministic: std::env::var("BEEMU_DET_TSC").is_ok(),
        }
    }

    /// Current virtual TSC value. Monotonic by construction.
    pub fn tsc(&self) -> u64 {
        if self.deterministic {
            return self.instructions_retired.wrapping_mul(DET_CPI);
        }
        let nanos = self.base.elapsed().as_nanos();
        // u128 keeps the scaling exact and overflow-free.
        ((nanos * TSC_HZ as u128) / 1_000_000_000) as u64
    }

    /// Record `n` retired instructions. Does not affect the TSC.
    pub fn advance_instructions(&mut self, n: u64) {
        self.instructions_retired = self.instructions_retired.wrapping_add(n);
    }

    /// Total guest instructions retired.
    pub fn instructions_retired(&self) -> u64 {
        self.instructions_retired
    }

    /// Nanoseconds elapsed since the clock was created (wall-clock time).
    pub fn elapsed_nanos(&self) -> u64 {
        self.base.elapsed().as_nanos() as u64
    }
}

impl Default for VirtualClock {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsc_is_monotonic_and_tracks_wall_clock() {
        let c = VirtualClock::new();
        let a = c.tsc();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let b = c.tsc();
        assert!(b >= a, "TSC must never go backwards");
        // ~5 ms at TSC_HZ is ~16M ticks; allow a wide band for scheduling jitter.
        assert!(
            b - a > TSC_HZ / 1000,
            "TSC should advance at roughly the nominal rate (delta {})",
            b - a
        );
    }

    #[test]
    fn retired_instructions_do_not_drive_the_tsc() {
        let mut c = VirtualClock::new();
        let before = c.tsc();
        c.advance_instructions(1_000_000);
        assert_eq!(c.instructions_retired(), 1_000_000);
        // The TSC follows wall-clock time, so a million "retired" instructions
        // must not jump it forward.
        assert!(
            c.tsc() - before < TSC_HZ,
            "TSC must not follow the instruction count"
        );
    }
}
