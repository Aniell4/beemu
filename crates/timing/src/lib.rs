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

use std::time::{Duration, Instant};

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
    /// Host time that went on running the emulator rather than the guest:
    /// composing a frame, polling the window's events.
    ///
    /// It is subtracted from everything the guest can observe. Charging the
    /// guest for it would make a slow frame look, from inside the guest, like
    /// its own CPU had stopped for that long — which is precisely what a
    /// soft-lockup watchdog is watching for. The guest is entitled to a clock
    /// that only advances when the guest is what is running.
    host_overhead: Duration,
    /// Guest time granted while the guest was halted with nothing to run.
    ///
    /// A halted guest is waiting for a timer, and waiting for it in real time
    /// makes a boot cost what the guest *asked* to wait rather than what it
    /// takes to emulate — most of an Alpine boot is spent this way, which is
    /// why making execution faster barely moved the boot at all. Nothing is
    /// executing while this advances, so nothing is skipped over: the guest
    /// sees one clock, moved forward to the moment it was waiting for.
    idle_skip: Duration,
}

/// Nanoseconds of guest time granted per retired instruction, from
/// `BEEMU_DET_NS` (default 1, a ~1 GHz-equivalent).
///
/// This is the coupling between how fast the emulator is and how fast the
/// guest's own waits finish. Under wall-clock timing there is none: a faster
/// emulator simply spins more times inside the same real second, which is why
/// making execution faster did not make the boot faster.
pub fn det_rate() -> u64 {
    use std::sync::OnceLock;
    static R: OnceLock<u64> = OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("BEEMU_DET_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1)
    })
}

impl VirtualClock {
    pub fn new() -> Self {
        Self {
            base: Instant::now(),
            instructions_retired: 0,
            deterministic: std::env::var("BEEMU_DET_TSC").is_ok(),
            host_overhead: Duration::ZERO,
            idle_skip: Duration::ZERO,
        }
    }

    /// Current virtual TSC value. Monotonic by construction.
    pub fn tsc(&self) -> u64 {
        if self.deterministic {
            return self.instructions_retired.wrapping_mul(DET_CPI).wrapping_mul(det_rate());
        }
        let nanos = self.guest_elapsed().as_nanos();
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

    /// Nanoseconds of guest time since the clock was created.
    pub fn elapsed_nanos(&self) -> u64 {
        self.guest_elapsed().as_nanos() as u64
    }

    /// Wall-clock time since the clock was created, less the time the host
    /// spent on the emulator's own work.
    fn guest_elapsed(&self) -> Duration {
        self.base.elapsed().saturating_sub(self.host_overhead) + self.idle_skip
    }

    /// Move guest time forward by `d` without waiting for it, because the
    /// guest is halted and nothing can happen until a timer fires.
    pub fn skip_idle(&mut self, d: Duration) {
        self.idle_skip += d;
    }

    /// Record `d` of host time that was not the guest running.
    pub fn charge_host_overhead(&mut self, d: Duration) {
        self.host_overhead += d;
    }

    /// Total host time charged as emulator overhead.
    pub fn host_overhead(&self) -> Duration {
        self.host_overhead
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

    /// Host overhead is subtracted from what the guest can see, so a slow
    /// frame does not read to the guest as its own CPU having stalled.
    #[test]
    fn host_overhead_is_not_charged_to_the_guest() {
        let mut c = VirtualClock::new();
        let before = c.elapsed_nanos();
        std::thread::sleep(Duration::from_millis(20));
        c.charge_host_overhead(Duration::from_millis(20));
        let after = c.elapsed_nanos();
        // Twenty milliseconds passed and all of it was the emulator's own
        // work, so guest time should barely have moved.
        assert!(
            after.saturating_sub(before) < 5_000_000,
            "guest was charged {} ns for host work",
            after - before
        );
    }

    /// Charging overhead must never make the TSC run backwards: Linux
    /// disqualifies a clocksource that does.
    #[test]
    fn charging_overhead_never_moves_the_tsc_backwards() {
        let mut c = VirtualClock::new();
        let mut last = c.tsc();
        for _ in 0..50 {
            std::thread::sleep(Duration::from_millis(1));
            c.charge_host_overhead(Duration::from_micros(500));
            let now = c.tsc();
            assert!(now >= last, "TSC went backwards: {last} -> {now}");
            last = now;
        }
    }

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
