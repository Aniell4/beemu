//! Virtual clock and TSC model.
//!
//! Two time sources:
//! - **TSC**: advanced by retired-instruction count (plumbing for Phase 5 deep
//!   timing evasion). Calibration to the profile CPU's apparent frequency and
//!   CPI-based advance arrive in Phase 5.
//! - **Wall-clock**: real elapsed time (`std::time::Instant`), used by device
//!   timers (PIT, etc.) so they fire at the correct rate regardless of emulator
//!   speed. This decouples device timing from interpreter performance.

use std::time::Instant;

/// A monotonically advancing virtual time source.
pub struct VirtualClock {
    tsc: u64,
    /// Modeled cycles retired per guest instruction. Placeholder = 1; Phase 5
    /// replaces this with a per-instruction CPI table calibrated to the profile
    /// CPU so the apparent frequency matches a real i7-8700.
    cycles_per_instruction: u64,
    /// Wall-clock anchor for device timer ticking.
    base: Instant,
}

impl VirtualClock {
    pub fn new() -> Self {
        Self {
            tsc: 0,
            cycles_per_instruction: 1,
            base: Instant::now(),
        }
    }

    /// Current virtual TSC value.
    pub fn tsc(&self) -> u64 {
        self.tsc
    }

    /// Advance the TSC by `n` retired instructions at the modeled CPI.
    pub fn advance_instructions(&mut self, n: u64) {
        self.tsc = self
            .tsc
            .wrapping_add(n.saturating_mul(self.cycles_per_instruction));
    }

    /// Advance the TSC by a raw cycle count (e.g. for memory-access latency).
    pub fn advance_cycles(&mut self, n: u64) {
        self.tsc = self.tsc.wrapping_add(n);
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
