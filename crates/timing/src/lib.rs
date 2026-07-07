//! Virtual clock and TSC model.
//!
//! This is plumbing for Phase 5 (deep timing/hardware-quirk evasion). Even in
//! Phase 0 the TSC advances by a modeled retired-instruction count rather than
//! the raw host clock, so the plumbing is in place from the start. Calibration
//! to the profile CPU's apparent frequency and CPI-based advance arrive later.

/// A monotonically advancing virtual time source.
pub struct VirtualClock {
    tsc: u64,
    /// Modeled cycles retired per guest instruction. Placeholder = 1; Phase 5
    /// replaces this with a per-instruction CPI table calibrated to the profile
    /// CPU so the apparent frequency matches a real i7-8700.
    cycles_per_instruction: u64,
}

impl VirtualClock {
    pub fn new() -> Self {
        Self { tsc: 0, cycles_per_instruction: 1 }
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
}

impl Default for VirtualClock {
    fn default() -> Self {
        Self::new()
    }
}
