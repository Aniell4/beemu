//! The richer [`Device`] trait, layered on top of [`beemu_mem::Mmio`].
//!
//! Phase 0 defines only the trait. Concrete devices (8259 PIC, IOAPIC, LAPIC,
//! 8253 PIT, HPET, 16550 UART, 8042 PS/2 KBC, RTC/CMOS, ...) arrive in their
//! named phases and implement both `Mmio` (low-level bus access) and `Device`
//! (lifecycle, naming, reset).

use beemu_mem::Mmio;

/// A guest-visible device. All devices implement [`Mmio`] for bus access;
/// `Device` adds identity and lifecycle on top.
pub trait Device: Mmio {
    /// Human-readable name, for diagnostics.
    fn name(&self) -> &str {
        "unnamed"
    }
    /// Reset to power-on state.
    fn reset(&mut self) {}
}
