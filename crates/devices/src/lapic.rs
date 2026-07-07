//! Local APIC (Advanced Programmable Interrupt Controller).
//!
//! MMIO at 0xFEE00000 (4KB register space). The LAPIC is the per-CPU
//! interrupt controller in x86-64 systems, replacing the 8259A PIC. It
//! provides a timer, inter-processor interrupts (IPI), and interrupt
//!vectoring for modern OSes.
//!
//! Phase 3e implements the registers Linux needs to boot:
//! - APIC ID, Version, Spurious Interrupt Vector Register (SVR)
//! - EOI (End of Interrupt)
//! - Timer: LVT entry, initial/current count, divide config
//! - ICR (Interrupt Command Register) for IPIs (stubbed — single CPU)
//! - TPR (Task Priority Register)
//!
//! The LAPIC timer is driven by wall-clock time via `tick(nanos)`, similar
//! to the PIT. When the timer fires, it raises an interrupt with the
//! vector programmed in the LVT Timer register.

use beemu_mem::Mmio;
use crate::Device;

/// LAPIC register offsets (from the MMIO base 0xFEE00000).
const REG_ID: u64 = 0x20;          // APIC ID
const REG_VERSION: u64 = 0x30;     // APIC Version
const REG_TPR: u64 = 0x80;         // Task Priority
const REG_EOI: u64 = 0xB0;         // End of Interrupt
const REG_SVR: u64 = 0xF0;         // Spurious Interrupt Vector
const REG_ICR_LOW: u64 = 0x300;    // Interrupt Command Register (low)
const REG_ICR_HIGH: u64 = 0x310;   // ICR (high)
const REG_LVT_TIMER: u64 = 0x320;  // LVT Timer
const REG_LVT_LINT0: u64 = 0x350;  // LVT LINT0
const REG_LVT_LINT1: u64 = 0x360;  // LVT LINT1
const REG_LVT_ERROR: u64 = 0x370;  // LVT Error
const REG_TIMER_INIT: u64 = 0x380; // Timer Initial Count
const REG_TIMER_CURRENT: u64 = 0x390; // Timer Current Count
const REG_TIMER_DIVIDE: u64 = 0x3E0;  // Timer Divide Config

/// LAPIC timer mode bits in the LVT Timer register.
const LVT_MASKED: u32 = 1 << 16;
#[allow(dead_code)] const LVT_PERIODIC: u32 = 1 << 17;
const LVT_VECTOR_MASK: u32 = 0xFF;

/// Local APIC.
pub struct Lapic {
    /// APIC ID (read-only from the guest's perspective; set at init).
    apic_id: u32,
    /// Task Priority Register.
    tpr: u32,
    /// Spurious Interrupt Vector Register.
    svr: u32,
    /// LVT Timer register.
    lvt_timer: u32,
    /// Timer initial count.
    timer_init: u32,
    /// Timer current count (decremented by tick()).
    timer_current: u32,
    /// Timer divide config.
    timer_divide: u32,
    /// ICR low.
    icr_low: u32,
    /// ICR high.
    icr_high: u32,
    /// Currently in-service vector (simplified: one at a time).
    in_service: u32,
    /// Pending interrupt vector (set by timer, consumed by the run loop).
    pub pending_vector: Option<u8>,
    /// Fractional accumulator for timer ticking.
    timer_frac: u64,
}

impl Lapic {
    pub fn new() -> Self {
        Self {
            apic_id: 0,
            tpr: 0,
            svr: 0,
            lvt_timer: LVT_MASKED, // timer masked by default
            timer_init: 0,
            timer_current: 0,
            timer_divide: 0,
            icr_low: 0,
            icr_high: 0,
            in_service: 0,
            pending_vector: None,
            timer_frac: 0,
        }
    }

    /// APIC base address (MMIO).
    pub const BASE: u64 = 0xFEE00000;

    /// Timer frequency in Hz (approximate; the real LAPIC timer runs at a
    /// fraction of the bus clock. We use a fixed 100MHz for simplicity).
    const TIMER_FREQ: u64 = 100_000_000;

    /// Divide value from the divide config register.
    fn divide_value(&self) -> u64 {
        match self.timer_divide & 0x0B {
            0x0B => 1,
            0x00 => 2,
            0x01 => 4,
            0x02 => 8,
            0x03 => 16,
            0x08 => 32,
            0x09 => 64,
            0x0A => 128,
            _ => 1,
        }
    }

    /// Advance the LAPIC timer by `elapsed_nanos` of wall-clock time.
    /// If the timer reaches zero, raise an interrupt with the LVT vector.
    pub fn tick(&mut self, elapsed_nanos: u64) {
        if self.lvt_timer & LVT_MASKED != 0 || self.timer_init == 0 {
            return;
        }

        let divide = self.divide_value();
        // Timer ticks at TIMER_FREQ / divide Hz.
        // ticks = elapsed_seconds * TIMER_FREQ / divide
        //       = elapsed_nanos * TIMER_FREQ / divide / 1_000_000_000
        let total_ticks = elapsed_nanos * Self::TIMER_FREQ / divide / 1_000_000_000
            + self.timer_frac;
        self.timer_frac = (elapsed_nanos * Self::TIMER_FREQ / divide) % 1_000_000_000;

        if total_ticks == 0 {
            return;
        }

        if total_ticks >= self.timer_current as u64 {
            // Timer fired.
            self.timer_current = self.timer_init;
            let vector = (self.lvt_timer & LVT_VECTOR_MASK) as u8;
            if vector != 0 {
                self.pending_vector = Some(vector);
            }
        } else {
            self.timer_current -= total_ticks as u32;
        }
    }

    /// Consume the pending interrupt vector (called by the run loop).
    pub fn ack_interrupt(&mut self) -> Option<u8> {
        if let Some(v) = self.pending_vector.take() {
            self.in_service = v as u32;
            Some(v)
        } else {
            None
        }
    }
}

impl Default for Lapic {
    fn default() -> Self {
        Self::new()
    }
}

impl Mmio for Lapic {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        let val = match offset {
            REG_ID => self.apic_id << 24,
            REG_VERSION => 0x00040014, // version 0x14, LVT count=4
            REG_TPR => self.tpr,
            REG_SVR => self.svr,
            REG_EOI => 0,
            REG_LVT_TIMER => self.lvt_timer,
            REG_TIMER_INIT => self.timer_init,
            REG_TIMER_CURRENT => self.timer_current,
            REG_TIMER_DIVIDE => self.timer_divide,
            REG_ICR_LOW => self.icr_low,
            REG_ICR_HIGH => self.icr_high,
            REG_LVT_LINT0 => LVT_MASKED,
            REG_LVT_LINT1 => LVT_MASKED,
            REG_LVT_ERROR => LVT_MASKED,
            _ => 0,
        };
        val as u64
    }

    fn mmio_write(&mut self, offset: u64, _len: u8, val: u64) {
        let v = val as u32;
        match offset {
            REG_ID => { /* APIC ID is read-only in most configs */ }
            REG_TPR => self.tpr = v,
            REG_EOI => {
                // EOI: clear the in-service vector.
                self.in_service = 0;
            }
            REG_SVR => self.svr = v,
            REG_LVT_TIMER => self.lvt_timer = v,
            REG_TIMER_INIT => {
                self.timer_init = v;
                self.timer_current = v;
            }
            REG_TIMER_DIVIDE => self.timer_divide = v,
            REG_ICR_LOW => {
                self.icr_low = v;
                // IPI: in a single-CPU system, self-IPI delivers the vector
                // immediately.
                if v & (1 << 14) != 0 {
                    // Level assert
                    let vector = (v & 0xFF) as u8;
                    self.pending_vector = Some(vector);
                }
            }
            REG_ICR_HIGH => self.icr_high = v,
            _ => {}
        }
    }
}

impl Device for Lapic {
    fn name(&self) -> &str {
        "Local APIC"
    }
    fn reset(&mut self) {
        self.tpr = 0;
        self.svr = 0;
        self.lvt_timer = LVT_MASKED;
        self.timer_init = 0;
        self.timer_current = 0;
        self.timer_divide = 0;
        self.icr_low = 0;
        self.icr_high = 0;
        self.in_service = 0;
        self.pending_vector = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::Mmio;

    #[test]
    fn apic_id_read() {
        let lapic = Lapic::new();
        assert_eq!(lapic.mmio_read(REG_ID, 4), 0);
    }

    #[test]
    fn version_register() {
        let lapic = Lapic::new();
        let v = lapic.mmio_read(REG_VERSION, 4);
        assert_eq!(v & 0xFF, 0x14); // version
        assert_eq!((v >> 16) & 0xFF, 4); // LVT count
    }

    #[test]
    fn svr_write_read() {
        let mut lapic = Lapic::new();
        lapic.mmio_write(REG_SVR, 4, 0x100 | 0xFF); // enable + vector 0xFF
        assert_eq!(lapic.mmio_read(REG_SVR, 4), 0x1FF);
    }

    #[test]
    fn eoi_clears_in_service() {
        let mut lapic = Lapic::new();
        lapic.in_service = 0x42;
        lapic.mmio_write(REG_EOI, 4, 0);
        assert_eq!(lapic.in_service, 0);
    }

    #[test]
    fn timer_program_and_fire() {
        let mut lapic = Lapic::new();
        // Enable SVR
        lapic.mmio_write(REG_SVR, 4, 0x100);
        // Program timer: vector 0x20, one-shot, unmasked
        lapic.mmio_write(REG_LVT_TIMER, 4, 0x20); // vector 0x20, not masked
        // Set initial count = 1000
        lapic.mmio_write(REG_TIMER_INIT, 4, 1000);
        // Set divide = 1
        lapic.mmio_write(REG_TIMER_DIVIDE, 4, 0x0B);
        // Tick enough to fire
        let nanos = (1000 * 1_000_000_000) / Lapic::TIMER_FREQ + 1;
        lapic.tick(nanos);
        // Should have a pending interrupt
        assert_eq!(lapic.ack_interrupt(), Some(0x20));
    }

    #[test]
    fn timer_masked_does_not_fire() {
        let mut lapic = Lapic::new();
        lapic.mmio_write(REG_SVR, 4, 0x100);
        lapic.mmio_write(REG_LVT_TIMER, 4, (LVT_MASKED | 0x20) as u64);
        lapic.mmio_write(REG_TIMER_INIT, 4, 1000);
        lapic.tick(1_000_000);
        assert_eq!(lapic.ack_interrupt(), None);
    }

    #[test]
    fn self_ipi_delivers_vector() {
        let mut lapic = Lapic::new();
        // Self-IPI: vector 0x30, level assert
        lapic.mmio_write(REG_ICR_LOW, 4, 0x30 | (1 << 14));
        assert_eq!(lapic.ack_interrupt(), Some(0x30));
    }

    #[test]
    fn tpr_read_write() {
        let mut lapic = Lapic::new();
        lapic.mmio_write(REG_TPR, 4, 0x42);
        assert_eq!(lapic.mmio_read(REG_TPR, 4), 0x42);
    }
}
