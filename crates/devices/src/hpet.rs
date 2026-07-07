//! HPET (High-Precision Event Timer).
//!
//! MMIO at 0xFED00000 (1KB register space). The HPET provides a main counter
//! and up to 3 (typically) comparator timers. Modern Linux uses the HPET as
//! a clock source and/or clock event device instead of the 8253 PIT.
//!
//! Register layout:
//! - 0x000: General Capabilities (64-bit, read-only)
//! - 0x010: General Configuration (64-bit)
//! - 0x0F0: Main Counter (64-bit, read/write)
//! - 0x100: Timer 0 Config (64-bit)
//! - 0x108: Timer 0 Comparator (64-bit)
//! - 0x120: Timer 1 Config
//! - 0x128: Timer 1 Comparator
//! - 0x140: Timer 2 Config
//! - 0x148: Timer 2 Comparator
//!
//! Phase 3f implements the registers Linux needs for boot: capabilities,
//! configuration, main counter, and timer 0 comparator. Timer firing raises
//! an interrupt via the IOAPIC.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_mem::Mmio;
use crate::Device;

use crate::ioapic::IoApic;

/// HPET register offsets.
const REG_CAPS: u64 = 0x000;
const REG_CONFIG: u64 = 0x010;
const REG_MAIN_COUNTER: u64 = 0x0F0;
const TIMER0_CONFIG: u64 = 0x100;
const TIMER0_COMPARATOR: u64 = 0x108;

/// HPET general config bits.
const CFG_ENABLE: u64 = 1 << 0; // Main counter enable

/// Timer config bits.
#[allow(dead_code)] const TN_INT_TYPE: u64 = 1 << 1; // 0=edge, 1=level
const TN_INT_ENABLE: u64 = 1 << 2; // Interrupt enable
const TN_PERIODIC: u64 = 1 << 3; // Periodic mode
const TN_32BIT: u64 = 1 << 5; // 32-bit mode (vs 64-bit)

/// HPET frequency in Hz (14.31818 MHz, the classic HPET clock).
const HPET_FREQ: u64 = 14_318_180;

/// HPET timer.
pub struct Hpet {
    /// General configuration.
    config: u64,
    /// Main counter (in HPET ticks).
    main_counter: u64,
    /// Timer 0 configuration.
    timer0_config: u64,
    /// Timer 0 comparator value.
    timer0_comparator: u64,
    /// Shared IOAPIC for delivering interrupts.
    ioapic: Rc<RefCell<IoApic>>,
    /// IRQ number for timer 0 (programmed by the guest via the routing in
    /// the timer config register's bits 15:11, but simplified: the guest
    /// writes the IRQ to a separate field or we use a fixed IRQ 2).
    timer0_irq: u8,
    /// Fractional accumulator for tick conversion.
    frac: u64,
    /// Whether timer 0 has fired and needs an EOI (for level-triggered).
    timer0_fired: bool,
}

impl Hpet {
    /// MMIO base address.
    pub const BASE: u64 = 0xFED00000;

    pub fn new(ioapic: Rc<RefCell<IoApic>>) -> Self {
        Self {
            config: 0,
            main_counter: 0,
            timer0_config: 0,
            timer0_comparator: 0,
            ioapic,
            timer0_irq: 2, // default to IRQ 2
            frac: 0,
            timer0_fired: false,
        }
    }

    /// Advance the HPET main counter by `elapsed_nanos` of wall-clock time.
    /// If the main counter passes a comparator, fire the timer.
    pub fn tick(&mut self, elapsed_nanos: u64) {
        if self.config & CFG_ENABLE == 0 {
            return;
        }

        // Convert nanoseconds to HPET ticks.
        let ticks = elapsed_nanos * HPET_FREQ / 1_000_000_000 + self.frac;
        self.frac = (elapsed_nanos * HPET_FREQ) % 1_000_000_000;

        if ticks == 0 {
            return;
        }

        let old = self.main_counter;
        self.main_counter = self.main_counter.wrapping_add(ticks);

        // Check timer 0.
        if self.timer0_config & TN_INT_ENABLE != 0 {
            let is_32bit = self.timer0_config & TN_32BIT != 0;
            let mask = if is_32bit { 0xFFFFFFFF } else { 0xFFFFFFFFFFFFFFFF };

            let counter = self.main_counter & mask;
            let comparator = self.timer0_comparator & mask;

            // Check if the counter wrapped past the comparator.
            // For one-shot: fire when counter >= comparator.
            // For periodic: fire each time counter wraps past comparator.
            if counter >= comparator && old & mask < comparator {
                self.fire_timer0();
            } else if self.timer0_config & TN_PERIODIC != 0 && counter >= comparator {
                // Periodic: also fire on wrap-around
                self.fire_timer0();
            }
        }
    }

    fn fire_timer0(&mut self) {
        self.ioapic.borrow().irq(self.timer0_irq);
        self.timer0_fired = true;

        // For periodic mode, advance the comparator.
        if self.timer0_config & TN_PERIODIC != 0 {
            self.timer0_comparator = self.timer0_comparator.wrapping_add(self.timer0_comparator);
        }
    }
}

impl Mmio for Hpet {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        match offset {
            REG_CAPS => {
                // Capabilities: counter clock period (32-bit) in femtoseconds,
                // vendor ID, num timers.
                // Period = 1e15 / HPET_FREQ ≈ 69891 fs
                let period = 1_000_000_000_000_000u64 / HPET_FREQ;
                (period & 0xFFFFFFFF) | (1 << 32) | (1 << 13) // 1 timer, legacy replacement
            }
            REG_CONFIG => self.config,
            REG_MAIN_COUNTER => self.main_counter,
            TIMER0_CONFIG => self.timer0_config,
            TIMER0_COMPARATOR => self.timer0_comparator,
            _ => 0,
        }
    }

    fn mmio_write(&mut self, offset: u64, _len: u8, val: u64) {
        match offset {
            REG_CONFIG => self.config = val,
            REG_MAIN_COUNTER => self.main_counter = val,
            TIMER0_CONFIG => {
                self.timer0_config = val;
                // Extract IRQ from bits 15:11 if the guest programs it.
                // Some guests use the IOAPIC redirection table instead.
            }
            TIMER0_COMPARATOR => self.timer0_comparator = val,
            _ => {}
        }
    }
}

impl Device for Hpet {
    fn name(&self) -> &str {
        "HPET"
    }
    fn reset(&mut self) {
        self.config = 0;
        self.main_counter = 0;
        self.timer0_config = 0;
        self.timer0_comparator = 0;
        self.frac = 0;
        self.timer0_fired = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lapic::Lapic;
    use crate::ioapic::IoApic;
    use beemu_mem::Mmio;

    fn make_hpet() -> (Hpet, Rc<RefCell<IoApic>>, Rc<RefCell<Lapic>>) {
        let lapic = Rc::new(RefCell::new(Lapic::new()));
        let ioapic = Rc::new(RefCell::new(IoApic::new(lapic.clone())));
        let hpet = Hpet::new(ioapic.clone());
        (hpet, ioapic, lapic)
    }

    #[test]
    fn capabilities_read() {
        let (hpet, _, _) = make_hpet();
        let caps = hpet.mmio_read(REG_CAPS, 8);
        // Period should be non-zero
        assert_ne!(caps & 0xFFFFFFFF, 0);
        // Num timers (bits 12:8) should be >= 1
        assert!((caps >> 8) & 0x1F >= 1);
    }

    #[test]
    fn config_write_read() {
        let (mut hpet, _, _) = make_hpet();
        hpet.mmio_write(REG_CONFIG, 8, CFG_ENABLE);
        assert_eq!(hpet.mmio_read(REG_CONFIG, 8), CFG_ENABLE);
    }

    #[test]
    fn main_counter_write_read() {
        let (mut hpet, _, _) = make_hpet();
        hpet.mmio_write(REG_MAIN_COUNTER, 8, 0x12345678);
        assert_eq!(hpet.mmio_read(REG_MAIN_COUNTER, 8), 0x12345678);
    }

    #[test]
    fn timer0_fires() {
        let (mut hpet, ioapic, lapic) = make_hpet();
        // Enable HPET
        hpet.mmio_write(REG_CONFIG, 8, CFG_ENABLE);
        // Program timer 0: one-shot, interrupt enabled
        hpet.mmio_write(TIMER0_CONFIG, 8, TN_INT_ENABLE);
        // Set comparator to 1000 ticks
        hpet.mmio_write(TIMER0_COMPARATOR, 8, 1000);
        // Set main counter to 0
        hpet.mmio_write(REG_MAIN_COUNTER, 8, 0);

        // Program IOAPIC RT entry for IRQ 2 with vector 0x40
        ioapic.borrow_mut().mmio_write(0x00, 4, 0x14); // IOREGSEL = RT_BASE + 4 = entry 2 low
        ioapic.borrow_mut().mmio_write(0x10, 4, 0x40); // vector 0x40, unmasked

        // Tick enough to reach the comparator (1000 ticks at 14.3MHz ≈ 70µs)
        let nanos = (1000 * 1_000_000_000) / HPET_FREQ + 1;
        hpet.tick(nanos);

        // The LAPIC should have a pending interrupt
        assert_eq!(lapic.borrow().pending_vector, Some(0x40));
    }

    #[test]
    fn disabled_hpet_no_tick() {
        let (mut hpet, _, lapic) = make_hpet();
        // Don't enable HPET
        hpet.mmio_write(TIMER0_CONFIG, 8, TN_INT_ENABLE);
        hpet.mmio_write(TIMER0_COMPARATOR, 8, 100);
        hpet.tick(1_000_000);
        assert_eq!(lapic.borrow().pending_vector, None);
    }
}
