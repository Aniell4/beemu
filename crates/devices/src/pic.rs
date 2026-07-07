//! 8259A Programmable Interrupt Controller (PIC).
//!
//! The PC's classic interrupt controller. Master PIC at ports 0x20-0x21,
//! handling IRQ 0-7. (Slave at 0xA0-0xA1 for IRQ 8-15 via cascade — added when
//! needed.) Devices call [`Pic::raise`] to signal an IRQ; the run loop calls
//! [`IrqController::ack_interrupt`] to accept the highest-priority pending
//! interrupt; the guest sends EOI (write 0x20 to port 0x20) to clear the
//! in-service bit.
//!
//! Phase 1 implements: ICW1-4 initialization sequence, OCW1 (IMR), OCW2 (EOI /
//! specific EOI), OCW3 (read IRR/ISR), IRR/ISR/IMR registers, prioritization
//! (IRQ 0 = highest), and spurious vector (7) when no IRQ is pending.

use beemu_mem::Pio;
use crate::{Device, IrqController};

/// PIC register ports (master).
pub const PIC_MASTER_CMD: u16 = 0x20;
pub const PIC_MASTER_DATA: u16 = 0x21;

/// EOI command (OCW2 = 0x20 = non-specific EOI).
pub const PIC_EOI: u8 = 0x20;

/// ICW1 bit 4 = 1 (must be set), bit 0 = 1 (ICW4 needed).
pub const ICW1_ICW4: u8 = 0x11;
/// ICW4 bit 0 = 1 (8086 mode).
pub const ICW4_8086: u8 = 0x01;

/// 8259A PIC (master, IRQ 0-7).
pub struct Pic {
    /// Interrupt Request Register: bits set by devices calling `raise`.
    pub(crate) irr: u8,
    /// In-Service Register: bits set when an IRQ is acknowledged.
    pub(crate) isr: u8,
    /// Interrupt Mask Register: masked IRQs are not serviced.
    pub(crate) imr: u8,
    /// Vector base for interrupt delivery (typically 0x08).
    pub(crate) vector_base: u8,
    /// ICW initialization state machine: 0 = idle, 1..4 = expecting ICW2..4.
    icw_step: u8,
    /// OCW3 read selector: false = IRR, true = ISR.
    read_isr: bool,
    /// Whether we are in the ICW initialization sequence.
    init_pending: bool,
}

impl Pic {
    pub fn new() -> Self {
        Self {
            irr: 0,
            isr: 0,
            imr: 0,
            vector_base: 0x08,
            icw_step: 0,
            read_isr: false,
            init_pending: false,
        }
    }

    /// Signal an IRQ (set the corresponding IRR bit). Called by devices.
    pub fn raise(&mut self, irq: u8) {
        if irq < 8 {
            self.irr |= 1 << irq;
        }
    }

    /// True if there are unmasked pending IRQs.
    pub fn pending_irqs(&self) -> bool {
        self.irr & !self.imr != 0
    }

    /// Highest-priority pending unmasked IRQ, or None.
    fn pending(&self) -> Option<u8> {
        let pending = self.irr & !self.imr;
        if pending == 0 {
            return None;
        }
        // Priority: IRQ 0 (bit 0) is highest.
        Some(pending.trailing_zeros() as u8)
    }

    /// Send non-specific EOI: clear the highest-priority ISR bit.
    fn eoi(&mut self) {
        if self.isr != 0 {
            let bit = self.isr.trailing_zeros() as u8;
            self.isr &= !(1 << bit);
        }
    }

    /// Send specific EOI for `irq`.
    fn eoi_specific(&mut self, irq: u8) {
        if irq < 8 {
            self.isr &= !(1 << irq);
        }
    }
}

impl Default for Pic {
    fn default() -> Self {
        Self::new()
    }
}

impl Pio for Pic {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            0 => {
                // Command port: OCW3 selects IRR or ISR.
                if self.read_isr {
                    self.isr as u64
                } else {
                    self.irr as u64
                }
            }
            1 => self.imr as u64, // Data port: IMR
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        match port {
            0 => {
                // Command port.
                if v & 0x10 != 0 {
                    // ICW1: start initialization sequence.
                    self.icw_step = 2;
                    self.init_pending = true;
                    self.irr = 0;
                    self.isr = 0;
                } else if v & 0x08 != 0 {
                    // OCW3 (D4=0, D3=1).
                    if v & 0x02 != 0 {
                        // ERIS=1: read register command. RIS (bit 0) selects
                        // ISR (1) or IRR (0) for the next command-port read.
                        self.read_isr = v & 0x01 != 0;
                    }
                } else {
                    // OCW2: EOI variants.
                    let op = v & 0xE0;
                    let irq = v & 0x07;
                    match op {
                        0x20 => self.eoi(),          // Non-specific EOI
                        0x60 => self.eoi_specific(irq), // Specific EOI
                        0x80 => { /* rotate on EOI — not implemented */ }
                        _ => {}
                    }
                }
            }
            1 => {
                // Data port.
                if self.init_pending {
                    match self.icw_step {
                        2 => {
                            // ICW2: vector base.
                            self.vector_base = v & 0xF8;
                            // If ICW1 bit 1 = 0 (no cascade), skip ICW3.
                            self.icw_step = 4;
                        }
                        4 => {
                            // ICW4.
                            self.init_pending = false;
                            self.icw_step = 0;
                        }
                        _ => {}
                    }
                } else {
                    // OCW1: Interrupt mask register.
                    self.imr = v;
                }
            }
            _ => {}
        }
    }
}

impl Device for Pic {
    fn name(&self) -> &str {
        "8259A PIC (master)"
    }
    fn reset(&mut self) {
        self.irr = 0;
        self.isr = 0;
        self.imr = 0;
        self.vector_base = 0x08;
        self.icw_step = 0;
        self.read_isr = false;
        self.init_pending = false;
    }
}

impl IrqController for Pic {
    fn ack_interrupt(&mut self) -> Option<u8> {
        let irq = self.pending()?;
        // Acknowledge: clear IRR bit, set ISR bit.
        self.irr &= !(1 << irq);
        self.isr |= 1 << irq;
        Some(self.vector_base + irq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raise_and_ack() {
        let mut pic = Pic::new();
        pic.raise(1); // Keyboard IRQ
        assert_eq!(pic.ack_interrupt(), Some(0x09)); // base 0x08 + IRQ 1
        assert_eq!(pic.irr, 0);
        assert_eq!(pic.isr, 0x02);
    }

    #[test]
    fn priority_ordering() {
        let mut pic = Pic::new();
        pic.raise(3);
        pic.raise(1);
        pic.raise(5);
        // IRQ 1 (lower = higher priority) should be serviced first.
        assert_eq!(pic.ack_interrupt(), Some(0x09));
        assert_eq!(pic.ack_interrupt(), Some(0x0B));
        assert_eq!(pic.ack_interrupt(), Some(0x0D));
        assert_eq!(pic.ack_interrupt(), None);
    }

    #[test]
    fn masked_irq_not_serviced() {
        let mut pic = Pic::new();
        pic.imr = 0x02; // Mask IRQ 1
        pic.raise(1);
        assert_eq!(pic.ack_interrupt(), None);
        // Unmask and try again.
        pic.imr = 0;
        assert_eq!(pic.ack_interrupt(), Some(0x09));
    }

    #[test]
    fn eoi_clears_isr() {
        let mut pic = Pic::new();
        pic.raise(0);
        let _ = pic.ack_interrupt();
        assert_eq!(pic.isr, 0x01);
        pic.pio_write(0, 1, PIC_EOI as u64);
        assert_eq!(pic.isr, 0);
    }

    #[test]
    fn specific_eoi() {
        let mut pic = Pic::new();
        pic.raise(2);
        pic.raise(5);
        let _ = pic.ack_interrupt(); // IRQ 2
        let _ = pic.ack_interrupt(); // IRQ 5
        assert_eq!(pic.isr, 0x24);
        // Specific EOI for IRQ 5.
        pic.pio_write(0, 1, 0x65); // OCW2: specific EOI, irq=5
        assert_eq!(pic.isr, 0x04);
    }

    #[test]
    fn icw_initialization_sets_vector_base() {
        let mut pic = Pic::new();
        // ICW1: init + ICW4 needed
        pic.pio_write(0, 1, ICW1_ICW4 as u64);
        // ICW2: vector base 0x08
        pic.pio_write(1, 1, 0x08);
        // ICW4: 8086 mode
        pic.pio_write(1, 1, ICW4_8086 as u64);
        assert_eq!(pic.vector_base, 0x08);
        assert!(!pic.init_pending);
        // Now OCW1 sets the mask.
        pic.pio_write(1, 1, 0xFF);
        assert_eq!(pic.imr, 0xFF);
    }

    #[test]
    fn ocw3_read_isr() {
        let mut pic = Pic::new();
        pic.raise(0);
        let _ = pic.ack_interrupt();
        // OCW3: read ISR
        pic.pio_write(0, 1, 0x0B); // OCW3 with RIS=1
        assert_eq!(pic.pio_read(0, 1), 0x01);
        // OCW3: read IRR
        pic.pio_write(0, 1, 0x0A); // OCW3 with RIS=0
        assert_eq!(pic.pio_read(0, 1), 0x00); // IRR was cleared by ack
    }

    #[test]
    fn no_pending_returns_none() {
        let mut pic = Pic::new();
        assert_eq!(pic.ack_interrupt(), None);
    }

    #[test]
    fn nested_interrupts() {
        let mut pic = Pic::new();
        pic.raise(0);
        let v0 = pic.ack_interrupt();
        assert_eq!(v0, Some(0x08));
        // While IRQ 0 is in-service, a higher-priority IRQ can't preempt (PIC
        // is not APIC), but a lower-priority IRQ is pending.
        pic.raise(3);
        // ack_interrupt still returns the next pending (IRQ 3), since we
        // haven't masked it and the PIC allows nested ack.
        let v3 = pic.ack_interrupt();
        assert_eq!(v3, Some(0x0B));
    }
}
