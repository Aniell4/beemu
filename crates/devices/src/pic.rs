//! 8259A Programmable Interrupt Controller (PIC).
//!
//! The PC's classic interrupt controller: a master at ports 0x20-0x21 for
//! IRQ 0-7 and a slave at 0xA0-0xA1 for IRQ 8-15, the slave's output feeding
//! the master's IRQ 2 line. Both halves are required — the disk (IRQ 14) and
//! the real-time clock (IRQ 8) live on the slave, so a master-only controller
//! silently drops their interrupts and those devices appear dead. Devices call [`Pic::raise`] to signal an IRQ; the run loop calls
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
    /// Where a raised line goes when this model is not the live controller.
    /// See [`Pic::set_line_sink`].
    line_sink: Option<Box<dyn Fn(u8, bool)>>,
    /// Interrupt Request Register: bits set by devices calling `raise`.
    pub(crate) irr: u8,
    /// In-Service Register: bits set when an IRQ is acknowledged.
    pub(crate) isr: u8,
    /// Interrupt Mask Register: masked IRQs are not serviced.
    pub(crate) imr: u8,
    /// Vector base for interrupt delivery (typically 0x08).
    pub(crate) vector_base: u8,
    /// ICW initialization state machine: which ICW the data port expects next
    /// (2, 3, or 4); 0 = not initializing.
    icw_step: u8,
    /// Whether ICW1 requested a cascade (SNGL=0 → ICW3 expected).
    expect_icw3: bool,
    /// Whether ICW1 requested ICW4 (IC4=1).
    expect_icw4: bool,
    /// OCW3 read selector: false = IRR, true = ISR.
    read_isr: bool,
    /// Whether we are in the ICW initialization sequence.
    init_pending: bool,

    // The slave bank (IRQ 8-15). Its registers mirror the master's; the
    // fields above belong to the master.
    pub(crate) slave_irr: u8,
    pub(crate) slave_isr: u8,
    pub(crate) slave_imr: u8,
    slave_vector_base: u8,
    slave_icw_step: u8,
    slave_expect_icw3: bool,
    slave_expect_icw4: bool,
    slave_read_isr: bool,
    slave_init_pending: bool,
}

/// Master IRQ line the slave's output is wired to.
const CASCADE_IRQ: u8 = 2;

impl Pic {
    pub fn new() -> Self {
        Self {
            line_sink: None,
            irr: 0,
            isr: 0,
            imr: 0,
            vector_base: 0x08,
            icw_step: 0,
            expect_icw3: false,
            expect_icw4: false,
            read_isr: false,
            init_pending: false,
            slave_irr: 0,
            slave_isr: 0,
            slave_imr: 0,
            slave_vector_base: 0x70,
            slave_icw_step: 0,
            slave_expect_icw3: false,
            slave_expect_icw4: false,
            slave_read_isr: false,
            slave_init_pending: false,
        }
    }

    /// Send raised lines somewhere else instead of latching them here.
    ///
    /// Under hardware virtualisation the kernel owns the real controller: the
    /// guest's accesses to ports 0x20 and 0xA0 are answered inside the kernel
    /// and never reach this model at all. A device that raises a line still
    /// calls `raise`, so that is where the forwarding belongs — the devices
    /// themselves stay unaware of which controller is live.
    pub fn set_line_sink(&mut self, sink: Box<dyn Fn(u8, bool)>) {
        self.line_sink = Some(sink);
    }

    /// Drive a line to a level and leave it there.
    ///
    /// This is what a device on a shared, level-triggered line does: it holds
    /// the line until its own status register says it has been dealt with.
    /// Pulsing instead loses interrupts under load — a second completion
    /// arriving before the first has been acknowledged finds the controller
    /// still holding the previous one, and by the time the acknowledgement
    /// comes the pulse is long over, so nothing is redelivered. The guest
    /// waits for a completion that already happened. Windows applying an
    /// image stopped dead after three gigabytes on exactly that.
    pub fn set_line(&mut self, irq: u8, level: bool) {
        if let Some(sink) = &self.line_sink {
            sink(irq, level);
            return;
        }
        if !level {
            self.lower(irq);
            return;
        }
        self.raise(irq);
    }

    /// Clear a line this model is holding.
    fn lower(&mut self, irq: u8) {
        if (8..16).contains(&irq) {
            self.slave_irr &= !(1 << (irq - 8));
            if self.slave_irr == 0 {
                self.irr &= !(1 << CASCADE_IRQ);
            }
        } else if irq < 8 {
            self.irr &= !(1 << irq);
        }
    }

    /// Signal an IRQ (set the corresponding IRR bit). Called by devices.
    ///
    /// Lines 8-15 belong to the slave, whose output drives the master's
    /// cascade input, so raising one of them also asserts IRQ 2.
    pub fn raise(&mut self, irq: u8) {
        if let Some(sink) = &self.line_sink {
            // An edge: asserted and released, which is what a device that
            // signals once and forgets is doing. Devices on a shared,
            // level-triggered line use `set_line` instead and hold it.
            sink(irq, true);
            sink(irq, false);
            return;
        }
        if (8..16).contains(&irq) {
            self.slave_irr |= 1 << (irq - 8);
            self.irr |= 1 << CASCADE_IRQ;
            return;
        }
        if irq < 8 {
            self.irr |= 1 << irq;
        }
    }

    /// True if there are unmasked pending IRQs.
    /// (IRR, IMR, ISR) — for diagnostics only.
    pub fn debug_state(&self) -> (u8, u8, u8) {
        (self.irr, self.imr, self.isr)
    }

    pub fn pending_irqs(&self) -> bool {
        self.effective_pending().is_some()
    }

    /// Highest-priority pending line as a 0-15 IRQ number, resolving the
    /// cascade: IRQ 2 pending means the slave has something to deliver.
    fn effective_pending(&self) -> Option<u8> {
        let master = self.irr & !self.imr;
        if master == 0 {
            return None;
        }
        let irq = master.trailing_zeros() as u8;
        if irq == CASCADE_IRQ {
            let slave = self.slave_irr & !self.slave_imr;
            if slave == 0 {
                // Nothing behind the cascade after all.
                return None;
            }
            return Some(8 + slave.trailing_zeros() as u8);
        }
        Some(irq)
    }

    /// Send non-specific EOI to the slave: clear its highest-priority ISR bit.
    fn slave_eoi(&mut self) {
        if self.slave_isr != 0 {
            let bit = self.slave_isr.trailing_zeros() as u8;
            self.slave_isr &= !(1 << bit);
        }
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

impl Pic {
    /// Read one of the slave's two registers (0 = command, 1 = data).
    fn slave_read(&mut self, reg: u16) -> u64 {
        match reg {
            0 => {
                if self.slave_read_isr {
                    self.slave_isr as u64
                } else {
                    self.slave_irr as u64
                }
            }
            _ => self.slave_imr as u64,
        }
    }

    /// Write one of the slave's two registers. The initialisation sequence
    /// mirrors the master's: ICW1 on the command port, then ICW2 (vector
    /// base), ICW3 and ICW4 on the data port.
    fn slave_write(&mut self, reg: u16, v: u8) {
        match reg {
            0 => {
                if v & 0x10 != 0 {
                    self.slave_icw_step = 2;
                    self.slave_init_pending = true;
                    self.slave_expect_icw3 = v & 0x02 == 0;
                    self.slave_expect_icw4 = v & 0x01 != 0;
                    self.slave_irr = 0;
                    self.slave_isr = 0;
                    self.slave_imr = 0;
                } else if v & 0x08 != 0 {
                    if v & 0x02 != 0 {
                        self.slave_read_isr = v & 0x01 != 0;
                    }
                } else {
                    match v & 0xE0 {
                        0x20 => self.slave_eoi(),
                        0x60 => self.slave_isr &= !(1 << (v & 0x07)),
                        _ => {}
                    }
                }
            }
            _ => {
                if self.slave_init_pending {
                    match self.slave_icw_step {
                        2 => {
                            self.slave_vector_base = v & 0xF8;
                            self.slave_icw_step = if self.slave_expect_icw3 {
                                3
                            } else if self.slave_expect_icw4 {
                                4
                            } else {
                                self.slave_init_pending = false;
                                0
                            };
                        }
                        3 => {
                            self.slave_icw_step = if self.slave_expect_icw4 {
                                4
                            } else {
                                self.slave_init_pending = false;
                                0
                            };
                        }
                        _ => {
                            self.slave_init_pending = false;
                            self.slave_icw_step = 0;
                        }
                    }
                } else {
                    self.slave_imr = v;
                }
            }
        }
    }
}

/// The slave PIC's ports (0xA0-0xA1) as their own PIO region: the two banks
/// are one device but sit at addresses far apart, and the bus addresses a
/// device by offset within its region.
pub struct PicSlavePort {
    pic: std::rc::Rc<std::cell::RefCell<Pic>>,
}

impl PicSlavePort {
    pub fn new(pic: std::rc::Rc<std::cell::RefCell<Pic>>) -> Self {
        Self { pic }
    }
}

impl Pio for PicSlavePort {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        self.pic.borrow_mut().slave_read(port)
    }
    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        self.pic.borrow_mut().slave_write(port, val as u8);
    }
}

impl Device for PicSlavePort {
    fn name(&self) -> &str {
        "8259A PIC (slave)"
    }
    fn reset(&mut self) {}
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
                    // ICW1: start initialization sequence. Bit 1 (SNGL) = 0 means a
                    // cascaded setup, so ICW3 follows ICW2; bit 0 (IC4) = 1 means an
                    // ICW4 follows. Tracking these is what keeps the vector base and
                    // mask from being corrupted by the master PIC's ICW3.
                    self.icw_step = 2;
                    self.init_pending = true;
                    self.expect_icw3 = v & 0x02 == 0;
                    self.expect_icw4 = v & 0x01 != 0;
                    self.irr = 0;
                    self.isr = 0;
                    self.imr = 0;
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
                            // ICW2: vector base (low 3 bits ignored).
                            self.vector_base = v & 0xF8;
                            self.icw_step = if self.expect_icw3 {
                                3
                            } else if self.expect_icw4 {
                                4
                            } else {
                                self.init_pending = false;
                                0
                            };
                        }
                        3 => {
                            // ICW3: cascade wiring (master: slave mask; slave: ID).
                            // We model a single PIC, so the value is accepted and
                            // ignored; only the sequencing matters.
                            self.icw_step = if self.expect_icw4 {
                                4
                            } else {
                                self.init_pending = false;
                                0
                            };
                        }
                        4 => {
                            // ICW4: mode byte (8086 mode etc.) — accepted.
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
        let irq = self.effective_pending()?;
        if irq >= 8 {
            // Slave line: both banks latch it, and the master's cascade bit
            // only clears once no further slave line is pending.
            let sbit = 1 << (irq - 8);
            self.slave_irr &= !sbit;
            self.slave_isr |= sbit;
            self.isr |= 1 << CASCADE_IRQ;
            if self.slave_irr & !self.slave_imr == 0 {
                self.irr &= !(1 << CASCADE_IRQ);
            }
            return Some(self.slave_vector_base + (irq - 8));
        }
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
        // IRQ 2 is the cascade input on a PC and never carries a device, so
        // this uses two real master lines.
        let mut pic = Pic::new();
        pic.raise(3);
        pic.raise(5);
        let _ = pic.ack_interrupt(); // IRQ 3
        let _ = pic.ack_interrupt(); // IRQ 5
        assert_eq!(pic.isr, 0x28);
        // Specific EOI for IRQ 5.
        pic.pio_write(0, 1, 0x65); // OCW2: specific EOI, irq=5
        assert_eq!(pic.isr, 0x08);
    }

    #[test]
    fn icw_initialization_sets_vector_base() {
        let mut pic = Pic::new();
        // ICW1: init, cascade (SNGL=0), ICW4 needed — the sequence Linux sends.
        pic.pio_write(0, 1, ICW1_ICW4 as u64);
        // ICW2: vector base 0x30 (Linux remaps IRQ0-7 out of the CPU exception
        // range; delivering the timer at the exception vectors would be fatal).
        pic.pio_write(1, 1, 0x30);
        // ICW3: cascade wiring (slave attached on IRQ2).
        pic.pio_write(1, 1, 0x04);
        // ICW4: 8086 mode.
        pic.pio_write(1, 1, ICW4_8086 as u64);
        assert_eq!(pic.vector_base, 0x30);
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

#[cfg(test)]
mod cascade_tests {
    use super::*;

    /// IRQ 8-15 arrive through the slave. Delivering one must produce the
    /// slave's vector, not the master's — and a master-only controller drops
    /// them entirely, which leaves the disk (IRQ 14) looking dead.
    #[test]
    fn slave_irq_delivers_slave_vector() {
        let mut pic = Pic::new();
        // Program the banks the way firmware does: master base 0x20, slave 0x28.
        pic.pio_write(0, 1, ICW1_ICW4 as u64);
        pic.pio_write(1, 1, 0x20);
        pic.pio_write(1, 1, 0x04);
        pic.pio_write(1, 1, ICW4_8086 as u64);
        pic.pio_write(1, 1, 0x00);
        pic.slave_write(0, ICW1_ICW4);
        pic.slave_write(1, 0x28);
        pic.slave_write(1, 0x02);
        pic.slave_write(1, ICW4_8086);
        pic.slave_write(1, 0x00);

        pic.raise(14);
        assert!(pic.pending_irqs(), "a slave line must count as pending");
        assert_eq!(pic.ack_interrupt(), Some(0x28 + 6), "IRQ 14 → slave vector base + 6");
        assert_ne!(pic.isr & (1 << CASCADE_IRQ), 0, "the cascade line is in service");
        assert_ne!(pic.slave_isr & (1 << 6), 0, "the slave latches the line");

        // The guest EOIs both banks.
        pic.slave_write(0, PIC_EOI);
        pic.pio_write(0, 1, PIC_EOI as u64);
        assert_eq!(pic.slave_isr, 0);
        assert_eq!(pic.isr, 0);
    }

    #[test]
    fn masked_slave_line_is_not_delivered() {
        let mut pic = Pic::new();
        pic.slave_write(1, 0xFF); // mask every slave line
        pic.raise(14);
        assert!(!pic.pending_irqs(), "a masked slave line must not be delivered");
    }
}
