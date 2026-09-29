//! 16550 UART (COM1 serial port).
//!
//! Ports 0x3F8-0x3FF. Writes to the transmit holding register (port 0x3F8,
//! DLAB=0) output bytes to host stdout. Receive bytes are supplied via
//! [`Uart16550::push_rx`] (host input) and read back from the RBR.
//!
//! Interrupts (IRQ 4): the Linux 8250 tty **write** path is interrupt-driven —
//! it enables the transmit-holding-empty interrupt (IER bit 1) and streams bytes
//! from its ISR as each THRE interrupt fires. Because our transmitter is always
//! ready (THRE set), we raise IRQ 4 whenever THRE-interrupts are enabled and after
//! each byte is sent, until the driver disables the interrupt — so userspace
//! serial output actually flows instead of blocking. Received-data interrupts
//! (IER bit 0) are raised when input is available, so the tty input path works too.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use crate::Device;
use crate::Pic;
use beemu_mem::Pio;

/// 16550 UART register offsets from the base port.
const RBR_THR: u16 = 0; // Receive Buffer / Transmit Holding (DLAB=0)
const IER: u16 = 1; // Interrupt Enable (DLAB=0) / DLM (DLAB=1)
const IIR_FCR: u16 = 2; // Interrupt ID / FIFO Control
const LCR: u16 = 3; // Line Control
const MCR: u16 = 4; // Modem Control
const LSR: u16 = 5; // Line Status
const MSR: u16 = 6; // Modem Status
const SCR: u16 = 7; // Scratch

/// LSR bit definitions.
const LSR_DR: u8 = 0x01; // Data Ready
const LSR_THRE: u8 = 0x20; // Transmit Holding Register Empty
const LSR_TEMT: u8 = 0x40; // Transmitter Empty

/// IER bit definitions.
const IER_RDI: u8 = 0x01; // Received-data-available interrupt
const IER_THRI: u8 = 0x02; // Transmit-holding-register-empty interrupt

/// IIR interrupt-ID values. Bit 0 clear = interrupt pending.
const IIR_NONE: u8 = 0x01; // No interrupt pending
const IIR_THRE: u8 = 0x02; // THR empty
const IIR_RDA: u8 = 0x04; // Received data available
/// Bits 7:6 of IIR read back as 11 while the FIFOs are enabled. Drivers use
/// exactly this to tell a 16550A from a FIFO-less 16450, and a 16450 is
/// driven one byte per interrupt.
const IIR_FIFO_ENABLED: u8 = 0xC0;

/// FCR bit 0 enables the FIFOs.
const FCR_ENABLE: u8 = 0x01;

/// 16550 UART at a given base port (COM1 = 0x3F8, IRQ 4).
pub struct Uart16550 {
    lcr: u8,
    ier: u8,
    scr: u8,
    /// Receive queue fed from host input; the low byte is the current RBR.
    rx: VecDeque<u8>,
    /// Shared PIC reference for raising the UART's IRQ.
    pic: Rc<RefCell<Pic>>,
    /// PIC IRQ line (4 for COM1).
    irq: u8,
    /// FIFO control register: bit 0 records whether the FIFOs are enabled.
    fcr: u8,
    /// Whether the transmitter has an unacknowledged "I am empty" interrupt.
    ///
    /// A real part raises this once when the holding register drains and
    /// drops it when the driver either reads the interrupt identification
    /// register or gives it another byte. Recomputing it from "is the
    /// transmitter empty" instead — which here it always is — reports the
    /// same interrupt for ever: the driver services it, asks again, is told
    /// the same thing, and never gets past its own interrupt handler.
    thre_pending: bool,
    /// `BEEMU_UARTDBG`: trace register traffic.
    debug: bool,
}

impl Uart16550 {
    pub fn new(_base: u16, pic: Rc<RefCell<Pic>>, irq: u8) -> Self {
        Self {
            lcr: 0,
            ier: 0,
            scr: 0,
            rx: VecDeque::new(),
            pic,
            irq,
            fcr: 0,
            thre_pending: false,
            debug: std::env::var("BEEMU_UARTDBG").is_ok(),
        }
    }

    /// COM1 at port 0x3F8, IRQ 4.
    pub fn com1(pic: Rc<RefCell<Pic>>) -> Self {
        Self::new(0x3F8, pic, 4)
    }

    fn dlab(&self) -> bool {
        self.lcr & 0x80 != 0
    }

    /// Feed a received byte from the host. Raises the RX interrupt if enabled.
    pub fn push_rx(&mut self, b: u8) {
        self.rx.push_back(b);
        self.update_irq();
    }

    /// Feed a string of received bytes from the host.
    pub fn push_rx_str(&mut self, s: &str) {
        for b in s.bytes() {
            self.rx.push_back(b);
        }
        self.update_irq();
    }

    /// Raise IRQ 4 if any enabled interrupt condition currently holds. The
    /// transmitter is always empty (THRE), so a pending THRE interrupt exists
    /// whenever IER_THRI is set; a pending RX interrupt exists when IER_RDI is
    /// set and there is buffered input.
    fn update_irq(&self) {
        let rx_int = self.ier & IER_RDI != 0 && !self.rx.is_empty();
        let tx_int = self.ier & IER_THRI != 0 && self.thre_pending;
        if rx_int || tx_int {
            let mut pic = self.pic.borrow_mut();
            pic.raise(self.irq);
            if self.debug {
                let (irr, imr, isr) = pic.debug_state();
                eprintln!(
                    "UART raise irq{} irr={irr:#04x} imr={imr:#04x} isr={isr:#04x}",
                    self.irq
                );
            }
        }
    }

    /// Log register traffic when `BEEMU_UARTDBG` is set — the fastest way to
    /// see whether a driver is actually driving the port (enabling interrupts,
    /// reading the identification register, writing bytes) or has given up.
    fn trace(&self, what: &str, v: u8) {
        if self.debug {
            eprintln!("UART {what}={v:#04x} ier={:#04x} rx={}", self.ier, self.rx.len());
        }
    }

    /// Current interrupt-identification value (RX has priority over THRE).
    /// Bits 7:6 advertise the FIFOs while they are enabled, which is how a
    /// driver identifies a 16550A; without them it treats the port as a
    /// FIFO-less 16450 and sends a single byte per interrupt.
    fn iir(&self) -> u8 {
        let id = if self.ier & IER_RDI != 0 && !self.rx.is_empty() {
            IIR_RDA
        } else if self.ier & IER_THRI != 0 && self.thre_pending {
            IIR_THRE
        } else {
            IIR_NONE
        };
        if self.fcr & FCR_ENABLE != 0 {
            id | IIR_FIFO_ENABLED
        } else {
            id
        }
    }
}

impl Pio for Uart16550 {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            RBR_THR if !self.dlab() => {
                // Consume one received byte; re-arm the RX interrupt if more
                // remain (the driver drains the FIFO one byte per interrupt).
                let b = self.rx.pop_front().unwrap_or(0);
                self.update_irq();
                b as u64
            }
            LSR => {
                let mut lsr = LSR_THRE | LSR_TEMT;
                if !self.rx.is_empty() {
                    lsr |= LSR_DR;
                }
                lsr as u64
            }
            LCR => self.lcr as u64,
            IER if !self.dlab() => self.ier as u64,
            // Reading IIR reports (and, for THRE, acknowledges) the highest
            // pending interrupt.
            IIR_FCR => {
                let v = self.iir();
                self.trace("read IIR", v);
                // Reporting the transmitter's interrupt is also acknowledging
                // it. Without this the driver is told the same thing every
                // time it asks and never leaves its handler.
                if v & 0x0F == IIR_THRE {
                    self.thre_pending = false;
                }
                v as u64
            }
            SCR => self.scr as u64,
            MCR => 0,
            MSR => 0x30, // DSR + CTS always asserted
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        match port {
            RBR_THR if !self.dlab() => {
                // Transmit: output the byte to host stdout. The transmitter is
                // immediately empty again, so if THRE interrupts are enabled,
                // re-raise IRQ 4 to pull the next byte from the driver.
                use std::io::Write;
                let _ = std::io::stdout().write_all(&[v]);
                let _ = std::io::stdout().flush();
                // The byte is gone, so the holding register is empty again and
                // the transmitter owes the driver one interrupt for it.
                self.thre_pending = true;
                self.update_irq();
            }
            LCR => self.lcr = v,
            IER if !self.dlab() => {
                let enabling_tx = v & IER_THRI != 0 && self.ier & IER_THRI == 0;
                self.ier = v;
                self.trace("write IER", v);
                // A driver that has just asked to hear about the transmitter
                // is owed one interrupt straight away: the holding register is
                // empty, and that is the condition it asked about.
                if enabling_tx {
                    self.thre_pending = true;
                }
                self.update_irq();
            }
            SCR => self.scr = v,
            IIR_FCR => {
                // FIFO control. We transmit instantly and queue received bytes
                // without limit, so enabling the FIFOs only has to be
                // remembered — it is what the identification register reports
                // back, and it lets the driver batch its writes.
                self.fcr = v;
                self.trace("write FCR", v);
            }
            MCR => self.trace("write MCR", v),
            _ => {}
        }
    }
}

impl Device for Uart16550 {
    fn name(&self) -> &str {
        "16550 UART (COM1)"
    }
    fn reset(&mut self) {
        self.lcr = 0;
        self.ier = 0;
        self.scr = 0;
        self.rx.clear();
        self.thre_pending = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::Pio;

    fn uart() -> (Uart16550, Rc<RefCell<Pic>>) {
        let pic = Rc::new(RefCell::new(Pic::new()));
        (Uart16550::com1(pic.clone()), pic)
    }

    #[test]
    fn transmit_outputs_byte() {
        let (mut uart, _pic) = uart();
        uart.pio_write(RBR_THR, 1, b'X' as u64);
        let lsr = uart.pio_read(LSR, 1);
        assert_eq!(lsr & LSR_THRE as u64, LSR_THRE as u64);
        assert_eq!(lsr & LSR_TEMT as u64, LSR_TEMT as u64);
    }

    /// Reading the interrupt identification register acknowledges the
    /// transmitter's interrupt. A driver services it, asks what is pending,
    /// and must be told "nothing" — otherwise it services the same interrupt
    /// again, and again: Windows read this register thirty million times and
    /// never left its handler.
    #[test]
    fn reading_the_interrupt_id_acknowledges_the_transmitter() {
        let (mut uart, _pic) = uart();
        uart.pio_write(IER, 1, IER_THRI as u64);
        assert_eq!(uart.pio_read(IIR_FCR, 1) as u8 & 0x0F, IIR_THRE, "owed one");
        assert_eq!(
            uart.pio_read(IIR_FCR, 1) as u8 & 0x0F,
            IIR_NONE,
            "and only one, until the transmitter is used again"
        );

        // Sending a byte empties the holding register, which owes another.
        uart.pio_write(RBR_THR, 1, b'x' as u64);
        assert_eq!(uart.pio_read(IIR_FCR, 1) as u8 & 0x0F, IIR_THRE);
        assert_eq!(uart.pio_read(IIR_FCR, 1) as u8 & 0x0F, IIR_NONE);
    }

    #[test]
    fn lcr_dlab_switches_registers() {
        let (mut uart, _pic) = uart();
        uart.pio_write(LCR, 1, 0x80);
        assert!(uart.dlab());
        uart.pio_write(RBR_THR, 1, 0x0C); // DLL, not transmit
        let lsr = uart.pio_read(LSR, 1);
        assert_eq!(lsr & LSR_THRE as u64, LSR_THRE as u64);
        uart.pio_write(LCR, 1, 0x03);
        assert!(!uart.dlab());
    }

    #[test]
    fn rx_reports_data_ready_and_reads_back() {
        let (mut uart, _pic) = uart();
        assert_eq!(uart.pio_read(LSR, 1) & LSR_DR as u64, 0);
        uart.push_rx(b'A');
        assert_eq!(uart.pio_read(LSR, 1) & LSR_DR as u64, LSR_DR as u64);
        assert_eq!(uart.pio_read(RBR_THR, 1), b'A' as u64);
        assert_eq!(uart.pio_read(LSR, 1) & LSR_DR as u64, 0); // consumed
    }

    fn irq4_pending(pic: &Rc<RefCell<Pic>>) -> bool {
        pic.borrow().irr & (1 << 4) != 0
    }

    #[test]
    fn enabling_thre_interrupt_raises_irq4() {
        let (mut uart, pic) = uart();
        assert!(!irq4_pending(&pic));
        uart.pio_write(IER, 1, IER_THRI as u64);
        assert!(irq4_pending(&pic), "THRE-interrupt enable must raise IRQ4");
        assert_eq!(uart.pio_read(IIR_FCR, 1) as u8, IIR_THRE);
    }

    #[test]
    fn rx_interrupt_raises_irq4_when_enabled() {
        let (mut uart, pic) = uart();
        uart.pio_write(IER, 1, IER_RDI as u64);
        assert!(!irq4_pending(&pic)); // no data yet
        uart.push_rx(b'z');
        assert!(irq4_pending(&pic), "RX data with RDI enabled must raise IRQ4");
        assert_eq!(uart.pio_read(IIR_FCR, 1) as u8, IIR_RDA);
    }

    #[test]
    fn scratch_roundtrip() {
        let (mut uart, _pic) = uart();
        uart.pio_write(SCR, 1, 0x42);
        assert_eq!(uart.pio_read(SCR, 1), 0x42);
    }
}
