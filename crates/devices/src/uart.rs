//! 16550 UART (COM1 serial port).
//!
//! Ports 0x3F8-0x3FF. The primary debug channel: writes to the transmit holding
//! register (port 0x3F8, DLAB=0) output bytes to host stdout. The line status
//! register always reports transmit-ready so the guest never blocks on output.
//!
//! Phase 1 implements: THR (transmit), RBR (receive — not yet wired to input),
//! LCR (line control, DLAB bit), LSR (line status), IER (interrupt enable,
//! stubbed), FCR/IIR (FIFO, stubbed), MCR/MSR (modem, stubbed), SCR (scratch).

use beemu_mem::Pio;
use crate::Device;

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

/// 16550 UART at a given base port (COM1 = 0x3F8).
pub struct Uart16550 {
    lcr: u8,
    ier: u8,
    scr: u8,
    /// Receive buffer (not wired to host input in Phase 1).
    rbr: u8,
    data_ready: bool,
}

impl Uart16550 {
    pub fn new(_base: u16) -> Self {
        Self {
            lcr: 0,
            ier: 0,
            scr: 0,
            rbr: 0,
            data_ready: false,
        }
    }

    /// COM1 at port 0x3F8.
    pub fn com1() -> Self {
        Self::new(0x3F8)
    }

    fn dlab(&self) -> bool {
        self.lcr & 0x80 != 0
    }
}

impl Pio for Uart16550 {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            RBR_THR if !self.dlab() => {
                if self.data_ready {
                    self.rbr as u64
                } else {
                    0
                }
            }
            LSR => {
                let mut lsr = LSR_THRE | LSR_TEMT;
                if self.data_ready {
                    lsr |= LSR_DR;
                }
                lsr as u64
            }
            LCR => self.lcr as u64,
            IER if !self.dlab() => self.ier as u64,
            SCR => self.scr as u64,
            IIR_FCR => 0x01, // No FIFO, no pending interrupt
            MCR => 0,
            MSR => 0x30, // DSR + CTS always asserted
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        match port {
            RBR_THR if !self.dlab() => {
                // Transmit: output the byte to host stdout.
                use std::io::Write;
                let _ = std::io::stdout().write_all(&[v]);
                let _ = std::io::stdout().flush();
            }
            LCR => {
                self.lcr = v;
            }
            IER if !self.dlab() => {
                self.ier = v;
            }
            SCR => {
                self.scr = v;
            }
            IIR_FCR => { /* FIFO control — accept and ignore */ }
            MCR => { /* Modem control — accept and ignore */ }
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
        self.data_ready = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::Pio;

    #[test]
    fn transmit_outputs_byte() {
        let mut uart = Uart16550::com1();
        // Writing to THR should not panic and should store the byte.
        // (Output goes to stdout; we verify LSR reflects transmit-ready.)
        uart.pio_write(RBR_THR, 1, b'X' as u64);
        let lsr = uart.pio_read(LSR, 1);
        assert_eq!(lsr & LSR_THRE as u64, LSR_THRE as u64);
        assert_eq!(lsr & LSR_TEMT as u64, LSR_TEMT as u64);
    }

    #[test]
    fn lcr_dlab_switches_registers() {
        let mut uart = Uart16550::com1();
        // Set DLAB=1
        uart.pio_write(LCR, 1, 0x80);
        assert!(uart.dlab());
        // Now writing to port 0 (RBR_THR) should NOT transmit (it's DLL).
        // Instead it sets the divisor latch low.
        uart.pio_write(RBR_THR, 1, 0x0C);
        // Read LSR — should still show transmit-ready.
        let lsr = uart.pio_read(LSR, 1);
        assert_eq!(lsr & LSR_THRE as u64, LSR_THRE as u64);
        // Clear DLAB
        uart.pio_write(LCR, 1, 0x03);
        assert!(!uart.dlab());
    }

    #[test]
    fn lsr_reports_data_ready() {
        let mut uart = Uart16550::com1();
        assert_eq!(uart.pio_read(LSR, 1) & LSR_DR as u64, 0);
        uart.data_ready = true;
        uart.rbr = b'A';
        assert_eq!(uart.pio_read(LSR, 1) & LSR_DR as u64, LSR_DR as u64);
        assert_eq!(uart.pio_read(RBR_THR, 1), b'A' as u64);
    }

    #[test]
    fn scratch_roundtrip() {
        let mut uart = Uart16550::com1();
        uart.pio_write(SCR, 1, 0x42);
        assert_eq!(uart.pio_read(SCR, 1), 0x42);
    }
}
