//! 8042 PS/2 Keyboard Controller (KBC).
//!
//! Ports 0x60 (data) and 0x64 (status/command). Host keyboard events are
//! translated to XT Set 1 scancodes and pushed to the output buffer; the guest
//! reads port 0x60 to retrieve them. When a scancode is available, IRQ 1 is
//! raised on the PIC.
//!
//! Status register (port 0x64 read):
//! - bit 0: OBF — output buffer full (scancode available to read from 0x60)
//! - bit 1: IBF — input buffer full (write to 0x60/0x64 pending)
//!
//! Phase 1 implements: scancode queue, OBF status, IRQ 1 raising, and basic
//! command stubs (self-test, read config). The controller acknowledges
//! commands by echoing status bytes into the output buffer.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use beemu_mem::Pio;
use crate::Device;

use crate::Pic;

/// KBC register ports (offsets from base 0x60).
pub const KBC_DATA: u16 = 0;
pub const KBC_STATUS_CMD: u16 = 4;

/// Status register bits.
pub const STS_OBF: u8 = 0x01; // Output Buffer Full
const _STS_IBF: u8 = 0x02; // Input Buffer Full (always 0 in Phase 1)

/// 8042 PS/2 keyboard controller.
pub struct Kbc8042 {
    /// Scancode output buffer (queue, so no keystrokes are lost).
    output: VecDeque<u8>,
    /// Shared PIC reference for raising IRQ 1.
    pic: Rc<RefCell<Pic>>,
    /// Configuration byte (controller command 0x20 / 0x60).
    config: u8,
}

impl Kbc8042 {
    pub fn new(pic: Rc<RefCell<Pic>>) -> Self {
        Self {
            output: VecDeque::new(),
            pic,
            config: 0x01, // Interrupts enabled on keyboard
        }
    }

    /// Push a XT Set 1 scancode byte from the host. Raises IRQ 1 if the
    /// output buffer was empty before the push.
    pub fn push_scancode(&mut self, sc: u8) {
        let was_empty = self.output.is_empty();
        self.output.push_back(sc);
        if was_empty && self.config & 0x01 != 0 {
            self.pic.borrow_mut().raise(1);
        }
    }

    fn obf(&self) -> bool {
        !self.output.is_empty()
    }

    fn status(&self) -> u8 {
        let mut s = 0u8;
        if self.obf() {
            s |= STS_OBF;
        }
        s
    }
}

impl Pio for Kbc8042 {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            KBC_DATA => {
                // Data port: pop and return the next scancode.
                self.output.pop_front().unwrap_or(0) as u64
            }
            KBC_STATUS_CMD => self.status() as u64,
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        match port {
            KBC_DATA => {
                // Data port write: usually a command to the keyboard (e.g., LED
                // control). Accept and ignore in Phase 1.
            }
            KBC_STATUS_CMD => {
                // Command port write.
                match v {
                    0x20 => {
                        // Read controller config → push to output buffer.
                        self.output.push_back(self.config);
                    }
                    0x60 => {
                        // Write controller config (next byte from port 0x60).
                        // Phase 1: accept and ignore the subsequent write.
                    }
                    0xAA => {
                        // Self-test → push 0x55 (success).
                        self.output.push_back(0x55);
                    }
                    0xAB => {
                        // Test keyboard interface → push 0x00 (no error).
                        self.output.push_back(0x00);
                    }
                    0xAE => {
                        // Enable keyboard — accept and ignore.
                    }
                    0xAD => {
                        // Disable keyboard — accept and ignore.
                    }
                    0xD1 => {
                        // Write output port — next byte from 0x60. Accept and ignore.
                    }
                    _ => { /* Unknown command — ignore */ }
                }
            }
            _ => {}
        }
    }
}

impl Device for Kbc8042 {
    fn name(&self) -> &str {
        "8042 PS/2 KBC"
    }
    fn reset(&mut self) {
        self.output.clear();
        self.config = 0x01;
    }
}

/// Pop and return the next scancode, or None if the buffer is empty. This is
/// also what `pio_read(0)` does; the method exists for direct testing.
impl Kbc8042 {
    pub fn pop_scancode(&mut self) -> Option<u8> {
        self.output.pop_front()
    }

    /// Check if a scancode is available without removing it.
    pub fn has_scancode(&self) -> bool {
        !self.output.is_empty()
    }

    /// Peek at the front scancode without removing it.
    pub fn peek_scancode(&self) -> Option<u8> {
        self.output.front().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_kbc() -> (Kbc8042, Rc<RefCell<Pic>>) {
        let pic = Rc::new(RefCell::new(Pic::new()));
        let kbc = Kbc8042::new(pic.clone());
        (kbc, pic)
    }

    #[test]
    fn push_scancode_raises_irq1() {
        let (mut kbc, pic) = make_kbc();
        kbc.push_scancode(0x1E); // 'A' make
        assert_eq!(pic.borrow().irr & (1 << 1), 1 << 1); // IRQ 1 pending
    }

    #[test]
    fn pop_scancode_returns_fifo() {
        let (mut kbc, _pic) = make_kbc();
        kbc.push_scancode(0x1E);
        kbc.push_scancode(0x9E); // 'A' break
        assert_eq!(kbc.pop_scancode(), Some(0x1E));
        assert_eq!(kbc.pop_scancode(), Some(0x9E));
        assert_eq!(kbc.pop_scancode(), None);
    }

    #[test]
    fn status_reflects_obf() {
        let (mut kbc, _pic) = make_kbc();
        assert_eq!(kbc.pio_read(KBC_STATUS_CMD, 1) & STS_OBF as u64, 0);
        kbc.push_scancode(0x1E);
        assert_eq!(kbc.pio_read(KBC_STATUS_CMD, 1) & STS_OBF as u64, STS_OBF as u64);
        // Reading data port pops the scancode, clearing OBF.
        let _ = kbc.pio_read(KBC_DATA, 1);
        assert_eq!(kbc.pio_read(KBC_STATUS_CMD, 1) & STS_OBF as u64, 0);
    }

    #[test]
    fn pio_read_pops_scancode() {
        let (mut kbc, _pic) = make_kbc();
        kbc.push_scancode(0x1E);
        kbc.push_scancode(0x9E);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x1E);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x9E);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0);
    }

    #[test]
    fn empty_read_returns_zero() {
        let (mut kbc, _pic) = make_kbc();
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0);
    }

    #[test]
    fn self_test_pushes_55() {
        let (mut kbc, _pic) = make_kbc();
        kbc.pio_write(KBC_STATUS_CMD, 1, 0xAA);
        assert_eq!(kbc.pop_scancode(), Some(0x55));
    }

    #[test]
    fn read_config_pushes_config() {
        let (mut kbc, _pic) = make_kbc();
        kbc.config = 0x42;
        kbc.pio_write(KBC_STATUS_CMD, 1, 0x20);
        assert_eq!(kbc.pop_scancode(), Some(0x42));
    }

    #[test]
    fn no_irq_when_buffer_nonempty() {
        let (mut kbc, pic) = make_kbc();
        kbc.push_scancode(0x1E);
        // Reset IRR
        pic.borrow_mut().irr = 0;
        // Push another scancode — IRQ should NOT be raised again (buffer was not empty).
        kbc.push_scancode(0x9E);
        assert_eq!(pic.borrow().irr & (1 << 1), 0);
    }
}
