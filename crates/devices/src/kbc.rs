//! 8042 PS/2 Keyboard Controller (KBC).
//!
//! Ports 0x60 (data) and 0x64 (status/command). Host keyboard events are
//! translated to XT Set 1 scancodes and pushed to the output buffer; the guest
//! reads port 0x60 to retrieve them. When a scancode is available, IRQ 1 is
//! raised on the PIC.
//!
//! Status register (port 0x64 read):
//! - bit 0: OBF — output buffer full (a byte is available to read from 0x60)
//! - bit 1: IBF — input buffer full (write to 0x60/0x64 pending)
//! - bit 2: SYS — set once the controller has completed its self-test
//! - bit 3: A2  — the last write went to the command port (0x64), not 0x60
//!
//! Two devices answer here and both must behave, or Linux's `i8042` driver
//! fails to probe and the machine has no keyboard at all:
//!
//! * the **controller**, which handles commands written to port 0x64 (self
//!   test, read/write the controller command byte, port tests, output port);
//! * the **keyboard**, which handles commands written to port 0x60 and
//!   answers every one of them with an ACK (0xFA). A controller that quietly
//!   swallows keyboard commands looks like a dead device: the driver waits
//!   for the ACK, times out, and gives up with -EIO.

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
const _STS_IBF: u8 = 0x02; // Input Buffer Full (we consume writes immediately)
const STS_SYS: u8 = 0x04; // System flag: self-test completed
const STS_CMD: u8 = 0x08; // Last write was to the command port (0x64)
/// Keyboard is not inhibited. Reporting this clear makes Linux announce
/// "Warning: Keylock active" and treat the keyboard as locked out.
const STS_UNLOCKED: u8 = 0x10;

/// Keyboard replies.
const KBD_ACK: u8 = 0xFA;
const KBD_RESEND: u8 = 0xFE;
const KBD_SELFTEST_OK: u8 = 0xAA;

/// Controller command byte (CTR) bits.
const CTR_KBD_INT: u8 = 0x01; // Raise IRQ 1 when the output buffer fills

/// 8042 PS/2 keyboard controller with an attached PS/2 keyboard.
pub struct Kbc8042 {
    /// Bytes readable at port 0x60 (scancodes and command replies).
    output: VecDeque<u8>,
    /// Shared PIC reference for raising IRQ 1.
    pic: Rc<RefCell<Pic>>,
    /// Controller command byte (read with 0x20, written with 0x60).
    config: u8,
    /// Controller command awaiting its parameter byte on port 0x60.
    pending_cmd: Option<u8>,
    /// Keyboard command awaiting its parameter byte on port 0x60.
    kbd_pending: Option<u8>,
    /// Output port latch (0xD0 reads it, 0xD1 writes it). Bit 1 is the A20
    /// gate and bit 0 is the CPU reset line.
    output_port: u8,
    /// Whether the keyboard is currently sending scancodes (0xF4/0xF5).
    scanning: bool,
    /// Set while the last port write went to 0x64 (status bit 3).
    last_write_cmd: bool,
}

impl Kbc8042 {
    pub fn new(pic: Rc<RefCell<Pic>>) -> Self {
        Self {
            output: VecDeque::new(),
            pic,
            // Keyboard interrupts on, translation to XT set 1 on — the state
            // firmware leaves behind, and what our scancodes assume.
            config: CTR_KBD_INT | 0x40,
            pending_cmd: None,
            kbd_pending: None,
            output_port: 0x02, // A20 enabled
            scanning: true,
            last_write_cmd: false,
        }
    }

    /// Queue a byte for the guest to read at port 0x60 and raise IRQ 1 if the
    /// controller has keyboard interrupts enabled.
    fn reply(&mut self, byte: u8) {
        self.output.push_back(byte);
        if self.config & CTR_KBD_INT != 0 {
            self.pic.borrow_mut().raise(1);
        }
    }

    /// Push an XT Set 1 scancode byte from the host.
    pub fn push_scancode(&mut self, sc: u8) {
        if self.scanning {
            self.reply(sc);
        }
    }

    /// Handle a byte written to port 0x60 that is destined for the keyboard
    /// itself. Every command is acknowledged; a driver that gets no ACK
    /// concludes the keyboard is missing.
    fn keyboard_command(&mut self, byte: u8) {
        if let Some(cmd) = self.kbd_pending.take() {
            self.reply(KBD_ACK);
            // 0xF0 with parameter 0 asks which scancode set is active.
            if cmd == 0xF0 && byte == 0 {
                self.reply(0x02); // set 2 (the controller translates to set 1)
            }
            return;
        }
        match byte {
            // Commands that take a parameter byte next.
            0xED | 0xF0 | 0xF3 => {
                self.kbd_pending = Some(byte);
                self.reply(KBD_ACK);
            }
            0xEE => self.reply(0xEE), // echo
            0xF2 => {
                // Identify: ACK then the two-byte MF2 keyboard ID.
                self.reply(KBD_ACK);
                self.reply(0xAB);
                self.reply(0x83);
            }
            0xF4 => {
                self.scanning = true;
                self.reply(KBD_ACK);
            }
            0xF5 | 0xF6 => {
                self.scanning = byte == 0xF6;
                self.reply(KBD_ACK);
            }
            0xFF => {
                // Reset: ACK, then report a passed self-test.
                self.scanning = true;
                self.reply(KBD_ACK);
                self.reply(KBD_SELFTEST_OK);
            }
            _ => self.reply(KBD_RESEND),
        }
    }

    fn obf(&self) -> bool {
        !self.output.is_empty()
    }

    fn status(&self) -> u8 {
        let mut s = STS_SYS | STS_UNLOCKED;
        if self.obf() {
            s |= STS_OBF;
        }
        if self.last_write_cmd {
            s |= STS_CMD;
        }
        s
    }
}

impl Pio for Kbc8042 {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            KBC_DATA => {
                // Data port: pop and return the next byte.
                self.output.pop_front().unwrap_or(0) as u64
            }
            KBC_STATUS_CMD => {
                // The interrupt line follows the output-buffer-full status, so
                // anything still queued keeps IRQ 1 asserted rather than being
                // stranded behind the byte that was just read.
                if self.obf() && self.config & CTR_KBD_INT != 0 {
                    self.pic.borrow_mut().raise(1);
                }
                self.status() as u64
            }
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        match port {
            KBC_DATA => {
                self.last_write_cmd = false;
                // A byte here is the parameter of a pending controller command,
                // otherwise a command for the keyboard device.
                match self.pending_cmd.take() {
                    Some(0x60) => self.config = v,
                    Some(0xD1) => self.output_port = v,
                    // 0xD2 injects a byte as though the keyboard sent it;
                    // 0xD4 addresses the (absent) auxiliary device, so its
                    // byte is discarded and left unanswered.
                    Some(0xD2) => self.reply(v),
                    Some(0xD4) => {}
                    Some(_) => {}
                    None => self.keyboard_command(v),
                }
            }
            KBC_STATUS_CMD => {
                self.last_write_cmd = true;
                match v {
                    // Read/write the controller command byte.
                    0x20 => {
                        let c = self.config;
                        self.output.push_back(c);
                    }
                    0x60 | 0xD1 | 0xD2 | 0xD3 | 0xD4 => self.pending_cmd = Some(v),
                    // Controller self-test.
                    0xAA => {
                        self.output.push_back(0x55);
                    }
                    // Test the keyboard port: 0x00 means no error.
                    0xAB => {
                        self.output.push_back(0x00);
                    }
                    // Test the auxiliary port. We have no mouse, so report a
                    // failure — that tells Linux there is no second port
                    // instead of leaving it waiting for one to answer.
                    0xA9 => {
                        self.output.push_back(0xFF);
                    }
                    // Read the output port (A20 state and reset line).
                    0xD0 => {
                        let p = self.output_port;
                        self.output.push_back(p);
                    }
                    // Enable/disable the keyboard port.
                    0xAE => self.scanning = true,
                    0xAD => self.scanning = false,
                    // Enable/disable the (absent) auxiliary port.
                    0xA7 | 0xA8 => {}
                    // Pulse the output port; bit 0 low resets the CPU.
                    0xF0..=0xFF => {}
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

/// The controller's status/command port (0x64) as its own PIO region.
///
/// The PIO bus addresses a device by the offset of the port within its
/// region, and the 8042's two ports are not adjacent: 0x61-0x63 belong to
/// other hardware, so the controller cannot claim one region spanning
/// 0x60-0x64. Registering 0x64 separately would otherwise deliver it as
/// offset 0 — indistinguishable from the data port, which turns every
/// controller command into a byte for the keyboard and every status read into
/// a dequeue. This adapter forwards it at the offset the controller expects.
pub struct KbcCommandPort {
    kbc: Rc<RefCell<Kbc8042>>,
}

impl KbcCommandPort {
    pub fn new(kbc: Rc<RefCell<Kbc8042>>) -> Self {
        Self { kbc }
    }
}

impl Pio for KbcCommandPort {
    fn pio_read(&mut self, _port: u16, len: u8) -> u64 {
        self.kbc.borrow_mut().pio_read(KBC_STATUS_CMD, len)
    }
    fn pio_write(&mut self, _port: u16, len: u8, val: u64) {
        self.kbc.borrow_mut().pio_write(KBC_STATUS_CMD, len, val);
    }
}

impl Device for KbcCommandPort {
    fn name(&self) -> &str {
        "8042 command port"
    }
    fn reset(&mut self) {}
}

impl Device for Kbc8042 {
    fn name(&self) -> &str {
        "8042 PS/2 KBC"
    }
    fn reset(&mut self) {
        self.output.clear();
        self.config = CTR_KBD_INT | 0x40;
        self.pending_cmd = None;
        self.kbd_pending = None;
        self.scanning = true;
        self.last_write_cmd = false;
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
    fn controller_command_byte_round_trips() {
        // Linux writes the controller command byte and reads it back; if the
        // write is ignored the values disagree and the driver bails out.
        let (mut kbc, _pic) = make_kbc();
        kbc.pio_write(KBC_STATUS_CMD, 1, 0x60); // write CTR
        kbc.pio_write(KBC_DATA, 1, 0x45);
        kbc.pio_write(KBC_STATUS_CMD, 1, 0x20); // read CTR
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x45);
    }

    #[test]
    fn keyboard_reset_acks_and_reports_self_test() {
        // A keyboard command must be answered: ACK, then the self-test result.
        let (mut kbc, _pic) = make_kbc();
        kbc.pio_write(KBC_DATA, 1, 0xFF);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_ACK as u64);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_SELFTEST_OK as u64);
    }

    #[test]
    fn keyboard_identify_returns_mf2_id() {
        let (mut kbc, _pic) = make_kbc();
        kbc.pio_write(KBC_DATA, 1, 0xF2);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_ACK as u64);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0xAB);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x83);
    }

    #[test]
    fn set_leds_consumes_its_parameter() {
        // 0xED takes a parameter; both bytes are ACKed and the parameter must
        // not be mistaken for a new command.
        let (mut kbc, _pic) = make_kbc();
        kbc.pio_write(KBC_DATA, 1, 0xED);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_ACK as u64);
        kbc.pio_write(KBC_DATA, 1, 0x02); // parameter: LED bitmap
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_ACK as u64);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0, "no extra reply");
    }

    #[test]
    fn status_reports_system_flag() {
        // Linux treats a clear system flag as "controller still in self-test".
        let (mut kbc, _pic) = make_kbc();
        assert_ne!(kbc.pio_read(KBC_STATUS_CMD, 1) & STS_SYS as u64, 0);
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
    fn every_queued_byte_raises_irq1() {
        // The driver takes one byte per interrupt, so each byte that lands in
        // the output buffer needs its own. Signalling only the empty →
        // non-empty transition strands every keystroke that arrives while the
        // guest has not yet drained the buffer.
        let (mut kbc, pic) = make_kbc();
        kbc.push_scancode(0x1E);
        pic.borrow_mut().irr = 0;
        kbc.push_scancode(0x9E);
        assert_ne!(pic.borrow().irr & (1 << 1), 0);
    }

    #[test]
    fn irq1_reasserts_while_data_remains() {
        // Reading one byte with more still queued must leave the interrupt
        // asserted — on real hardware the line follows the output-buffer-full
        // status rather than pulsing once.
        let (mut kbc, pic) = make_kbc();
        kbc.push_scancode(0x1E);
        kbc.push_scancode(0x9E);
        let _ = kbc.pio_read(KBC_DATA, 1);
        pic.borrow_mut().irr = 0;
        let _ = kbc.pio_read(KBC_STATUS_CMD, 1);
        assert_ne!(
            pic.borrow().irr & (1 << 1),
            0,
            "a byte is still pending, so IRQ 1 must still be asserted"
        );
    }
}
