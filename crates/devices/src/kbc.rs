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
/// The auxiliary port's clock is held low: there is no second device.
///
/// This controller has no mouse on it — the machine's pointer is on USB —
/// and the configuration byte has to say so as plainly as the port test does.
/// A driver told the port is enabled addresses the mouse through it, waits
/// for the acknowledgement a mouse would send, and gets none; Linux gives up
/// after a moment and says so, and Windows keeps waiting, taking the keyboard
/// down with it because both live behind the same controller.
const CTR_AUX_DISABLED: u8 = 0x20;
/// Scan codes are translated to set 1 before the host sees them, which is
/// what every PC-compatible controller does by default and what the tables in
/// this file assume.
const CTR_TRANSLATE: u8 = 0x40;

/// 8042 PS/2 keyboard controller with an attached PS/2 keyboard.
pub struct Kbc8042 {
    /// Bytes readable at port 0x60: the controller's own replies, and the
    /// one keyboard byte that has been let into the output buffer. Keyboard
    /// bytes behind it wait in `held`, in the keyboard, as they do on a real
    /// one — see `refill`.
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
    /// Whether the keyboard is scanning at all (0xF4 on, 0xF5 off). A key
    /// pressed on a keyboard that is not scanning is not a key.
    scanning: bool,
    /// Whether the controller lets the keyboard send (0xAE open, 0xAD shut).
    /// Shut, the keyboard keeps what is typed and sends it later — a different
    /// thing from not scanning, and drivers rely on the difference.
    port_open: bool,
    /// Typed and not yet in the output buffer: waiting for the guest to read
    /// the byte before it, or for the port to be enabled again.
    held: VecDeque<u8>,
    /// Set while the last port write went to 0x64 (status bit 3).
    last_write_cmd: bool,
    /// Whether the guest has pulsed the reset line and expects the machine to
    /// restart.
    reset_requested: bool,
    /// The level IRQ 1 is being driven at: see `update_line`.
    line: bool,
    /// The byte at the front of `output` came from the keyboard, rather than
    /// being a reply to a command.
    key_in_buffer: bool,
}

impl Kbc8042 {
    pub fn new(pic: Rc<RefCell<Pic>>) -> Self {
        Self {
            output: VecDeque::new(),
            pic,
            // Keyboard interrupts on, translation to XT set 1 on — the state
            // firmware leaves behind, and what our scancodes assume.
            config: CTR_KBD_INT | CTR_TRANSLATE | CTR_AUX_DISABLED,
            pending_cmd: None,
            kbd_pending: None,
            output_port: 0x02, // A20 enabled
            scanning: true,
            port_open: true,
            held: VecDeque::new(),
            last_write_cmd: false,
            reset_requested: false,
            line: false,
            key_in_buffer: false,
        }
    }

    /// Whether the guest has pulsed the reset line, clearing the ask.
    pub fn take_reset(&mut self) -> bool {
        std::mem::take(&mut self.reset_requested)
    }

    /// Queue a byte for the guest to read at port 0x60 and raise IRQ 1 if the
    /// controller has keyboard interrupts enabled.
    fn reply(&mut self, byte: u8) {
        self.output.push_back(byte);
        self.update_line();
    }

    /// Drive IRQ 1 the way the controller's pin is driven: high while the
    /// output buffer is full and keyboard interrupts are on, low otherwise.
    /// Reading a byte with another behind it takes the line low and high
    /// again, which is the edge that byte is delivered on.
    ///
    /// A level that follows the buffer rather than a pulse per byte also
    /// covers the command byte being written with interrupts back on while a
    /// byte waits — which Windows does, many times a minute — where a pulse
    /// would already be over and the byte would sit there unannounced.
    fn update_line(&mut self) {
        let level = !self.output.is_empty() && self.config & CTR_KBD_INT != 0;
        if level != self.line {
            self.line = level;
            self.pic.borrow_mut().set_line(1, level);
        }
    }

    /// Push an XT Set 1 scancode byte from the host.
    ///
    /// A disabled port does not lose what was typed at it. The keyboard holds
    /// its own bytes until the controller will take them again, and a driver
    /// that disables the port to do something and re-enables it afterwards
    /// expects to find them waiting — which is exactly what Windows does,
    /// constantly, around its own housekeeping.
    ///
    /// Dropping them instead loses whichever half of a keystroke happened to
    /// land in the gap. A lost release is the worse half: the guest goes on
    /// believing shift is held, and everything typed afterwards is the wrong
    /// character.
    pub fn push_scancode(&mut self, sc: u8) {
        if !self.scanning {
            return;
        }
        self.held.push_back(sc);
        self.refill();
    }

    /// Let the keyboard's next byte into the output buffer, if the buffer is
    /// empty and the port is open, and interrupt for it.
    ///
    /// One byte at a time, with an edge for each, because that is what the
    /// hardware does and what drivers are written against. Queuing a whole
    /// keystroke into the buffer at once went wrong two ways under Windows:
    ///
    /// - The interrupt is an edge. Six bytes pushed in one instant are six
    ///   edges on a line whose interrupt is still pending from the first, and
    ///   they coalesce into one or two. Windows' handler takes one byte per
    ///   interrupt, so the rest sat in the buffer until some later key's
    ///   interrupt — a key typed and seen a key late, or a release not seen
    ///   at all.
    /// - Windows disables the port (0xAD) and then reads the command byte
    ///   (0x20) around its housekeeping, many times a minute. A reply queued
    ///   behind scancodes already in the buffer is read as a scancode, and
    ///   the scancode is taken for the command byte — and written back as
    ///   one, switching interrupts off.
    ///
    /// Together they were the keys lost during setup: the guest read every
    /// byte it was interrupted for, and was not interrupted for all of them.
    fn refill(&mut self) {
        if !self.output.is_empty() || !self.port_open {
            return;
        }
        if let Some(sc) = self.held.pop_front() {
            self.key_in_buffer = true;
            self.reply(sc);
        }
    }

    /// A reply from the controller itself, to a command written at 0x64. It
    /// is what the driver reads next even if a keystroke had already been let
    /// into the buffer: a real controller overwrites the buffer with it. The
    /// keystroke goes back to the keyboard rather than being lost, and comes
    /// after.
    fn controller_reply(&mut self, byte: u8) {
        if self.key_in_buffer {
            if let Some(sc) = self.output.pop_front() {
                self.held.push_front(sc);
            }
            self.key_in_buffer = false;
        }
        self.reply(byte);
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
            // Enable, disable and set-defaults all clear what the keyboard
            // was holding, as reset does: a driver that has just taken the
            // keyboard over is not asking for keys pressed before it did.
            // Kept, they were replayed into the next thing to read the
            // keyboard — keys sent at a boot prompt arrived in the installer
            // a minute later, as answers to questions not yet asked.
            0xF4 => {
                self.held.clear();
                self.scanning = true;
                self.reply(KBD_ACK);
            }
            0xF5 | 0xF6 => {
                self.held.clear();
                self.scanning = byte == 0xF6;
                self.reply(KBD_ACK);
            }
            0xFF => {
                // Reset: ACK, then report a passed self-test.
                self.held.clear();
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
                let b = self.output.pop_front().unwrap_or(0);
                self.key_in_buffer = false;
                if std::env::var_os("BEEMU_KBCTRACE").is_some() {
                    eprintln!(
                        "beemu: kbc read {b:#04x} ({} left, {} held)",
                        self.output.len(),
                        self.held.len()
                    );
                }
                self.taken();
                b as u64
            }
            KBC_STATUS_CMD => self.status() as u64,
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        match port {
            KBC_DATA => {
                self.last_write_cmd = false;
                if std::env::var_os("BEEMU_KBCTRACE").is_some() {
                    eprintln!(
                        "beemu: kbc data {v:#04x} (pending={:?})",
                        self.pending_cmd
                    );
                }
                // A byte here is the parameter of a pending controller command,
                // otherwise a command for the keyboard device.
                match self.pending_cmd.take() {
                    Some(0x60) => {
                        self.config = v;
                        self.update_line();
                    }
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
                if std::env::var_os("BEEMU_KBCTRACE").is_some() {
                    // What the guest asked the controller to do. A driver
                    // stalled here is waiting on one particular command, and
                    // which one is not visible any other way.
                    eprintln!(
                        "beemu: kbc command {v:#04x} scanning={} queued={}",
                        self.scanning,
                        self.output.len()
                    );
                }
                match v {
                    // Read/write the controller command byte.
                    // A controller's own replies are not keyboard data: they
                    // take the buffer even when a keystroke is in it, which is
                    // what a driver that has disabled the port and drained it
                    // is entitled to assume. Put behind a scancode, the reply
                    // to 0x20 was read as the scancode's value.
                    0x20 => {
                        let c = self.config;
                        self.controller_reply(c);
                    }
                    0x60 | 0xD1 | 0xD2 | 0xD3 | 0xD4 => self.pending_cmd = Some(v),
                    // Controller self-test.
                    0xAA => self.controller_reply(0x55),
                    // Test the keyboard port: 0x00 means no error.
                    0xAB => self.controller_reply(0x00),
                    // Test the auxiliary port. We have no mouse, so report a
                    // failure — that tells Linux there is no second port
                    // instead of leaving it waiting for one to answer.
                    0xA9 => self.controller_reply(0xFF),
                    // Read the output port (A20 state and reset line).
                    0xD0 => {
                        let p = self.output_port;
                        self.controller_reply(p);
                    }
                    // Enable/disable the keyboard port. Re-enabling hands over
                    // whatever was typed while it was shut.
                    0xAE => {
                        self.port_open = true;
                        self.refill();
                    }
                    0xAD => self.port_open = false,
                    // Enable/disable the (absent) auxiliary port.
                    0xA7 | 0xA8 => {}
                    // Pulse the output port. Bit zero of it is the processor's
                    // reset line, so a pulse that drives it low restarts the
                    // machine — the oldest way to reboot a PC, and still the
                    // fallback when the chipset's own reset register does not
                    // answer. A controller that quietly ignores it leaves an
                    // operating system that has asked to restart sitting at a
                    // halt instead.
                    0xF0..=0xFF => {
                        if v & 1 == 0 {
                            self.reset_requested = true;
                        }
                    }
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
        self.config = CTR_KBD_INT | CTR_TRANSLATE | CTR_AUX_DISABLED;
        self.pending_cmd = None;
        self.kbd_pending = None;
        self.scanning = true;
        self.port_open = true;
        self.held.clear();
        self.last_write_cmd = false;
        self.key_in_buffer = false;
        self.update_line();
    }
}

/// Pop and return the next scancode, or None if the buffer is empty. This is
/// also what `pio_read(0)` does; the method exists for direct testing.
impl Kbc8042 {
    pub fn pop_scancode(&mut self) -> Option<u8> {
        let b = self.output.pop_front();
        self.key_in_buffer = false;
        self.taken();
        b
    }

    /// The guest has read the buffer. The line drops, and whatever is next —
    /// a further byte of a reply, or the keyboard's next key — raises it
    /// again, so every byte arrives on its own edge.
    ///
    /// Dropping it unconditionally matters for replies: identify answers
    /// ACK, 0xAB, 0x83 in one go, and with the line merely following the
    /// buffer it stayed high from the ACK on. Linux took the ACK and waited
    /// for an ID that never interrupted it, and the keyboard was not bound.
    fn taken(&mut self) {
        if self.line {
            self.line = false;
            self.pic.borrow_mut().set_line(1, false);
        }
        self.update_line();
        self.refill();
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

    /// A key typed while the port is disabled is not lost — it waits.
    ///
    /// A driver disables the port around its own housekeeping and expects to
    /// find anything typed meanwhile still there. Dropping it loses whichever
    /// half of a keystroke fell in the gap, and a lost *release* is the worse
    /// half: the guest goes on believing the key is held down.
    #[test]
    fn keys_typed_while_disabled_arrive_when_it_is_enabled() {
        let (mut kbc, _pic) = make_kbc();
        kbc.pio_write(KBC_STATUS_CMD, 1, 0xAD); // disable the port
        kbc.push_scancode(0x2A); // shift down
        kbc.push_scancode(0x1E); // a
        kbc.push_scancode(0xAA); // shift up
        assert_eq!(kbc.pop_scancode(), None, "nothing while it is shut");

        kbc.pio_write(KBC_STATUS_CMD, 1, 0xAE); // enable it again
        assert_eq!(kbc.pop_scancode(), Some(0x2A));
        assert_eq!(kbc.pop_scancode(), Some(0x1E));
        assert_eq!(kbc.pop_scancode(), Some(0xAA), "the release too");
        assert_eq!(kbc.pop_scancode(), None);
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

    /// The edges IRQ 1 is driven with, as an edge-triggered interrupt
    /// controller would count them: a rising edge each.
    fn edges() -> (Kbc8042, Rc<RefCell<Vec<bool>>>) {
        let pic = Rc::new(RefCell::new(Pic::new()));
        let seen = Rc::new(RefCell::new(Vec::new()));
        let s = seen.clone();
        pic.borrow_mut()
            .set_line_sink(Box::new(move |irq, level| {
                if irq == 1 {
                    s.borrow_mut().push(level);
                }
            }));
        (Kbc8042::new(pic), seen)
    }

    fn rising(seen: &Rc<RefCell<Vec<bool>>>) -> usize {
        let s = seen.borrow();
        s.iter().filter(|&&l| l).count()
    }

    /// One edge per byte, each after the guest has read the one before. A
    /// whole keystroke put into the buffer at once was one or two edges on a
    /// line whose interrupt was still pending, and Windows, which takes one
    /// byte an interrupt, saw the rest a key late or never.
    #[test]
    fn each_byte_gets_its_own_edge_once_the_last_is_read() {
        let (mut kbc, seen) = edges();
        for sc in [0x2A, 0x1E, 0x9E, 0xAA] {
            kbc.push_scancode(sc);
        }
        assert_eq!(rising(&seen), 1, "one byte in the buffer, one edge");
        let mut got = Vec::new();
        for n in 1..=4 {
            assert_eq!(rising(&seen), n);
            assert_ne!(kbc.pio_read(KBC_STATUS_CMD, 1) as u8 & STS_OBF, 0);
            got.push(kbc.pio_read(KBC_DATA, 1) as u8);
        }
        assert_eq!(got, [0x2A, 0x1E, 0x9E, 0xAA]);
        assert_eq!(kbc.pio_read(KBC_STATUS_CMD, 1) as u8 & STS_OBF, 0);
        assert_eq!(rising(&seen), 4, "and none for an empty buffer");
    }

    /// Windows writes the command byte with keyboard interrupts off and then
    /// on again around its housekeeping. A key arriving in between must be
    /// announced when they come back on, not left in the buffer silently.
    #[test]
    fn a_key_typed_with_interrupts_off_is_announced_when_they_return() {
        let (mut kbc, seen) = edges();
        kbc.pio_write(KBC_STATUS_CMD, 1, 0x60);
        kbc.pio_write(KBC_DATA, 1, 0x60); // interrupts off
        kbc.push_scancode(0x1C);
        assert_eq!(rising(&seen), 0);
        kbc.pio_write(KBC_STATUS_CMD, 1, 0x60);
        kbc.pio_write(KBC_DATA, 1, 0x61); // and on
        assert_eq!(rising(&seen), 1);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x1C);
    }

    /// The reply to reading the command byte is the next thing read, even
    /// with a keystroke already in the buffer. Behind it, Windows read the
    /// scancode as its command byte and wrote it back as one.
    #[test]
    fn a_controller_reply_is_read_before_a_waiting_key() {
        let (mut kbc, _pic) = make_kbc();
        kbc.push_scancode(0x1C);
        kbc.push_scancode(0x9C);
        kbc.pio_write(KBC_STATUS_CMD, 1, 0xAD);
        kbc.pio_write(KBC_STATUS_CMD, 1, 0x20);
        assert_eq!(kbc.pio_read(KBC_DATA, 1) as u8, kbc.config);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0, "nothing while it is shut");
        kbc.pio_write(KBC_STATUS_CMD, 1, 0xAE);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x1C, "the key is not lost");
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x9C);
    }

    /// A driver that resets the keyboard does not get keys pressed before it
    /// did, and a keyboard told to stop scanning does not see keys at all —
    /// unlike a port the controller has merely shut, above, where the
    /// keyboard keeps them.
    #[test]
    fn reset_and_disable_forget_what_was_typed() {
        let (mut kbc, _pic) = make_kbc();
        kbc.pio_write(KBC_STATUS_CMD, 1, 0xAD);
        kbc.push_scancode(0x1C);
        kbc.push_scancode(0x9C);
        kbc.pio_write(KBC_DATA, 1, 0xFF);
        kbc.pio_write(KBC_STATUS_CMD, 1, 0xAE);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_ACK as u64);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_SELFTEST_OK as u64);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0, "the Enter is gone");

        kbc.pio_write(KBC_DATA, 1, 0xF5);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_ACK as u64);
        kbc.push_scancode(0x1E);
        kbc.pio_write(KBC_DATA, 1, 0xF4);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_ACK as u64);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0, "not scanning, not typed");
        kbc.push_scancode(0x1E);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x1E);
    }

    /// Each byte of a several-byte reply interrupts on its own.
    #[test]
    fn each_byte_of_a_reply_gets_its_own_edge() {
        let (mut kbc, seen) = edges();
        kbc.pio_write(KBC_DATA, 1, 0xF2); // identify: ACK, 0xAB, 0x83
        for n in 1..=3 {
            assert_eq!(rising(&seen), n);
            kbc.pio_read(KBC_DATA, 1);
        }
        assert_eq!(rising(&seen), 3);
    }

    /// A keyboard command's acknowledgement is not stuck behind typing that
    /// has not reached the buffer yet.
    #[test]
    fn a_keyboard_ack_comes_before_held_keys() {
        let (mut kbc, _pic) = make_kbc();
        kbc.push_scancode(0x1C);
        kbc.push_scancode(0x9C);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x1C);
        // 0x9C is in the buffer now; the LED command's ACK follows it.
        kbc.pio_write(KBC_DATA, 1, 0xED);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), 0x9C);
        assert_eq!(kbc.pio_read(KBC_DATA, 1), KBD_ACK as u64);
    }
}
