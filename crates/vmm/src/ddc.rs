//! A monitor's side of the display data channel: the little memory chip in
//! every monitor that says what the monitor is, as it answers on two wires.
//!
//! A graphics card finds out what is plugged into one of its ports by
//! reading that chip over I2C, and a card's driver commonly does the I2C
//! itself, a bit at a time: it sets the clock and data lines through a
//! register and reads their levels back. A passed-through card whose ports
//! have nothing on them — or nothing that works — never gets an answer, and
//! its driver brings up no display. This is the answer: given what the
//! driver does to the two lines, it says what a monitor would do to them.
//!
//! Two devices answer, as on a monitor with a modern HDMI input: the EDID at
//! address 0x50, with its segment pointer at 0x30 for blocks past the
//! second, and at 0x54 the status and control registers a source uses above
//! 340 MHz, where it must switch scrambling on and wants to see it taken.

/// The wires, and the chip listening on them.
pub struct Ddc {
    edid: Vec<u8>,
    /// The lines as the source last drove them (released is high).
    scl: bool,
    sda_source: bool,
    /// The data line as this end drives it: low to acknowledge or to send a
    /// zero, released otherwise.
    sda_sink: bool,
    /// Between a start and a stop.
    busy: bool,
    /// Bits of the byte in progress, and how many of them there are.
    shift: u8,
    bits: u8,
    step: Step,
    /// Which device was addressed, whether to be read from, and where its
    /// pointer is.
    device: u8,
    reading: bool,
    edid_at: usize,
    segment: u8,
    scdc_at: u8,
    scdc: [u8; 256],
    /// The first byte written after an address is where to read from.
    first_written: bool,
    /// The byte being sent to the source.
    sending: u8,
    /// How many bytes the source has read, for whoever is watching.
    pub bytes_read: u64,
    /// Every address the source has called, with how often it was answered
    /// and how often not: `[address] = (answered, unanswered)`. A source
    /// that keeps calling an address nothing answers at is waiting for a
    /// part of a monitor this is not being.
    pub called: [(u32, u32); 128],
    /// What the source last wrote to the status and control registers, by
    /// register, in the order written: a short history for the curious.
    pub scdc_writes: Vec<(u8, u8)>,
}

/// What the next byte on the wire is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Step {
    /// Nothing addressed to this end.
    Idle,
    /// The address and direction, from the source.
    Address,
    /// A byte from the source to the device addressed.
    Receiving,
    /// A byte from the device to the source.
    Sending,
    /// The source's acknowledgement of a byte sent to it.
    SourceAck,
}

const EDID: u8 = 0x50;
const SEGMENT: u8 = 0x30;
const SCDC: u8 = 0x54;

impl Ddc {
    /// A monitor with this EDID: whole 128-byte blocks.
    pub fn new(edid: Vec<u8>) -> Self {
        let mut scdc = [0u8; 256];
        scdc[0x01] = 1; // sink version
        // Clock detected and all three channels locked: this sink never
        // loses a signal it was never sent.
        scdc[0x40] = 0x0F;
        Self {
            edid,
            scl: true,
            sda_source: true,
            sda_sink: true,
            busy: false,
            shift: 0,
            bits: 0,
            step: Step::Idle,
            device: 0,
            reading: false,
            edid_at: 0,
            segment: 0,
            scdc_at: 0,
            scdc,
            first_written: false,
            sending: 0xFF,
            bytes_read: 0,
            called: [(0, 0); 128],
            scdc_writes: Vec::new(),
        }
    }

    /// The data line's level: either end can hold it low.
    pub fn sda(&self) -> bool {
        self.sda_source && self.sda_sink
    }

    /// The clock line's level. Only the source drives it: this end never
    /// holds a clock to make the source wait.
    pub fn scl(&self) -> bool {
        self.scl
    }

    /// The source has set the lines: clock, and its side of the data line
    /// (true is released, which reads high unless this end holds it low).
    pub fn drive(&mut self, scl: bool, sda: bool) {
        let (was_scl, was_sda) = (self.scl, self.sda_source);
        self.scl = scl;
        self.sda_source = sda;
        if was_scl && scl && was_sda != sda {
            // The data line moving while the clock is high is not data: a
            // fall is a start, a rise a stop.
            if sda {
                self.busy = false;
                self.step = Step::Idle;
                // The segment is chosen afresh for each exchange.
                self.segment = 0;
            } else {
                self.busy = true;
                self.step = Step::Address;
                self.bits = 0;
                self.shift = 0;
            }
            self.sda_sink = true;
        } else if !was_scl && scl {
            self.clock_rose();
        } else if was_scl && !scl {
            self.clock_fell();
        }
    }

    /// The clock went high: whoever is listening samples the data line.
    fn clock_rose(&mut self) {
        if !self.busy {
            return;
        }
        match self.step {
            Step::Address | Step::Receiving if self.bits < 8 => {
                self.shift = (self.shift << 1) | u8::from(self.sda_source);
                self.bits += 1;
            }
            // The source says whether it wants another byte: low is yes.
            Step::SourceAck => {
                if self.sda_source {
                    self.step = Step::Idle;
                } else {
                    self.load();
                    self.step = Step::Sending;
                }
                self.bits = 0;
            }
            _ => {}
        }
    }

    /// The clock went low: whoever is talking sets up the next bit.
    fn clock_fell(&mut self) {
        if !self.busy {
            return;
        }
        match self.step {
            Step::Address | Step::Receiving if self.bits == 8 => {
                // A whole byte from the source. Acknowledge it — hold the
                // data line low for the ninth clock — if it is for a device
                // that is here.
                let taken = if self.step == Step::Address { self.addressed() } else { self.received() };
                self.sda_sink = !taken;
                self.bits = 9;
                if !taken {
                    self.step = Step::Idle;
                }
            }
            Step::Address | Step::Receiving if self.bits == 9 => {
                // The acknowledgement has been clocked. Either this end now
                // talks, or it lets go of the line and listens on.
                self.bits = 0;
                self.shift = 0;
                if self.step == Step::Address && self.reading {
                    self.load();
                    self.step = Step::Sending;
                    self.send_bit();
                } else {
                    self.step = Step::Receiving;
                    self.sda_sink = true;
                }
            }
            Step::Sending if self.bits < 8 => self.send_bit(),
            Step::Sending => {
                // Eight bits out: let go, for the source's answer.
                self.sda_sink = true;
                self.step = Step::SourceAck;
            }
            Step::Idle => self.sda_sink = true,
            _ => {}
        }
    }

    /// Put the next bit of the byte being sent on the line, top bit first.
    fn send_bit(&mut self) {
        self.sda_sink = self.sending & (0x80 >> self.bits) != 0;
        self.bits += 1;
    }

    /// An address byte has arrived. Whether a device here answers to it.
    fn addressed(&mut self) -> bool {
        let (device, reading) = (self.shift >> 1, self.shift & 1 != 0);
        self.device = device;
        self.reading = reading;
        self.first_written = false;
        let here = matches!(device, EDID | SEGMENT | SCDC);
        let count = &mut self.called[usize::from(device & 0x7F)];
        if here {
            count.0 = count.0.saturating_add(1);
        } else {
            count.1 = count.1.saturating_add(1);
        }
        here
    }

    /// A data byte has arrived for the device addressed.
    fn received(&mut self) -> bool {
        let byte = self.shift;
        match self.device {
            EDID => self.edid_at = usize::from(self.segment) * 256 + usize::from(byte),
            SEGMENT => self.segment = byte,
            SCDC if !self.first_written => self.scdc_at = byte,
            SCDC => {
                if self.scdc_writes.len() < 64 {
                    self.scdc_writes.push((self.scdc_at, byte));
                }
                self.scdc[usize::from(self.scdc_at)] = byte;
                // Scrambling asked for is scrambling reported: the source
                // reads this back before it trusts the link.
                if self.scdc_at == 0x20 {
                    self.scdc[0x21] = byte & 1;
                }
                self.scdc_at = self.scdc_at.wrapping_add(1);
            }
            _ => return false,
        }
        self.first_written = true;
        true
    }

    /// Fetch the next byte the device addressed has to send.
    fn load(&mut self) {
        self.sending = match self.device {
            EDID => {
                // Past the end reads as an undriven line, all ones.
                let b = self.edid.get(self.edid_at).copied().unwrap_or(0xFF);
                self.edid_at += 1;
                b
            }
            SCDC => {
                let b = self.scdc[usize::from(self.scdc_at)];
                self.scdc_at = self.scdc_at.wrapping_add(1);
                b
            }
            _ => 0xFF,
        };
        self.bytes_read += 1;
        self.bits = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source, bit-banging as a driver does: every change of a line is a
    /// call to `drive`, and it reads the data line while the clock is high.
    struct Source<'a>(&'a mut Ddc);

    impl Source<'_> {
        fn start(&mut self) {
            self.0.drive(true, true);
            self.0.drive(true, false);
            self.0.drive(false, false);
        }
        fn stop(&mut self) {
            self.0.drive(false, false);
            self.0.drive(true, false);
            self.0.drive(true, true);
        }
        /// Send a byte; whether it was acknowledged.
        fn write(&mut self, byte: u8) -> bool {
            for i in 0..8 {
                let bit = byte & (0x80 >> i) != 0;
                self.0.drive(false, bit);
                self.0.drive(true, bit);
                self.0.drive(false, bit);
            }
            self.0.drive(false, true);
            self.0.drive(true, true);
            let ack = !self.0.sda();
            self.0.drive(false, true);
            ack
        }
        /// Read a byte, and say whether another is wanted.
        fn read(&mut self, more: bool) -> u8 {
            let mut byte = 0;
            for _ in 0..8 {
                self.0.drive(true, true);
                byte = (byte << 1) | u8::from(self.0.sda());
                self.0.drive(false, true);
            }
            self.0.drive(false, !more);
            self.0.drive(true, !more);
            self.0.drive(false, !more);
            self.0.drive(false, true);
            byte
        }
    }

    fn edid() -> Vec<u8> {
        (0..256u32).map(|i| (i * 7 + 3) as u8).collect()
    }

    /// The whole EDID is read the way every source reads it: set the
    /// pointer, start again, and clock the bytes out.
    #[test]
    fn the_edid_is_read_back() {
        let mut ddc = Ddc::new(edid());
        let mut s = Source(&mut ddc);
        s.start();
        assert!(s.write(0xA0), "the EDID's address is acknowledged");
        assert!(s.write(0x00), "and the offset");
        s.start();
        assert!(s.write(0xA1));
        let got: Vec<u8> = (0..256).map(|i| s.read(i != 255)).collect();
        s.stop();
        assert_eq!(got, edid());
        assert!(ddc.sda() && ddc.scl(), "both lines let go at the end");
    }

    /// A read from the middle, and an address nothing answers to.
    #[test]
    fn reads_start_where_asked_and_strangers_are_not_answered() {
        let mut ddc = Ddc::new(edid());
        let mut s = Source(&mut ddc);
        s.start();
        assert!(!s.write(0x6E), "DDC/CI is not here");
        s.stop();
        s.start();
        assert!(s.write(0xA0));
        assert!(s.write(0x80));
        s.start();
        assert!(s.write(0xA1));
        assert_eq!(s.read(true), edid()[0x80]);
        assert_eq!(s.read(false), edid()[0x81]);
        s.stop();
    }

    /// Above 340 MHz a source switches scrambling on in the sink and reads
    /// back that it took, and that the sink sees its clock.
    #[test]
    fn scrambling_asked_for_is_reported() {
        let mut ddc = Ddc::new(edid());
        let mut s = Source(&mut ddc);
        s.start();
        assert!(s.write(0xA8));
        assert!(s.write(0x20));
        assert!(s.write(0x03));
        s.stop();
        s.start();
        assert!(s.write(0xA8));
        assert!(s.write(0x21));
        s.start();
        assert!(s.write(0xA9));
        assert_eq!(s.read(false), 0x01, "scrambling is on");
        s.stop();
        s.start();
        assert!(s.write(0xA8));
        assert!(s.write(0x40));
        s.start();
        assert!(s.write(0xA9));
        assert_eq!(s.read(false), 0x0F, "clock seen, channels locked");
        s.stop();
    }
}
