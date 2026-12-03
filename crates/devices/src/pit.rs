//! 8253 Programmable Interval Timer (PIT).
//!
//! Ports 0x40-0x43. The classic PC timer at 1.193182 MHz. Channel 0 generates
//! IRQ 0 at a configurable rate (the system timer tick). Channel 2 drives the
//! speaker (not implemented in Phase 1).
//!
//! Driven by wall-clock time via [`Pit::tick`], so timer ticks fire at the
//! correct rate regardless of emulator speed. When the counter reaches zero,
//! the PIT raises IRQ 0 on the PIC.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_mem::Pio;
use crate::Device;

use crate::Pic;

/// PIT input frequency: 1.193182 MHz.
const PIT_FREQ: u64 = 1_193_182;

/// PIT register offsets within the region registered at base port 0x40.
///
/// [`beemu_mem::Pio`] hands devices the *offset* from their region base, not the
/// absolute port — every other device (UART, KBC, IDE, PIC) already follows that
/// convention. These were previously absolute (0x40-0x43), so no access from the
/// guest ever matched and the PIT silently ignored all of its programming.
pub const CH0: u16 = 0;
pub const CH1: u16 = 1;
pub const CH2: u16 = 2;
pub const MODE_CMD: u16 = 3;

/// A single PIT channel.
struct Channel {
    counter: u16,
    reload: u16,
    mode: u8,
    bcd: bool,
    /// Access mode: 0 = lobyte, 1 = hibyte, 2 = lobyte then hibyte, 3 = lobyte then hibyte.
    access: u8,
    /// Phase of the 2-byte read/write (false = waiting for low byte, true = waiting for high byte).
    hi_byte: bool,
    /// Latched value for read-back.
    latch: Option<u8>,
    /// Whether the channel has been programmed (reload is valid).
    programmed: bool,
    /// Gate input. Channels 0 and 1 are permanently gated on; channel 2's gate is
    /// driven by bit 0 of System Control Port B (0x61).
    gate: bool,
    /// OUT pin state. Channel 2's OUT is readable via bit 5 of port 0x61, which is
    /// how Linux times the PIT when calibrating the TSC.
    output: bool,
    /// Phase of a two-byte counter read (false = next read returns the low byte).
    read_hi: bool,
}

impl Channel {
    fn new() -> Self {
        Self {
            counter: 0,
            reload: 0,
            mode: 0,
            bcd: false,
            access: 0,
            hi_byte: false,
            latch: None,
            programmed: false,
            gate: true,
            output: false,
            read_hi: false,
        }
    }

    /// Advance this channel by `ticks` PIT cycles. Returns true if the counter
    /// reached terminal count (channel 0 uses this to raise IRQ 0).
    fn advance(&mut self, ticks: u64) -> bool {
        // Mode 0 stops at terminal count (OUT latched high until reprogrammed).
        if !self.programmed || !self.gate || (self.mode == 0 && self.output) {
            return false;
        }
        let mut remaining = ticks;
        let mut expired = false;
        while remaining > 0 {
            // A count value of 0 means 65536 on the 8253/8254 — the BIOS
            // programs exactly that for the standard 18.2 Hz tick.
            let current = if self.counter == 0 { 65536 } else { self.counter as u64 };
            if remaining >= current {
                remaining -= current;
                expired = true;
                match self.mode {
                    // Mode 0: counting stops at terminal count and OUT stays high.
                    0 => {
                        self.counter = 0;
                        self.output = true;
                        break;
                    }
                    // Rate generator / square wave: reload and keep running.
                    _ => {
                        self.counter = self.reload;
                        self.output = true;
                    }
                }
            } else {
                self.counter = (current - remaining) as u16;
                remaining = 0;
            }
        }
        expired
    }
}

/// 8253 PIT.
pub struct Pit {
    channels: [Channel; 3],
    /// Shared PIC reference for raising IRQ 0.
    pic: Rc<RefCell<Pic>>,
    /// Fractional PIT ticks carried over from the last tick() call.
    frac: u64,
    /// When the counters were last brought up to date, in host-clock mode.
    host_clock: Option<std::time::Instant>,
}

impl Pit {
    pub fn new(pic: Rc<RefCell<Pic>>) -> Self {
        Self {
            channels: [Channel::new(), Channel::new(), Channel::new()],
            pic,
            frac: 0,
            host_clock: None,
        }
    }

    /// Count in step with the host's clock: every access first catches up
    /// with the time that has passed, and so does [`Pit::sync`].
    ///
    /// For a machine whose run loop wakes only every tenth of a second. A
    /// counter advanced only then would read the same value for a tenth of a
    /// second and then jump, and a guest timing anything against it would
    /// measure nonsense.
    pub fn use_host_clock(&mut self) {
        self.host_clock = Some(std::time::Instant::now());
    }

    /// Catch up with the host's clock, in host-clock mode.
    pub fn sync(&mut self) {
        let Some(then) = self.host_clock else { return };
        let now = std::time::Instant::now();
        self.host_clock = Some(now);
        self.tick(now.duration_since(then).as_nanos() as u64);
    }

    /// Advance the PIT by `elapsed_nanos` of wall-clock time. If channel 0's
    /// counter expires, IRQ 0 is raised on the PIC.
    pub fn tick(&mut self, elapsed_nanos: u64) {
        // Convert nanoseconds to PIT ticks (1.193182 MHz), carrying the remainder
        // so the average rate is correct regardless of how often tick() is called.
        let scaled = elapsed_nanos * PIT_FREQ + self.frac;
        let total_pit_ticks = scaled / 1_000_000_000;
        self.frac = scaled % 1_000_000_000;
        if total_pit_ticks == 0 {
            return;
        }

        // Channel 0 drives IRQ 0.
        if self.channels[0].advance(total_pit_ticks) {
            self.pic.borrow_mut().raise(0);
        }
        // Channel 2 has no interrupt line; its OUT pin is read via port 0x61.
        // Linux polls it to calibrate the TSC, so it must actually count.
        self.channels[2].advance(total_pit_ticks);
    }

    /// (programmed, reload, counter, mode) for channel 0 — diagnostics only.
    pub fn debug_channel0(&self) -> (bool, u16, u16, u8) {
        let c = &self.channels[0];
        (c.programmed, c.reload, c.counter, c.mode)
    }

    /// (programmed, reload, counter, mode, gate) for channel 2 — diagnostics only.
    pub fn debug_channel2(&self) -> (bool, u16, u16, u8, bool) {
        let c = &self.channels[2];
        (c.programmed, c.reload, c.counter, c.mode, c.gate)
    }

    /// Channel 2 OUT pin, exposed through bit 5 of System Control Port B (0x61).
    pub fn channel2_output(&self) -> bool {
        self.channels[2].output
    }

    /// Set channel 2's gate (bit 0 of port 0x61). Enabling the gate restarts the
    /// count from the programmed reload value and drives OUT low.
    pub fn set_channel2_gate(&mut self, on: bool) {
        let ch = &mut self.channels[2];
        if on && !ch.gate {
            ch.counter = ch.reload;
            ch.output = false;
        }
        ch.gate = on;
    }
}

impl Pio for Pit {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        self.sync();
        let ch = match port {
            CH0 => 0,
            CH1 => 1,
            CH2 => 2,
            _ => return 0,
        };
        // A latched byte (from a counter-latch command) is consumed first.
        if let Some(latched) = self.channels[ch].latch.take() {
            return latched as u64;
        }
        let value = self.channels[ch].counter;
        match self.channels[ch].access {
            // Low byte only / high byte only.
            1 => (value & 0xFF) as u64,
            2 => (value >> 8) as u64,
            // Access mode 3: low byte then high byte on successive reads. Reading
            // only the low byte (as before) made 16-bit counter reads meaningless,
            // so timing loops that poll the counter never made progress.
            _ => {
                let hi = self.channels[ch].read_hi;
                self.channels[ch].read_hi = !hi;
                if hi { (value >> 8) as u64 } else { (value & 0xFF) as u64 }
            }
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        self.sync();
        let v = val as u8;
        match port {
            MODE_CMD => {
                // Control word: select channel (bits 7:6), access mode (5:4),
                // operating mode (3:1), BCD (0).
                let ch = ((v >> 6) & 3) as usize;
                if ch >= 3 {
                    // Read-back command — not implemented.
                    return;
                }
                let access = (v >> 4) & 3;
                let mode = (v >> 1) & 7;
                let bcd = v & 1 != 0;
                if access == 0 {
                    // Latch command: latch the current counter value.
                    self.channels[ch].latch = Some(self.channels[ch].counter as u8);
                    return;
                }
                self.channels[ch].access = access;
                self.channels[ch].mode = mode;
                self.channels[ch].bcd = bcd;
                self.channels[ch].hi_byte = false;
                self.channels[ch].programmed = false;
            }
            CH0 | CH1 | CH2 => {
                let ch = (port - CH0) as usize;
                let c = &mut self.channels[ch];
                match c.access {
                    1 => {
                        // High byte only.
                        c.reload = (c.reload & 0x00FF) | ((v as u16) << 8);
                        c.counter = c.reload;
                        c.programmed = true;
                    }
                    2 => {
                        // Low byte only.
                        c.reload = (c.reload & 0xFF00) | v as u16;
                        c.counter = c.reload;
                        c.programmed = true;
                    }
                    3 => {
                        // Low byte then high byte.
                        if !c.hi_byte {
                            c.reload = (c.reload & 0xFF00) | v as u16;
                            c.hi_byte = true;
                        } else {
                            c.reload = (c.reload & 0x00FF) | ((v as u16) << 8);
                            c.counter = c.reload;
                            c.hi_byte = false;
                            c.programmed = true;
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

impl Device for Pit {
    fn name(&self) -> &str {
        "8253 PIT"
    }
    fn reset(&mut self) {
        for c in &mut self.channels {
            *c = Channel::new();
        }
        self.frac = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pit() -> (Pit, Rc<RefCell<Pic>>) {
        let pic = Rc::new(RefCell::new(Pic::new()));
        let pit = Pit::new(pic.clone());
        (pit, pic)
    }

    fn program_ch0(pit: &mut Pit, reload: u16) {
        // Control word: channel 0, access=3 (lobyte then hibyte), mode 2.
        pit.pio_write(MODE_CMD, 1, 0x34u64);
        pit.pio_write(CH0, 1, (reload & 0xFF) as u64);
        pit.pio_write(CH0, 1, (reload >> 8) as u64);
    }

    #[test]
    fn program_channel0_mode2() {
        let (mut pit, _) = make_pit();
        program_ch0(&mut pit, 1000);
        assert!(pit.channels[0].programmed);
        assert_eq!(pit.channels[0].reload, 1000);
        assert_eq!(pit.channels[0].counter, 1000);
        assert_eq!(pit.channels[0].mode, 2);
    }

    #[test]
    fn reload_zero_counts_full_65536() {
        // Count 0 = 65536 on the 8253/8254 — the BIOS's standard 18.2 Hz
        // tick is programmed exactly this way. It used to be treated as
        // "channel off", freezing every BIOS-tick-based delay loop.
        let (mut pit, pic) = make_pit();
        program_ch0(&mut pit, 0);
        // 65536 PIT cycles ≈ 54.925 ms. Half that must not fire.
        pit.tick(27_000_000);
        assert_eq!(pic.borrow().irr & 1, 0, "no IRQ0 before 65536 cycles");
        pit.tick(28_000_000);
        assert_eq!(pic.borrow().irr & 1, 1, "IRQ0 after a full 65536-cycle period");
    }

    #[test]
    fn tick_fires_irq0_on_terminal_count() {
        let (mut pit, pic) = make_pit();
        program_ch0(&mut pit, 100);
        // 100 PIT ticks at 1.193182 MHz ≈ 83.88 microseconds.
        let nanos = (100 * 1_000_000_000) / PIT_FREQ + 1;
        pit.tick(nanos);
        // PIC should have IRQ 0 pending.
        assert_eq!(pic.borrow().irr & 1, 1);
    }

    #[test]
    fn tick_reloads_counter() {
        let (mut pit, _pic) = make_pit();
        program_ch0(&mut pit, 100);
        let nanos = (100 * 1_000_000_000) / PIT_FREQ + 1;
        pit.tick(nanos);
        // After firing, counter should be reloaded.
        assert_eq!(pit.channels[0].counter, 100);
    }

    #[test]
    fn tick_partial_decrement() {
        let (mut pit, pic) = make_pit();
        program_ch0(&mut pit, 1000);
        // Tick only 100 PIT ticks.
        let nanos = (100 * 1_000_000_000) / PIT_FREQ;
        pit.tick(nanos);
        // IRQ should NOT have fired (counter was 1000, decremented by ~100).
        assert_eq!(pic.borrow().irr & 1, 0);
        assert!(pit.channels[0].counter < 1000);
    }

    #[test]
    fn tick_multiple_firings() {
        let (mut pit, pic) = make_pit();
        program_ch0(&mut pit, 50);
        // Tick enough for 3 firings (150 PIT ticks).
        let nanos = (150 * 1_000_000_000) / PIT_FREQ + 1;
        pit.tick(nanos);
        // IRQ 0 should be pending (raise sets the bit, not a count).
        assert_eq!(pic.borrow().irr & 1, 1);
        assert_eq!(pit.channels[0].counter, 50);
    }

    #[test]
    fn unprogrammed_channel_does_not_fire() {
        let (mut pit, pic) = make_pit();
        // Don't program channel 0.
        pit.tick(1_000_000);
        assert_eq!(pic.borrow().irr, 0);
    }

    #[test]
    fn lobyte_then_hibyte_write() {
        let (mut pit, _) = make_pit();
        // Control word: ch0, access=3, mode 3.
        pit.pio_write(MODE_CMD, 1, 0x36);
        pit.pio_write(CH0, 1, 0x34); // Low byte
        assert!(!pit.channels[0].programmed);
        assert_eq!(pit.channels[0].reload, 0x34);
        pit.pio_write(CH0, 1, 0x12); // High byte
        assert!(pit.channels[0].programmed);
        assert_eq!(pit.channels[0].reload, 0x1234);
    }
}
