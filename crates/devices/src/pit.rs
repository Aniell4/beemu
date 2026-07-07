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

/// PIT register ports.
pub const CH0: u16 = 0x40;
pub const CH1: u16 = 0x41;
pub const CH2: u16 = 0x42;
pub const MODE_CMD: u16 = 0x43;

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
        }
    }
}

/// 8253 PIT.
pub struct Pit {
    channels: [Channel; 3],
    /// Shared PIC reference for raising IRQ 0.
    pic: Rc<RefCell<Pic>>,
    /// Fractional PIT ticks carried over from the last tick() call.
    frac: u64,
}

impl Pit {
    pub fn new(pic: Rc<RefCell<Pic>>) -> Self {
        Self {
            channels: [Channel::new(), Channel::new(), Channel::new()],
            pic,
            frac: 0,
        }
    }

    /// Advance the PIT by `elapsed_nanos` of wall-clock time. If channel 0's
    /// counter expires, IRQ 0 is raised on the PIC.
    pub fn tick(&mut self, elapsed_nanos: u64) {
        if !self.channels[0].programmed || self.channels[0].reload == 0 {
            return;
        }

        // Convert nanoseconds to PIT ticks (1.193182 MHz).
        let total_pit_ticks = elapsed_nanos * PIT_FREQ / 1_000_000_000 + self.frac;
        self.frac = elapsed_nanos * PIT_FREQ % 1_000_000_000;

        if total_pit_ticks == 0 {
            return;
        }

        // Decrement channel 0's counter. In mode 2/3, it reloads on terminal
        // count and raises IRQ 0.
        let reload = self.channels[0].reload as u64;
        if reload == 0 {
            return;
        }
        let mut remaining = total_pit_ticks;
        while remaining > 0 {
            let current = self.channels[0].counter as u64;
            if remaining >= current {
                // Counter expires: reload and raise IRQ.
                remaining -= current;
                self.channels[0].counter = self.channels[0].reload;
                match self.channels[0].mode {
                    2 | 3 => {
                        self.pic.borrow_mut().raise(0);
                    }
                    _ => {
                        // Mode 0: raise IRQ once on terminal count.
                        self.pic.borrow_mut().raise(0);
                    }
                }
            } else {
                self.channels[0].counter -= remaining as u16;
                remaining = 0;
            }
        }
    }
}

impl Pio for Pit {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        let ch = match port {
            CH0 => 0,
            CH1 => 1,
            CH2 => 2,
            _ => return 0,
        };
        // Read latched value if available, otherwise read counter.
        if let Some(latched) = self.channels[ch].latch {
            // After reading the latched byte, clear it (simplified: single-byte latch).
            return latched as u64;
        }
        // Simplified: return the current counter value's low byte.
        (self.channels[ch].counter & 0xFF) as u64
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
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
