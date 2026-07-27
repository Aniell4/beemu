//! System Control Port B (I/O port 0x61).
//!
//! On a real PC this port sits between the PIT and the PC speaker, and also
//! exposes a couple of status bits the chipset drives:
//!
//! | bit | direction | meaning                                          |
//! |-----|-----------|--------------------------------------------------|
//! | 0   | write     | PIT channel 2 GATE (1 = counter runs)            |
//! | 1   | write     | speaker data enable                              |
//! | 4   | read      | refresh request toggle (flips every ~15 µs)      |
//! | 5   | read      | PIT channel 2 OUT pin                            |
//!
//! Linux's fallback TSC calibration (`pit_calibrate_tsc`) drives the gate via
//! bit 0 and then spins reading bit 5 until channel 2 reaches terminal count.
//! Without this port that loop never finishes, so the kernel hangs before it
//! prints "Calibrating delay loop".
//!
//! Note this is a distinct device from the 8042 keyboard controller, which only
//! decodes ports 0x60 and 0x64 — 0x61 must not be routed to it.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_mem::Pio;

use crate::pit::Pit;

/// Bit 0: PIT channel 2 gate enable (write).
const GATE2: u8 = 1 << 0;
/// Bit 1: speaker data enable (write).
const SPEAKER: u8 = 1 << 1;
/// Bit 4: refresh request toggle (read-only status).
const REFRESH: u8 = 1 << 4;
/// Bit 5: PIT channel 2 OUT (read-only status).
const OUT2: u8 = 1 << 5;

pub struct Port61 {
    pit: Rc<RefCell<Pit>>,
    /// Last value written (only the low control bits are meaningful).
    control: u8,
    /// Toggles on every read so software that times the DRAM refresh bit sees it
    /// change instead of spinning forever.
    refresh_toggle: bool,
}

impl Port61 {
    pub const PORT: u16 = 0x61;

    pub fn new(pit: Rc<RefCell<Pit>>) -> Self {
        Self {
            pit,
            control: 0,
            refresh_toggle: false,
        }
    }
}

impl Pio for Port61 {
    fn pio_read(&mut self, _port: u16, _len: u8) -> u64 {
        self.refresh_toggle = !self.refresh_toggle;
        let mut v = self.control & (GATE2 | SPEAKER);
        if self.refresh_toggle {
            v |= REFRESH;
        }
        if self.pit.borrow().channel2_output() {
            v |= OUT2;
        }
        v as u64
    }

    fn pio_write(&mut self, _port: u16, _len: u8, val: u64) {
        let v = val as u8;
        self.control = v;
        self.pit.borrow_mut().set_channel2_gate(v & GATE2 != 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pic::Pic;

    fn setup() -> (Port61, Rc<RefCell<Pit>>) {
        let pic = Rc::new(RefCell::new(Pic::new()));
        let pit = Rc::new(RefCell::new(Pit::new(pic)));
        (Port61::new(pit.clone()), pit)
    }

    #[test]
    fn refresh_bit_toggles_between_reads() {
        let (mut p, _pit) = setup();
        let a = p.pio_read(Port61::PORT, 1) as u8 & REFRESH;
        let b = p.pio_read(Port61::PORT, 1) as u8 & REFRESH;
        assert_ne!(a, b, "refresh bit must change so timing loops progress");
    }

    #[test]
    fn gate_write_reaches_channel2_and_out_reads_back() {
        let (mut p, pit) = setup();
        // Program channel 2: control word (ch2, access 3, mode 0), then reload=2.
        pit.borrow_mut().pio_write(crate::pit::MODE_CMD, 1, 0xB0);
        pit.borrow_mut().pio_write(crate::pit::CH2, 1, 0x02);
        pit.borrow_mut().pio_write(crate::pit::CH2, 1, 0x00);
        // Enable the gate, then let enough time pass to reach terminal count.
        p.pio_write(Port61::PORT, 1, GATE2 as u64);
        assert_eq!(p.pio_read(Port61::PORT, 1) as u8 & OUT2, 0, "OUT starts low");
        pit.borrow_mut().tick(1_000_000);
        assert_ne!(
            p.pio_read(Port61::PORT, 1) as u8 & OUT2,
            0,
            "OUT must go high at terminal count"
        );
    }
}
