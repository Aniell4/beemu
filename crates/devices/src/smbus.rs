//! The chipset's SMBus controller, and the small functions beside it.
//!
//! Every board of this kind has a slow two-wire bus for the things that are
//! not worth a real one: the memory modules' identification chips, a
//! temperature sensor, a clock generator. The controller for it is a chipset
//! function at 00:1F.4, and an operating system finds it on every such
//! machine whether or not it ever uses it. Its absence is not something a
//! driver trips over; it is a gap in the device list where every real board
//! of the family has an entry.
//!
//! So the controller is here, and behaves: it has its registers, takes a
//! transaction, and reports the outcome. What it has is an empty bus. Every
//! address is tried and none answers, which is what a transaction to an
//! address with no chip on it looks like — a driver scanning for sensors
//! comes back with none, as it does on a board that has none.

use crate::pci::{Identity, PciDevice, BOARD_SUBSYSTEM};
use beemu_mem::Pio;

/// Where the controller's I/O registers sit, and how many there are.
pub const IO_BASE: u16 = 0xEFA0;
pub const IO_PORTS: u16 = 32;

/// 00:1F.4.
pub const SLOT: u32 = (0x1F << 11) | (4 << 8);

/// Host status: the transaction finished, and nothing acknowledged it.
const STS_INTR: u8 = 1 << 1;
const STS_DEV_ERR: u8 = 1 << 2;
/// The bits software clears by writing them.
const STS_CLEARABLE: u8 = 0xFE;
/// Host control: start the transaction.
const CNT_START: u8 = 1 << 6;

const REG_STATUS: u16 = 0x00;
const REG_CONTROL: u16 = 0x02;

pub struct SmBus {
    config: [u32; 64],
    sizing: bool,
    status: u8,
    /// The registers that only hold what was written to them: command,
    /// address, the two data bytes and the rest.
    plain: [u8; IO_PORTS as usize],
}

impl SmBus {
    pub fn new() -> Self {
        let mut config = [0u32; 64];
        config[0] = 0x8086 | (0xA323 << 16);
        config[1] = 0x0280_0001; // I/O space on; fast back-to-back, medium timing
        config[2] = 0x0C05_0000; // serial bus, SMBus
        config[8] = u32::from(IO_BASE) | 1; // BAR4: the I/O registers
        config[11] = BOARD_SUBSYSTEM;
        // Host configuration: the controller is enabled, which firmware
        // does and a driver checks.
        config[16] = 0x01;
        Self {
            config,
            sizing: false,
            status: 0,
            plain: [0; IO_PORTS as usize],
        }
    }

    pub fn with_identity(mut self, id: Identity) -> Self {
        id.apply(&mut self.config);
        self
    }
}

impl Default for SmBus {
    fn default() -> Self {
        Self::new()
    }
}

impl Pio for SmBus {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            REG_STATUS => u64::from(self.status),
            p => u64::from(self.plain.get(usize::from(p)).copied().unwrap_or(0xFF)),
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        match port {
            // Status bits are cleared by writing them back.
            REG_STATUS => self.status &= !(v & STS_CLEARABLE),
            REG_CONTROL => {
                // The start bit reads back as zero; the rest is kept.
                self.plain[usize::from(REG_CONTROL)] = v & !CNT_START;
                if v & CNT_START != 0 {
                    // Whatever was addressed is not there. The transaction
                    // is over at once, and it failed for want of an answer.
                    self.status |= STS_INTR | STS_DEV_ERR;
                }
            }
            p => {
                if let Some(slot) = self.plain.get_mut(usize::from(p)) {
                    *slot = v;
                }
            }
        }
    }
}

impl PciDevice for SmBus {
    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset / 4) as usize;
        if i == 8 && self.sizing {
            return !(u32::from(IO_PORTS) - 1) | 1;
        }
        self.config.get(i).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        match offset / 4 {
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0x0003),
            // The registers stay where firmware put them.
            8 => self.sizing = val == 0xFFFF_FFFF,
            16 => self.config[16] = val & 0xFF,
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        SLOT
    }

    fn name(&self) -> &str {
        "SMBus controller"
    }
}

/// The controller as the PCI bus sees it, sharing the one model with the
/// I/O ports.
pub struct SmBusPci(pub std::rc::Rc<std::cell::RefCell<SmBus>>);

impl PciDevice for SmBusPci {
    fn config_read(&self, offset: u8) -> u32 {
        self.0.borrow().config_read(offset)
    }
    fn config_write(&mut self, offset: u8, val: u32) {
        self.0.borrow_mut().config_write(offset, val);
    }
    fn bdf(&self) -> u32 {
        SLOT
    }
    fn name(&self) -> &str {
        "SMBus controller"
    }
}

/// 00:14.2, the chipset's shared SRAM: a function that is nothing but a
/// class code and two small memory windows, which no driver binds to and
/// every board of the family lists.
///
/// The windows are reported with no address. They are firmware's to place
/// and this firmware leaves them unplaced, which an operating system treats
/// as it does on a board that does the same: the function is listed and
/// left alone.
pub struct SharedSram {
    config: [u32; 64],
}

pub const SRAM_SLOT: u32 = (0x14 << 11) | (2 << 8);

impl SharedSram {
    pub fn new() -> Self {
        let mut config = [0u32; 64];
        config[0] = 0x8086 | (0xA36F << 16);
        config[2] = 0x0500_0000; // memory controller, RAM
        config[11] = BOARD_SUBSYSTEM;
        Self { config }
    }

    pub fn with_identity(mut self, id: Identity) -> Self {
        id.apply(&mut self.config);
        self
    }
}

impl Default for SharedSram {
    fn default() -> Self {
        Self::new()
    }
}

impl PciDevice for SharedSram {
    fn config_read(&self, offset: u8) -> u32 {
        self.config.get((offset / 4) as usize).copied().unwrap_or(0)
    }
    fn config_write(&mut self, _offset: u8, _val: u32) {}
    fn bdf(&self) -> u32 {
        SRAM_SLOT
    }
    fn name(&self) -> &str {
        "shared SRAM"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A transaction to an address nobody is at ends at once with "no
    /// acknowledgement", and stays reported until software clears it. A
    /// status that never changed would leave a driver waiting out its
    /// timeout on every address it tried.
    #[test]
    fn a_transaction_finds_nobody_and_says_so() {
        let mut s = SmBus::new();
        assert_eq!(s.pio_read(REG_STATUS, 1), 0, "idle");
        s.pio_write(0x04, 1, 0xA1); // address 0x50, read
        s.pio_write(REG_CONTROL, 1, u64::from(CNT_START | 0x08));
        let status = s.pio_read(REG_STATUS, 1) as u8;
        assert_ne!(status & STS_DEV_ERR, 0, "nothing acknowledged");
        assert_ne!(status & STS_INTR, 0, "and the transaction is over");
        assert_eq!(s.pio_read(REG_CONTROL, 1) as u8 & CNT_START, 0, "start reads back clear");
        assert_eq!(s.pio_read(0x04, 1), 0xA1, "the address register holds what was written");

        s.pio_write(REG_STATUS, 1, u64::from(status));
        assert_eq!(s.pio_read(REG_STATUS, 1), 0, "cleared by writing it back");
    }

    #[test]
    fn it_is_an_smbus_controller_with_its_registers_declared() {
        let mut s = SmBus::new();
        assert_eq!(s.config_read(0x08) >> 8, 0x0C_0500);
        assert_eq!(s.config_read(0x20), u32::from(IO_BASE) | 1, "an I/O window");
        s.config_write(0x20, 0xFFFF_FFFF);
        assert_eq!(s.config_read(0x20), 0xFFFF_FFE1, "thirty-two ports");
        assert_ne!(s.config_read(0x40) & 1, 0, "and enabled, as firmware leaves it");
    }

    #[test]
    fn the_shared_sram_is_a_ram_controller_and_nothing_else() {
        let s = SharedSram::new();
        assert_eq!(s.config_read(0x08) >> 16, 0x0500);
        assert_eq!(s.config_read(0x10), 0, "its windows are not placed");
        assert_eq!(s.bdf(), SRAM_SLOT);
    }
}
