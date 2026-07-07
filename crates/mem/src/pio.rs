//! Port I/O address space: the separate 16-bit I/O port space used by x86
//! `IN`/`OUT` instructions. Mirrors the memory bus architecture: devices
//! implement [`Pio`] and register at port ranges with [`PioBusImpl`]; the CPU
//! talks to ports through the [`PioBus`] trait.
//!
//! Unlike [`crate::Mmio`], `Pio::pio_read` takes `&mut self` because port reads
//! can have side effects (e.g., the 8042 KBC clearing its output buffer on
//! read).

use std::cell::RefCell;
use std::rc::Rc;

/// Low-level port-I/O target. Devices implement this and register themselves
/// at a port range with [`PioBusImpl::register`].
///
/// `len` is the access size in bytes (1 or 2 for x86 port I/O). `port` is the
/// offset from the region's base port. Values are little-endian.
pub trait Pio {
    fn pio_read(&mut self, port: u16, len: u8) -> u64;
    fn pio_write(&mut self, port: u16, len: u8, val: u64);
}

/// The port-I/O bus as the CPU sees it. Implemented by [`PioBusImpl`]; a mock
/// implementation is used by unit tests that don't exercise port I/O.
pub trait PioBus {
    fn pio_read8(&mut self, port: u16) -> u8;
    fn pio_read16(&mut self, port: u16) -> u16;
    fn pio_write8(&mut self, port: u16, v: u8);
    fn pio_write16(&mut self, port: u16, v: u16);
}

struct PioRegion {
    base: u16,
    len: u16,
    dev: Rc<RefCell<dyn Pio>>,
}

/// Port I/O address space dispatcher.
pub struct PioBusImpl {
    regions: Vec<PioRegion>,
}

impl PioBusImpl {
    pub fn new() -> Self {
        Self { regions: Vec::new() }
    }

    /// Register a device at `[base, base+len)`. Overlapping regions resolve
    /// first-match (registration order).
    pub fn register(&mut self, base: u16, len: u16, dev: Rc<RefCell<dyn Pio>>) {
        assert!(len > 0, "PIO region must be non-empty");
        self.regions.push(PioRegion { base, len, dev });
    }

    fn find(&self, port: u16) -> Option<&PioRegion> {
        self.regions
            .iter()
            .find(|r| port >= r.base && port < r.base + r.len)
    }
}

impl Default for PioBusImpl {
    fn default() -> Self {
        Self::new()
    }
}

impl PioBus for PioBusImpl {
    fn pio_read8(&mut self, port: u16) -> u8 {
        match self.find(port) {
            Some(r) => r.dev.borrow_mut().pio_read(port - r.base, 1) as u8,
            None => 0xFF,
        }
    }

    fn pio_read16(&mut self, port: u16) -> u16 {
        match self.find(port) {
            Some(r) if r.len - (port - r.base) >= 2 => {
                r.dev.borrow_mut().pio_read(port - r.base, 2) as u16
            }
            _ => {
                let lo = self.pio_read8(port) as u16;
                let hi = self.pio_read8(port.wrapping_add(1)) as u16;
                (hi << 8) | lo
            }
        }
    }

    fn pio_write8(&mut self, port: u16, v: u8) {
        if let Some(r) = self.find(port) {
            r.dev.borrow_mut().pio_write(port - r.base, 1, v as u64);
        }
    }

    fn pio_write16(&mut self, port: u16, v: u16) {
        match self.find(port) {
            Some(r) if r.len - (port - r.base) >= 2 => {
                r.dev.borrow_mut().pio_write(port - r.base, 2, v as u64);
            }
            _ => {
                let bytes = v.to_le_bytes();
                self.pio_write8(port, bytes[0]);
                self.pio_write8(port.wrapping_add(1), bytes[1]);
            }
        }
    }
}

/// A no-op PioBus for tests that don't exercise port I/O.
pub struct NopPioBus;

impl PioBus for NopPioBus {
    fn pio_read8(&mut self, _port: u16) -> u8 {
        0xFF
    }
    fn pio_read16(&mut self, _port: u16) -> u16 {
        0xFFFF
    }
    fn pio_write8(&mut self, _port: u16, _v: u8) {}
    fn pio_write16(&mut self, _port: u16, _v: u16) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoDev {
        last: u64,
    }

    impl Pio for EchoDev {
        fn pio_read(&mut self, _port: u16, len: u8) -> u64 {
            self.last & ((1 << (8 * len as u64)) - 1)
        }
        fn pio_write(&mut self, _port: u16, _len: u8, val: u64) {
            self.last = val;
        }
    }

    #[test]
    fn register_and_rw() {
        let mut bus = PioBusImpl::new();
        let dev: Rc<RefCell<dyn Pio>> = Rc::new(RefCell::new(EchoDev { last: 0 }));
        bus.register(0x3F8, 8, dev);
        bus.pio_write8(0x3F8, 0x42);
        assert_eq!(bus.pio_read8(0x3F8), 0x42);
    }

    #[test]
    fn unmapped_returns_ff() {
        let mut bus = PioBusImpl::new();
        assert_eq!(bus.pio_read8(0x00), 0xFF);
        assert_eq!(bus.pio_read16(0x00), 0xFFFF);
    }

    #[test]
    fn nop_bus_is_noop() {
        let mut bus = NopPioBus;
        assert_eq!(bus.pio_read8(0x3F8), 0xFF);
        bus.pio_write8(0x3F8, 0x42);
        assert_eq!(bus.pio_read8(0x3F8), 0xFF);
    }
}
