//! Port I/O address space: the separate 16-bit I/O port space used by x86
//! `IN`/`OUT` instructions. Mirrors the memory bus architecture: devices
//! implement [`Pio`] and register at port ranges with [`PioBusImpl`]; the CPU
//! talks to ports through the [`PioBus`] trait.
//!
//! Unlike [`crate::Mmio`], `Pio::pio_read` takes `&mut self` because port reads
//! can have side effects (e.g., the 8042 KBC clearing its output buffer on
//! read).

use std::cell::RefCell;
use std::collections::BTreeMap;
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
    /// 32-bit port read (`inl`). Real hardware has registers that are only
    /// meaningful as a whole dword — PCI's config-address register is the
    /// obvious one — so splitting these into narrower accesses corrupts them.
    fn pio_read32(&mut self, port: u16) -> u32;
    fn pio_write8(&mut self, port: u16, v: u8);
    fn pio_write16(&mut self, port: u16, v: u16);
    /// 32-bit port write (`outl`). See [`PioBus::pio_read32`].
    fn pio_write32(&mut self, port: u16, v: u32);
}

struct PioRegion {
    base: u16,
    len: u16,
    /// Whether the device decodes the width of an access itself.
    ///
    /// Ports are usually a span of bytes, and an access running off the end of
    /// one region into the next has to be split so each device sees its own
    /// part. But some ports are *registers* that happen to sit next to each
    /// other: the display adapter's index and data ports are both sixteen bits
    /// wide and one byte apart, so a word read of the data port is one
    /// register access and not two bytes, the second of which belongs to
    /// nobody. Splitting it returns the register's low half and 0xFF, which
    /// software reads as a different device entirely.
    wide: bool,
    dev: Rc<RefCell<dyn Pio>>,
}

/// Port I/O address space dispatcher.
pub struct PioBusImpl {
    regions: Vec<PioRegion>,
    /// Port number to registered region, or `NO_REGION`. A PIO disk transfer
    /// moves a sector two bytes at a time, so this lookup is on the hottest
    /// path the machine has — a scan of the region list per access showed up
    /// as real time spent reading a disc.
    by_port: Box<[u16; 0x10000]>,
    /// A record of what the guest has touched, when one was asked for.
    ///
    /// Behind a `RefCell` because the dispatch that would fill it holds only a
    /// shared borrow, and behind an `Option` because this sits on the hottest
    /// path the machine has — a disc read moves a sector two bytes at a time
    /// through here — and a machine that is not being investigated should pay
    /// a null check and nothing more.
    log: Option<RefCell<PortLog>>,
}

/// Marker for a port with nothing registered.
const NO_REGION: u16 = u16::MAX;

impl PioBusImpl {
    pub fn new() -> Self {
        Self {
            regions: Vec::new(),
            by_port: vec![NO_REGION; 0x10000].into_boxed_slice().try_into().unwrap(),
            log: None,
        }
    }

    /// Register a device at `[base, base+len)`. Overlapping regions resolve
    /// first-match (registration order).
    pub fn register(&mut self, base: u16, len: u16, dev: Rc<RefCell<dyn Pio>>) {
        self.add(base, len, false, dev);
    }

    /// Register a device whose ports are registers rather than a span of
    /// bytes, so an access is passed on at the width it was made even when
    /// that runs past the end of the region. See [`PioRegion::wide`].
    pub fn register_wide(&mut self, base: u16, len: u16, dev: Rc<RefCell<dyn Pio>>) {
        self.add(base, len, true, dev);
    }

    fn add(&mut self, base: u16, len: u16, wide: bool, dev: Rc<RefCell<dyn Pio>>) {
        assert!(len > 0, "PIO region must be non-empty");
        let idx = u16::try_from(self.regions.len()).expect("too many PIO regions");
        assert!(idx != NO_REGION, "too many PIO regions");
        for port in base..base.saturating_add(len) {
            // First registration wins, matching the documented resolution
            // order for overlapping regions.
            if self.by_port[port as usize] == NO_REGION {
                self.by_port[port as usize] = idx;
            }
        }
        self.regions.push(PioRegion {
            base,
            len,
            wide,
            dev,
        });
    }

    fn find(&self, port: u16) -> Option<&PioRegion> {
        self.note(port);
        match self.by_port[port as usize] {
            NO_REGION => None,
            idx => Some(&self.regions[idx as usize]),
        }
    }

    /// Record an access, if anyone asked for a record.
    ///
    /// A guest that has stopped making progress usually stopped waiting for a
    /// device, and the last few ports it touched name which one. There is no
    /// way to see that from inside a guest that has already given up, and from
    /// out here every access looks the same as every other unless they are
    /// counted.
    fn note(&self, port: u16) {
        if let Some(log) = &self.log {
            let mut log = log.borrow_mut();
            *log.counts.entry(port).or_insert(0) += 1;
            let n = log.total;
            log.recent[n % RECENT] = port;
            log.total += 1;
        }
    }

    /// Begin counting port accesses.
    pub fn trace(&mut self) {
        self.log = Some(RefCell::new(PortLog {
            counts: BTreeMap::new(),
            recent: [0; RECENT],
            total: 0,
        }));
    }

    /// What has been touched: the busiest ports, and the last few in order.
    pub fn traced(&self) -> Option<PortTrace> {
        let log = self.log.as_ref()?.borrow();
        let mut counts: Vec<(u16, u64)> = log.counts.iter().map(|(&p, &c)| (p, c)).collect();
        counts.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
        let shown = RECENT.min(log.total);
        let recent = (0..shown)
            .map(|i| log.recent[(log.total - shown + i) % RECENT])
            .collect();
        Some(PortTrace { counts, recent })
    }
}

/// What the guest has been touching.
pub struct PortTrace {
    /// Every port that has been accessed and how often, busiest first.
    pub counts: Vec<(u16, u64)>,
    /// The most recent accesses, oldest first.
    pub recent: Vec<u16>,
}

/// How many of the most recent accesses to keep.
const RECENT: usize = 48;

/// A record of what the guest has been touching.
struct PortLog {
    counts: BTreeMap<u16, u64>,
    recent: [u16; RECENT],
    total: usize,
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
            Some(r) if r.wide || r.len - (port - r.base) >= 2 => {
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
            Some(r) if r.wide || r.len - (port - r.base) >= 2 => {
                r.dev.borrow_mut().pio_write(port - r.base, 2, v as u64);
            }
            _ => {
                let bytes = v.to_le_bytes();
                self.pio_write8(port, bytes[0]);
                self.pio_write8(port.wrapping_add(1), bytes[1]);
            }
        }
    }

    fn pio_read32(&mut self, port: u16) -> u32 {
        match self.find(port) {
            // Hand the device the whole dword when its region covers it: a
            // register like PCI's config address only behaves correctly when
            // written and read as one 32-bit access.
            Some(r) if r.wide || r.len - (port - r.base) >= 4 => {
                r.dev.borrow_mut().pio_read(port - r.base, 4) as u32
            }
            _ => {
                let lo = self.pio_read16(port) as u32;
                let hi = self.pio_read16(port.wrapping_add(2)) as u32;
                (hi << 16) | lo
            }
        }
    }

    fn pio_write32(&mut self, port: u16, v: u32) {
        match self.find(port) {
            Some(r) if r.wide || r.len - (port - r.base) >= 4 => {
                r.dev.borrow_mut().pio_write(port - r.base, 4, v as u64);
            }
            _ => {
                self.pio_write16(port, v as u16);
                self.pio_write16(port.wrapping_add(2), (v >> 16) as u16);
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
    fn pio_read32(&mut self, _port: u16) -> u32 {
        0xFFFF_FFFF
    }
    fn pio_write8(&mut self, _port: u16, _v: u8) {}
    fn pio_write16(&mut self, _port: u16, _v: u16) {}
    fn pio_write32(&mut self, _port: u16, _v: u32) {}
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

    /// A region covers exactly the ports it registered and nothing beyond.
    #[test]
    fn region_lookup_is_bounded_to_its_ports() {
        let mut bus = PioBusImpl::new();
        let dev: Rc<RefCell<dyn Pio>> = Rc::new(RefCell::new(EchoDev { last: 0 }));
        bus.register(0x1F0, 8, dev);
        bus.pio_write8(0x1F7, 0x42);
        assert_eq!(bus.pio_read8(0x1F7), 0x42, "last port of the region");
        assert_eq!(bus.pio_read8(0x1F8), 0xFF, "one past the region is unmapped");
        assert_eq!(bus.pio_read8(0x1EF), 0xFF, "one before it is unmapped");
    }

    /// Overlapping registrations resolve to the first one, as documented.
    #[test]
    fn overlapping_regions_resolve_to_the_first() {
        let mut bus = PioBusImpl::new();
        let first: Rc<RefCell<dyn Pio>> = Rc::new(RefCell::new(EchoDev { last: 0x11 }));
        let second: Rc<RefCell<dyn Pio>> = Rc::new(RefCell::new(EchoDev { last: 0x22 }));
        bus.register(0x60, 1, first);
        bus.register(0x60, 4, second);
        assert_eq!(bus.pio_read8(0x60), 0x11);
        assert_eq!(bus.pio_read8(0x61), 0x22, "ports the first did not claim");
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
