//! Guest physical address space: flat RAM plus memory-mapped I/O dispatch.
//!
//! This crate owns the guest's physical address space. RAM is a flat byte
//! vector; devices register themselves at physical address ranges and receive
//! reads/writes via the [`Mmio`] trait. The CPU talks to memory through the
//! [`Bus`] trait (implemented by [`PhysBus`]), which keeps the CPU crate
//! decoupled from the concrete bus so future backends and the differential
//! test harness can substitute a mock bus.
//!
//! The [`pio`] module provides the separate 16-bit port I/O address space.

pub mod pio;

pub use pio::{NopPioBus, Pio, PioBus, PioBusImpl};

use std::cell::RefCell;
use std::rc::Rc;

/// Low-level memory-mapped target. Devices implement this and register
/// themselves at a guest physical address range with [`PhysBus::register_mmio`].
///
/// `len` is the access size in bytes (1, 2, 4, or 8). `offset` is relative to
/// the region base. Values are little-endian.
pub trait Mmio {
    fn mmio_read(&self, offset: u64, len: u8) -> u64;
    fn mmio_write(&mut self, offset: u64, len: u8, val: u64);
}

/// The memory bus as the CPU sees it. Implemented by [`PhysBus`]; a mock
/// implementation is used by the differential test harness.
pub trait Bus {
    fn read8(&self, addr: u64) -> u8;
    fn read16(&self, addr: u64) -> u16;
    fn read32(&self, addr: u64) -> u32;
    fn write8(&mut self, addr: u64, v: u8);
    fn write16(&mut self, addr: u64, v: u16);
    fn write32(&mut self, addr: u64, v: u32);
    fn read_bytes(&self, addr: u64, dst: &mut [u8]);
    fn write_bytes(&mut self, addr: u64, src: &[u8]);
}

struct MmioRegion {
    base: u64,
    len: u64,
    dev: Rc<RefCell<dyn Mmio>>,
}

/// Guest physical address space.
pub struct PhysBus {
    ram: Vec<u8>,
    mmio: Vec<MmioRegion>,
}

impl PhysBus {
    /// Create a bus with `ram_size` bytes of flat RAM (zero-initialized).
    pub fn new(ram_size: usize) -> Self {
        Self {
            ram: vec![0; ram_size],
            mmio: Vec::new(),
        }
    }

    pub fn ram_size(&self) -> usize {
        self.ram.len()
    }

    /// Register an MMIO device at `[base, base+len)`. Overlapping regions are
    /// resolved first-match (registration order).
    pub fn register_mmio(&mut self, base: u64, len: u64, dev: Rc<RefCell<dyn Mmio>>) {
        assert!(len > 0, "MMIO region must be non-empty");
        self.mmio.push(MmioRegion { base, len, dev });
    }

    fn find_mmio(&self, addr: u64) -> Option<&MmioRegion> {
        self.mmio.iter().find(|r| addr >= r.base && addr < r.base + r.len)
    }

    /// Direct RAM load bypassing MMIO dispatch (for firmware/MBR loading).
    pub fn load_ram(&mut self, addr: u64, data: &[u8]) {
        let a = addr as usize;
        let end = (a + data.len()).min(self.ram.len());
        if a < end {
            self.ram[a..end].copy_from_slice(&data[..end - a]);
        }
    }
}

impl Bus for PhysBus {
    fn read8(&self, addr: u64) -> u8 {
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow().mmio_read(addr - r.base, 1) as u8
        } else {
            let a = addr as usize;
            if a < self.ram.len() { self.ram[a] } else { 0xFF }
        }
    }

    fn read16(&self, addr: u64) -> u16 {
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow().mmio_read(addr - r.base, 2) as u16
        } else {
            let a = addr as usize;
            if a + 2 <= self.ram.len() {
                u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
            } else {
                0xFFFF
            }
        }
    }

    fn read32(&self, addr: u64) -> u32 {
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow().mmio_read(addr - r.base, 4) as u32
        } else {
            let a = addr as usize;
            if a + 4 <= self.ram.len() {
                u32::from_le_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]])
            } else {
                0xFFFFFFFF
            }
        }
    }

    fn write8(&mut self, addr: u64, v: u8) {
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow_mut().mmio_write(addr - r.base, 1, v as u64);
        } else {
            let a = addr as usize;
            if a < self.ram.len() { self.ram[a] = v; }
        }
    }

    fn write16(&mut self, addr: u64, v: u16) {
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow_mut().mmio_write(addr - r.base, 2, v as u64);
        } else {
            let a = addr as usize;
            if a + 2 <= self.ram.len() {
                self.ram[a..a + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn write32(&mut self, addr: u64, v: u32) {
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow_mut().mmio_write(addr - r.base, 4, v as u64);
        } else {
            let a = addr as usize;
            if a + 4 <= self.ram.len() {
                self.ram[a..a + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn read_bytes(&self, addr: u64, dst: &mut [u8]) {
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.read8(addr + i as u64);
        }
    }

    fn write_bytes(&mut self, addr: u64, src: &[u8]) {
        for (i, b) in src.iter().enumerate() {
            self.write8(addr + i as u64, *b);
        }
    }
}
