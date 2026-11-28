//! The chipset's SPI controller, 00:1F.5: how firmware reaches its own flash
//! part to write it.
//!
//! Reads of the flash are plain memory reads of the top of the address
//! space; writes are not, because a flash part is not written by storing to
//! it. They go through this controller's hardware sequencer: an address, up
//! to sixty-four bytes in its data registers, a cycle type, and a go bit.
//! That is how a board's firmware keeps its variables, and how this one's
//! does — at runtime too, when the operating system calls SetVariable and
//! the firmware, running in the operating system's mappings, drives this
//! controller through the window it asked the operating system to map.
//!
//! The part behind it is the machine's flash mapping itself, so what is
//! written is what the next read of that memory sees, and the variable
//! store's range is also written through to a file: the part keeps it when
//! the machine is switched off, which is the point of it.
//!
//! Only the variable store is writable. The rest is the firmware's code,
//! protected as a board's is by a protected range; a write there fails as a
//! protected-range violation does on one.

use crate::pci::{Identity, PciDevice, BOARD_SUBSYSTEM};
use beemu_mem::Mmio;
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;

/// 00:1F.5.
pub const SLOT: u32 = (0x1F << 11) | (5 << 8);
/// Where the controller's registers are.
pub const SPIBAR: u64 = 0xFE01_0000;
pub const BAR_LEN: u64 = 0x1000;

const BFPREG: u64 = 0x00;
const HSFSTS_CTL: u64 = 0x04;
const FADDR: u64 = 0x08;
const FDATA: u64 = 0x10;
const FDATA_END: u64 = 0x50;
const FRACC: u64 = 0x50;
const FREG0: u64 = 0x54;
const FREG_COUNT: u64 = 12;
const PR0: u64 = 0x84;
/// The descriptor observability window: an index into the flash
/// descriptor, and the dword there.
const FDOC: u64 = 0xB4;
const FDOD: u64 = 0xB8;
/// Vendor-specific component capabilities, lower and upper parts.
const LVSCC: u64 = 0xC4;
const UVSCC: u64 = 0xC8;

/// FDOC selecting the component section's first dword, FLCOMP.
const FDOC_FLCOMP: u32 = 0x1000;
/// FLCOMP's density field: 5 is sixteen megabytes.
const FLCOMP_16M: u32 = 0x5;
/// 4 KiB erase with opcode 20h, writes sixty-four bytes at a time. An erase
/// opcode here is what tells a driver the hardware sequencer can erase; with
/// none, Linux's decides erases need the software sequencer, which this
/// generation does not have, and refuses the controller: "software sequencer
/// not supported, but required".
const VSCC: u32 = 0x0000_2005;

const FDONE: u32 = 1 << 0;
const FCERR: u32 = 1 << 1;
const H_AEL: u32 = 1 << 2;
const FDOPSS: u32 = 1 << 13;
const FDV: u32 = 1 << 14;
const FLOCKDN: u32 = 1 << 15;
const FGO: u32 = 1 << 16;
/// The bits software writes: cycle, byte count, SMI enable.
const CONTROL: u32 = 0xBF3E_0000;

const CYCLE_READ: u32 = 0;
const CYCLE_WRITE: u32 = 2;
const CYCLE_ERASE_4K: u32 = 3;
const CYCLE_ERASE_64K: u32 = 4;
const CYCLE_JEDEC_ID: u32 = 6;

/// A Winbond W25Q128: sixteen megabytes, the part boards of this kind carry.
const JEDEC_ID: u32 = 0x0018_40EF;

/// The flash the controller reaches, and the file that keeps part of it.
pub struct Part {
    ptr: *mut u8,
    len: usize,
    writable: Range<usize>,
    file: Option<File>,
}

impl Part {
    /// # Safety
    /// `ptr` is `len` bytes that stay mapped for as long as the controller
    /// does, and nothing else writes them.
    pub unsafe fn new(ptr: *mut u8, len: usize, writable: Range<usize>, file: Option<File>) -> Self {
        Part {
            ptr,
            len,
            writable,
            file,
        }
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: see `new`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn persist(&mut self, at: usize, n: usize) {
        let base = self.writable.start;
        let data = self.bytes()[at..at + n].to_vec();
        if let Some(f) = &self.file {
            if let Err(e) = f.write_all_at(&data, (at - base) as u64) {
                eprintln!("beemu: spi: the variable store could not be saved: {e}");
            }
        }
    }
}

pub struct Spi {
    config: [u32; 64],
    sizing: bool,
    status: u32,
    control: u32,
    faddr: u32,
    fdata: [u32; 16],
    fdoc: u32,
    part: Option<Part>,
}

impl Spi {
    pub fn new() -> Self {
        let mut config = [0u32; 64];
        config[0] = 0x8086 | (0xA324 << 16);
        config[1] = 0x0000_0402; // memory space on, INTx off
        config[2] = 0x0C80_0000; // serial bus controller, other
        config[4] = SPIBAR as u32; // BAR0, 32-bit memory
        config[11] = BOARD_SUBSYSTEM;
        // BIOS decode enable, and BIOS control: write protection on and
        // locked, as a board's firmware leaves it. The firmware's own writes
        // are its business; what this says is what an operating system that
        // looks at the controller is told, which is that it may not.
        config[0xD8 / 4] = 0x0000_FFCF;
        config[0xDC / 4] = 0x1000_08AA;
        Spi {
            config,
            sizing: false,
            status: FDOPSS | FDV | FLOCKDN,
            control: 0,
            faddr: 0,
            fdata: [0; 16],
            fdoc: 0,
            part: None,
        }
    }

    pub fn with_identity(mut self, id: Identity) -> Self {
        id.apply(&mut self.config);
        self
    }

    /// Connect the flash part, once it exists.
    pub fn attach(&mut self, part: Part) {
        self.part = Some(part);
    }

    fn region_len(&self) -> usize {
        self.part.as_ref().map_or(16 << 20, |p| p.len)
    }

    fn register(&self, off: u64) -> u32 {
        let limit = ((self.region_len() - 1) >> 12) as u32;
        let protected_from = self.part.as_ref().map_or(0, |p| p.writable.end >> 12) as u32;
        match off {
            // The BIOS region: everything after the descriptor's page.
            BFPREG => limit << 16 | 1,
            HSFSTS_CTL => self.status | self.control,
            FADDR => self.faddr,
            FDATA..FDATA_END => self.fdata[((off - FDATA) / 4) as usize],
            // The BIOS region readable and writable by the host.
            FRACC => 0x0000_0202,
            // Region 0 is the descriptor, the first page; region 1, the
            // BIOS, is the rest; the others are unused. As the part's own
            // descriptor says.
            FREG0 => 0,
            o if o == FREG0 + 4 => limit << 16 | 1,
            o if (FREG0..FREG0 + FREG_COUNT * 4).contains(&o) => 0x0000_7FFF,
            // Protected range 0: everything above the variable store,
            // write-protected.
            PR0 => 1 << 31 | limit << 16 | protected_from,
            FDOC => self.fdoc,
            FDOD if self.fdoc == FDOC_FLCOMP => FLCOMP_16M,
            LVSCC | UVSCC => VSCC,
            _ => 0,
        }
    }

    /// Run the cycle the control register asks for.
    fn go(&mut self) {
        let cycle = (self.control >> 17) & 0xF;
        let count = (((self.control >> 24) & 0x3F) + 1) as usize;
        let at = (self.faddr & 0x07FF_FFFF) as usize;
        let ok = match cycle {
            CYCLE_READ => self.read(at, count),
            CYCLE_WRITE => self.program(at, count),
            CYCLE_ERASE_4K => self.erase(at & !0xFFF, 0x1000),
            CYCLE_ERASE_64K => self.erase(at & !0xFFFF, 0x1_0000),
            CYCLE_JEDEC_ID => {
                self.fdata[0] = JEDEC_ID;
                true
            }
            _ => false,
        };
        self.status |= FDONE;
        if !ok {
            self.status |= FCERR;
        }
    }

    fn read(&mut self, at: usize, n: usize) -> bool {
        let Some(p) = self.part.as_mut() else {
            return false;
        };
        if at + n > p.len {
            return false;
        }
        let mut bytes = [0u8; 64];
        bytes[..n].copy_from_slice(&p.bytes()[at..at + n]);
        for (i, w) in self.fdata.iter_mut().enumerate() {
            *w = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        }
        true
    }

    fn writable(&mut self, at: usize, n: usize) -> Option<&mut Part> {
        match self.part.as_mut() {
            Some(p) if at >= p.writable.start && at + n <= p.writable.end => Some(p),
            Some(_) => {
                // A protected range: refused, and logged as an access error.
                self.status |= H_AEL;
                None
            }
            None => None,
        }
    }

    fn program(&mut self, at: usize, n: usize) -> bool {
        let mut data = [0u8; 64];
        for (i, w) in self.fdata.iter().enumerate() {
            data[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let Some(p) = self.writable(at, n) else {
            return false;
        };
        // Programming flash can only clear bits; setting them is what an
        // erase is for.
        for (b, d) in p.bytes()[at..at + n].iter_mut().zip(&data[..n]) {
            *b &= d;
        }
        p.persist(at, n);
        true
    }

    fn erase(&mut self, at: usize, n: usize) -> bool {
        let Some(p) = self.writable(at, n) else {
            return false;
        };
        p.bytes()[at..at + n].fill(0xFF);
        p.persist(at, n);
        true
    }
}

impl Default for Spi {
    fn default() -> Self {
        Self::new()
    }
}

impl Mmio for Spi {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        let word = self.register(offset & !3);
        let v = u64::from(word) >> ((offset & 3) * 8);
        match len {
            1 => v & 0xFF,
            2 => v & 0xFFFF,
            8 => v | u64::from(self.register((offset & !3) + 4)) << 32,
            _ => v & 0xFFFF_FFFF,
        }
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        let off = offset & !3;
        let v = (val << ((offset & 3) * 8)) as u32;
        let mask: u32 = match len {
            1 => 0xFF << ((offset & 3) * 8),
            2 => 0xFFFF << ((offset & 3) * 8),
            _ => 0xFFFF_FFFF,
        };
        match off {
            HSFSTS_CTL => {
                // The status bits clear by being written as ones.
                self.status &= !(v & mask & (FDONE | FCERR | H_AEL));
                if mask & CONTROL != 0 {
                    self.control = (self.control & !(mask & CONTROL)) | (v & mask & CONTROL);
                }
                if v & mask & FGO != 0 {
                    self.go();
                }
            }
            FADDR => self.faddr = (self.faddr & !mask) | (v & mask),
            FDOC => self.fdoc = ((self.fdoc & !mask) | (v & mask)) & 0x7FFC,
            FDATA..FDATA_END => {
                let w = &mut self.fdata[((off - FDATA) / 4) as usize];
                *w = (*w & !mask) | (v & mask);
            }
            _ => {}
        }
        if len == 8 {
            self.mmio_write(offset + 4, 4, val >> 32);
        }
    }
}

impl PciDevice for Spi {
    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset / 4) as usize;
        if i == 4 && self.sizing {
            return !(BAR_LEN as u32 - 1);
        }
        self.config.get(i).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        match offset / 4 {
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0x0406),
            4 => self.sizing = val == 0xFFFF_FFFF,
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        SLOT
    }

    fn name(&self) -> &str {
        "SPI controller"
    }
}

/// The controller as the PCI bus sees it, sharing the one model with its
/// registers.
pub struct SpiPci(pub std::rc::Rc<std::cell::RefCell<Spi>>);

impl PciDevice for SpiPci {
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
        "SPI controller"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controller(part: &mut Vec<u8>, file: Option<File>) -> Spi {
        let mut s = Spi::new();
        // SAFETY: `part` outlives the controller in every test.
        s.attach(unsafe { Part::new(part.as_mut_ptr(), part.len(), 0..0x4_0000, file) });
        s
    }

    fn cycle(s: &mut Spi, kind: u32, at: u32, n: u32) -> u32 {
        s.mmio_write(FADDR, 4, u64::from(at));
        s.mmio_write(HSFSTS_CTL, 4, u64::from(FGO | kind << 17 | (n - 1) << 24));
        let st = s.mmio_read(HSFSTS_CTL, 4) as u32;
        s.mmio_write(HSFSTS_CTL, 4, u64::from(FDONE | FCERR | H_AEL));
        st
    }

    #[test]
    fn erase_program_read() {
        let mut part = vec![0u8; 16 << 20];
        let mut s = controller(&mut part, None);
        assert_eq!(cycle(&mut s, CYCLE_ERASE_4K, 0x1000, 1) & (FDONE | FCERR), FDONE);
        assert!(part[0x1000..0x2000].iter().all(|&b| b == 0xFF));
        for i in 0..16 {
            s.mmio_write(FDATA + i * 4, 4, 0x0403_0201 + (i << 24));
        }
        assert_eq!(cycle(&mut s, CYCLE_WRITE, 0x1010, 64) & FCERR, 0);
        assert_eq!(&part[0x1010..0x1014], &[1, 2, 3, 4]);
        // Read it back through the controller.
        s.mmio_write(FDATA, 4, 0);
        assert_eq!(cycle(&mut s, CYCLE_READ, 0x1010, 8) & FCERR, 0);
        assert_eq!(s.mmio_read(FDATA, 4), 0x0403_0201);
    }

    #[test]
    fn programming_only_clears_bits() {
        let mut part = vec![0xFFu8; 16 << 20];
        let mut s = controller(&mut part, None);
        s.mmio_write(FDATA, 4, 0xF0);
        cycle(&mut s, CYCLE_WRITE, 0, 1);
        s.mmio_write(FDATA, 4, 0x0F);
        cycle(&mut s, CYCLE_WRITE, 0, 1);
        assert_eq!(part[0], 0);
    }

    #[test]
    fn the_code_is_protected() {
        let mut part = vec![0x55u8; 16 << 20];
        let mut s = controller(&mut part, None);
        let st = cycle(&mut s, CYCLE_ERASE_4K, 0x10_0000, 1);
        assert_ne!(st & FCERR, 0);
        assert_ne!(st & H_AEL, 0);
        assert_eq!(part[0x10_0000], 0x55);
        // The protected range says so.
        let pr0 = s.mmio_read(PR0, 4) as u32;
        assert_ne!(pr0 & 1 << 31, 0);
        assert_eq!(pr0 & 0x7FFF, 0x40);
    }

    #[test]
    fn the_store_is_kept_in_its_file() {
        let path = std::env::temp_dir().join(format!("beemu-spi-{}.bin", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let mut part = vec![0xFFu8; 16 << 20];
        let mut s = controller(&mut part, Some(file));
        s.mmio_write(FDATA, 4, 0x4D45_4542);
        cycle(&mut s, CYCLE_WRITE, 0x2000, 4);
        drop(s);
        let kept = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(&kept[0x2000..0x2004], b"BEEM");
    }

    #[test]
    fn the_part_says_what_it_is() {
        let mut part = vec![0u8; 16 << 20];
        let mut s = controller(&mut part, None);
        cycle(&mut s, CYCLE_JEDEC_ID, 0, 3);
        assert_eq!(s.mmio_read(FDATA, 4) & 0xFF_FFFF, 0x18_40EF);
        assert_eq!(s.mmio_read(BFPREG, 4), 0x0FFF_0001);
        // Its size, through the descriptor window.
        s.mmio_write(FDOC, 4, u64::from(FDOC_FLCOMP));
        assert_eq!(s.mmio_read(FDOD, 4) & 0xF, 5);
        // And that the hardware sequencer erases it.
        assert_ne!(s.mmio_read(LVSCC, 4) & 0xFF00, 0);
        assert_ne!(s.mmio_read(UVSCC, 4) & 0xFF00, 0);
    }
}
