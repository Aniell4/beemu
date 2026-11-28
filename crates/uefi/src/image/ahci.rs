//! The SATA controller, in AHCI mode: the firmware's driver for the disks
//! and the optical drive on it.
//!
//! Polled. One command slot per port, a command table with room for a
//! transfer of up to four megabytes in one PRD, and the transfer goes
//! straight into the caller's buffer when the controller can reach it.

use crate::mem;
use crate::pci::Function;
use alloc::vec::Vec;
use beemu_uefi::memmap::kind;

const CAP: u64 = 0x00;
const GHC: u64 = 0x04;
const PI: u64 = 0x0C;

const PX_CLB: u64 = 0x00;
const PX_FB: u64 = 0x08;
const PX_IS: u64 = 0x10;
const PX_CMD: u64 = 0x18;
const PX_TFD: u64 = 0x20;
const PX_SIG: u64 = 0x24;
const PX_SSTS: u64 = 0x28;
const PX_SERR: u64 = 0x30;
const PX_CI: u64 = 0x38;

const CMD_ST: u32 = 1 << 0;
const CMD_SUD: u32 = 1 << 1;
const CMD_POD: u32 = 1 << 2;
const CMD_FRE: u32 = 1 << 4;
const CMD_FR: u32 = 1 << 14;
const CMD_CR: u32 = 1 << 15;

const SIG_ATAPI: u32 = 0xEB14_0101;

/// The largest transfer one command takes: a single PRD's limit.
pub const MAX_TRANSFER: usize = 4 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Disk,
    Optical,
}

pub struct Port {
    abar: u64,
    pub index: u32,
    pub kind: Kind,
    pub block_size: u32,
    pub blocks: u64,
    pub model: [u8; 40],
    /// Command list, received FIS area and command table, in one page below
    /// 4 GiB.
    page: u64,
    /// A bounce buffer for transfers the controller cannot reach directly.
    bounce: u64,
    /// Whether the controller takes 64-bit addresses.
    wide: bool,
}

fn r(abar: u64, off: u64) -> u32 {
    // SAFETY: the HBA's registers, identity-mapped.
    unsafe { core::ptr::read_volatile((abar + off) as *const u32) }
}
fn w(abar: u64, off: u64, v: u32) {
    // SAFETY: as above.
    unsafe { core::ptr::write_volatile((abar + off) as *mut u32, v) }
}

impl Port {
    fn reg(&self, off: u64) -> u32 {
        r(self.abar, 0x100 + self.index as u64 * 0x80 + off)
    }
    fn set(&self, off: u64, v: u32) {
        w(self.abar, 0x100 + self.index as u64 * 0x80 + off, v)
    }

    fn stop(&self) {
        self.set(PX_CMD, self.reg(PX_CMD) & !CMD_ST);
        for _ in 0..100_000 {
            if self.reg(PX_CMD) & CMD_CR == 0 {
                break;
            }
            core::hint::spin_loop();
        }
        self.set(PX_CMD, self.reg(PX_CMD) & !CMD_FRE);
        for _ in 0..100_000 {
            if self.reg(PX_CMD) & CMD_FR == 0 {
                break;
            }
            core::hint::spin_loop();
        }
    }

    fn start(&self) {
        self.set(PX_CLB, self.page as u32);
        self.set(PX_CLB + 4, (self.page >> 32) as u32);
        self.set(PX_FB, (self.page + 0x400) as u32);
        self.set(PX_FB + 4, ((self.page + 0x400) >> 32) as u32);
        self.set(PX_SERR, 0xFFFF_FFFF);
        self.set(PX_IS, 0xFFFF_FFFF);
        self.set(PX_CMD, self.reg(PX_CMD) | CMD_SUD | CMD_POD | CMD_FRE);
        self.set(PX_CMD, self.reg(PX_CMD) | CMD_ST);
    }

    /// Run one command: the register FIS's command, LBA and count, the SCSI
    /// command for ATAPI, and the one buffer it moves.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        command: u8,
        lba: u64,
        count: u16,
        packet: Option<&[u8; 12]>,
        buf: u64,
        len: usize,
        write: bool,
    ) -> Result<(), ()> {
        let table = self.page + 0x800;
        // SAFETY: the port's own page, which nothing else uses.
        unsafe {
            core::ptr::write_bytes(table as *mut u8, 0, 0x100);
            let f = table as *mut u8;
            *f = 0x27; // register, host to device
            *f.add(1) = 0x80; // a command, not a control write
            *f.add(2) = command;
            *f.add(3) = if packet.is_some() { 1 } else { 0 }; // DMA, for PACKET
            *f.add(4) = lba as u8;
            *f.add(5) = (lba >> 8) as u8;
            *f.add(6) = (lba >> 16) as u8;
            *f.add(7) = 0x40; // LBA mode
            *f.add(8) = (lba >> 24) as u8;
            *f.add(9) = (lba >> 32) as u8;
            *f.add(10) = (lba >> 40) as u8;
            *f.add(12) = count as u8;
            *f.add(13) = (count >> 8) as u8;
            if let Some(p) = packet {
                core::ptr::copy_nonoverlapping(p.as_ptr(), f.add(0x40), 12);
            }
            if len > 0 {
                let prd = (table + 0x80) as *mut u32;
                prd.write_volatile(buf as u32);
                prd.add(1).write_volatile((buf >> 32) as u32);
                prd.add(3).write_volatile((len as u32 - 1) & 0x3F_FFFF);
            }
            let header = self.page as *mut u32;
            let mut flags = 5u32; // FIS length in dwords
            if packet.is_some() {
                flags |= 1 << 5;
            }
            if write {
                flags |= 1 << 6;
            }
            if len > 0 {
                flags |= 1 << 16;
            }
            header.write_volatile(flags);
            header.add(1).write_volatile(0);
            header.add(2).write_volatile(table as u32);
            header.add(3).write_volatile((table >> 32) as u32);
        }
        self.set(PX_IS, 0xFFFF_FFFF);
        self.set(PX_CI, 1);
        let deadline = crate::time::now_ns() + 30_000_000_000;
        loop {
            if self.reg(PX_CI) & 1 == 0 {
                break;
            }
            if self.reg(PX_IS) & (1 << 30) != 0 || crate::time::now_ns() > deadline {
                self.stop();
                self.start();
                return Err(());
            }
            core::hint::spin_loop();
        }
        if self.reg(PX_TFD) & 0x01 != 0 {
            return Err(());
        }
        Ok(())
    }

    fn identify(&mut self) -> Result<(), ()> {
        let command = if self.kind == Kind::Optical { 0xA1 } else { 0xEC };
        self.run(command, 0, 0, None, self.bounce, 512, false)?;
        // SAFETY: the bounce buffer, just filled.
        let id = unsafe { core::slice::from_raw_parts(self.bounce as *const u16, 256) };
        for (i, word) in id[27..47].iter().enumerate() {
            self.model[i * 2] = (word >> 8) as u8;
            self.model[i * 2 + 1] = *word as u8;
        }
        if self.kind == Kind::Disk {
            self.block_size = 512;
            self.blocks = id[100] as u64 | (id[101] as u64) << 16 | (id[102] as u64) << 32 | (id[103] as u64) << 48;
            if self.blocks == 0 {
                self.blocks = id[60] as u64 | (id[61] as u64) << 16;
            }
        } else {
            self.block_size = 2048;
            self.blocks = self.capacity().unwrap_or(0);
        }
        Ok(())
    }

    /// READ CAPACITY(10): the last block's address and the block size.
    fn capacity(&self) -> Result<u64, ()> {
        let mut p = [0u8; 12];
        p[0] = 0x25;
        self.run(0xA0, 0, 0, Some(&p), self.bounce, 8, false)?;
        // SAFETY: the bounce buffer, just filled.
        let b = unsafe { core::slice::from_raw_parts(self.bounce as *const u8, 8) };
        let last = u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as u64;
        Ok(last + 1)
    }

    /// Read `n` blocks at `lba` into `buf`, which holds at least
    /// `n * block_size` bytes.
    pub fn read(&self, lba: u64, buf: *mut u8, n: usize) -> Result<(), ()> {
        self.transfer(lba, buf, n, false)
    }

    pub fn write(&self, lba: u64, buf: *const u8, n: usize) -> Result<(), ()> {
        if self.kind == Kind::Optical {
            return Err(());
        }
        self.transfer(lba, buf as *mut u8, n, true)
    }

    fn transfer(&self, mut lba: u64, mut buf: *mut u8, mut n: usize, write: bool) -> Result<(), ()> {
        let bs = self.block_size as usize;
        let per = MAX_TRANSFER / bs;
        while n > 0 {
            let k = n.min(per);
            let len = k * bs;
            // The controller needs word alignment and an address it can
            // reach; the bounce buffer is both.
            let end = buf as u64 + len as u64;
            let direct = (buf as usize).is_multiple_of(2) && (self.wide || end <= 0x1_0000_0000);
            let target = if direct { buf as u64 } else { self.bounce };
            if !direct && write {
                // SAFETY: the caller's buffer holds `len` bytes; the bounce
                // buffer is MAX_TRANSFER.
                unsafe { core::ptr::copy_nonoverlapping(buf, self.bounce as *mut u8, len) };
            }
            match (self.kind, write) {
                (Kind::Disk, false) => self.run(0x25, lba, k as u16, None, target, len, false)?,
                (Kind::Disk, true) => self.run(0x35, lba, k as u16, None, target, len, true)?,
                (Kind::Optical, _) => {
                    let mut p = [0u8; 12];
                    p[0] = 0x28;
                    p[2..6].copy_from_slice(&(lba as u32).to_be_bytes());
                    p[7..9].copy_from_slice(&(k as u16).to_be_bytes());
                    self.run(0xA0, 0, 0, Some(&p), target, len, false)?;
                }
            }
            if !direct && !write {
                // SAFETY: as above.
                unsafe { core::ptr::copy_nonoverlapping(self.bounce as *const u8, buf, len) };
            }
            lba += k as u64;
            n -= k;
            // SAFETY: still inside the caller's buffer.
            buf = unsafe { buf.add(len) };
        }
        Ok(())
    }

    pub fn flush(&self) -> Result<(), ()> {
        if self.kind == Kind::Optical {
            return Ok(());
        }
        self.run(0xEA, 0, 0, None, 0, 0, false)
    }
}

/// Bring the controller up and find what is on it.
pub fn init(f: &Function) -> Vec<Port> {
    f.enable();
    let abar = f.bar(5);
    let mut ports = Vec::new();
    if abar == 0 {
        return ports;
    }
    // AHCI mode, which is the only mode it has.
    w(abar, GHC, r(abar, GHC) | 1 << 31);
    let wide = r(abar, CAP) & 1 << 31 != 0;
    let implemented = r(abar, PI);
    for i in 0..32 {
        if implemented & (1 << i) == 0 {
            continue;
        }
        let ssts = r(abar, 0x100 + i as u64 * 0x80 + PX_SSTS);
        if ssts & 0xF != 3 {
            continue;
        }
        let Some(page) = mem::low_pages(kind::BOOT_SERVICES_DATA, 1) else {
            continue;
        };
        let Some(bounce) = mem::low_pages(kind::BOOT_SERVICES_DATA, (MAX_TRANSFER / 4096) as u64) else {
            continue;
        };
        let sig = r(abar, 0x100 + i as u64 * 0x80 + PX_SIG);
        let mut p = Port {
            abar,
            index: i,
            kind: if sig == SIG_ATAPI { Kind::Optical } else { Kind::Disk },
            block_size: 512,
            blocks: 0,
            model: [b' '; 40],
            page,
            bounce,
            wide,
        };
        p.stop();
        p.start();
        if p.identify().is_err() {
            log!("ahci: port {i} did not identify");
            continue;
        }
        log!(
            "ahci: port {i} {:?}, {} blocks of {}",
            p.kind,
            p.blocks,
            p.block_size
        );
        ports.push(p);
    }
    ports
}
