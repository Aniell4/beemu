//! IDE/ATA disk controller (PIO mode, LBA28).
//!
//! Primary controller at I/O ports 0x1F0-0x1F7 and 0x3F6 (control/alt-status).
//! Supports LBA28 PIO data transfer: the guest programs the sector address,
//! issues the READ SECTORS command, then reads 256 16-bit words via the data
//! register (port 0x1F0). Each sector is 512 bytes.
//!
//! Phase 2g implements read-only LBA28 PIO. Write support and multi-sector
//! transfers are deferred.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_mem::Pio;
use crate::Device;

/// ATA register offsets from the base port (0x1F0 for primary).
const REG_DATA: u16 = 0; // Read/Write data (16-bit)
const REG_ERROR: u16 = 1; // Read: error features
const REG_FEATURES: u16 = 1; // Write: features
const REG_SECTOR_COUNT: u16 = 2;
const REG_LBA_LOW: u16 = 3;
const REG_LBA_MID: u16 = 4;
const REG_LBA_HIGH: u16 = 5;
const REG_DEVICE: u16 = 6; // Device/head register
const REG_STATUS: u16 = 7; // Read: status
const REG_COMMAND: u16 = 7; // Write: command

/// Control register (0x3F6 for primary).
const REG_CONTROL: u16 = 0x3F6 - 0x1F0; // Offset from base (0x206)

/// Status register bits.
const STS_ERR: u8 = 0x01; // Error
const STS_DRQ: u8 = 0x08; // Data Request (ready to transfer)
const STS_DRDY: u8 = 0x40; // Device ready

/// ATA commands.
const CMD_READ_SECTORS: u8 = 0x20;
const CMD_WRITE_SECTORS: u8 = 0x30;
const CMD_IDENTIFY_DEVICE: u8 = 0xEC;

/// IDE/ATA disk controller with a backing disk image.
pub struct IdeController {
    /// Disk image (raw 512-byte sectors).
    disk: Vec<u8>,
    /// Programmed LBA (28-bit).
    lba: u32,
    /// Sector count for the current command.
    sector_count: u8,
    /// Device/head register value.
    device_reg: u8,
    /// Status register.
    status: u8,
    /// Error register.
    error: u8,
    /// Command in progress.
    active_command: u8,
    /// Data buffer for the current transfer (512 bytes = 256 words).
    data_buf: [u16; 256],
    /// Index into the data buffer (in words).
    data_index: usize,
    /// Whether a data transfer is in progress.
    transfer_active: bool,
}

impl IdeController {
    /// Create a primary IDE controller (base 0x1F0) with a disk image.
    pub fn primary(disk: Vec<u8>) -> Self {
        Self {
            disk,
            lba: 0,
            sector_count: 0,
            device_reg: 0,
            status: STS_DRDY, // Ready, not busy
            error: 0,
            active_command: 0,
            data_buf: [0; 256],
            data_index: 0,
            transfer_active: false,
        }
    }

    /// Create a controller with an empty disk of `n_sectors` sectors.
    pub fn with_size(n_sectors: u32) -> Self {
        Self::primary(vec![0; n_sectors as usize * 512])
    }

    fn disk_sectors(&self) -> u32 {
        (self.disk.len() / 512) as u32
    }

    /// Load a sector from the disk image into the data buffer.
    fn load_sector(&mut self) {
        let sector_offset = self.lba as usize * 512;
        if sector_offset + 512 > self.disk.len() {
            self.status = STS_ERR | STS_DRDY;
            self.error = 0x04; // ABRT
            self.transfer_active = false;
            return;
        }
        for i in 0..256 {
            let off = sector_offset + i * 2;
            self.data_buf[i] = u16::from_le_bytes([self.disk[off], self.disk[off + 1]]);
        }
        self.data_index = 0;
        self.status = STS_DRQ | STS_DRDY; // Data ready, not busy
        self.transfer_active = true;
    }

    /// Execute an ATA command.
    fn exec_command(&mut self, cmd: u8) {
        self.active_command = cmd;
        match cmd {
            CMD_READ_SECTORS => {
                // LBA28: read `sector_count` sectors starting at `lba`.
                // Phase 2g: single-sector read (sector_count is stored but we
                // transfer one sector at a time).
                self.load_sector();
            }
            CMD_IDENTIFY_DEVICE => {
                // Return the IDENTIFY DEVICE data (512 bytes = 256 words).
                self.fill_identify_data();
                self.data_index = 0;
                self.status = STS_DRQ | STS_DRDY;
                self.transfer_active = true;
            }
            CMD_WRITE_SECTORS => {
                // Phase 2g: defer write support. Signal DRQ to accept data
                // but don't actually write.
                self.data_index = 0;
                self.status = STS_DRQ | STS_DRDY;
                self.transfer_active = true;
            }
            _ => {
                self.status = STS_ERR | STS_DRDY;
                self.error = 0x04; // ABRT: unknown command
            }
        }
    }

    /// Fill the data buffer with IDENTIFY DEVICE response data.
    fn fill_identify_data(&mut self) {
        self.data_buf.fill(0);
        // Word 0: general configuration (0x0040 = non-removable, not ATAPI)
        self.data_buf[0] = 0x0040;
        // Words 1-2: obsolete cylinders
        // Words 3: obsolete
        // Words 4: obsolete
        // Words 5-6: obsolete
        // Word 10-19: serial number (20 ASCII chars, padded with spaces)
        let serial = b"BEEMU0000001        ";
        assert_eq!(serial.len(), 20);
        for i in 0..10 {
            self.data_buf[10 + i] = u16::from_be_bytes([serial[i * 2], serial[i * 2 + 1]]);
        }
        // Words 23-26: firmware revision (8 ASCII chars)
        let fw = b"0.01    ";
        assert_eq!(fw.len(), 8);
        for i in 0..4 {
            self.data_buf[23 + i] = u16::from_be_bytes([fw[i * 2], fw[i * 2 + 1]]);
        }
        // Words 27-46: model number (40 ASCII chars)
        let model = b"beemu Virtual HDD                      "; // 38 chars
        let mut model40 = [b' '; 40];
        model40[..model.len()].copy_from_slice(model);
        for i in 0..20 {
            self.data_buf[27 + i] = u16::from_be_bytes([model40[i * 2], model40[i * 2 + 1]]);
        }
        // Word 47: max sectors per interrupt (0x8001 = 1 sector)
        self.data_buf[47] = 0x8001;
        // Word 49: capabilities (0x0200 = LBA supported)
        self.data_buf[49] = 0x0200;
        // Word 50: reserved
        // Word 53: field validity (0x01 = words 54-58 valid)
        self.data_buf[53] = 0x0001;
        // Words 54-58: current CHS geometry (not used with LBA, but valid)
        self.data_buf[54] = 0x3FFF; // cylinders
        self.data_buf[55] = 16; // heads
        self.data_buf[56] = 255; // sectors per track
        // Word 57-58: current capacity in sectors (LBA)
        let sectors = self.disk_sectors();
        self.data_buf[57] = (sectors & 0xFFFF) as u16;
        self.data_buf[58] = (sectors >> 16) as u16;
        // Word 60-61: total user addressable sectors (LBA28)
        self.data_buf[60] = (sectors & 0xFFFF) as u16;
        self.data_buf[61] = (sectors >> 16) as u16;
        // Word 63: Multiword DMA modes (0x0000 = none)
        // Word 64-65: PIO modes (0x0200 = PIO4)
        self.data_buf[64] = 0x0002;
        // Word 80: major version (0x0070 = ATA-4/5/6)
        self.data_buf[80] = 0x0070;
        // Word 81: minor version
        self.data_buf[81] = 0x00;
        // Word 82: supported features
        self.data_buf[82] = 0x0000;
        // Word 83: supported features
        self.data_buf[83] = 0x0000;
        // Word 255: checksum (0xA5 = valid, 0x00 = don't care)
        self.data_buf[255] = 0x0000;
    }

    /// Read a 16-bit data word from the data register. When the buffer is
    /// exhausted, the transfer completes and DRQ clears.
    fn data_read(&mut self) -> u16 {
        if !self.transfer_active {
            return 0;
        }
        let val = self.data_buf[self.data_index];
        self.data_index += 1;
        if self.data_index >= 256 {
            // Transfer complete.
            self.transfer_active = false;
            self.status = STS_DRDY;
        }
        val
    }

    /// Write a 16-bit data word to the data register.
    fn data_write(&mut self, val: u16) {
        if !self.transfer_active {
            return;
        }
        self.data_buf[self.data_index] = val;
        self.data_index += 1;
        if self.data_index >= 256 && self.active_command == CMD_WRITE_SECTORS {
            // Write the sector to disk.
            let sector_offset = self.lba as usize * 512;
            if sector_offset + 512 <= self.disk.len() {
                for i in 0..256 {
                    let off = sector_offset + i * 2;
                    let bytes = self.data_buf[i].to_le_bytes();
                    self.disk[off] = bytes[0];
                    self.disk[off + 1] = bytes[1];
                }
            }
            self.transfer_active = false;
            self.status = STS_DRDY;
        }
    }
}

impl Pio for IdeController {
    fn pio_read(&mut self, port: u16, len: u8) -> u64 {
        let reg = port; // port is already offset from base (registered at base)
        match reg {
            REG_DATA if len == 2 => self.data_read() as u64,
            REG_DATA if len == 1 => {
                // Low byte of the data word (rare; used by some BIOSes).
                self.data_read() as u64 & 0xFF
            }
            REG_ERROR => self.error as u64,
            REG_SECTOR_COUNT => self.sector_count as u64,
            REG_LBA_LOW => (self.lba & 0xFF) as u64,
            REG_LBA_MID => ((self.lba >> 8) & 0xFF) as u64,
            REG_LBA_HIGH => ((self.lba >> 16) & 0xFF) as u64,
            REG_DEVICE => self.device_reg as u64,
            REG_STATUS => {
                // Reading status clears any pending interrupt (we don't
                // generate IRQs in Phase 2g).
                self.status as u64
            }
            REG_CONTROL => {
                // Alternate status (same as status, doesn't clear IRQ).
                self.status as u64
            }
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        let reg = port;
        match reg {
            REG_DATA if _len == 2 => self.data_write(val as u16),
            REG_DATA if _len == 1 => self.data_write((v as u16) | ((v as u16) << 8)),
            REG_FEATURES => { /* accept and ignore */ }
            REG_SECTOR_COUNT => self.sector_count = v,
            REG_LBA_LOW => {
                self.lba = (self.lba & !0xFF) | v as u32;
            }
            REG_LBA_MID => {
                self.lba = (self.lba & !0xFF00) | (v as u32) << 8;
            }
            REG_LBA_HIGH => {
                self.lba = (self.lba & !0xFF0000) | (v as u32) << 16;
            }
            REG_DEVICE => {
                // Bit 6 = LBA mode, bits 3:0 = LBA bits 27:24
                self.device_reg = v;
                if v & 0x40 != 0 {
                    // LBA mode: extract LBA[27:24] from bits 3:0
                    self.lba = (self.lba & 0x00FFFFFF) | ((v as u32 & 0x0F) << 24);
                }
            }
            REG_COMMAND => self.exec_command(v),
            REG_CONTROL => { /* control register: accept and ignore */ }
            _ => {}
        }
    }
}

impl Device for IdeController {
    fn name(&self) -> &str {
        "IDE/ATA controller (primary)"
    }
    fn reset(&mut self) {
        self.lba = 0;
        self.sector_count = 0;
        self.device_reg = 0;
        self.status = STS_DRDY;
        self.error = 0;
        self.active_command = 0;
        self.data_buf.fill(0);
        self.data_index = 0;
        self.transfer_active = false;
    }
}

/// A shared (Rc<RefCell>) IDE controller for registering with the PIO bus.
#[allow(dead_code)]
pub fn shared_ide(disk: Vec<u8>) -> Rc<RefCell<IdeController>> {
    Rc::new(RefCell::new(IdeController::primary(disk)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::Pio;

    /// Create a test disk with known sector data.
    fn make_disk() -> Vec<u8> {
        let mut disk = vec![0u8; 512 * 4]; // 4 sectors
        // Sector 0: fill with 0xAA pattern
        for b in &mut disk[0..512] {
            *b = 0xAA;
        }
        // Sector 1: fill with 0x42 pattern
        for b in &mut disk[512..1024] {
            *b = 0x42;
        }
        // Sector 2: fill with a known pattern (word 0 = 0xDEAD, word 1 = 0xBEEF)
        // Stored little-endian: 0xDEAD = [0xAD, 0xDE], 0xBEEF = [0xEF, 0xBE]
        disk[1024] = 0xAD;
        disk[1025] = 0xDE;
        disk[1026] = 0xEF;
        disk[1027] = 0xBE;
        disk
    }

    #[test]
    fn status_starts_ready() {
        let mut ide = IdeController::with_size(4);
        assert_eq!(ide.pio_read(REG_STATUS, 1), STS_DRDY as u64);
    }

    #[test]
    fn read_sector_lba28() {
        let mut ide = IdeController::primary(make_disk());

        // Program LBA = 0, sector count = 1
        ide.pio_write(REG_SECTOR_COUNT, 1, 1);
        ide.pio_write(REG_LBA_LOW, 1, 0x00);
        ide.pio_write(REG_LBA_MID, 1, 0x00);
        ide.pio_write(REG_LBA_HIGH, 1, 0x00);
        ide.pio_write(REG_DEVICE, 1, 0xE0); // LBA mode, drive 0, LBA[27:24]=0

        // Issue READ SECTORS command
        ide.pio_write(REG_COMMAND, 1, CMD_READ_SECTORS as u64);

        // Status should now have DRQ set
        assert_eq!(ide.pio_read(REG_STATUS, 1) & STS_DRQ as u64, STS_DRQ as u64);

        // Read 256 words — all should be 0xAAAA
        for i in 0..256 {
            let word = ide.pio_read(REG_DATA, 2);
            assert_eq!(word, 0xAAAA, "word {} should be 0xAAAA", i);
        }

        // After reading all data, DRQ should clear
        assert_eq!(ide.pio_read(REG_STATUS, 1) & STS_DRQ as u64, 0);
    }

    #[test]
    fn read_sector_1() {
        let mut ide = IdeController::primary(make_disk());

        // Program LBA = 1
        ide.pio_write(REG_SECTOR_COUNT, 1, 1);
        ide.pio_write(REG_LBA_LOW, 1, 0x01);
        ide.pio_write(REG_LBA_MID, 1, 0x00);
        ide.pio_write(REG_LBA_HIGH, 1, 0x00);
        ide.pio_write(REG_DEVICE, 1, 0xE0);
        ide.pio_write(REG_COMMAND, 1, CMD_READ_SECTORS as u64);

        // Read first word — should be 0x4242
        let word = ide.pio_read(REG_DATA, 2);
        assert_eq!(word, 0x4242);
    }

    #[test]
    fn read_sector_2_pattern() {
        let mut ide = IdeController::primary(make_disk());

        ide.pio_write(REG_SECTOR_COUNT, 1, 1);
        ide.pio_write(REG_LBA_LOW, 1, 0x02);
        ide.pio_write(REG_DEVICE, 1, 0xE0);
        ide.pio_write(REG_COMMAND, 1, CMD_READ_SECTORS as u64);

        // First word should be 0xDEAD
        assert_eq!(ide.pio_read(REG_DATA, 2), 0xDEAD);
        // Second word should be 0xBEEF
        assert_eq!(ide.pio_read(REG_DATA, 2), 0xBEEF);
    }

    #[test]
    fn identify_device() {
        let mut ide = IdeController::with_size(1024); // 512 KB disk

        ide.pio_write(REG_COMMAND, 1, CMD_IDENTIFY_DEVICE as u64);
        assert_eq!(ide.pio_read(REG_STATUS, 1) & STS_DRQ as u64, STS_DRQ as u64);

        // Word 0: general configuration
        assert_eq!(ide.pio_read(REG_DATA, 2), 0x0040);
        // Word 49: capabilities (LBA bit)
        // Read through words 1-48
        for _ in 1..49 {
            let _ = ide.pio_read(REG_DATA, 2);
        }
        let caps = ide.pio_read(REG_DATA, 2);
        assert_eq!(caps & 0x0200, 0x0200, "LBA should be supported");
    }

    #[test]
    fn identify_device_sector_count() {
        let mut ide = IdeController::with_size(1024);

        ide.pio_write(REG_COMMAND, 1, CMD_IDENTIFY_DEVICE as u64);
        // Read through words 0-59
        for _ in 0..60 {
            let _ = ide.pio_read(REG_DATA, 2);
        }
        // Word 60: low 16 bits of sector count
        let lo = ide.pio_read(REG_DATA, 2);
        // Word 61: high 16 bits
        let hi = ide.pio_read(REG_DATA, 2);
        let sectors = lo | (hi << 16);
        assert_eq!(sectors, 1024);
    }

    #[test]
    fn out_of_range_sector_sets_error() {
        let mut ide = IdeController::with_size(4); // only 4 sectors

        // Try to read sector 100 (out of range)
        ide.pio_write(REG_SECTOR_COUNT, 1, 1);
        ide.pio_write(REG_LBA_LOW, 1, 100);
        ide.pio_write(REG_DEVICE, 1, 0xE0);
        ide.pio_write(REG_COMMAND, 1, CMD_READ_SECTORS as u64);

        // Status should have ERR set
        let status = ide.pio_read(REG_STATUS, 1);
        assert_eq!(status & STS_ERR as u64, STS_ERR as u64);
    }

    #[test]
    fn lba28_full_address() {
        let mut ide = IdeController::primary(make_disk());

        // Program LBA = 0x1234567
        ide.pio_write(REG_SECTOR_COUNT, 1, 1);
        ide.pio_write(REG_LBA_LOW, 1, 0x67);
        ide.pio_write(REG_LBA_MID, 1, 0x45);
        ide.pio_write(REG_LBA_HIGH, 1, 0x23);
        ide.pio_write(REG_DEVICE, 1, 0xE0 | 0x01); // LBA mode, LBA[27:24] = 1

        assert_eq!(ide.lba, 0x1234567);
    }

    #[test]
    fn write_sector() {
        let mut ide = IdeController::with_size(4);

        // Program LBA = 0
        ide.pio_write(REG_SECTOR_COUNT, 1, 1);
        ide.pio_write(REG_LBA_LOW, 1, 0);
        ide.pio_write(REG_DEVICE, 1, 0xE0);
        ide.pio_write(REG_COMMAND, 1, CMD_WRITE_SECTORS as u64);

        // Status should have DRQ set
        assert_eq!(ide.pio_read(REG_STATUS, 1) & STS_DRQ as u64, STS_DRQ as u64);

        // Write 256 words
        for i in 0..256u16 {
            ide.pio_write(REG_DATA, 2, (0xBEEF + i) as u64);
        }

        // After writing, DRQ should clear
        assert_eq!(ide.pio_read(REG_STATUS, 1) & STS_DRQ as u64, 0);

        // Read it back
        ide.pio_write(REG_SECTOR_COUNT, 1, 1);
        ide.pio_write(REG_LBA_LOW, 1, 0);
        ide.pio_write(REG_DEVICE, 1, 0xE0);
        ide.pio_write(REG_COMMAND, 1, CMD_READ_SECTORS as u64);

        for i in 0..256u16 {
            let word = ide.pio_read(REG_DATA, 2);
            assert_eq!(word, (0xBEEF + i) as u64, "word {} mismatch", i);
        }
    }
}
