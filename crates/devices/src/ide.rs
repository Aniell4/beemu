//! IDE/ATA disk controller (PIO mode).
//!
//! Primary channel at I/O ports 0x1F0-0x1F7 with the control/alt-status
//! register at 0x3F6. The guest programs the task-file registers, issues a
//! command, and moves each 512-byte block through the data register at 0x1F0
//! — sixteen bits at a time, or thirty-two where the driver has negotiated
//! 32-bit PIO.
//!
//! Only device 0 is attached. A channel with one drive is not a channel with
//! two: reads addressed to the absent device 1 return zero, which is what
//! tells a driver the slot is empty. Answering them would conjure a phantom
//! second disk backed by the same image.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_mem::Pio;
use crate::Device;
use crate::Pic;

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
const STS_DSC: u8 = 0x10; // Device seek complete
const STS_DRDY: u8 = 0x40; // Device ready

/// Error register bits.
const ERR_ABRT: u8 = 0x04; // Command aborted
const ERR_IDNF: u8 = 0x10; // Requested sector not on the medium

/// Device/head register bits.
const DEV_SELECT: u8 = 0x10; // 0 = device 0, 1 = device 1
const DEV_LBA: u8 = 0x40; // LBA addressing rather than CHS

/// Device control register bits.
const CTL_NIEN: u8 = 0x02; // Mask the drive's interrupt
const CTL_SRST: u8 = 0x04; // Software reset
const CTL_HOB: u8 = 0x80; // Read the high-order byte of an LBA48 register

/// ATAPI packet commands (the ATA side of the packet interface).
const CMD_PACKET: u8 = 0xA0;
const CMD_IDENTIFY_PACKET_DEVICE: u8 = 0xA1;

/// Interrupt-reason bits, reported in the sector-count register during a
/// packet command: C/D distinguishes the command phase from the data phase,
/// I/O gives the direction.
const IR_CD: u8 = 0x01;
const IR_IO: u8 = 0x02;

/// Bytes in an ATAPI command descriptor block.
const CDB_LEN: usize = 12;
/// Bytes per CD-ROM logical block.
const CD_BLOCK_SIZE: usize = 2048;

/// SCSI operation codes an optical drive has to answer.
const SCSI_TEST_UNIT_READY: u8 = 0x00;
const SCSI_REQUEST_SENSE: u8 = 0x03;
const SCSI_INQUIRY: u8 = 0x12;
const SCSI_START_STOP_UNIT: u8 = 0x1B;
const SCSI_PREVENT_ALLOW_REMOVAL: u8 = 0x1E;
const SCSI_READ_CAPACITY: u8 = 0x25;
const SCSI_READ_10: u8 = 0x28;
const SCSI_SEEK_10: u8 = 0x2B;
const SCSI_READ_TOC: u8 = 0x43;
const SCSI_GET_CONFIGURATION: u8 = 0x46;
const SCSI_GET_EVENT_STATUS: u8 = 0x4A;
const SCSI_READ_DISC_INFORMATION: u8 = 0x51;
const SCSI_READ_TRACK_INFORMATION: u8 = 0x52;
const SCSI_MODE_SENSE_6: u8 = 0x1A;
const SCSI_MODE_SENSE_10: u8 = 0x5A;
const SCSI_READ_12: u8 = 0xA8;
const SCSI_MECHANISM_STATUS: u8 = 0xBD;

/// Sense keys.
const SENSE_NONE: u8 = 0x00;
const SENSE_ILLEGAL_REQUEST: u8 = 0x05;
/// Additional sense code: invalid command operation code.
const ASC_INVALID_COMMAND: u8 = 0x20;
/// Additional sense code: logical block address out of range.
const ASC_LBA_OUT_OF_RANGE: u8 = 0x21;
/// Additional sense code: invalid field in the command descriptor block.
const ASC_INVALID_FIELD_IN_CDB: u8 = 0x24;
/// Sense key: the medium could not be read.
const SENSE_MEDIUM_ERROR: u8 = 0x03;
/// Additional sense code: unrecovered read error.
const ASC_UNRECOVERED_READ: u8 = 0x11;

/// Mode page 0x2A: CD/DVD capabilities and mechanical status.
const MODE_PAGE_CD_CAPABILITIES: u8 = 0x2A;
/// Page code 0x3F asks for every page the drive has.
const MODE_PAGE_ALL: u8 = 0x3F;
/// Bytes in mode page 0x2A after its two-byte header.
const CAPABILITIES_PAGE_LEN: usize = 0x1C;
/// Read speed reported in mode page 0x2A, in KB/s. 1x is 176 KB/s, so this is
/// a 16x drive.
const READ_SPEED_KBPS: u16 = 176 * 16;

/// ATA commands.
const CMD_NOP: u8 = 0x00;
const CMD_READ_SECTORS: u8 = 0x20;
const CMD_READ_SECTORS_NORETRY: u8 = 0x21;
const CMD_READ_SECTORS_EXT: u8 = 0x24;
const CMD_READ_MULTIPLE_EXT: u8 = 0x29;
const CMD_WRITE_SECTORS: u8 = 0x30;
const CMD_WRITE_SECTORS_NORETRY: u8 = 0x31;
const CMD_WRITE_SECTORS_EXT: u8 = 0x34;
const CMD_WRITE_MULTIPLE_EXT: u8 = 0x39;
const CMD_READ_VERIFY: u8 = 0x40;
const CMD_READ_VERIFY_NORETRY: u8 = 0x41;
const CMD_READ_VERIFY_EXT: u8 = 0x42;
const CMD_INIT_DEV_PARAMS: u8 = 0x91;
const CMD_READ_MULTIPLE: u8 = 0xC4;
const CMD_WRITE_MULTIPLE: u8 = 0xC5;
const CMD_SET_MULTIPLE_MODE: u8 = 0xC6;
const CMD_STANDBY_IMMEDIATE: u8 = 0xE0;
const CMD_IDLE_IMMEDIATE: u8 = 0xE1;
const CMD_CHECK_POWER_MODE: u8 = 0xE5;
const CMD_FLUSH_CACHE: u8 = 0xE7;
const CMD_FLUSH_CACHE_EXT: u8 = 0xEA;
const CMD_IDENTIFY_DEVICE: u8 = 0xEC;
const CMD_SET_FEATURES: u8 = 0xEF;

/// Bytes per sector.
const SECTOR_SIZE: usize = 512;

/// One task-file register.
///
/// Every address register on an ATA drive is two bytes deep. A write pushes
/// the old contents into the high-order half, which is how a 48-bit sector
/// address is programmed through eight-bit registers: the driver writes each
/// register twice, high byte first, and reads the high half back by setting
/// HOB in the control register.
#[derive(Default, Clone, Copy)]
struct TaskFileReg {
    cur: u8,
    prev: u8,
}

impl TaskFileReg {
    fn write(&mut self, v: u8) {
        self.prev = self.cur;
        self.cur = v;
    }
    fn read(&self, hob: bool) -> u8 {
        if hob {
            self.prev
        } else {
            self.cur
        }
    }
    fn set(&mut self, v: u8) {
        self.cur = v;
        self.prev = 0;
    }
}

/// What is attached: a fixed disk speaking ATA, or an optical drive speaking
/// SCSI through the ATA packet interface. An ISO image is a CD, and saying so
/// is what lets a guest's optical-media logic — mounting the boot medium,
/// reading a TOC — work as designed instead of against a disk that lies about
/// what it is.
#[derive(PartialEq, Clone, Copy)]
enum Medium {
    Disk,
    Cdrom,
}

/// What the drive is doing with the data register right now.
#[derive(PartialEq, Clone, Copy)]
enum Transfer {
    /// No block in the buffer; the data register reads as zero.
    Idle,
    /// A block is waiting to be read by the host.
    ToHost,
    /// The drive is waiting for the host to fill a block.
    FromHost,
}

/// IDE/ATA disk controller with a backing disk image.
pub struct IdeController {
    /// What the drive is backed by.
    ///
    /// Behind a trait rather than a buffer of bytes: a disk the guest believes
    /// is a hundred gigabytes was a hundred gigabytes of this process's memory,
    /// and nothing written to it outlived the run. An install needs both of
    /// those to be untrue. See [`crate::disk`].
    disk: Box<dyn crate::disk::Disk>,
    /// Task-file registers as the guest last wrote them.
    features: TaskFileReg,
    sector_count: TaskFileReg,
    lba_low: TaskFileReg,
    lba_mid: TaskFileReg,
    lba_high: TaskFileReg,
    /// Device/head register value.
    device_reg: u8,
    /// Status register.
    status: u8,
    /// Error register.
    error: u8,
    /// Command in progress.
    active_command: u8,
    /// Bytes staged for the current data phase: one sector for ATA, one
    /// byte-count-limited chunk of a SCSI response for ATAPI.
    xfer: Vec<u8>,
    /// How far the host has moved through `xfer`, in bytes.
    xfer_pos: usize,
    /// Whether this is a disk or an optical drive.
    medium: Medium,
    /// ATAPI: the SCSI response being handed over a block at a time.
    packet_rest: Vec<u8>,
    /// How far through `packet_rest` the host has been given.
    packet_pos: usize,
    /// ATAPI: the host's byte-count limit for one data block, from the
    /// cylinder registers of the PACKET command.
    byte_limit: u16,
    /// ATAPI: sense data for the next REQUEST SENSE.
    sense: (u8, u8, u8),
    /// Whether to report every optical read. A guest that stops booting
    /// stopped after some particular read, and which one it was is not
    /// visible from inside the guest once the loader has given up.
    trace: bool,
    /// Direction of the transfer in progress, if any.
    transfer: Transfer,
    /// Sectors still to move, counting the one in the buffer.
    sectors_left: u32,
    /// Sector the buffered block came from (reads) or goes to (writes).
    xfer_lba: u64,
    /// Sectors per DRQ block for the READ/WRITE MULTIPLE commands.
    multi_count: u8,
    /// Interrupt controller and line (IRQ 14 for the primary channel).
    /// A drive that never interrupts looks broken to the kernel: libata
    /// issues a command and waits for the completion interrupt, so without
    /// one every probe times out and the disk is never registered.
    pic: Option<Rc<RefCell<Pic>>>,
    irq: u8,
    /// Device control register: bit 1 (nIEN) masks the drive's interrupt.
    device_control: u8,
    /// Whether the drive is currently asserting INTRQ. Held until the driver
    /// reads the status register, so a command that completes while the
    /// previous interrupt is still unacknowledged doesn't post a second edge.
    irq_pending: bool,
}

impl IdeController {
    /// Create a primary IDE controller (base 0x1F0) with a disk image held in
    /// memory. Convenient for tests and for a machine meant to leave nothing
    /// behind; see [`Self::with_disk`] for one that persists.
    pub fn primary(disk: Vec<u8>) -> Self {
        Self::with_disk(Box::new(crate::disk::MemoryDisk::from_bytes(disk)))
    }

    /// Create a primary IDE controller backed by whatever the caller has —
    /// an image on the host, which is what an installed system needs.
    pub fn with_disk(disk: Box<dyn crate::disk::Disk>) -> Self {
        Self {
            disk,
            features: TaskFileReg::default(),
            sector_count: TaskFileReg::default(),
            lba_low: TaskFileReg::default(),
            lba_mid: TaskFileReg::default(),
            lba_high: TaskFileReg::default(),
            device_reg: 0,
            status: STS_DRDY | STS_DSC,
            error: 0,
            active_command: 0,
            xfer: Vec::new(),
            xfer_pos: 0,
            medium: Medium::Disk,
            packet_rest: Vec::new(),
            packet_pos: 0,
            byte_limit: 0,
            sense: (SENSE_NONE, 0, 0),
            trace: std::env::var_os("BEEMU_CDTRACE").is_some(),
            transfer: Transfer::Idle,
            sectors_left: 0,
            xfer_lba: 0,
            multi_count: 1,
            pic: None,
            irq: 14,
            device_control: 0,
            irq_pending: false,
        }
    }

    /// Attach an optical drive holding `image` instead of a fixed disk.
    pub fn cdrom(image: Vec<u8>) -> Self {
        Self::cdrom_disk(Box::new(crate::disk::MemoryDisk::from_bytes(image)))
    }

    /// An optical drive backed by whatever the caller has.
    ///
    /// Worth having separately because installation media are large: a
    /// Windows image is five gigabytes, and holding it in memory to read a
    /// few hundred megabytes off it costs more than the machine's own RAM.
    pub fn cdrom_disk(disk: Box<dyn crate::disk::Disk>) -> Self {
        let mut dev = Self::with_disk(disk);
        dev.medium = Medium::Cdrom;
        dev
    }

    fn is_atapi(&self) -> bool {
        self.medium == Medium::Cdrom
    }

    /// Attach the interrupt controller so completed commands raise IRQ 14.
    pub fn with_irq(mut self, pic: Rc<RefCell<Pic>>, irq: u8) -> Self {
        self.pic = Some(pic);
        self.irq = irq;
        self
    }

    /// Assert the drive's interrupt unless the guest masked it with nIEN.
    fn raise_irq(&mut self) {
        if self.device_control & CTL_NIEN != 0 || self.irq_pending {
            return;
        }
        self.irq_pending = true;
        if let Some(pic) = &self.pic {
            pic.borrow_mut().raise(self.irq);
        }
    }

    /// Create a controller with an empty disk of `n_sectors` sectors.
    pub fn with_size(n_sectors: u32) -> Self {
        Self::primary(vec![0; n_sectors as usize * SECTOR_SIZE])
    }

    fn disk_sectors(&self) -> u64 {
        self.disk.sectors()
    }

    /// Whether the drive the host has selected is the one that exists.
    fn selected_present(&self) -> bool {
        self.device_reg & DEV_SELECT == 0
    }

    /// Sector address programmed in the task file, LBA28 or LBA48.
    fn programmed_lba(&self, ext: bool) -> u64 {
        let low = self.lba_low.cur as u64
            | (self.lba_mid.cur as u64) << 8
            | (self.lba_high.cur as u64) << 16;
        if ext {
            low | (self.lba_low.prev as u64) << 24
                | (self.lba_mid.prev as u64) << 32
                | (self.lba_high.prev as u64) << 40
        } else {
            low | ((self.device_reg & 0x0F) as u64) << 24
        }
    }

    /// Sector count for the current command. Zero means the maximum: an
    /// eight-bit count of 0 is 256 sectors, a sixteen-bit one is 65536.
    fn programmed_count(&self, ext: bool) -> u32 {
        if ext {
            let n = self.sector_count.cur as u32 | (self.sector_count.prev as u32) << 8;
            if n == 0 { 65536 } else { n }
        } else {
            let n = self.sector_count.cur as u32;
            if n == 0 { 256 } else { n }
        }
    }

    /// Write the address of the sector a command stopped on back into the
    /// task file, which is where a driver looks after an error.
    fn report_lba(&mut self, lba: u64) {
        self.lba_low.set(lba as u8);
        self.lba_mid.set((lba >> 8) as u8);
        self.lba_high.set((lba >> 16) as u8);
    }

    /// Fail the current command.
    fn abort(&mut self, err: u8) {
        self.status = STS_DRDY | STS_DSC | STS_ERR;
        self.error = err;
        self.transfer = Transfer::Idle;
        self.sectors_left = 0;
        self.xfer.clear();
        self.xfer_pos = 0;
        self.packet_rest.clear();
        self.packet_pos = 0;
    }

    /// Finish a command that moved no data.
    fn complete(&mut self) {
        self.status = STS_DRDY | STS_DSC;
        self.error = 0;
        self.transfer = Transfer::Idle;
        self.xfer.clear();
        self.xfer_pos = 0;
    }

    /// Offer `bytes` to the host as one data block.
    fn stage_to_host(&mut self, bytes: Vec<u8>) {
        self.xfer = bytes;
        self.xfer_pos = 0;
        self.transfer = Transfer::ToHost;
        self.status = STS_DRDY | STS_DSC | STS_DRQ;
    }

    /// Load the sector at `xfer_lba` into the buffer and offer it to the host.
    fn begin_read_block(&mut self) {
        if self.xfer_lba >= self.disk.sectors() {
            let lba = self.xfer_lba;
            self.report_lba(lba);
            self.abort(ERR_IDNF);
            return;
        }
        let mut block = vec![0u8; SECTOR_SIZE];
        if self.disk.read(self.xfer_lba, &mut block).is_err() {
            let lba = self.xfer_lba;
            self.report_lba(lba);
            self.abort(ERR_IDNF);
            return;
        }
        self.stage_to_host(block);
    }

    /// Accept the next block from the host.
    fn begin_write_block(&mut self) {
        if self.xfer_lba >= self.disk.sectors() {
            let lba = self.xfer_lba;
            self.report_lba(lba);
            self.abort(ERR_IDNF);
            return;
        }
        self.xfer = vec![0; SECTOR_SIZE];
        self.xfer_pos = 0;
        self.transfer = Transfer::FromHost;
        self.status = STS_DRDY | STS_DSC | STS_DRQ;
    }

    /// Start a PIO transfer of `count` sectors from `lba`.
    fn start_transfer(&mut self, lba: u64, count: u32, to_host: bool) {
        if lba + count as u64 > self.disk_sectors() {
            self.report_lba(lba);
            self.abort(ERR_IDNF);
            self.raise_irq();
            return;
        }
        self.xfer_lba = lba;
        self.sectors_left = count;
        if to_host {
            self.begin_read_block();
            // Data-in interrupts as soon as the first block is ready.
            self.raise_irq();
        } else {
            // Data-out asserts DRQ for the first block without interrupting;
            // the drive interrupts once it has taken the block.
            self.begin_write_block();
        }
    }

    /// Complete a soft reset (the SRST bit going 1 -> 0).
    ///
    /// Drivers identify what is attached by reading the signature the drive
    /// posts after a reset: sector count and LBA-low of 1 with LBA-mid/high
    /// zero mean a plain ATA disk (an ATAPI device answers 0x14/0xEB). Error
    /// register 0x01 reports "diagnostics passed". Without this the channel
    /// looks empty no matter how well the command registers behave.
    fn finish_soft_reset(&mut self) {
        self.sector_count.set(1);
        self.lba_low.set(1);
        // An optical drive answers with 0x14/0xEB in the cylinder registers;
        // that signature is the whole reason a driver knows to speak SCSI to
        // it instead of issuing plain ATA commands.
        let (mid, high) = if self.is_atapi() { (0x14, 0xEB) } else { (0, 0) };
        self.lba_mid.set(mid);
        self.lba_high.set(high);
        self.error = 0x01; // Diagnostics passed
        self.status = STS_DRDY | STS_DSC;
        self.transfer = Transfer::Idle;
        self.sectors_left = 0;
        self.xfer.clear();
        self.xfer_pos = 0;
        self.packet_rest.clear();
        self.packet_pos = 0;
        // A reset leaves device 0 selected.
        self.device_reg &= !DEV_SELECT;
    }

    /// Execute an ATA command.
    fn exec_command(&mut self, cmd: u8) {
        // `BEEMU_IDEDBG` traces the command stream, which is the quickest way
        // to see how far a driver's probe actually gets.
        if beemu_mem::debug_flag!("BEEMU_IDEDBG") {
            eprintln!(
                "IDE cmd={cmd:#04x} lba={:#x} count={} dev={:#04x} ctl={:#04x}",
                self.programmed_lba(false),
                self.sector_count.cur,
                self.device_reg,
                self.device_control
            );
        }
        // Commands addressed to the empty slot go nowhere at all.
        if !self.selected_present() {
            return;
        }
        self.active_command = cmd;
        // An optical drive speaks the packet interface: only a handful of ATA
        // commands mean anything to it, and IDENTIFY DEVICE must fail so the
        // driver falls back to IDENTIFY PACKET DEVICE.
        if self.is_atapi() {
            match cmd {
                CMD_PACKET => self.begin_packet(),
                CMD_IDENTIFY_PACKET_DEVICE => {
                    let data = self.fill_identify_packet();
                    self.stage_to_host(data);
                    self.raise_irq();
                }
                CMD_IDENTIFY_DEVICE => {
                    // Per the spec the drive also re-posts its signature here.
                    self.lba_mid.set(0x14);
                    self.lba_high.set(0xEB);
                    self.abort(ERR_ABRT);
                    self.raise_irq();
                }
                CMD_SET_FEATURES | CMD_FLUSH_CACHE | CMD_CHECK_POWER_MODE => {
                    self.complete();
                    self.raise_irq();
                }
                _ => {
                    self.abort(ERR_ABRT);
                    self.raise_irq();
                }
            }
            return;
        }
        let ext = matches!(
            cmd,
            CMD_READ_SECTORS_EXT
                | CMD_READ_MULTIPLE_EXT
                | CMD_WRITE_SECTORS_EXT
                | CMD_WRITE_MULTIPLE_EXT
                | CMD_READ_VERIFY_EXT
        );
        let lba = self.programmed_lba(ext);
        let count = self.programmed_count(ext);
        match cmd {
            CMD_READ_SECTORS
            | CMD_READ_SECTORS_NORETRY
            | CMD_READ_SECTORS_EXT
            | CMD_READ_MULTIPLE
            | CMD_READ_MULTIPLE_EXT => {
                self.start_transfer(lba, count, true);
                return; // start_transfer decides whether to interrupt
            }
            CMD_WRITE_SECTORS
            | CMD_WRITE_SECTORS_NORETRY
            | CMD_WRITE_SECTORS_EXT
            | CMD_WRITE_MULTIPLE
            | CMD_WRITE_MULTIPLE_EXT => {
                self.start_transfer(lba, count, false);
                return;
            }
            CMD_READ_VERIFY | CMD_READ_VERIFY_NORETRY | CMD_READ_VERIFY_EXT => {
                if lba + count as u64 > self.disk_sectors() {
                    self.report_lba(lba);
                    self.abort(ERR_IDNF);
                } else {
                    self.complete();
                }
            }
            CMD_IDENTIFY_DEVICE => {
                let data = self.fill_identify_data();
                self.sectors_left = 1;
                self.stage_to_host(data);
            }
            CMD_NOP => self.abort(ERR_ABRT),
            CMD_SET_MULTIPLE_MODE => {
                // The block size has to be a power of two we can honour, and
                // IDENTIFY word 47 says that is one sector.
                if self.sector_count.cur == 1 {
                    self.multi_count = 1;
                    self.complete();
                } else {
                    self.abort(ERR_ABRT);
                }
            }
            // Transfer-mode and feature selection: nothing here changes how
            // the drive behaves, but refusing them fails the probe.
            CMD_SET_FEATURES | CMD_INIT_DEV_PARAMS | CMD_FLUSH_CACHE | CMD_FLUSH_CACHE_EXT
            | CMD_STANDBY_IMMEDIATE | CMD_IDLE_IMMEDIATE => self.complete(),
            CMD_CHECK_POWER_MODE => {
                self.complete();
                self.sector_count.set(0xFF); // Active/idle
            }
            _ => self.abort(ERR_ABRT),
        }
        // Every command that reaches here has finished: data is ready, or it
        // failed. Either way the drive interrupts, and libata waits for it.
        self.raise_irq();
    }


    // ---- ATAPI: the packet interface ----

    /// True while the drive is waiting for the host to write the command
    /// descriptor block of a PACKET command.
    fn awaiting_cdb(&self) -> bool {
        self.active_command == CMD_PACKET && self.transfer == Transfer::FromHost
    }

    /// Set the interrupt-reason register (an ATAPI drive reports the phase in
    /// the sector-count register) and the byte count of the current block.
    fn set_phase(&mut self, reason: u8, byte_count: usize) {
        self.sector_count.set(reason);
        self.lba_mid.set(byte_count as u8);
        self.lba_high.set((byte_count >> 8) as u8);
    }

    /// Begin a PACKET command: ask the host for the twelve-byte CDB.
    ///
    /// The command phase is not interrupt-driven — the drive raises DRQ and
    /// the driver writes the CDB straight away.
    fn begin_packet(&mut self) {
        self.byte_limit = self.lba_mid.cur as u16 | (self.lba_high.cur as u16) << 8;
        self.xfer = vec![0; CDB_LEN];
        self.xfer_pos = 0;
        self.transfer = Transfer::FromHost;
        self.error = 0;
        self.status = STS_DRDY | STS_DSC | STS_DRQ;
        self.set_phase(IR_CD, CDB_LEN);
    }

    /// Fail a packet command, recording sense data for the REQUEST SENSE the
    /// driver will issue next.
    fn packet_error(&mut self, key: u8, asc: u8) {
        self.sense = (key, asc, 0);
        self.packet_rest.clear();
        self.packet_pos = 0;
        self.status = STS_DRDY | STS_DSC | STS_ERR;
        // The error register carries the sense key in its high nibble.
        self.error = key << 4;
        self.transfer = Transfer::Idle;
        self.set_phase(IR_CD | IR_IO, 0);
        self.raise_irq();
    }

    /// Finish a packet command that returned no data.
    fn packet_ok(&mut self) {
        self.sense = (SENSE_NONE, 0, 0);
        self.complete();
        self.set_phase(IR_CD | IR_IO, 0);
        self.raise_irq();
    }

    /// Hand `data` back to the host, chunked to the byte-count limit it asked
    /// for. A drive may never exceed that limit in one data block.
    fn packet_data(&mut self, mut data: Vec<u8>, allocation: usize) {
        self.sense = (SENSE_NONE, 0, 0);
        data.truncate(allocation);
        if data.is_empty() {
            self.packet_ok();
            return;
        }
        self.packet_rest = data;
        self.packet_pos = 0;
        self.next_packet_block();
    }

    /// Stage the next chunk of a packet response.
    ///
    /// The response is walked with a cursor rather than being cut up. Cutting
    /// it up is the obvious way to write this and it is quadratic: every block
    /// handed over allocated a fresh copy of everything still to come, so a
    /// single sixty-kilobyte read churned a megabyte of allocation, and
    /// reading a DVD-sized image churned gigabytes. The guest saw a working
    /// disc the whole time; the machine was killed for running out of memory.
    fn next_packet_block(&mut self) {
        // A zero limit means "no limit given"; 64 KB is the most a single
        // block can describe anyway.
        let limit = match self.byte_limit {
            0 => 0xFFFE,
            n => n & !1,
        } as usize;
        let take = (self.packet_rest.len() - self.packet_pos).min(limit);
        let from = self.packet_pos;
        self.packet_pos += take;

        // Reuse the staging buffer's allocation rather than handing over a
        // new one: this runs once per block for the whole length of a disc.
        self.xfer.clear();
        self.xfer.extend_from_slice(&self.packet_rest[from..from + take]);
        self.xfer_pos = 0;
        self.transfer = Transfer::ToHost;
        self.status = STS_DRDY | STS_DSC | STS_DRQ;

        self.set_phase(IR_IO, take);
        self.raise_irq();
    }

    /// A packet data block has been drained.
    fn finish_packet_block(&mut self) {
        if self.packet_pos < self.packet_rest.len() {
            self.next_packet_block();
            return;
        }
        // Nothing more to hand over: let the response go rather than holding
        // its buffer until the next command happens to replace it.
        self.packet_rest = Vec::new();
        self.packet_pos = 0;
        self.complete();
        self.set_phase(IR_CD | IR_IO, 0);
        self.raise_irq();
    }

    /// Number of CD logical blocks on the medium.
    ///
    /// An optical block is four times a disk sector, and the backing store
    /// counts in sectors — so this is a conversion, not a rename. Getting it
    /// wrong reports a disc four times its real length, and a filesystem
    /// driver reading the end of it finds nothing there.
    fn cd_blocks(&self) -> u32 {
        (self.disk.sectors() / (CD_BLOCK_SIZE / SECTOR_SIZE) as u64) as u32
    }

    /// Execute a SCSI command descriptor block.
    fn exec_packet(&mut self, cdb: &[u8]) {
        if beemu_mem::debug_flag!("BEEMU_IDEDBG") {
            eprintln!("ATAPI cdb={:02x?}", &cdb[..cdb.len().min(CDB_LEN)]);
        }
        let op = cdb[0];
        // Allocation length: how much the host is willing to accept. Its
        // position depends on the command group.
        let be16 = |i: usize| (cdb[i] as usize) << 8 | cdb[i + 1] as usize;
        match op {
            SCSI_TEST_UNIT_READY | SCSI_START_STOP_UNIT | SCSI_PREVENT_ALLOW_REMOVAL
            | SCSI_SEEK_10 => self.packet_ok(),
            SCSI_REQUEST_SENSE => {
                let (key, asc, ascq) = self.sense;
                let mut d = vec![0u8; 18];
                d[0] = 0x70; // current error, fixed format
                d[2] = key;
                d[7] = 10; // additional sense length
                d[12] = asc;
                d[13] = ascq;
                let alloc = cdb[4] as usize;
                self.packet_data(d, alloc);
            }
            SCSI_INQUIRY => {
                let mut d = vec![0u8; 36];
                d[0] = 0x05; // peripheral device type: CD/DVD
                d[1] = 0x80; // removable medium
                d[2] = 0x00;
                d[3] = 0x21; // response data format 1, HiSup
                d[4] = 31; // additional length
                // The same drive the IDENTIFY data names. It said "beemu
                // Virtual CD-ROM", which is the first thing any inventory
                // of the machine prints.
                d[8..16].copy_from_slice(b"HL-DT-ST");
                d[16..32].copy_from_slice(b"DVDRAM GH24NSD1 ");
                d[32..36].copy_from_slice(b"LG00");
                let alloc = cdb[4] as usize;
                self.packet_data(d, alloc);
            }
            SCSI_READ_CAPACITY => {
                let last = self.cd_blocks().saturating_sub(1);
                let mut d = vec![0u8; 8];
                d[0..4].copy_from_slice(&last.to_be_bytes());
                d[4..8].copy_from_slice(&(CD_BLOCK_SIZE as u32).to_be_bytes());
                self.packet_data(d, 8);
            }
            SCSI_READ_10 | SCSI_READ_12 => {
                let lba = u32::from_be_bytes([cdb[2], cdb[3], cdb[4], cdb[5]]) as usize;
                let count = if op == SCSI_READ_10 {
                    be16(7)
                } else {
                    u32::from_be_bytes([cdb[6], cdb[7], cdb[8], cdb[9]]) as usize
                };
                let end = lba.saturating_add(count);
                if end > self.cd_blocks() as usize {
                    // Worth saying out loud rather than only in the sense
                    // data: a guest that asks past the end has been told a
                    // wrong size somewhere, and it will report the refusal as
                    // a missing file rather than as the bad geometry it is.
                    eprintln!(
                        "beemu: atapi read past the end — lba {lba} + {count} of {}",
                        self.cd_blocks()
                    );
                    self.packet_error(SENSE_ILLEGAL_REQUEST, ASC_LBA_OUT_OF_RANGE);
                    return;
                }
                // Optical blocks are four disk sectors each; the backing store
                // speaks in sectors.
                let per_block = (CD_BLOCK_SIZE / SECTOR_SIZE) as u64;
                let len = count * CD_BLOCK_SIZE;
                let mut data = vec![0u8; len];
                // A read the host could not serve must not be handed over as
                // the zeroes the buffer already holds: a guest cannot tell
                // that from a file full of zeroes, and goes looking for the
                // fault everywhere except here.
                if let Err(e) = self.disk.read(lba as u64 * per_block, &mut data) {
                    eprintln!("beemu: atapi read of lba {lba} +{count} failed: {e}");
                    self.packet_error(SENSE_MEDIUM_ERROR, ASC_UNRECOVERED_READ);
                    return;
                }
                if self.trace {
                    eprintln!("beemu: atapi read lba {lba} +{count}");
                }
                self.packet_data(data, len);
            }
            SCSI_READ_TOC => {
                // A single-session disc with one data track and a lead-out.
                let msf = cdb[1] & 0x02 != 0;
                let format = cdb[2] & 0x0F;
                let alloc = be16(7);
                let lead_out = self.cd_blocks();
                let addr = |lba: u32| -> [u8; 4] {
                    if msf {
                        // Minute/second/frame, offset by the 2-second lead-in.
                        let f = lba + 150;
                        [0, (f / (60 * 75)) as u8, ((f / 75) % 60) as u8, (f % 75) as u8]
                    } else {
                        lba.to_be_bytes()
                    }
                };
                let mut d = vec![0u8; 4];
                match format {
                    // Formatted TOC: the track descriptors.
                    0 => {
                        d[2] = 1; // first track
                        d[3] = 1; // last track
                        for (track, lba) in [(1u8, 0u32), (0xAA, lead_out)] {
                            d.extend_from_slice(&[0, 0x14, track, 0]);
                            d.extend_from_slice(&addr(lba));
                        }
                    }
                    // Session information: where the last session starts.
                    1 => {
                        d[2] = 1; // first session
                        d[3] = 1; // last session
                        d.extend_from_slice(&[0, 0x14, 1, 0]);
                        d.extend_from_slice(&addr(0));
                    }
                    // Full TOC: the lead-in's raw Q sub-channel.
                    2 => {
                        d[2] = 1;
                        d[3] = 1;
                        let msf_of = |lba: u32| -> [u8; 3] {
                            let f = lba + 150;
                            [(f / (60 * 75)) as u8, ((f / 75) % 60) as u8, (f % 75) as u8]
                        };
                        // POINT A0/A1/A2 describe the track range and lead-out.
                        for (point, p) in [
                            (0xA0u8, [1, 0x00, 0]), // first track, disc type 0 (CD-DA/data)
                            (0xA1, [1, 0, 0]),      // last track
                            (0xA2, msf_of(lead_out)),
                        ] {
                            d.extend_from_slice(&[1, 0x14, 0, point, 0, 0, 0, 0]);
                            d.extend_from_slice(&p);
                        }
                        // The track itself.
                        d.extend_from_slice(&[1, 0x14, 0, 1, 0, 0, 0, 0]);
                        d.extend_from_slice(&msf_of(0));
                    }
                    _ => {
                        self.packet_error(SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD_IN_CDB);
                        return;
                    }
                }
                let len = (d.len() - 2) as u16;
                d[0..2].copy_from_slice(&len.to_be_bytes());
                self.packet_data(d, alloc);
            }
            SCSI_READ_TRACK_INFORMATION => {
                // Only track 1 exists, and it covers the whole disc.
                let mut d = vec![0u8; 36];
                d[0..2].copy_from_slice(&34u16.to_be_bytes());
                d[2] = 1; // track number
                d[3] = 1; // session number
                d[5] = 0x04; // data mode 1, track is not blank
                d[6] = 0x01; // next writable address invalid; track is complete
                d[8..12].copy_from_slice(&0u32.to_be_bytes()); // track start
                d[24..28].copy_from_slice(&self.cd_blocks().to_be_bytes()); // track size
                let alloc = be16(7);
                self.packet_data(d, alloc);
            }
            SCSI_READ_DISC_INFORMATION => {
                let mut d = vec![0u8; 34];
                d[1] = 32; // length
                d[2] = 0x0E; // disc status: complete, last session complete
                d[3] = 1; // first track
                d[4] = 1; // sessions
                d[5] = 1; // first track in last session
                d[6] = 1; // last track in last session
                d[8] = 0x00; // disc type: CD-ROM
                let alloc = be16(7);
                self.packet_data(d, alloc);
            }
            SCSI_GET_EVENT_STATUS => {
                // No event pending. Byte 1 bit 0 selects polled operation.
                let mut d = vec![0u8; 8];
                d[0] = 0;
                d[1] = 6; // event data length
                d[2] = 0x00; // no event class
                d[3] = cdb[4]; // supported event classes = those requested
                let alloc = be16(7);
                self.packet_data(d, alloc);
            }
            SCSI_MODE_SENSE_6 | SCSI_MODE_SENSE_10 => {
                let page = cdb[2] & 0x3F;
                let body = match page {
                    // 0x2A: capabilities and mechanical status. Without it a
                    // driver has no speed or loading mechanism to report and
                    // says so ("0x/0x caddy"), which no real drive does.
                    MODE_PAGE_CD_CAPABILITIES | MODE_PAGE_ALL => Self::mode_page_capabilities(),
                    _ => Vec::new(),
                };
                if body.is_empty() && page != MODE_PAGE_ALL {
                    self.packet_error(SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD_IN_CDB);
                    return;
                }
                let mut d = Vec::new();
                if op == SCSI_MODE_SENSE_6 {
                    d.extend_from_slice(&[0, 0x01, 0, 0]);
                    d.extend_from_slice(&body);
                    d[0] = (d.len() - 1) as u8;
                } else {
                    d.extend_from_slice(&[0, 0, 0x01, 0, 0, 0, 0, 0]);
                    d.extend_from_slice(&body);
                    let len = (d.len() - 2) as u16;
                    d[0..2].copy_from_slice(&len.to_be_bytes());
                }
                let alloc = if op == SCSI_MODE_SENSE_6 { cdb[4] as usize } else { be16(7) };
                self.packet_data(d, alloc);
            }
            SCSI_GET_CONFIGURATION => {
                // Feature header only: current profile CD-ROM (0x0008).
                let mut d = vec![0u8; 8];
                d[6..8].copy_from_slice(&0x0008u16.to_be_bytes());
                let len = (d.len() - 4) as u32;
                d[0..4].copy_from_slice(&len.to_be_bytes());
                let alloc = be16(7);
                self.packet_data(d, alloc);
            }
            SCSI_MECHANISM_STATUS => {
                let d = vec![0u8; 8];
                let alloc = be16(8);
                self.packet_data(d, alloc);
            }
            _ => self.packet_error(SENSE_ILLEGAL_REQUEST, ASC_INVALID_COMMAND),
        }
    }

    /// Mode page 0x2A: what this drive can do. A driver reads its speed and
    /// loading mechanism from here and prints them at probe time.
    fn mode_page_capabilities() -> Vec<u8> {
        let mut p = vec![0u8; 2 + CAPABILITIES_PAGE_LEN];
        p[0] = MODE_PAGE_CD_CAPABILITIES;
        p[1] = CAPABILITIES_PAGE_LEN as u8;
        p[2] = 0x03; // reads CD-R and CD-RW
        p[3] = 0x00; // writes nothing
        p[4] = 0x31; // multi-session, mode 2 form 1 and form 2
        p[5] = 0x03; // CD-DA and accurate stream reads
        p[6] = 0x28; // tray loading mechanism, can eject
        p[8..10].copy_from_slice(&READ_SPEED_KBPS.to_be_bytes()); // max speed
        p[10..12].copy_from_slice(&256u16.to_be_bytes()); // volume levels
        p[12..14].copy_from_slice(&256u16.to_be_bytes()); // buffer, KB
        p[14..16].copy_from_slice(&READ_SPEED_KBPS.to_be_bytes()); // current speed
        p
    }

    /// IDENTIFY PACKET DEVICE data: what the drive is, in the ATA form.
    fn fill_identify_packet(&mut self) -> Vec<u8> {
        let mut w = [0u16; 256];
        // Word 0: ATAPI device, CD-ROM class, removable, 12-byte packets,
        // DRQ asserted within 3 ms of the command.
        w[0] = 0x85C0;
        let serial = b"K9QF4L12947         ";
        for i in 0..10 {
            w[10 + i] = u16::from_be_bytes([serial[i * 2], serial[i * 2 + 1]]);
        }
        let fw = b"LG00    ";
        for i in 0..4 {
            w[23 + i] = u16::from_be_bytes([fw[i * 2], fw[i * 2 + 1]]);
        }
        let model = b"HL-DT-ST DVDRAM GH24NSD1";
        let mut model40 = [b' '; 40];
        model40[..model.len()].copy_from_slice(model);
        for i in 0..20 {
            w[27 + i] = u16::from_be_bytes([model40[i * 2], model40[i * 2 + 1]]);
        }
        // Word 49: LBA and IORDY, no DMA — this drive transfers by PIO.
        w[49] = 0x0E00;
        w[53] = 0x0003;
        w[64] = 0x0003; // PIO modes 3 and 4
        w[67] = 240;
        w[68] = 120;
        // Words 71/72: nanoseconds from PACKET to bus release / to DRQ.
        w[71] = 30;
        w[72] = 30;
        w[80] = 0x0070; // ATA-4 through ATA-6
        let mut out = Vec::with_capacity(512);
        for x in w {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    /// Fill the data buffer with IDENTIFY DEVICE response data.
    fn fill_identify_data(&mut self) -> Vec<u8> {
        let mut data_buf = [0u16; 256];
        // Word 0: general configuration (0x0040 = non-removable, not ATAPI)
        data_buf[0] = 0x0040;
        // Word 10-19: serial number (20 ASCII chars, padded with spaces)
        let serial = b"WD-WCC2EF381726     ";
        for i in 0..10 {
            data_buf[10 + i] = u16::from_be_bytes([serial[i * 2], serial[i * 2 + 1]]);
        }
        // Words 23-26: firmware revision (8 ASCII chars)
        let fw = b"15.01H15";
        for i in 0..4 {
            data_buf[23 + i] = u16::from_be_bytes([fw[i * 2], fw[i * 2 + 1]]);
        }
        // Words 27-46: model number (40 ASCII chars)
        let model = b"WDC WD5000AAKX-00ERMA0";
        let mut model40 = [b' '; 40];
        model40[..model.len()].copy_from_slice(model);
        for i in 0..20 {
            data_buf[27 + i] = u16::from_be_bytes([model40[i * 2], model40[i * 2 + 1]]);
        }
        // Word 47: sectors per interrupt for READ/WRITE MULTIPLE. One block
        // per sector: honest, and the same path as READ SECTORS.
        data_buf[47] = 0x8000 | self.multi_count as u16;
        // Word 49: capabilities — LBA, IORDY, IORDY may be disabled. No DMA
        // bit: this drive transfers by PIO, and claiming otherwise would have
        // the driver programming a bus-master engine we do not implement.
        data_buf[49] = 0x0E00;
        // Word 53: words 54-58 and 64-70 are valid.
        data_buf[53] = 0x0003;
        // Words 54-58: current CHS geometry (superseded by LBA, still valid)
        let sectors = self.disk_sectors();
        data_buf[54] = 0x3FFF; // cylinders
        data_buf[55] = 16; // heads
        data_buf[56] = 63; // sectors per track
        data_buf[57] = (sectors & 0xFFFF) as u16;
        data_buf[58] = ((sectors >> 16) & 0xFFFF) as u16;
        // Word 59: current multiple-sector setting, valid.
        data_buf[59] = 0x0100 | self.multi_count as u16;
        // Word 60-61: total addressable sectors (LBA28, saturating).
        let lba28 = sectors.min(0x0FFF_FFFF) as u32;
        data_buf[60] = (lba28 & 0xFFFF) as u16;
        data_buf[61] = (lba28 >> 16) as u16;
        // Word 64: PIO modes 3 and 4 supported.
        data_buf[64] = 0x0003;
        // Words 67-68: minimum PIO cycle times in nanoseconds.
        data_buf[67] = 240;
        data_buf[68] = 120;
        // Word 80: major version (ATA-4 through ATA-6)
        data_buf[80] = 0x0070;
        // Word 82/83: supported command sets. Bit 14 of word 83 marks the
        // word valid; LBA48 and both flush-cache commands are real here.
        data_buf[82] = 0x0000;
        data_buf[83] = 0x4000 | 0x2000 | 0x1000 | 0x0400;
        data_buf[84] = 0x4000;
        // Words 85-87: the same set, enabled.
        data_buf[86] = 0x2000 | 0x1000 | 0x0400;
        data_buf[87] = 0x4000;
        // Words 100-103: total addressable sectors (LBA48).
        for i in 0..4 {
            data_buf[100 + i] = ((sectors >> (16 * i)) & 0xFFFF) as u16;
        }
        let mut out = Vec::with_capacity(512);
        for x in data_buf {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    /// The buffered block has been fully moved; advance the command.
    fn finish_block(&mut self, to_host: bool) {
        self.sectors_left = self.sectors_left.saturating_sub(1);
        self.xfer_lba += 1;
        if self.sectors_left == 0 {
            self.status = STS_DRDY | STS_DSC;
            self.transfer = Transfer::Idle;
            // A data-in transfer already interrupted for this block; a
            // data-out transfer interrupts now that the drive has the data.
            if !to_host {
                self.raise_irq();
            }
            return;
        }
        if to_host {
            self.begin_read_block();
            self.raise_irq();
        } else {
            self.begin_write_block();
            self.raise_irq();
        }
    }

    /// Read a 16-bit data word from the data register. When the block is
    /// exhausted, the next one is fetched or the transfer completes.
    fn data_read(&mut self) -> u16 {
        if self.transfer != Transfer::ToHost {
            return 0;
        }
        let lo = self.xfer.get(self.xfer_pos).copied().unwrap_or(0);
        let hi = self.xfer.get(self.xfer_pos + 1).copied().unwrap_or(0);
        self.xfer_pos += 2;
        if self.xfer_pos >= self.xfer.len() {
            self.finish_data_block(true);
        }
        u16::from_le_bytes([lo, hi])
    }

    /// Write a 16-bit data word to the data register.
    fn data_write(&mut self, val: u16) {
        if self.transfer != Transfer::FromHost {
            return;
        }
        let bytes = val.to_le_bytes();
        for b in bytes {
            if self.xfer_pos < self.xfer.len() {
                self.xfer[self.xfer_pos] = b;
            }
            self.xfer_pos += 1;
        }
        if self.xfer_pos >= self.xfer.len() {
            self.finish_data_block(false);
        }
    }

    /// The staged block has been fully moved. Decide what comes next: another
    /// sector, another packet chunk, or the end of the command.
    fn finish_data_block(&mut self, to_host: bool) {
        if self.awaiting_cdb() {
            let cdb = std::mem::take(&mut self.xfer);
            self.xfer_pos = 0;
            self.transfer = Transfer::Idle;
            self.exec_packet(&cdb);
            return;
        }
        if self.is_atapi() {
            if self.active_command == CMD_IDENTIFY_PACKET_DEVICE {
                self.complete();
            } else {
                self.finish_packet_block();
            }
            return;
        }
        if self.active_command == CMD_IDENTIFY_DEVICE {
            self.sectors_left = 0;
            self.complete();
            return;
        }
        if !to_host {
            // A finished data-out block is a sector to commit.
            if self.xfer_lba < self.disk.sectors() {
                let lba = self.xfer_lba;
                let data = std::mem::take(&mut self.xfer);
                let _ = self.disk.write(lba, &data);
                self.xfer = data;
            }
        }
        self.finish_block(to_host);
    }
}

impl Pio for IdeController {
    fn pio_read(&mut self, port: u16, len: u8) -> u64 {
        let reg = port; // port is already offset from base (registered at base)
        // Tracing reads as well as writes shows how far a driver's probe gets
        // even when it never issues a command — the status/alt-status polls
        // are the only evidence that it looked at the channel at all. The
        // data register is skipped so a sector transfer doesn't drown it out.
        if reg != REG_DATA && beemu_mem::debug_flag!("BEEMU_IDEDBG") {
            eprintln!("IDE read reg={reg:#x} status={:#04x}", self.status);
        }
        // The empty device slot drives zero onto the bus. This is what a
        // presence check is reading when it decides nothing is there.
        if !self.selected_present() && reg != REG_DATA {
            return 0;
        }
        let hob = self.device_control & CTL_HOB != 0;
        match reg {
            REG_DATA if len == 4 => {
                // 32-bit PIO: two consecutive words, low word first. Drivers
                // that negotiate 32-bit transfers move a sector with `insl`
                // and would otherwise read every other word.
                let lo = self.data_read() as u64;
                let hi = self.data_read() as u64;
                (hi << 16) | lo
            }
            REG_DATA if len == 2 => self.data_read() as u64,
            REG_DATA => self.data_read() as u64 & 0xFF,
            REG_ERROR => self.error as u64,
            REG_SECTOR_COUNT => self.sector_count.read(hob) as u64,
            REG_LBA_LOW => self.lba_low.read(hob) as u64,
            REG_LBA_MID => self.lba_mid.read(hob) as u64,
            REG_LBA_HIGH => self.lba_high.read(hob) as u64,
            REG_DEVICE => (self.device_reg | 0xA0) as u64,
            REG_STATUS => {
                // Reading the status register acknowledges the drive's
                // interrupt: INTRQ drops here, which is how a driver's
                // handler ends one command before the next is issued.
                self.irq_pending = false;
                self.status as u64
            }
            // Alternate status: the same value, without the acknowledgement.
            REG_CONTROL => self.status as u64,
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, len: u8, val: u64) {
        let v = val as u8;
        let reg = port;
        match reg {
            REG_DATA if len == 4 => {
                self.data_write(val as u16);
                self.data_write((val >> 16) as u16);
            }
            REG_DATA if len == 2 => self.data_write(val as u16),
            REG_DATA => self.data_write((v as u16) | ((v as u16) << 8)),
            REG_FEATURES => self.features.write(v),
            REG_SECTOR_COUNT => self.sector_count.write(v),
            REG_LBA_LOW => self.lba_low.write(v),
            REG_LBA_MID => self.lba_mid.write(v),
            REG_LBA_HIGH => self.lba_high.write(v),
            REG_DEVICE => self.device_reg = v & (DEV_SELECT | DEV_LBA | 0x0F),
            REG_COMMAND => self.exec_command(v),
            REG_CONTROL => {
                // Device control: bit 1 (nIEN) masks the drive interrupt, and
                // bit 2 (SRST) resets the channel. Software toggles nIEN
                // around every command, so it must actually be honoured.
                let was_reset = self.device_control & CTL_SRST != 0;
                if beemu_mem::debug_flag!("BEEMU_IDEDBG") {
                    eprintln!("IDE control={v:#04x}");
                }
                self.device_control = v;
                if was_reset && v & CTL_SRST == 0 {
                    self.finish_soft_reset();
                }
            }
            _ => {}
        }
    }
}

impl Device for IdeController {
    fn name(&self) -> &str {
        "IDE/ATA controller (primary)"
    }
    fn reset(&mut self) {
        self.features = TaskFileReg::default();
        self.sector_count = TaskFileReg::default();
        self.lba_low = TaskFileReg::default();
        self.lba_mid = TaskFileReg::default();
        self.lba_high = TaskFileReg::default();
        self.device_reg = 0;
        self.status = STS_DRDY | STS_DSC;
        self.error = 0;
        self.active_command = 0;
        self.xfer.clear();
        self.xfer_pos = 0;
        self.packet_rest.clear();
        self.packet_pos = 0;
        self.sense = (SENSE_NONE, 0, 0);
        self.transfer = Transfer::Idle;
        self.sectors_left = 0;
        self.multi_count = 1;
        self.irq_pending = false;
    }
}

/// A shared (Rc<RefCell>) IDE controller for registering with the PIO bus.
#[allow(dead_code)]
pub fn shared_ide(disk: Vec<u8>) -> Rc<RefCell<IdeController>> {
    Rc::new(RefCell::new(IdeController::primary(disk)))
}


/// The drive's control/alt-status register (0x3F6) as its own PIO region.
///
/// The command block (0x1F0-0x1F7) and this register are not adjacent, and
/// the bus hands a device the offset within its region — so registering the
/// controller at 0x3F6 directly would deliver offset 0 and be mistaken for
/// the data register.
pub struct IdeControlPort {
    ide: Rc<RefCell<IdeController>>,
}

impl IdeControlPort {
    pub fn new(ide: Rc<RefCell<IdeController>>) -> Self {
        Self { ide }
    }
}

impl Pio for IdeControlPort {
    fn pio_read(&mut self, _port: u16, len: u8) -> u64 {
        self.ide.borrow_mut().pio_read(REG_CONTROL, len)
    }
    fn pio_write(&mut self, _port: u16, len: u8, val: u64) {
        self.ide.borrow_mut().pio_write(REG_CONTROL, len, val);
    }
}

impl Device for IdeControlPort {
    fn name(&self) -> &str {
        "IDE control port"
    }
    fn reset(&mut self) {}
}

/// Bus-master IDE register block (the controller's BAR 4).
///
/// Two 8-byte sets, one per channel: command, status and the physical-region
/// descriptor table address. We transfer in PIO — the drive advertises no
/// DMA modes, so nothing ever starts a DMA — but the registers must still
/// exist. Left unimplemented they read back as all-ones, which tells the
/// driver the engine is simultaneously active and in error, and libata stops
/// touching the channel before it ever probes for a drive.
pub struct IdeBusMaster {
    /// Per-channel command register (bit 0 = start, bit 3 = direction).
    command: [u8; 2],
    /// Per-channel status. Bit 0 = active, bit 1 = error, bit 2 = interrupt;
    /// bits 5/6 report that a drive is DMA-capable.
    status: [u8; 2],
    /// Per-channel PRD table physical address.
    prd_addr: [u32; 2],
}

impl IdeBusMaster {
    pub fn new() -> Self {
        Self { command: [0; 2], status: [0; 2], prd_addr: [0; 2] }
    }
}

impl Default for IdeBusMaster {
    fn default() -> Self {
        Self::new()
    }
}

impl Pio for IdeBusMaster {
    fn pio_read(&mut self, port: u16, len: u8) -> u64 {
        let ch = (port / 8) as usize & 1;
        match port % 8 {
            0 => self.command[ch] as u64,
            2 => self.status[ch] as u64,
            4..=7 if len == 4 => self.prd_addr[ch] as u64,
            4..=7 => {
                let shift = (port % 8 - 4) * 8;
                ((self.prd_addr[ch] >> shift) & 0xFF) as u64
            }
            _ => 0,
        }
    }

    fn pio_write(&mut self, port: u16, len: u8, val: u64) {
        let ch = (port / 8) as usize & 1;
        let v = val as u8;
        match port % 8 {
            // Starting a transfer would mark the engine active; since no DMA
            // is ever programmed, only the bit itself is remembered.
            0 => self.command[ch] = v,
            // Writing 1 to the interrupt or error bit clears it.
            2 => self.status[ch] &= !(v & 0x06),
            4..=7 if len == 4 => self.prd_addr[ch] = val as u32,
            4..=7 => {
                let shift = (port % 8 - 4) * 8;
                self.prd_addr[ch] =
                    (self.prd_addr[ch] & !(0xFF << shift)) | ((v as u32) << shift);
            }
            _ => {}
        }
    }
}

impl Device for IdeBusMaster {
    fn name(&self) -> &str {
        "IDE bus master"
    }
    fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::Pio;

    /// Linux decides whether a drive is present by writing a pattern to the
    /// sector-count and LBA-low registers and reading it back
    /// (`ata_devchk`). If that round-trip fails the channel is treated as
    /// empty — and libata says nothing at all, so the disk simply never
    /// appears.
    #[test]
    fn device_presence_check_round_trips() {
        let mut ide = IdeController::primary(make_disk());
        ide.pio_write(REG_DEVICE, 1, 0xA0); // select drive 0
        ide.pio_write(REG_SECTOR_COUNT, 1, 0x55);
        ide.pio_write(REG_LBA_LOW, 1, 0xAA);
        assert_eq!(ide.pio_read(REG_SECTOR_COUNT, 1), 0x55);
        assert_eq!(ide.pio_read(REG_LBA_LOW, 1), 0xAA);
        ide.pio_write(REG_SECTOR_COUNT, 1, 0xAA);
        ide.pio_write(REG_LBA_LOW, 1, 0x55);
        assert_eq!(ide.pio_read(REG_SECTOR_COUNT, 1), 0xAA);
        assert_eq!(ide.pio_read(REG_LBA_LOW, 1), 0x55);
    }

    /// After a soft reset the drive posts the signature that tells the driver
    /// what kind of device it is: an ATA disk answers with sector count and
    /// LBA-low of 1 and zero in LBA-mid/high.
    #[test]
    fn soft_reset_posts_ata_signature() {
        let mut ide = IdeController::primary(make_disk());
        ide.pio_write(REG_CONTROL, 1, 0x04); // assert SRST
        ide.pio_write(REG_CONTROL, 1, 0x00); // release it
        assert_eq!(ide.pio_read(REG_SECTOR_COUNT, 1), 1);
        assert_eq!(ide.pio_read(REG_LBA_LOW, 1), 1);
        assert_eq!(ide.pio_read(REG_LBA_MID, 1), 0);
        assert_eq!(ide.pio_read(REG_LBA_HIGH, 1), 0);
        assert_eq!(ide.pio_read(REG_ERROR, 1), 0x01, "diagnostics passed");
        assert_eq!(ide.pio_read(REG_STATUS, 1) & STS_DRDY as u64, STS_DRDY as u64);
    }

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

    /// An idle drive reports ready and seek-complete, and nothing else: a
    /// stray BSY or DRQ at rest would make a driver wait for a transfer that
    /// is not coming.
    #[test]
    fn status_starts_ready() {
        let mut ide = IdeController::with_size(4);
        assert_eq!(ide.pio_read(REG_STATUS, 1), (STS_DRDY | STS_DSC) as u64);
    }

    /// Only device 0 is attached. Reads addressed to device 1 return zero,
    /// which is how a presence check learns the slot is empty — answering
    /// them would register a phantom second disk backed by the same image.
    #[test]
    fn absent_device_one_reads_as_zero() {
        let mut ide = IdeController::primary(make_disk());
        ide.pio_write(REG_DEVICE, 1, 0xB0); // select device 1
        ide.pio_write(REG_SECTOR_COUNT, 1, 0x55);
        ide.pio_write(REG_LBA_LOW, 1, 0xAA);
        assert_eq!(ide.pio_read(REG_SECTOR_COUNT, 1), 0);
        assert_eq!(ide.pio_read(REG_LBA_LOW, 1), 0);
        assert_eq!(ide.pio_read(REG_STATUS, 1), 0, "no drive drives the bus");

        ide.pio_write(REG_DEVICE, 1, 0xA0); // back to device 0
        assert_eq!(ide.pio_read(REG_STATUS, 1) & STS_DRDY as u64, STS_DRDY as u64);
    }

    /// A multi-sector read has to keep going: each block ends with a fresh
    /// DRQ and the next sector's data, until the count is exhausted. Stopping
    /// after one sector silently truncates every read the filesystem makes.
    #[test]
    fn multi_sector_read_walks_the_disk() {
        let mut ide = IdeController::primary(make_disk());
        ide.pio_write(REG_SECTOR_COUNT, 1, 2);
        ide.pio_write(REG_LBA_LOW, 1, 0);
        ide.pio_write(REG_DEVICE, 1, 0xE0);
        ide.pio_write(REG_COMMAND, 1, CMD_READ_SECTORS as u64);

        for _ in 0..SECTOR_SIZE / 2 {
            assert_eq!(ide.pio_read(REG_DATA, 2), 0xAAAA, "sector 0");
        }
        assert_eq!(
            ide.pio_read(REG_STATUS, 1) & STS_DRQ as u64,
            STS_DRQ as u64,
            "the second sector must be offered without a new command"
        );
        for _ in 0..SECTOR_SIZE / 2 {
            assert_eq!(ide.pio_read(REG_DATA, 2), 0x4242, "sector 1");
        }
        assert_eq!(ide.pio_read(REG_STATUS, 1) & STS_DRQ as u64, 0, "transfer done");
    }

    /// LBA48 addresses arrive as two writes per register, high byte first,
    /// and the count register widens to sixteen bits the same way.
    #[test]
    fn lba48_registers_latch_the_high_order_byte() {
        let mut ide = IdeController::with_size(8);
        // Address 0x0000_5566_7788, count 0x0102.
        ide.pio_write(REG_SECTOR_COUNT, 1, 0x01);
        ide.pio_write(REG_SECTOR_COUNT, 1, 0x02);
        ide.pio_write(REG_LBA_LOW, 1, 0x66);
        ide.pio_write(REG_LBA_LOW, 1, 0x88);
        ide.pio_write(REG_LBA_MID, 1, 0x55);
        ide.pio_write(REG_LBA_MID, 1, 0x77);
        ide.pio_write(REG_LBA_HIGH, 1, 0x00);
        ide.pio_write(REG_LBA_HIGH, 1, 0x66);
        assert_eq!(ide.programmed_lba(true), 0x55_6666_7788);
        assert_eq!(ide.programmed_count(true), 0x0102);

        // With HOB set, reads return the high half of each register.
        ide.pio_write(REG_CONTROL, 1, CTL_HOB as u64);
        assert_eq!(ide.pio_read(REG_LBA_LOW, 1), 0x66);
        assert_eq!(ide.pio_read(REG_SECTOR_COUNT, 1), 0x01);
    }

    /// Drive a full ATAPI packet command the way a driver does: PACKET, then
    /// the twelve-byte CDB through the data register, then the data phase.
    fn atapi_packet(ide: &mut IdeController, cdb: &[u8], limit: u16) -> Vec<u8> {
        ide.pio_write(REG_LBA_MID, 1, (limit & 0xFF) as u64);
        ide.pio_write(REG_LBA_HIGH, 1, (limit >> 8) as u64);
        ide.pio_write(REG_COMMAND, 1, CMD_PACKET as u64);
        assert_eq!(
            ide.pio_read(REG_STATUS, 1) as u8 & STS_DRQ,
            STS_DRQ,
            "the drive must ask for the command block"
        );
        assert_eq!(
            ide.pio_read(REG_SECTOR_COUNT, 1) as u8 & (IR_CD | IR_IO),
            IR_CD,
            "command phase, host to drive"
        );
        let mut cdb12 = [0u8; CDB_LEN];
        cdb12[..cdb.len()].copy_from_slice(cdb);
        for pair in cdb12.chunks(2) {
            ide.pio_write(REG_DATA, 2, u16::from_le_bytes([pair[0], pair[1]]) as u64);
        }
        let mut out = Vec::new();
        while ide.pio_read(REG_STATUS, 1) as u8 & STS_DRQ != 0 {
            let count = ide.pio_read(REG_LBA_MID, 1) | (ide.pio_read(REG_LBA_HIGH, 1) << 8);
            assert!(count > 0 && count <= limit.max(1) as u64, "byte count {count} within limit");
            for _ in 0..count / 2 {
                let w = ide.pio_read(REG_DATA, 2) as u16;
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        assert_eq!(
            ide.pio_read(REG_SECTOR_COUNT, 1) as u8 & (IR_CD | IR_IO),
            IR_CD | IR_IO,
            "command complete"
        );
        out
    }

    /// A read larger than one data block comes back whole, in order, however
    /// many blocks the byte-count limit breaks it into.
    ///
    /// The cheap way to write the drive side of this is to cut the response
    /// up as it goes, which costs a copy of everything still to come for
    /// every block handed over. It works — this test passed against that
    /// version too — and it is quadratic: reading a DVD-sized image that way
    /// churned gigabytes and the machine was killed for running out of
    /// memory, hours into a boot that looked healthy from the guest.
    #[test]
    fn a_multi_block_read_arrives_whole_and_in_order() {
        let img = make_iso();
        let mut ide = IdeController::cdrom(img.clone());
        // Four blocks at once, handed over 2 KiB at a time: four data blocks.
        let cdb = [SCSI_READ_10, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0];
        let out = atapi_packet(&mut ide, &cdb, CD_BLOCK_SIZE as u16);
        assert_eq!(out.len(), CD_BLOCK_SIZE * 4);
        assert_eq!(out, img, "every block, in the order they were asked for");

        // And again with an odd limit, so the blocks do not line up with the
        // sectors: the cursor has to survive a partial block.
        let mut ide = IdeController::cdrom(img.clone());
        let out = atapi_packet(&mut ide, &cdb, 512);
        assert_eq!(out, img, "the same bytes, cut differently");
    }

    fn make_iso() -> Vec<u8> {
        let mut img = vec![0u8; CD_BLOCK_SIZE * 4];
        for (i, b) in img.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        img
    }

    /// An optical drive posts 0x14/0xEB in the cylinder registers after a
    /// reset. That signature is how a driver knows to speak SCSI to it; a
    /// plain ATA signature makes it probe the disc as a hard disk.
    #[test]
    fn cdrom_posts_the_atapi_signature_and_refuses_identify_device() {
        let mut ide = IdeController::cdrom(make_iso());
        ide.pio_write(REG_CONTROL, 1, CTL_SRST as u64);
        ide.pio_write(REG_CONTROL, 1, 0);
        assert_eq!(ide.pio_read(REG_LBA_MID, 1), 0x14);
        assert_eq!(ide.pio_read(REG_LBA_HIGH, 1), 0xEB);

        ide.pio_write(REG_COMMAND, 1, CMD_IDENTIFY_DEVICE as u64);
        assert_eq!(
            ide.pio_read(REG_STATUS, 1) as u8 & STS_ERR,
            STS_ERR,
            "IDENTIFY DEVICE must abort on a packet device"
        );

        ide.pio_write(REG_COMMAND, 1, CMD_IDENTIFY_PACKET_DEVICE as u64);
        assert_eq!(ide.pio_read(REG_STATUS, 1) as u8 & STS_DRQ, STS_DRQ);
        let w0 = ide.pio_read(REG_DATA, 2) as u16;
        assert_eq!(w0 >> 14, 0b10, "ATAPI device");
        assert_eq!((w0 >> 8) & 0x1F, 5, "CD-ROM command set");
        assert_eq!(w0 & 0x03, 0, "twelve-byte command packets");
    }

    /// READ CAPACITY and READ(10) are the whole of reading a disc.
    #[test]
    fn cdrom_reports_capacity_and_reads_blocks() {
        let iso = make_iso();
        let mut ide = IdeController::cdrom(iso.clone());
        let cap = atapi_packet(&mut ide, &[SCSI_READ_CAPACITY], 8);
        assert_eq!(
            u32::from_be_bytes([cap[0], cap[1], cap[2], cap[3]]),
            3,
            "last block number of a four-block disc"
        );
        assert_eq!(
            u32::from_be_bytes([cap[4], cap[5], cap[6], cap[7]]),
            CD_BLOCK_SIZE as u32
        );

        // READ(10): two blocks starting at block 1.
        let data = atapi_packet(
            &mut ide,
            &[SCSI_READ_10, 0, 0, 0, 0, 1, 0, 0, 2],
            0xFFFE,
        );
        assert_eq!(data.len(), 2 * CD_BLOCK_SIZE);
        assert_eq!(data[..], iso[CD_BLOCK_SIZE..3 * CD_BLOCK_SIZE]);
    }

    /// The host's byte-count limit caps one data block; a longer response has
    /// to arrive as several. A drive that ignores the limit overruns the
    /// driver's buffer.
    #[test]
    fn cdrom_splits_a_read_across_byte_count_limits() {
        let iso = make_iso();
        let mut ide = IdeController::cdrom(iso.clone());
        let data = atapi_packet(&mut ide, &[SCSI_READ_10, 0, 0, 0, 0, 0, 0, 0, 2], 512);
        assert_eq!(data.len(), 2 * CD_BLOCK_SIZE);
        assert_eq!(data[..], iso[..2 * CD_BLOCK_SIZE]);
    }

    /// A read past the end of the disc reports sense data rather than
    /// returning rubbish.
    #[test]
    fn cdrom_rejects_a_read_past_the_end() {
        let mut ide = IdeController::cdrom(make_iso());
        ide.pio_write(REG_COMMAND, 1, CMD_PACKET as u64);
        let cdb = [SCSI_READ_10, 0, 0, 0, 0, 99, 0, 0, 1, 0, 0, 0];
        for pair in cdb.chunks(2) {
            ide.pio_write(REG_DATA, 2, u16::from_le_bytes([pair[0], pair[1]]) as u64);
        }
        assert_eq!(ide.pio_read(REG_STATUS, 1) as u8 & STS_ERR, STS_ERR);

        let sense = atapi_packet(&mut ide, &[SCSI_REQUEST_SENSE, 0, 0, 0, 18], 18);
        assert_eq!(sense[2] & 0x0F, SENSE_ILLEGAL_REQUEST);
        assert_eq!(sense[12], ASC_LBA_OUT_OF_RANGE);
    }

    /// A driver probing an unknown disc asks for the session information and
    /// the raw lead-in as well as the plain table of contents. Rejecting those
    /// makes it log errors on a disc that is perfectly readable.
    #[test]
    fn cdrom_answers_every_toc_format_it_should() {
        let mut ide = IdeController::cdrom(make_iso());
        // Format 0: one data track plus the lead-out.
        let toc = atapi_packet(&mut ide, &[SCSI_READ_TOC, 0, 0, 0, 0, 0, 0, 0, 64], 64);
        assert_eq!(u16::from_be_bytes([toc[0], toc[1]]) as usize, toc.len() - 2);
        assert_eq!((toc[2], toc[3]), (1, 1), "one track");
        assert_eq!(toc[6], 1, "track 1");
        assert_eq!(toc[14], 0xAA, "lead-out");

        // Format 1: where the last session starts.
        let s = atapi_packet(&mut ide, &[SCSI_READ_TOC, 0, 1, 0, 0, 0, 0, 0, 64], 64);
        assert_eq!((s[2], s[3]), (1, 1), "one session");
        assert_eq!(s[6], 1, "first track of the last session");

        // Format 2: the raw lead-in, which must name the track range.
        let full = atapi_packet(&mut ide, &[SCSI_READ_TOC, 0, 2, 0, 0, 0, 0, 0, 96], 96);
        let points: Vec<u8> = full[4..].chunks(11).map(|c| c[3]).collect();
        assert!(points.contains(&0xA0) && points.contains(&0xA1) && points.contains(&0xA2));

        // And the track itself is described.
        let ti = atapi_packet(
            &mut ide,
            &[SCSI_READ_TRACK_INFORMATION, 1, 0, 0, 0, 1, 0, 0, 36],
            36,
        );
        assert_eq!(ti[2], 1, "track number");
        assert_eq!(
            u32::from_be_bytes([ti[24], ti[25], ti[26], ti[27]]),
            4,
            "track covers the whole disc"
        );
    }

    /// The capabilities page carries the drive's speed and loading mechanism.
    /// Without it the kernel reports "0x/0x caddy" — no real drive does.
    #[test]
    fn cdrom_mode_sense_reports_speed_and_tray() {
        let mut ide = IdeController::cdrom(make_iso());
        let d = atapi_packet(
            &mut ide,
            &[SCSI_MODE_SENSE_10, 0, MODE_PAGE_CD_CAPABILITIES, 0, 0, 0, 0, 0, 64],
            64,
        );
        let page = &d[8..];
        assert_eq!(page[0] & 0x3F, MODE_PAGE_CD_CAPABILITIES);
        assert_eq!(page[1] as usize, CAPABILITIES_PAGE_LEN);
        assert_eq!(page[6] >> 5, 0b001, "tray loading mechanism");
        assert_eq!(
            u16::from_be_bytes([page[8], page[9]]),
            READ_SPEED_KBPS,
            "maximum read speed"
        );
        assert_eq!(u16::from_be_bytes([page[14], page[15]]), READ_SPEED_KBPS);
    }

    /// INQUIRY identifies the drive as removable optical media.
    #[test]
    fn cdrom_inquiry_reports_an_optical_drive() {
        let mut ide = IdeController::cdrom(make_iso());
        let d = atapi_packet(&mut ide, &[SCSI_INQUIRY, 0, 0, 0, 36], 36);
        assert_eq!(d[0] & 0x1F, 0x05, "CD/DVD peripheral type");
        assert_eq!(d[1] & 0x80, 0x80, "removable");
        assert_eq!(&d[8..16], b"HL-DT-ST");
        assert!(
            !d.windows(5).any(|w| w.eq_ignore_ascii_case(b"beemu")),
            "and nothing in it names what the drive really is"
        );
    }

    /// libata sends SET FEATURES to pick a transfer mode and FLUSH CACHE on
    /// every sync. A drive that aborts them fails its own probe.
    #[test]
    fn housekeeping_commands_succeed() {
        let mut ide = IdeController::with_size(8);
        for cmd in [CMD_SET_FEATURES, CMD_FLUSH_CACHE, CMD_FLUSH_CACHE_EXT, CMD_CHECK_POWER_MODE] {
            ide.pio_write(REG_COMMAND, 1, cmd as u64);
            let status = ide.pio_read(REG_STATUS, 1) as u8;
            assert_eq!(status & STS_ERR, 0, "command {cmd:#04x} must not abort");
            assert_eq!(status & STS_DRDY, STS_DRDY);
        }
        // A fixed disk has no packet interface, and must say so.
        ide.pio_write(REG_COMMAND, 1, CMD_IDENTIFY_PACKET_DEVICE as u64);
        assert_eq!(ide.pio_read(REG_STATUS, 1) as u8 & STS_ERR, STS_ERR);
        assert_eq!(ide.pio_read(REG_ERROR, 1) as u8, ERR_ABRT);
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

        assert_eq!(ide.programmed_lba(false), 0x1234567);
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
