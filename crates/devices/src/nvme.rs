//! An NVMe solid-state drive: a Samsung 970 EVO Plus, as one sits in the M.2
//! slot of a board of this decade.
//!
//! The machine's disk was a SATA drive on the chipset's AHCI controller,
//! and that worked, and was slow in the way that shows: Windows measured
//! fifty megabytes a second of small reads from it, a third of a
//! millisecond each, with the image itself on a host drive that does them
//! in a twentieth of that. The time went on the controller, not the disk.
//! An AHCI command is a dozen register accesses — issue it, be interrupted,
//! read which port, read which slot, acknowledge each — and every one of
//! them leaves the guest for this process and comes back.
//!
//! NVMe was designed so that almost none do. Commands and their answers are
//! queues in the guest's own memory; the one register access a command
//! costs is the write that says the queue's tail has moved, and one more
//! when the answers have been read. That is the shape `CLAUDE.md` asks of
//! every device here — the data path stays in the guest, only doorbells
//! trap — and it is why this one is quick.
//!
//! A doorbell write does no work itself: it has no bus to read the queue
//! with. It is noted, and [`Nvme::service`] does the work with a bus in
//! hand, as the network card's and the USB controller's do.

use crate::disk::Disk;
use crate::pci::PciDevice;
use beemu_mem::{Bus, Mmio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

/// Samsung, and the controller the 970 range is built on.
const VENDOR: u32 = 0x144D;
const DEVICE: u32 = 0xA808;
/// Mass storage, non-volatile memory, NVM Express.
const CLASS_NVME: u32 = 0x0108_0200;

/// Where the registers sit. Fixed, as every device's here are: the firmware
/// reads the BAR and uses what it finds. In a megabyte of their own, which
/// is the least a bridge's window can be: the drive is behind a root port,
/// and a window that took in a neighbour's registers as well would say
/// they were behind it too.
pub const DEFAULT_BAR: u64 = 0xFE70_0000;
pub const BAR_LEN: u64 = 0x4000;
pub const DEFAULT_IRQ: u8 = 7;

/// Queue pairs, the admin pair included. A driver asks how many it may
/// have and makes one per processor up to that.
const QUEUES: usize = 33;
/// The most entries a queue may have, less one, as `CAP` gives it.
const MAX_ENTRIES: u32 = 1023;
const PAGE: u64 = 4096;
const SECTOR: u64 = 512;
/// The largest transfer one command may ask for, as a power of two of
/// pages: two megabytes, which is what one page of page pointers reaches.
const MDTS: u8 = 9;

const REG_CAP: u64 = 0x00;
const REG_VS: u64 = 0x08;
const REG_INTMS: u64 = 0x0C;
const REG_INTMC: u64 = 0x10;
const REG_CC: u64 = 0x14;
const REG_CSTS: u64 = 0x1C;
const REG_AQA: u64 = 0x24;
const REG_ASQ: u64 = 0x28;
const REG_ACQ: u64 = 0x30;
const DOORBELLS: u64 = 0x1000;

/// Message-signalled interrupts, one vector for each queue pair, which is
/// what the real drive has and what every driver uses when it can. The line
/// alone is not enough for Windows: its driver, once past its polled start,
/// stopped claiming the line's interrupt while the line stayed up — the
/// interrupt was taken and acknowledged without end and the machine stopped
/// with DPC_WATCHDOG_VIOLATION a minute into every boot.
const VECTORS: usize = QUEUES;
/// The capability, and where in the registers its table and its pending
/// bits are: past the doorbells, where the real drive has them.
const CAP_MSIX: usize = 0x40 / 4;
const MSIX_PENDING: u64 = 0x2000;
const MSIX_TABLE: u64 = 0x3000;
const MSIX_ENABLE: u32 = 1 << 31;
const MSIX_FUNCTION_MASK: u32 = 1 << 30;

/// Status codes, generic command status unless said otherwise.
mod status {
    pub const SUCCESS: u16 = 0x00;
    pub const INVALID_OPCODE: u16 = 0x01;
    pub const INVALID_FIELD: u16 = 0x02;
    pub const DATA_TRANSFER_ERROR: u16 = 0x04;
    pub const INVALID_NAMESPACE: u16 = 0x0B;
    pub const LBA_OUT_OF_RANGE: u16 = 0x80;
    /// Command specific: no such queue, or one too many.
    pub const INVALID_QUEUE: u16 = 0x101;
    pub const INVALID_QUEUE_SIZE: u16 = 0x102;
}

/// A submission queue the driver has made.
#[derive(Clone, Copy, Default)]
struct Sq {
    base: u64,
    /// Entries.
    size: u32,
    head: u32,
    tail: u32,
    /// The completion queue its answers go to.
    cq: u16,
    live: bool,
}

/// A completion queue.
#[derive(Clone, Copy, Default)]
struct Cq {
    base: u64,
    size: u32,
    /// How far the driver says it has read.
    head: u32,
    tail: u32,
    /// The phase the next entry written carries: it turns over each time
    /// the queue wraps, and is how a driver tells a new entry from an old.
    phase: bool,
    interrupts: bool,
    /// Which message says it has answers, when messages are in use.
    vector: u16,
    live: bool,
}

/// Something for the disk's thread to do, and whose command it was.
struct Job {
    work: Work,
    sq: u16,
    cid: u16,
    /// Where in guest memory the data goes or came from.
    spans: Vec<(u64, usize)>,
    /// Which life of the controller this belongs to: answers to commands
    /// from before a reset are not for the queues made after it.
    epoch: u64,
}

enum Work {
    Read { lba: u64, len: usize },
    Write { lba: u64, data: Vec<u8> },
    Flush,
}

struct Done {
    job: Job,
    outcome: std::io::Result<Vec<u8>>,
}

type Notify = Arc<std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>>;

pub struct Nvme {
    bdf: u32,
    config: [u32; 64],
    /// Which BAR register is being sized, if one is.
    sizing: Option<usize>,
    cc: u32,
    csts: u32,
    aqa: u32,
    asq: u64,
    acq: u64,
    /// Interrupt mask: bit 0 is the one vector there is.
    intms: u32,
    sq: [Sq; QUEUES],
    cq: [Cq; QUEUES],
    /// Submission queues whose doorbell has been rung and not yet looked
    /// at.
    rung: Vec<u16>,
    sectors: u64,
    jobs: Option<Sender<Job>>,
    done: Option<Receiver<Done>>,
    ready: Arc<AtomicUsize>,
    notify: Notify,
    epoch: u64,
    pic: Option<std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>>,
    irq: u8,
    serial_seed: u64,
    /// How many reads and writes the trace has shown.
    traced: u32,
    /// The message table: address low and high, data, and control, whose
    /// bit 0 masks the vector.
    table: [[u32; 4]; VECTORS],
    /// Vectors that had something to say while masked.
    pending: u64,
    /// Completion queues given an answer since the driver was last told.
    posted: u64,
    /// Messages to send, as (address, data), for whoever can send them.
    outbox: Vec<(u64, u32)>,
}

impl Nvme {
    pub fn new(bdf: u32, disk: Box<dyn Disk>) -> Self {
        let mut config = [0u32; 64];
        config[0] = VENDOR | (DEVICE << 16);
        config[1] = 0x0000_0006; // memory space, bus master
        config[2] = CLASS_NVME;
        // A 64-bit memory BAR, as the real controller has.
        config[4] = DEFAULT_BAR as u32 | 0x4;
        config[5] = (DEFAULT_BAR >> 32) as u32;
        // Samsung's own subsystem: the drive is a product, not part of the
        // board.
        config[11] = 0xA801_144D;
        config[15] = u32::from(DEFAULT_IRQ) | (1 << 8);
        // A capability list, of the one capability: MSI-X, its table and
        // pending bits both in the register BAR.
        config[1] |= 1 << 20;
        config[13] = (CAP_MSIX * 4) as u32;
        config[CAP_MSIX] = 0x11 | (VECTORS as u32 - 1) << 16;
        config[CAP_MSIX + 1] = MSIX_TABLE as u32;
        config[CAP_MSIX + 2] = MSIX_PENDING as u32;

        let notify = Notify::default();
        let ready = Arc::new(AtomicUsize::new(0));
        let sectors = disk.sectors();
        let (jobs, done) = Self::spawn(disk, notify.clone(), ready.clone());
        Self {
            bdf,
            config,
            sizing: None,
            cc: 0,
            csts: 0,
            aqa: 0,
            asq: 0,
            acq: 0,
            intms: 0,
            sq: [Sq::default(); QUEUES],
            cq: [Cq::default(); QUEUES],
            rung: Vec::new(),
            sectors,
            jobs,
            done,
            ready,
            notify,
            epoch: 0,
            pic: None,
            irq: DEFAULT_IRQ,
            serial_seed: 0,
            traced: 0,
            // Every vector masked, as the capability says a table starts.
            table: [[0, 0, 0, 1]; VECTORS],
            pending: 0,
            posted: 0,
            outbox: Vec::new(),
        }
    }

    /// The messages raised since the last call. They are the drive's own
    /// writes to the interrupt window and go through the remapping unit as
    /// its.
    pub fn take_messages(&mut self) -> Vec<(u64, u32)> {
        std::mem::take(&mut self.outbox)
    }

    fn messages_on(&self) -> bool {
        self.config[CAP_MSIX] & MSIX_ENABLE != 0
    }

    fn masked(&self, vector: usize) -> bool {
        self.config[CAP_MSIX] & MSIX_FUNCTION_MASK != 0 || self.table[vector][3] & 1 != 0
    }

    /// Send `vector`'s message, or note that it is owed if it is masked.
    fn message(&mut self, vector: usize) {
        if self.masked(vector) {
            self.pending |= 1 << vector;
        } else {
            let [low, high, data, _] = self.table[vector];
            self.outbox.push((u64::from(low) | u64::from(high) << 32, data));
        }
    }

    /// Send what was owed by vectors that are masked no longer. A driver
    /// masks a vector while it works and expects to hear, on unmasking,
    /// about what arrived meanwhile: without this it waits for an answer
    /// it already has.
    fn send_owed(&mut self) {
        if !self.messages_on() {
            return;
        }
        for vector in 0..VECTORS {
            if self.pending & (1 << vector) != 0 && !self.masked(vector) {
                self.pending &= !(1 << vector);
                self.message(vector);
            }
        }
    }

    /// Tell the driver about the answers given since it was last told: by
    /// message for each queue that has new ones, or by the line.
    fn interrupt(&mut self) {
        let posted = std::mem::take(&mut self.posted);
        if self.messages_on() {
            for id in 0..QUEUES {
                let c = self.cq[id];
                if posted & (1 << id) != 0 && c.live && c.interrupts {
                    self.message(usize::from(c.vector).min(VECTORS - 1));
                }
            }
        }
        self.update_irq();
    }

    /// The disk on a thread of its own, for the reason the SATA drive's is:
    /// the thread that decodes a command is the one every processor's
    /// device accesses wait on.
    fn spawn(mut disk: Box<dyn Disk>, notify: Notify, ready: Arc<AtomicUsize>) -> (Option<Sender<Job>>, Option<Receiver<Done>>) {
        let (jobs, work) = std::sync::mpsc::channel::<Job>();
        let (finished, done) = std::sync::mpsc::channel();
        let spawned = std::thread::Builder::new().name("nvme".into()).spawn(move || {
            for mut job in work {
                let outcome = match std::mem::replace(&mut job.work, Work::Flush) {
                    Work::Read { lba, len } => {
                        let mut buf = vec![0u8; len];
                        disk.read(lba, &mut buf).map(|()| buf)
                    }
                    Work::Write { lba, data } => disk.write(lba, &data).map(|()| Vec::new()),
                    Work::Flush => {
                        let _ = disk.flush();
                        Ok(Vec::new())
                    }
                };
                ready.fetch_add(1, Ordering::Release);
                if finished.send(Done { job, outcome }).is_err() {
                    return;
                }
                if let Some(n) = notify.get() {
                    n();
                }
            }
        });
        match spawned {
            Ok(_) => (Some(jobs), Some(done)),
            Err(e) => {
                eprintln!("beemu: cannot start the drive's thread: {e}");
                (None, None)
            }
        }
    }

    pub fn with_irq(mut self, pic: std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>, irq: u8) -> Self {
        self.pic = Some(pic);
        self.irq = irq;
        self.config[15] = u32::from(irq) | (1 << 8);
        self
    }

    /// Draw the drive's serial number from `seed`: see the SATA drive's.
    pub fn with_serial_from(mut self, seed: u64) -> Self {
        self.serial_seed = seed;
        self
    }

    /// `wake` is called from the disk's thread when it has finished
    /// something, and must bring the machine round to [`Self::service`].
    pub fn set_notify(&self, wake: Box<dyn Fn() + Send + Sync>) {
        let _ = self.notify.set(wake);
    }

    pub fn sectors(&self) -> u64 {
        self.sectors
    }

    /// Whether there is anything for [`Self::service`] to do.
    pub fn wants_service(&self) -> bool {
        !self.rung.is_empty() || self.ready.load(Ordering::Acquire) != 0
    }

    fn serial(&self) -> String {
        let mut x = self.serial_seed ^ 0x6E76_6D65_9E37_79B9;
        x ^= x >> 31;
        x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        x ^= x >> 29;
        format!("S4EUNX0M{:06}{}", x % 1_000_000, (b'A' + ((x >> 40) % 26) as u8) as char)
    }

    fn enabled(&self) -> bool {
        self.csts & 1 != 0
    }

    /// The driver changed the configuration register: bring the controller
    /// up, take it down, or acknowledge a shutdown.
    fn configure(&mut self, val: u32) {
        let was = self.cc;
        if beemu_mem::debug_flag!("BEEMU_NVMEDBG") {
            eprintln!("beemu: nvme CC {was:#x} -> {val:#x}, AQA {:#x} ASQ {:#x} ACQ {:#x}", self.aqa, self.asq, self.acq);
        }
        self.cc = val;
        if val & 1 != 0 && was & 1 == 0 {
            self.traced = 0;
            self.sq = [Sq::default(); QUEUES];
            self.cq = [Cq::default(); QUEUES];
            let entries = |v: u32| (v & 0xFFF) + 1;
            self.sq[0] = Sq { base: self.asq & !(PAGE - 1), size: entries(self.aqa), head: 0, tail: 0, cq: 0, live: true };
            self.cq[0] = Cq {
                base: self.acq & !(PAGE - 1),
                size: entries(self.aqa >> 16),
                head: 0,
                tail: 0,
                phase: true,
                interrupts: true,
                vector: 0,
                live: true,
            };
            self.csts |= 1;
        } else if val & 1 == 0 && was & 1 != 0 {
            // A reset: every queue is gone, and what the disk still has in
            // hand is answered to nobody.
            self.sq = [Sq::default(); QUEUES];
            self.cq = [Cq::default(); QUEUES];
            self.rung.clear();
            self.epoch += 1;
            self.csts = 0;
            self.intms = 0;
            self.pending = 0;
            self.posted = 0;
            self.update_irq();
        }
        // A shutdown asked for is a shutdown done: there is nothing to
        // flush that a flush command has not.
        if (val >> 14) & 3 != 0 {
            self.csts = (self.csts & !0xC) | 0x8;
        } else {
            self.csts &= !0xC;
        }
    }

    /// The line is up while any queue that interrupts has answers the
    /// driver has not said it read.
    fn update_irq(&mut self) {
        // With messages in use the line is not: a device drives one or the
        // other.
        let waiting =
            !self.messages_on() && self.cq.iter().any(|c| c.live && c.interrupts && c.head != c.tail);
        if let Some(pic) = &self.pic {
            if beemu_mem::debug_flag!("BEEMU_NVMEDBG") && (self.traced < 40 || beemu_mem::debug_flag!("BEEMU_IRQDBG")) {
                eprintln!("beemu: nvme line {}", waiting && self.intms & 1 == 0);
            }
            pic.borrow_mut().set_line(self.irq, waiting && self.intms & 1 == 0);
        }
    }

    /// Put an answer on the completion queue of submission queue `sq`.
    fn complete(&mut self, bus: &mut dyn Bus, sq: u16, cid: u16, status: u16, result: u32) {
        let (head, cq) = (self.sq[sq as usize].head, self.sq[sq as usize].cq as usize);
        let c = &mut self.cq[cq];
        if !c.live {
            return;
        }
        let at = c.base + u64::from(c.tail) * 16;
        bus.write32(at, result);
        bus.write32(at + 4, 0);
        bus.write32(at + 8, head | u32::from(sq) << 16);
        bus.write32(at + 12, u32::from(cid) | u32::from(c.phase) << 16 | u32::from(status) << 17);
        c.tail += 1;
        if c.tail == c.size {
            c.tail = 0;
            c.phase = !c.phase;
        }
        self.posted |= 1 << cq;
    }

    /// The spans of guest memory a command's two page pointers name for
    /// `len` bytes of data.
    fn spans(bus: &dyn Bus, prp1: u64, prp2: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        let mut out = Vec::new();
        let first = ((PAGE - (prp1 & (PAGE - 1))) as usize).min(len);
        out.push((prp1, first));
        let mut left = len - first;
        if left == 0 {
            return Some(out);
        }
        if left <= PAGE as usize {
            out.push((prp2 & !(PAGE - 1), left));
            return Some(out);
        }
        // A list of pages, whose last entry is the next list when one page
        // of them is not enough.
        let mut list = prp2 & !3;
        let mut i = (list & (PAGE - 1)) / 8;
        list &= !(PAGE - 1);
        for _ in 0..1 << 16 {
            let entry = {
                let mut b = [0u8; 8];
                bus.read_bytes(list + i * 8, &mut b);
                u64::from_le_bytes(b)
            };
            if i == PAGE / 8 - 1 && left > PAGE as usize {
                list = entry & !(PAGE - 1);
                i = 0;
                continue;
            }
            let take = left.min(PAGE as usize);
            out.push((entry & !(PAGE - 1), take));
            left -= take;
            if left == 0 {
                return Some(out);
            }
            i += 1;
        }
        None
    }

    fn write_out(bus: &mut dyn Bus, spans: &[(u64, usize)], data: &[u8]) {
        let mut at = 0;
        for &(addr, len) in spans {
            let end = (at + len).min(data.len());
            if at < end {
                bus.write_bytes(addr, &data[at..end]);
            }
            at += len;
        }
    }

    fn read_in(bus: &dyn Bus, spans: &[(u64, usize)]) -> Vec<u8> {
        let mut data = vec![0u8; spans.iter().map(|s| s.1).sum()];
        let mut at = 0;
        for &(addr, len) in spans {
            bus.read_bytes(addr, &mut data[at..at + len]);
            at += len;
        }
        data
    }

    /// What the controller says of itself.
    fn identify_controller(&self) -> Vec<u8> {
        let mut d = vec![0u8; 4096];
        let text = |d: &mut [u8], at: usize, len: usize, s: &str| {
            d[at..at + len].fill(b' ');
            d[at..at + s.len().min(len)].copy_from_slice(&s.as_bytes()[..s.len().min(len)]);
        };
        d[0..2].copy_from_slice(&(VENDOR as u16).to_le_bytes());
        d[2..4].copy_from_slice(&(VENDOR as u16).to_le_bytes());
        text(&mut d, 4, 20, &self.serial());
        text(&mut d, 24, 40, model_for(self.sectors));
        text(&mut d, 64, 8, "2B2QEXM7");
        d[72] = 2; // recommended arbitration burst
        d[73..76].copy_from_slice(&[0x38, 0x25, 0x00]); // Samsung's IEEE number
        d[77] = MDTS;
        d[78] = 4; // controller id
        d[80..84].copy_from_slice(&0x0001_0300u32.to_le_bytes());
        d[84..88].copy_from_slice(&200_000u32.to_le_bytes()); // RTD3 resume latency
        d[88..92].copy_from_slice(&8_000_000u32.to_le_bytes()); // and entry
        d[256] = 0x17; // security, format, firmware download, self-test
        d[258] = 7; // abort command limit
        d[259] = 3; // asynchronous event request limit
        d[260] = 0x16; // firmware slots
        d[261] = 0x03; // log pages: SMART per namespace, command effects
        d[262] = 63; // error log entries
        d[266..268].copy_from_slice(&358u16.to_le_bytes()); // warning temperature, kelvin
        d[268..270].copy_from_slice(&358u16.to_le_bytes());
        d[512] = 0x66; // submission queue entries: 64 bytes
        d[513] = 0x44; // completion queue entries: 16
        d[516..520].copy_from_slice(&1u32.to_le_bytes()); // one namespace
        d[520] = 0x0C; // dataset management and write zeroes
        d[525] = 1; // a volatile write cache
        let nqn = format!("nqn.1994-11.com.samsung:nvme:970M.2:{}", self.serial());
        d[768..768 + nqn.len()].copy_from_slice(nqn.as_bytes());
        // Power state 0: 7.8 W.
        d[2048..2050].copy_from_slice(&780u16.to_le_bytes());
        d
    }

    fn identify_namespace(&self) -> Vec<u8> {
        let mut d = vec![0u8; 4096];
        for at in [0, 8, 16] {
            d[at..at + 8].copy_from_slice(&self.sectors.to_le_bytes());
        }
        d[120..128].copy_from_slice(&self.eui64());
        d[130] = 9; // LBA format 0: 512-byte sectors, no metadata
        d
    }

    /// The namespace's own number: Samsung's, then one of the drive's.
    fn eui64(&self) -> [u8; 8] {
        let mut e = [0x00, 0x25, 0x38, 0, 0, 0, 0, 0];
        e[3..].copy_from_slice(&self.serial_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes()[..5]);
        e
    }

    /// Run one admin command. Nothing, for one that is answered later or
    /// never.
    fn admin(&mut self, bus: &mut dyn Bus, c: &[u32; 16]) -> Option<(u16, u32)> {
        let (opcode, nsid) = (c[0] as u8, c[1]);
        let (prp1, prp2) = (u64::from(c[6]) | u64::from(c[7]) << 32, u64::from(c[8]) | u64::from(c[9]) << 32);
        let give = |bus: &mut dyn Bus, data: &[u8]| match Self::spans(bus, prp1, prp2, data.len()) {
            Some(s) => {
                Self::write_out(bus, &s, data);
                (status::SUCCESS, 0)
            }
            None => (status::DATA_TRANSFER_ERROR, 0),
        };
        Some(match opcode {
            // Identify.
            0x06 => match c[10] & 0xFF {
                0 if nsid == 1 => give(bus, &self.identify_namespace()),
                0 => give(bus, &[0u8; 4096]),
                1 => give(bus, &self.identify_controller()),
                // The namespaces in use, above the one named.
                2 => {
                    let mut d = [0u8; 4096];
                    if nsid < 1 {
                        d[0] = 1;
                    }
                    give(bus, &d)
                }
                // How the namespace is told apart: its EUI-64.
                3 if nsid == 1 => {
                    let mut d = [0u8; 4096];
                    d[0] = 1;
                    d[1] = 8;
                    d[4..12].copy_from_slice(&self.eui64());
                    give(bus, &d)
                }
                _ => (status::INVALID_FIELD, 0),
            },
            // Create a completion queue, then a submission queue for it.
            0x05 => {
                let (id, size) = ((c[10] & 0xFFFF) as usize, (c[10] >> 16) + 1);
                if id == 0 || id >= QUEUES || self.cq[id].live {
                    (status::INVALID_QUEUE, 0)
                } else if !(2..=MAX_ENTRIES + 1).contains(&size) {
                    (status::INVALID_QUEUE_SIZE, 0)
                } else {
                    self.cq[id] = Cq {
                        base: prp1 & !(PAGE - 1),
                        size,
                        head: 0,
                        tail: 0,
                        phase: true,
                        interrupts: c[11] & 2 != 0,
                        vector: (c[11] >> 16) as u16,
                        live: true,
                    };
                    (status::SUCCESS, 0)
                }
            }
            0x01 => {
                let (id, size, cq) = ((c[10] & 0xFFFF) as usize, (c[10] >> 16) + 1, (c[11] >> 16) as usize);
                if id == 0 || id >= QUEUES || self.sq[id].live || cq >= QUEUES || !self.cq[cq].live {
                    (status::INVALID_QUEUE, 0)
                } else if !(2..=MAX_ENTRIES + 1).contains(&size) {
                    (status::INVALID_QUEUE_SIZE, 0)
                } else {
                    self.sq[id] = Sq { base: prp1 & !(PAGE - 1), size, head: 0, tail: 0, cq: cq as u16, live: true };
                    (status::SUCCESS, 0)
                }
            }
            // Delete a submission queue, a completion queue.
            0x00 | 0x04 => {
                let id = (c[10] & 0xFFFF) as usize;
                if id == 0 || id >= QUEUES {
                    (status::INVALID_QUEUE, 0)
                } else {
                    if opcode == 0x00 {
                        self.sq[id] = Sq::default();
                    } else {
                        self.cq[id] = Cq::default();
                        self.update_irq();
                    }
                    (status::SUCCESS, 0)
                }
            }
            // A log page: nothing has gone wrong, and the drive is new.
            0x02 => {
                let len = (((c[10] >> 16) & 0xFFF) as usize + 1) * 4;
                give(bus, &vec![0u8; len.min(4096)])
            }
            // Set features, get features. The one that is answered with a
            // number is how many queues there may be.
            0x09 | 0x0A => {
                let queues = (QUEUES as u32 - 2) << 16 | (QUEUES as u32 - 2);
                (status::SUCCESS, if c[10] & 0xFF == 0x07 { queues } else { 0 })
            }
            // Abort: the command named has already run or will.
            0x08 => (status::SUCCESS, 1),
            // A request to be told of events. There are none to tell of, so
            // it is never answered, which is what the driver expects of it.
            0x0C => return None,
            _ => (status::INVALID_OPCODE, 0),
        })
    }

    /// Run one I/O command: answered now, or handed to the disk.
    fn io(&mut self, bus: &mut dyn Bus, sq: u16, c: &[u32; 16]) -> Option<(u16, u32)> {
        let (opcode, cid, nsid) = (c[0] as u8, (c[0] >> 16) as u16, c[1]);
        if nsid != 1 {
            return Some((status::INVALID_NAMESPACE, 0));
        }
        let (prp1, prp2) = (u64::from(c[6]) | u64::from(c[7]) << 32, u64::from(c[8]) | u64::from(c[9]) << 32);
        let lba = u64::from(c[10]) | u64::from(c[11]) << 32;
        let blocks = u64::from(c[12] & 0xFFFF) + 1;
        let len = (blocks * SECTOR) as usize;
        let work = match opcode {
            0x00 => (Work::Flush, Vec::new()),
            0x01 | 0x02 | 0x08 => {
                if lba.checked_add(blocks).is_none_or(|end| end > self.sectors) {
                    return Some((status::LBA_OUT_OF_RANGE, 0));
                }
                match opcode {
                    // Write zeroes carries no data.
                    0x08 => (Work::Write { lba, data: vec![0u8; len] }, Vec::new()),
                    _ => {
                        let Some(spans) = Self::spans(bus, prp1, prp2, len) else {
                            return Some((status::DATA_TRANSFER_ERROR, 0));
                        };
                        if opcode == 0x01 {
                            (Work::Write { lba, data: Self::read_in(bus, &spans) }, Vec::new())
                        } else {
                            (Work::Read { lba, len }, spans)
                        }
                    }
                }
            }
            // Dataset management: told which blocks are no longer needed.
            // The image keeps them; nothing reads them back expecting less.
            0x09 => return Some((status::SUCCESS, 0)),
            _ => return Some((status::INVALID_OPCODE, 0)),
        };
        let job = Job { work: work.0, sq, cid, spans: work.1, epoch: self.epoch };
        match &self.jobs {
            Some(jobs) if jobs.send(job).is_ok() => None,
            _ => Some((status::DATA_TRANSFER_ERROR, 0)),
        }
    }

    /// Do what the doorbells asked for and collect what the disk has
    /// finished, with a bus to reach the guest's queues through.
    pub fn service(&mut self, bus: &mut dyn Bus) {
        let mut answered = false;
        // What the disk has finished.
        while self.ready.load(Ordering::Acquire) != 0 {
            let Some(done) = self.done.as_ref().and_then(|d| d.try_recv().ok()) else { break };
            self.ready.fetch_sub(1, Ordering::AcqRel);
            if done.job.epoch != self.epoch || !self.enabled() {
                continue;
            }
            let code = match &done.outcome {
                Ok(data) => {
                    Self::write_out(bus, &done.job.spans, data);
                    status::SUCCESS
                }
                Err(_) => status::DATA_TRANSFER_ERROR,
            };
            self.complete(bus, done.job.sq, done.job.cid, code, 0);
            answered = true;
        }
        // New commands, on each queue that was rung.
        for id in std::mem::take(&mut self.rung) {
            if !self.enabled() {
                break;
            }
            loop {
                let q = self.sq[id as usize];
                if !q.live || q.head == q.tail {
                    break;
                }
                let mut raw = [0u8; 64];
                bus.read_bytes(q.base + u64::from(q.head) * 64, &mut raw);
                let mut c = [0u32; 16];
                for (i, w) in c.iter_mut().enumerate() {
                    *w = u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
                }
                self.sq[id as usize].head = (q.head + 1) % q.size;
                let cid = (c[0] >> 16) as u16;
                let now = if id == 0 { self.admin(bus, &c) } else { self.io(bus, id, &c) };
                // `BEEMU_NVMEDBG`: every admin command and what it was
                // told, and the first of the reads and writes — what a
                // driver that gives the drive up was asking when it did.
                if beemu_mem::debug_flag!("BEEMU_NVMEDBG") && (id == 0 || self.traced < 40) {
                    self.traced += u32::from(id != 0);
                    eprintln!(
                        "beemu: nvme q{id} op {:#04x} nsid {} cdw10 {:#x} cdw11 {:#x} cdw12 {:#x} prp {:#x} {:#x} -> {:x?}",
                        c[0] & 0xFF,
                        c[1],
                        c[10],
                        c[11],
                        c[12],
                        u64::from(c[6]) | u64::from(c[7]) << 32,
                        u64::from(c[8]) | u64::from(c[9]) << 32,
                        now
                    );
                }
                if let Some((code, result)) = now {
                    self.complete(bus, id, cid, code, result);
                    answered = true;
                }
            }
        }
        if answered {
            self.interrupt();
        }
    }

    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset / 4) as usize;
        match (i, self.sizing) {
            (4, Some(4)) => !(BAR_LEN as u32 - 1) | 0x4,
            (5, Some(5)) => 0xFFFF_FFFF,
            _ => self.config[i],
        }
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let i = (offset / 4) as usize;
        match i {
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0xFFFF),
            4 | 5 => self.sizing = (val == 0xFFFF_FFFF).then_some(i),
            15 => self.config[15] = (self.config[15] & 0xFFFF_FF00) | (val & 0xFF),
            // Of the capability's first word only "enable" and "mask them
            // all" can be written.
            CAP_MSIX => {
                let writable = MSIX_ENABLE | MSIX_FUNCTION_MASK;
                self.config[i] = (self.config[i] & !writable) | (val & writable);
                self.send_owed();
                self.update_irq();
            }
            _ => {}
        }
    }
}

/// The model of this range with `sectors` sectors, or the commonest for a
/// size none has: see the SATA drive's `model_for`.
fn model_for(sectors: u64) -> &'static str {
    match sectors {
        488_397_168 => "Samsung SSD 970 EVO Plus 250GB",
        1_953_525_168 => "Samsung SSD 970 EVO Plus 1TB",
        3_907_029_168 => "Samsung SSD 970 EVO Plus 2TB",
        _ => "Samsung SSD 970 EVO Plus 500GB",
    }
}

impl Mmio for Nvme {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        // Up to sixteen queues of a thousand entries; a page is four
        // kibibytes; the NVM command set; a ready time-out of 30 seconds.
        let cap: u64 = u64::from(MAX_ENTRIES) | 1 << 16 | 60 << 24 | 1 << 37;
        if (MSIX_TABLE..MSIX_TABLE + 16 * VECTORS as u64).contains(&offset) {
            let at = (offset - MSIX_TABLE) as usize;
            return u64::from(self.table[at / 16][(at % 16) / 4]);
        }
        let whole = match offset & !7 {
            MSIX_PENDING => self.pending,
            REG_CAP => cap,
            REG_VS => 0x0001_0300 | u64::from(self.intms) << 32,
            REG_INTMC => u64::from(self.intms) | u64::from(self.cc) << 32,
            at if at == REG_CSTS & !7 => u64::from(self.csts) << 32,
            0x20 => u64::from(self.aqa) << 32,
            REG_ASQ => self.asq,
            REG_ACQ => self.acq,
            _ => 0,
        };
        let v = whole >> ((offset & 7) * 8);
        match len {
            8 => v,
            4 => v & 0xFFFF_FFFF,
            2 => v & 0xFFFF,
            _ => v & 0xFF,
        }
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        if beemu_mem::debug_flag!("BEEMU_NVMEDBG") && (self.traced < 40 || beemu_mem::debug_flag!("BEEMU_IRQDBG")) {
            eprintln!("beemu: nvme write {offset:#x} = {val:#x} ({len}), intms {:#x}", self.intms);
        }
        if (MSIX_TABLE..MSIX_TABLE + 16 * VECTORS as u64).contains(&offset) {
            let at = (offset - MSIX_TABLE) as usize;
            self.table[at / 16][(at % 16) / 4] = val as u32;
            if len == 8 && at.is_multiple_of(8) {
                self.table[at / 16][(at % 16) / 4 + 1] = (val >> 32) as u32;
            }
            self.send_owed();
            return;
        }
        if offset >= DOORBELLS {
            let which = (offset - DOORBELLS) / 4;
            let (id, completion) = ((which / 2) as usize, which % 2 == 1);
            if id >= QUEUES {
                return;
            }
            if completion {
                if self.cq[id].live && (val as u32) < self.cq[id].size {
                    self.cq[id].head = val as u32;
                    self.update_irq();
                }
            } else if self.sq[id].live && (val as u32) < self.sq[id].size {
                self.sq[id].tail = val as u32;
                if !self.rung.contains(&(id as u16)) {
                    self.rung.push(id as u16);
                }
            }
            return;
        }
        let v = val as u32;
        // The two addresses may be written whole or a half at a time.
        let halves = |old: u64, at: u64| match (len, offset - at) {
            (8, 0) => val,
            (_, 0) => (old & !0xFFFF_FFFF) | u64::from(v),
            _ => (old & 0xFFFF_FFFF) | u64::from(v) << 32,
        };
        match offset {
            REG_INTMS => {
                self.intms |= v;
                self.update_irq();
            }
            REG_INTMC => {
                self.intms &= !v;
                self.update_irq();
            }
            REG_CC => self.configure(v),
            REG_AQA => self.aqa = v,
            REG_ASQ | 0x2C => self.asq = halves(self.asq, REG_ASQ),
            REG_ACQ | 0x34 => self.acq = halves(self.acq, REG_ACQ),
            _ => {
                if beemu_mem::debug_flag!("BEEMU_NVMEDBG") {
                    eprintln!("beemu: nvme write to {offset:#x} of {val:#x} ({len}) taken no notice of");
                }
            }
        }
    }
}

/// The drive as PCI enumeration sees it, sharing one model with the bus.
pub struct NvmePci(pub std::rc::Rc<std::cell::RefCell<Nvme>>);

impl PciDevice for NvmePci {
    fn config_read(&self, offset: u8) -> u32 {
        self.0.borrow().config_read(offset)
    }
    fn config_write(&mut self, offset: u8, val: u32) {
        self.0.borrow_mut().config_write(offset, val);
    }
    fn bdf(&self) -> u32 {
        self.0.borrow().bdf
    }
    fn name(&self) -> &str {
        "nvme"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::MemoryDisk;
    use beemu_mem::PhysBus;

    const ASQ: u64 = 0x1_0000;
    const ACQ: u64 = 0x2_0000;
    const IOSQ: u64 = 0x3_0000;
    const IOCQ: u64 = 0x4_0000;
    const DATA: u64 = 0x10_0000;

    /// A disk of a size and nothing else: a real drive's sector count is a
    /// quarter of a terabyte, which a disk held in memory would ask for.
    struct Blank(u64);

    impl Disk for Blank {
        fn sectors(&self) -> u64 {
            self.0
        }
        fn read(&mut self, _lba: u64, buf: &mut [u8]) -> std::io::Result<()> {
            buf.fill(0);
            Ok(())
        }
        fn write(&mut self, _lba: u64, _data: &[u8]) -> std::io::Result<()> {
            Ok(())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A controller brought up as a driver brings one up, with one I/O
    /// queue pair made.
    fn up(sectors: u64) -> (PhysBus, Nvme) {
        let disk: Box<dyn Disk> =
            if sectors > 1 << 20 { Box::new(Blank(sectors)) } else { Box::new(MemoryDisk::new(sectors)) };
        up_on(disk)
    }

    fn up_on(disk: Box<dyn Disk>) -> (PhysBus, Nvme) {
        let mut bus = PhysBus::new(4 << 20);
        let mut c = Nvme::new(0, disk);
        c.mmio_write(REG_AQA, 4, 63 << 16 | 63);
        c.mmio_write(REG_ASQ, 8, ASQ);
        c.mmio_write(REG_ACQ, 8, ACQ);
        c.mmio_write(REG_CC, 4, 0x0046_0001);
        assert_eq!(c.mmio_read(REG_CSTS, 4) & 1, 1, "ready once enabled");
        let (s, _) = admin(&mut bus, &mut c, &[(0, 0x05), (6, IOCQ as u32), (10, 63 << 16 | 1), (11, 3)]);
        assert_eq!(s, 0, "completion queue made");
        let (s, _) = admin(&mut bus, &mut c, &[(0, 0x01), (6, IOSQ as u32), (10, 63 << 16 | 1), (11, 1 << 16 | 1)]);
        assert_eq!(s, 0, "submission queue made");
        (bus, c)
    }

    /// Queue a command on `sq` at `base`, ring, and service until its
    /// answer is on the completion queue at `cq_base`; its status and
    /// result.
    fn run(bus: &mut PhysBus, c: &mut Nvme, sq: usize, base: u64, cq_base: u64, fields: &[(usize, u32)]) -> (u16, u32) {
        let tail = c.sq[sq].tail;
        let at = base + u64::from(tail) * 64;
        bus.write_bytes(at, &[0u8; 64]);
        for &(i, v) in fields {
            let v = if i == 0 { v | (0x100 + tail) << 16 } else { v };
            bus.write32(at + i as u64 * 4, v);
        }
        let cq = c.sq[sq].cq as usize;
        let slot = c.cq[cq].tail;
        c.mmio_write(DOORBELLS + sq as u64 * 8, 4, u64::from((tail + 1) % c.sq[sq].size));
        for _ in 0..2000 {
            c.service(bus);
            if c.cq[cq].tail != slot {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_ne!(c.cq[cq].tail, slot, "the command was answered");
        let e = cq_base + u64::from(slot) * 16;
        let dw3 = bus.read32(e + 12);
        assert_eq!(dw3 & 0xFFFF, 0x100 + tail, "the answer names the command");
        c.mmio_write(DOORBELLS + sq as u64 * 8 + 4, 4, u64::from(c.cq[cq].tail));
        ((dw3 >> 17) as u16, bus.read32(e))
    }

    fn admin(bus: &mut PhysBus, c: &mut Nvme, fields: &[(usize, u32)]) -> (u16, u32) {
        run(bus, c, 0, ASQ, ACQ, fields)
    }

    #[test]
    fn it_says_what_it_is() {
        let (mut bus, mut c) = up(488_397_168);
        let (s, _) = admin(&mut bus, &mut c, &[(0, 0x06), (6, DATA as u32), (10, 1)]);
        assert_eq!(s, 0);
        let mut d = [0u8; 4096];
        bus.read_bytes(DATA, &mut d);
        assert_eq!(&d[24..54], b"Samsung SSD 970 EVO Plus 250GB");
        assert_eq!(d[512], 0x66);
        let (s, _) = admin(&mut bus, &mut c, &[(0, 0x06), (1, 1), (6, DATA as u32), (10, 0)]);
        assert_eq!(s, 0);
        bus.read_bytes(DATA, &mut d);
        assert_eq!(u64::from_le_bytes(d[0..8].try_into().unwrap()), 488_397_168);
        assert_eq!(d[130], 9, "512-byte sectors");
    }

    /// What is written comes back, across a transfer long enough to need a
    /// list of pages and starting part of the way into one.
    #[test]
    fn a_write_is_read_back_through_a_list_of_pages() {
        let (mut bus, mut c) = up(4096);
        let blocks = 40u32; // 20 KiB: five pages and a bit
        let data: Vec<u8> = (0..blocks as usize * 512).map(|i| (i * 7 + i / 300) as u8).collect();
        // Written from one run of memory, read back to scattered pages.
        bus.write_bytes(DATA + 0x200, &data);
        let list = DATA + 0x10000;
        for i in 0..5u64 {
            bus.write_bytes(list + i * 8, &(DATA + 0x1000 * (i + 1)).to_le_bytes());
        }
        let w = [(0, 0x01), (1, 1), (6, (DATA + 0x200) as u32), (8, list as u32), (10, 100), (12, blocks - 1)];
        assert_eq!(run(&mut bus, &mut c, 1, IOSQ, IOCQ, &w).0, 0);
        let back = DATA + 0x20000;
        let list2 = DATA + 0x30000;
        for i in 0..5u64 {
            bus.write_bytes(list2 + i * 8, &(back + 0x2000 * (i + 1)).to_le_bytes());
        }
        let r = [(0, 0x02), (1, 1), (6, (back + 0x200) as u32), (8, list2 as u32), (10, 100), (12, blocks - 1)];
        assert_eq!(run(&mut bus, &mut c, 1, IOSQ, IOCQ, &r).0, 0);
        let mut got = vec![0u8; data.len()];
        bus.read_bytes(back + 0x200, &mut got[..0xE00]);
        let mut at = 0xE00;
        for i in 0..5u64 {
            let take = (data.len() - at).min(4096);
            bus.read_bytes(back + 0x2000 * (i + 1), &mut got[at..at + take]);
            at += take;
        }
        assert!(got == data);
    }

    #[test]
    fn a_read_past_the_end_is_refused() {
        let (mut bus, mut c) = up(1000);
        let r = [(0, 0x02), (1, 1), (6, DATA as u32), (10, 999), (12, 1)];
        assert_eq!(run(&mut bus, &mut c, 1, IOSQ, IOCQ, &r).0, status::LBA_OUT_OF_RANGE);
    }

    /// The line goes up when an answer is waiting and down when the driver
    /// has said how far it read — and stays down while masked.
    #[test]
    fn the_interrupt_follows_what_is_unread() {
        let (mut bus, mut c) = up(1000);
        let waiting = |c: &Nvme| c.cq.iter().any(|q| q.live && q.interrupts && q.head != q.tail);
        assert!(!waiting(&c));
        let tail = c.sq[0].tail;
        bus.write_bytes(ASQ + u64::from(tail) * 64, &[0u8; 64]);
        bus.write32(ASQ + u64::from(tail) * 64, 0x0A);
        c.mmio_write(DOORBELLS, 4, u64::from(tail + 1));
        c.service(&mut bus);
        assert!(waiting(&c), "an answer nobody has read");
        c.mmio_write(DOORBELLS + 4, 4, u64::from(c.cq[0].tail));
        assert!(!waiting(&c));
    }

    /// With messages enabled an answer sends its queue's message, a masked
    /// vector's is kept until it is unmasked, and the line stays down.
    #[test]
    fn an_answer_sends_its_message_once_unmasked() {
        let (mut bus, mut c) = up(1000);
        let ask = |bus: &mut PhysBus, c: &mut Nvme| {
            let tail = c.sq[0].tail;
            bus.write_bytes(ASQ + u64::from(tail) * 64, &[0u8; 64]);
            bus.write32(ASQ + u64::from(tail) * 64, 0x0A);
            c.mmio_write(DOORBELLS, 4, u64::from(tail + 1));
            c.service(bus);
        };
        assert_eq!(c.config_read(0x34), 0x40, "a capability list");
        assert_eq!(c.config_read(0x40) & 0xFF, 0x11, "of MSI-X");
        c.mmio_write(MSIX_TABLE, 4, 0xFEE0_1000);
        c.mmio_write(MSIX_TABLE + 8, 4, 0x41);
        c.config_write(0x40, MSIX_ENABLE);
        ask(&mut bus, &mut c);
        assert!(c.take_messages().is_empty(), "masked: nothing sent");
        assert_eq!(c.mmio_read(MSIX_PENDING, 4) & 1, 1, "but owed");
        c.mmio_write(MSIX_TABLE + 12, 4, 0);
        assert_eq!(c.take_messages(), vec![(0xFEE0_1000, 0x41)], "sent on unmasking");
        assert_eq!(c.mmio_read(MSIX_PENDING, 4) & 1, 0);
        ask(&mut bus, &mut c);
        assert_eq!(c.take_messages().len(), 1, "and at once when not masked");
    }

    #[test]
    fn a_reset_forgets_the_queues() {
        let (_, mut c) = up(1000);
        c.mmio_write(REG_CC, 4, 0);
        assert_eq!(c.mmio_read(REG_CSTS, 4) & 1, 0);
        assert!(!c.sq[1].live && !c.cq[1].live);
    }
}
