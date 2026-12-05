//! An NVMe drive: the firmware's driver for the disk a machine boots from
//! when that disk is not on the SATA controller.
//!
//! Polled, with interrupts masked, one command at a time: an admin queue
//! to find out what the drive is and to make one I/O queue, and that queue
//! for everything read and written. A transfer goes through a buffer of
//! the driver's own, a quarter of a megabyte at a time, which is all a
//! loader reading a kernel a file at a time needs of it.

use crate::mem;
use crate::pci::Function;
use beemu_uefi::memmap::kind;
use core::cell::Cell;

const CAP: u64 = 0x00;
const INTMS: u64 = 0x0C;
const CC: u64 = 0x14;
const CSTS: u64 = 0x1C;
const AQA: u64 = 0x24;
const ASQ: u64 = 0x28;
const ACQ: u64 = 0x30;
const DOORBELLS: u64 = 0x1000;

/// Entries in each queue: one command is ever outstanding.
const ENTRIES: u32 = 16;
const PAGE: u64 = 4096;
/// The buffer transfers go through, in pages.
const BOUNCE_PAGES: u64 = 64;

/// A queue pair: where each queue is and how far along it this has got.
struct Queues {
    id: u16,
    sq: u64,
    cq: u64,
    tail: Cell<u32>,
    head: Cell<u32>,
    /// The phase an entry not yet read carries.
    phase: Cell<bool>,
}

pub struct Drive {
    regs: u64,
    /// How far apart the doorbells are.
    stride: u64,
    pub block_size: u32,
    pub blocks: u64,
    /// The namespace's own number, for the path it is named by.
    pub eui64: [u8; 8],
    admin: Queues,
    io: Queues,
    /// A page for the list of pages a long transfer names.
    list: u64,
    bounce: u64,
    next: Cell<u16>,
}

fn r32(at: u64) -> u32 {
    // SAFETY: the controller's registers, identity-mapped.
    unsafe { core::ptr::read_volatile(at as *const u32) }
}
fn w32(at: u64, v: u32) {
    // SAFETY: as above.
    unsafe { core::ptr::write_volatile(at as *mut u32, v) }
}

impl Drive {
    /// Queue `cmd` on `q`, wait for its answer, and say whether the drive
    /// took it.
    fn run(&self, q: &Queues, mut cmd: [u32; 16]) -> Result<(), ()> {
        let cid = self.next.get();
        self.next.set(cid.wrapping_add(1));
        cmd[0] = (cmd[0] & 0xFFFF) | u32::from(cid) << 16;
        let tail = q.tail.get();
        // SAFETY: the queue's own page, sixty-four bytes an entry.
        unsafe { core::ptr::write_volatile((q.sq + u64::from(tail) * 64) as *mut [u32; 16], cmd) };
        let tail = (tail + 1) % ENTRIES;
        q.tail.set(tail);
        w32(self.regs + DOORBELLS + u64::from(q.id) * 2 * self.stride, tail);

        let head = q.head.get();
        let entry = q.cq + u64::from(head) * 16;
        let mut waited = 0u64;
        // The phase bit turning to the one expected is the answer arriving.
        while (r32(entry + 12) >> 16) & 1 != u32::from(q.phase.get()) {
            waited += 1;
            if waited > 2_000_000_000 {
                log!("nvme: no answer to command {:#x}", cmd[0] & 0xFF);
                return Err(());
            }
            core::hint::spin_loop();
        }
        let status = r32(entry + 12) >> 17;
        let head = (head + 1) % ENTRIES;
        q.head.set(head);
        if head == 0 {
            q.phase.set(!q.phase.get());
        }
        w32(self.regs + DOORBELLS + (u64::from(q.id) * 2 + 1) * self.stride, head);
        if status == 0 {
            Ok(())
        } else {
            log!("nvme: command {:#x} failed, status {status:#x}", cmd[0] & 0xFF);
            Err(())
        }
    }

    /// The two page pointers for `len` bytes in the bounce buffer.
    fn pointers(&self, len: usize) -> (u64, u64) {
        let pages = (len as u64).div_ceil(PAGE);
        if pages <= 1 {
            return (self.bounce, 0);
        }
        if pages == 2 {
            return (self.bounce, self.bounce + PAGE);
        }
        for i in 1..pages {
            // SAFETY: the list page holds 512 entries and a transfer is at
            // most BOUNCE_PAGES pages.
            unsafe { core::ptr::write_volatile((self.list + (i - 1) * 8) as *mut u64, self.bounce + i * PAGE) };
        }
        (self.bounce, self.list)
    }

    fn transfer(&self, mut lba: u64, mut buf: *mut u8, mut n: usize, write: bool) -> Result<(), ()> {
        let bs = self.block_size as usize;
        let per = (BOUNCE_PAGES * PAGE) as usize / bs;
        while n > 0 {
            let k = n.min(per);
            let len = k * bs;
            if write {
                // SAFETY: the caller's buffer holds `len` bytes, and so
                // does the bounce buffer.
                unsafe { core::ptr::copy_nonoverlapping(buf, self.bounce as *mut u8, len) };
            }
            let (p1, p2) = self.pointers(len);
            let mut c = [0u32; 16];
            c[0] = if write { 0x01 } else { 0x02 };
            c[1] = 1;
            c[6] = p1 as u32;
            c[7] = (p1 >> 32) as u32;
            c[8] = p2 as u32;
            c[9] = (p2 >> 32) as u32;
            c[10] = lba as u32;
            c[11] = (lba >> 32) as u32;
            c[12] = k as u32 - 1;
            self.run(&self.io, c)?;
            if !write {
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

    pub fn read(&self, lba: u64, buf: *mut u8, n: usize) -> Result<(), ()> {
        self.transfer(lba, buf, n, false)
    }

    pub fn write(&self, lba: u64, buf: *const u8, n: usize) -> Result<(), ()> {
        self.transfer(lba, buf as *mut u8, n, true)
    }

    pub fn flush(&self) -> Result<(), ()> {
        let mut c = [0u32; 16];
        c[1] = 1;
        self.run(&self.io, c)
    }
}

/// Bring the controller up and find its first namespace.
pub fn init(f: &Function) -> Option<Drive> {
    f.enable();
    let regs = f.bar(0);
    if regs == 0 {
        return None;
    }
    let stride = 4u64 << (r32(regs + CAP + 4) & 0xF);
    // Off, then on with queues of this driver's own: whatever was there
    // before is nobody's.
    w32(regs + CC, 0);
    let settle = |ready: u32| {
        for _ in 0..500_000_000u64 {
            if r32(regs + CSTS) & 1 == ready {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    };
    if !settle(0) {
        log!("nvme: the controller would not stop");
        return None;
    }
    let pages = mem::low_pages(kind::BOOT_SERVICES_DATA, 6)?;
    let bounce = mem::low_pages(kind::BOOT_SERVICES_DATA, BOUNCE_PAGES)?;
    // SAFETY: six pages just handed out.
    unsafe { core::ptr::write_bytes(pages as *mut u8, 0, 6 * PAGE as usize) };
    let queues = |id: u16, sq: u64, cq: u64| Queues {
        id,
        sq,
        cq,
        tail: Cell::new(0),
        head: Cell::new(0),
        phase: Cell::new(true),
    };
    let mut d = Drive {
        regs,
        stride,
        block_size: 512,
        blocks: 0,
        eui64: [0; 8],
        admin: queues(0, pages, pages + PAGE),
        io: queues(1, pages + 2 * PAGE, pages + 3 * PAGE),
        list: pages + 4 * PAGE,
        bounce,
        next: Cell::new(1),
    };
    w32(regs + INTMS, 0xFFFF_FFFF);
    w32(regs + AQA, (ENTRIES - 1) << 16 | (ENTRIES - 1));
    w32(regs + ASQ, d.admin.sq as u32);
    w32(regs + ASQ + 4, (d.admin.sq >> 32) as u32);
    w32(regs + ACQ, d.admin.cq as u32);
    w32(regs + ACQ + 4, (d.admin.cq >> 32) as u32);
    // Enabled, with entries of sixty-four and sixteen bytes.
    w32(regs + CC, 1 | 6 << 16 | 4 << 20);
    if !settle(1) {
        log!("nvme: the controller did not come ready");
        return None;
    }

    // What the first namespace is.
    let id = pages + 5 * PAGE;
    let mut c = [0u32; 16];
    c[0] = 0x06;
    c[1] = 1;
    c[6] = id as u32;
    c[7] = (id >> 32) as u32;
    d.run(&d.admin, c).ok()?;
    // SAFETY: the page the drive has just filled.
    let ns = unsafe { core::slice::from_raw_parts(id as *const u8, 4096) };
    d.blocks = u64::from_le_bytes([ns[0], ns[1], ns[2], ns[3], ns[4], ns[5], ns[6], ns[7]]);
    let format = (ns[26] & 0xF) as usize;
    d.block_size = 1 << ns[128 + format * 4 + 2].clamp(9, 12);
    d.eui64.copy_from_slice(&ns[120..128]);

    // One I/O queue pair: the completion queue first, then the submission
    // queue that answers to it. Contiguous, and without interrupts.
    let mut c = [0u32; 16];
    c[0] = 0x05;
    c[6] = d.io.cq as u32;
    c[7] = (d.io.cq >> 32) as u32;
    c[10] = (ENTRIES - 1) << 16 | 1;
    c[11] = 1;
    d.run(&d.admin, c).ok()?;
    let mut c = [0u32; 16];
    c[0] = 0x01;
    c[6] = d.io.sq as u32;
    c[7] = (d.io.sq >> 32) as u32;
    c[10] = (ENTRIES - 1) << 16 | 1;
    c[11] = 1 << 16 | 1;
    d.run(&d.admin, c).ok()?;
    log!("nvme: {} blocks of {}", d.blocks, d.block_size);
    Some(d)
}
