//! The picture a passed-through NVIDIA card is showing, taken from the card
//! itself, with nothing running in the guest.
//!
//! The card's display engine scans a frame out of its own video memory.
//! Reading that memory from the host is hopeless — a read of card memory is
//! a round trip over PCIe, twenty megabytes a second at best, two frames a
//! second — but the card will copy it into ordinary memory itself, by DMA,
//! at gigabytes a second, if it is asked the way its driver asks: with a
//! command in a channel. So this makes a channel of its own beside the
//! driver's, on a copy engine the driver does not share with graphics, whose
//! every structure lives in host memory the guest has never heard of, and
//! queues one command a frame: "copy the buffer on screen to this address".
//!
//! What that buys over a program in the guest sending frames
//! ([`crate::stream`]) is everything such a program is not allowed to see —
//! the secure desktop a UAC prompt is shown on, the logon screen — and that
//! nothing has to be installed or running for there to be a picture.
//!
//! Worked out on a GP107 (GTX 1050 Ti) under NVIDIA's Windows driver, and
//! particular to that generation in several places, each marked. The layout
//! of channels and page tables is the one nouveau documents for GP100; the
//! copy engine's methods are from NVIDIA's own class header (`clc1b5.h`).
//!
//! The rule everything here is bent around: **the card must never raise an
//! interrupt on this channel's account.** The driver's interrupt handler
//! does not know the channel, cannot make sense of an error on it, and
//! Windows stops with VIDEO_TDR_FAILURE — which is what one malformed
//! command header did while this was being worked out. So every command is
//! one fixed template with only addresses and sizes filled in, and those are
//! checked against what the display registers say before anything is sent.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where the arena is on the card's bus: see `passthrough::ARENA_IOVA`.
const IOVA: u64 = crate::passthrough::ARENA_IOVA;
/// The channel's number. The driver hands out the low ones (it had sixty-four
/// of 4096 in use on a desktop); this one it is not going to reach.
const CHID: u32 = 4000;
/// The run list of the copy engine the driver keeps apart from graphics
/// (CE2, engine 5, on a GP107). A handful of the driver's own channels are
/// on it and they seldom change.
const RUNL: u32 = 5;
/// Pages of the arena, by what is in them.
const P_INST: u64 = 0;
const P_USERD: u64 = 1;
const P_PD3: u64 = 2;
const P_PD2: u64 = 3;
const P_PD1: u64 = 4;
const P_PD0: u64 = 5;
const P_PT: u64 = 6;
const P_GPFIFO: u64 = 7;
const P_PB: u64 = 8;
const P_SEMA: u64 = 9;
const P_RUNL: u64 = 10;
/// Where a copied frame lands in the arena.
const DST: u64 = 1 << 20;
/// The channel's own addresses for the three pages its commands name.
const VA_GPFIFO: u64 = 0x10_0000;
const VA_PB: u64 = 0x10_1000;
const VA_SEMA: u64 = 0x10_2000;
/// System memory, as a target or aperture, in every field that has one.
const SYS: u64 = 2;
/// Entries in the queue of command buffers; a power of two.
const GPFIFO_ENTRIES: u32 = 512;
/// The copy class of this generation.
const CLASS_COPY: u32 = 0xC1B5;
/// The PRAMIN window (BAR0 + 0x700000, a megabyte of card memory chosen by
/// register 0x1700) as the driver leaves it: over the top of card memory,
/// where the display's table of objects is.
const WINDOW_HOME: u32 = 0xFFF0;
const PRAMIN: usize = 0x70_0000;
/// The display's hash table and objects, within that window.
const DISP_HASH: usize = 0xE_0000;

/// What the window takes from here.
pub struct Share {
    /// The newest frame, until the window takes it.
    pub latest: Mutex<Option<Frame>>,
    /// Buffers the window is done with.
    pub spare: Mutex<Vec<Vec<u8>>>,
    /// Whether anyone is looking: nothing is copied for a hidden window.
    pub wanted: AtomicBool,
    pub quit: AtomicBool,
}

/// One frame, as rows of BGRX.
pub struct Frame {
    pub number: u64,
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

/// The card, as this module reaches it.
pub struct Card {
    /// The whole of BAR0, including the pages the guest's accesses trap on.
    pub bar0: *mut u8,
    /// BAR1, the card's window onto its own memory.
    pub bar1: *mut u8,
    pub bar1_len: usize,
    pub arena: *mut u8,
    pub arena_len: usize,
}

// SAFETY: the mappings last as long as the process, and the thread this is
// moved to is the only one that uses them through this value.
unsafe impl Send for Card {}

/// The frame on screen, as the display's registers describe it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Shown {
    handle: u32,
    /// Where in card memory, and how many bytes.
    at: u64,
    len: u64,
    width: u32,
    height: u32,
    /// Row width in 64-byte columns.
    columns: u32,
}

impl Card {
    fn r(&self, off: usize) -> u32 {
        // SAFETY: within BAR0, sixteen megabytes.
        unsafe { self.bar0.add(off).cast::<u32>().read_volatile() }
    }

    fn w(&self, off: usize, v: u32) {
        // SAFETY: as `r`.
        unsafe { self.bar0.add(off).cast::<u32>().write_volatile(v) }
    }

    fn a32(&self, off: u64, v: u32) {
        debug_assert!(off as usize + 4 <= self.arena_len);
        // SAFETY: within the arena.
        unsafe { self.arena.add(off as usize).cast::<u32>().write_volatile(v) }
    }

    fn a64(&self, off: u64, v: u64) {
        self.a32(off, v as u32);
        self.a32(off + 4, (v >> 32) as u32);
    }

    fn g32(&self, off: u64) -> u32 {
        // SAFETY: within the arena.
        unsafe { self.arena.add(off as usize).cast::<u32>().read_volatile() }
    }

    /// Whether the driver has the card up far enough to be joined: it has
    /// channels, a run list for the copy engine, and a frame on screen.
    fn driver_up(&self) -> bool {
        let runl = self.r(0x2284 + RUNL as usize * 8) & 0xFFFF;
        self.r(0x80_0000) & 0x8000_0000 != 0
            && (1..=400).contains(&runl)
            && self.r(0x64_10C0) != 0
            && self.r(0x1700) == WINDOW_HOME
            && self.r(0x2254) & 0x1000_0000 != 0
    }

    /// What is on screen, or nothing if it is not something this can copy.
    ///
    /// The handle the display was last told to show names an object in the
    /// display's table, and the object says where in card memory the frame
    /// is. Both are read through the PRAMIN window where the driver leaves
    /// it. The driver moves that window now and then; what is read then is
    /// some other megabyte, so nothing is believed that does not agree with
    /// the size the display registers give.
    fn shown(&self) -> Option<Shown> {
        let handle = self.r(0x64_10C0);
        let size = self.r(0x64_1408);
        let storage = self.r(0x64_140C);
        let (width, height) = (size & 0xFFFF, size >> 16);
        let columns = (storage >> 8) & 0xFFFF;
        // 32-bit BGRA, in blocks sixteen "gobs" (128 rows) high: the one
        // layout `untile` knows.
        if handle == 0 || self.r(0x64_1410) != 0xCF00 || storage & 0xF != 4 || storage & (1 << 24) != 0 {
            return None;
        }
        if width == 0 || height == 0 || width > 4096 || height > 2304 || columns != width.div_ceil(16) {
            return None;
        }
        if self.r(0x1700) != WINDOW_HOME {
            return None;
        }
        let word = |i: usize| self.r(PRAMIN + DISP_HASH + i * 4);
        // The table is 4 KiB of (handle, context) pairs.
        let slot = (0..512).find(|&i| word(i * 2) == handle)?;
        let ctx = word(slot * 2 + 1);
        let obj = DISP_HASH + ((ctx & 0x07FF_FE00) >> 9) as usize;
        if obj + 12 > 0x10_0000 {
            return None;
        }
        let flags = self.r(PRAMIN + obj);
        let at = u64::from(self.r(PRAMIN + obj + 4)) << 8;
        let limit = (u64::from(self.r(PRAMIN + obj + 8)) << 8) | 0xFF;
        let len = u64::from(height.div_ceil(128)) * 128 * u64::from(columns) * 64;
        // An object in card memory (the low bits say so) exactly as long as
        // a frame of this size is.
        if flags & 0xFF != 0x49 || limit < at || limit + 1 - at != len || self.r(0x1700) != WINDOW_HOME {
            return None;
        }
        (DST + len <= self.arena_len as u64).then_some(Shown { handle, at, len, width, height, columns })
    }

    /// Write the channel: its instance block, a page table for the three
    /// pages its commands name, and empty queues. Nothing here touches the
    /// card.
    fn build(&self) {
        // SAFETY: the first megabyte of the arena is this module's.
        unsafe { std::ptr::write_bytes(self.arena, 0, DST as usize) };
        let page = |p: u64| IOVA + p * 0x1000;
        let pde = |addr: u64| ((addr >> 12) << 8) | (SYS << 1) | 8;
        let pte = |addr: u64| ((addr >> 12) << 8) | (SYS << 1) | 8 | 1;
        let i = P_INST * 0x1000;
        let userd = page(P_USERD);
        // The fields nouveau writes for a channel of this generation, with
        // the two the driver's own channels differ in taken from those.
        self.a32(i + 0x08, userd as u32 | SYS as u32);
        self.a32(i + 0x0C, (userd >> 32) as u32);
        self.a32(i + 0x10, 0x0000_FACE);
        self.a32(i + 0x30, 0xFFFF_F902);
        self.a32(i + 0x48, VA_GPFIFO as u32);
        self.a32(i + 0x4C, (VA_GPFIFO >> 32) as u32 | (GPFIFO_ENTRIES.trailing_zeros() << 16));
        self.a32(i + 0x84, 0x2040_0000);
        self.a32(i + 0x94, 0x3000_0001);
        self.a32(i + 0x9C, 0x0000_0100);
        self.a32(i + 0xAC, RUNL);
        // Privileged: only such a channel may name physical memory, which
        // is what spares this one a page table for card memory.
        self.a32(i + 0xE4, 0x0000_0020);
        self.a32(i + 0xE8, CHID);
        self.a32(i + 0xB8, 0xF800_0000);
        self.a32(i + 0xF8, 0x1000_3080);
        self.a32(i + 0xFC, 0x1000_0010);
        let pd3 = page(P_PD3);
        self.a32(i + 0x200, (pd3 as u32 & 0xFFFF_F000) | 0xC00 | SYS as u32 | 4);
        self.a32(i + 0x204, (pd3 >> 32) as u32);
        self.a32(i + 0x208, 0xFFFF_FFFF);
        self.a32(i + 0x20C, 0x0001_FFFF);
        self.a64(P_PD3 * 0x1000, pde(page(P_PD2)));
        self.a64(P_PD2 * 0x1000, pde(page(P_PD1)));
        self.a64(P_PD1 * 0x1000, pde(page(P_PD0)));
        // The second half of the entry is the one for 4 KiB pages.
        self.a64(P_PD0 * 0x1000 + 8, pde(page(P_PT)));
        for (va, p) in [(VA_GPFIFO, P_GPFIFO), (VA_PB, P_PB), (VA_SEMA, P_SEMA)] {
            self.a64(P_PT * 0x1000 + ((va >> 12) & 0x1FF) * 8, pte(page(p)));
        }
    }

    fn inst_word(&self) -> u32 {
        (SYS as u32) << 28 | ((IOVA + P_INST * 0x1000) >> 12) as u32
    }

    fn runl_word(&self) -> u32 {
        3 << 28 | ((IOVA + P_RUNL * 0x1000) >> 12) as u32
    }

    /// Put the channel on the copy engine's run list, behind the driver's.
    ///
    /// The driver commits a list of its own whenever its channels on this
    /// engine change, and the card then runs that list, which this channel
    /// is not on; so this is done again whenever the register shows a list
    /// that is not ours. The driver's list is in card memory, read through
    /// the PRAMIN window moved there and put straight back.
    ///
    /// Between the driver committing its list and this one taking its
    /// place the driver may be tearing a channel down that the list just
    /// copied still names. It has not been seen to; a commit trapped in
    /// `passthrough`, with the lists merged before the card sees either,
    /// would close it.
    fn join(&self) -> bool {
        let reg = 0x2280 + RUNL as usize * 8;
        let base = self.r(reg);
        if base == self.runl_word() {
            return true;
        }
        let n = (self.r(reg + 4) & 0xFFFF) as u64;
        if !(1..=400).contains(&n) || base >> 28 != 0 || self.r(0x1700) != WINDOW_HOME {
            return false;
        }
        let at = u64::from(base & 0x0FFF_FFFF) << 12;
        self.w(0x1700, (at >> 16) as u32);
        for k in 0..n * 2 {
            let v = self.r(PRAMIN + (at & 0xFFFF) as usize + k as usize * 4);
            self.a32(P_RUNL * 0x1000 + k * 4, v);
        }
        self.w(0x1700, WINDOW_HOME);
        // The driver's entries are (channel, instance block) pairs with
        // channel numbers it could have given out; anything else is not a
        // run list and is not sent back to the card.
        if (0..n).any(|k| self.g32(P_RUNL * 0x1000 + k * 8) >= CHID) {
            return false;
        }
        self.a32(P_RUNL * 0x1000 + n * 8, CHID);
        self.a32(P_RUNL * 0x1000 + n * 8 + 4, self.inst_word());
        self.w(0x2270, self.runl_word());
        self.w(0x2274, RUNL << 20 | (n as u32 + 1));
        true
    }

    /// Bind the channel and let it run.
    fn start(&self) {
        let c = 0x80_0000 + CHID as usize * 8;
        self.w(c, 0x8000_0000 | self.inst_word());
        self.w(c + 4, (self.r(c + 4) & !0x000F_0000) | RUNL << 16);
        self.w(c + 4, self.r(c + 4) | 0x400);
    }

    fn bound(&self) -> bool {
        self.r(0x80_0000 + CHID as usize * 8) == 0x8000_0000 | self.inst_word()
    }

    /// Queue one command buffer.
    fn push(&self, words: &[u32]) {
        let u = P_USERD * 0x1000;
        let put = self.g32(u + 0x8C);
        // Sixteen buffers of sixty-four words, used in turn.
        let off = u64::from(put % 16) * 0x100;
        debug_assert!(words.len() <= 64);
        for (k, v) in words.iter().enumerate() {
            self.a32(P_PB * 0x1000 + off + k as u64 * 4, *v);
        }
        let va = VA_PB + off;
        self.a32(P_GPFIFO * 0x1000 + u64::from(put) * 8, va as u32);
        self.a32(P_GPFIFO * 0x1000 + u64::from(put) * 8 + 4, (va >> 32) as u32 | (words.len() as u32) << 10);
        let next = (put + 1) % GPFIFO_ENTRIES;
        self.a32(u + 0x8C, next);
        // The card looks at a channel's queue again only when the channel's
        // slot in the driver's array of such pointers is written through
        // BAR1: it watches for exactly that write, since that is how the
        // driver's own channels are told of work. Without it the first
        // buffer ran, when the channel was enabled, and no other ever did.
        // The slot is spare — the driver has no channel of this number —
        // and what is written is the true value anyway.
        //
        // Added to the array's base, not or-ed into it: the base is not
        // aligned to the array's size, and or-ing landed this write on the
        // pointer of one of the driver's own channels.
        let slot = (((self.r(0x2254) & 0x0FFF_FFFF) as usize) << 12) + CHID as usize * 0x200 + 0x8C;
        if self.r(0x2254) & 0x1000_0000 != 0 && slot + 4 <= self.bar1_len {
            // SAFETY: within BAR1.
            unsafe { self.bar1.add(slot).cast::<u32>().write_volatile(next) };
        }
    }

    /// The command that copies `s` out of card memory as it lies there,
    /// and then writes `payload` where this can see it.
    fn copy(&self, s: &Shown, payload: u32, first: bool) -> Vec<u32> {
        let hdr = |method: u32, count: u32| 1 << 29 | count << 16 | 4 << 13 | method >> 2;
        let dst = IOVA + DST;
        // Both sides as plain rows of 8192 bytes: the card's own untiling
        // does not undo the layout the display uses (see `untile`), so the
        // bytes are taken as they are.
        let (row, rows) = (8192u32, (s.len / 8192) as u32);
        let mut c = Vec::with_capacity(32);
        if first {
            c.extend([hdr(0x000, 1), CLASS_COPY]);
        }
        // Source in card memory, destination in system memory, both by
        // physical address.
        c.extend([hdr(0x260, 2), 0, 1]);
        c.extend([
            hdr(0x400, 8),
            (s.at >> 32) as u32,
            s.at as u32,
            (dst >> 32) as u32,
            dst as u32,
            row,
            row,
            row,
            rows,
        ]);
        c.extend([hdr(0x240, 3), (VA_SEMA >> 32) as u32, VA_SEMA as u32, payload]);
        // Copy, flush, release the semaphore; rows on both sides; several
        // lines; physical addresses on both sides. No interrupt.
        c.extend([hdr(0x300, 1), 2 | 1 << 2 | 1 << 3 | 1 << 7 | 1 << 8 | 1 << 9 | 1 << 12 | 1 << 13]);
        c
    }

    fn sema(&self) -> u32 {
        self.g32(P_SEMA * 0x1000)
    }
}

/// Where in a block's 8192 bytes each run of four pixels is, by row within
/// the block and by which quarter of the block's sixteen pixels.
///
/// Found, not read anywhere: a frame taken from the card as it lies was
/// matched pixel for pixel against the same screen as a program in the
/// guest captured it, and every one of a block's 2048 places came out a
/// fixed mix of the pixel's coordinates' bits — but not the mix the copy
/// engine's own "block linear" untiling assumes, which gets about one pixel
/// in eight wrong on these frames.
fn tile_table() -> [[u16; 4]; 128] {
    let mut t = [[0u16; 4]; 128];
    for (y, row) in t.iter_mut().enumerate() {
        for (g, at) in row.iter_mut().enumerate() {
            let bit = |v: usize, n: usize| (v >> n) & 1;
            let slot = bit(y, 0) << 2
                | (bit(y, 1) ^ bit(g, 0) ^ 1) << 3
                | (bit(g, 0) ^ bit(y, 2)) << 4
                | bit(y, 2) << 5
                | bit(y, 3) << 6
                | bit(g, 1) << 7
                | (y >> 4) << 8;
            *at = (slot * 4) as u16;
        }
    }
    t
}

/// Rows of BGRX out of a frame as it lies in card memory.
fn untile(raw: &[u8], s: &Shown, table: &[[u16; 4]; 128], out: &mut Vec<u8>) {
    let (w, h, columns) = (s.width as usize, s.height as usize, s.columns as usize);
    out.resize(w * h * 4, 0);
    for y in 0..h {
        let band = (y / 128) * columns * 8192;
        let places = &table[y % 128];
        let row = &mut out[y * w * 4..(y + 1) * w * 4];
        for (bx, sixteen) in row.chunks_mut(64).enumerate() {
            let block = band + bx * 8192;
            for (g, four) in sixteen.chunks_mut(16).enumerate() {
                let at = block + places[g] as usize;
                four.copy_from_slice(&raw[at..at + four.len()]);
            }
        }
    }
}

/// Copy frames for as long as the machine runs.
pub fn run(card: Card, share: Arc<Share>) {
    let table = tile_table();
    let nap = |us: u64| std::thread::sleep(Duration::from_micros(us));
    let mut up = false;
    let mut seen_up: Option<Instant> = None;
    let mut first = true;
    let mut payload = 0x1000u32;
    let mut number = 0u64;
    let mut last: Option<(Shown, u32)> = None;
    let mut last_copy = Instant::now();
    let mut misses = 0u32;
    let mut buf: Vec<u8> = Vec::new();
    let mut said = false;
    while !share.quit.load(Ordering::Relaxed) {
        if !share.wanted.load(Ordering::Acquire) {
            nap(100_000);
            continue;
        }
        if !up {
            // The driver gets a few seconds with the card to itself first:
            // joining a run list while it is still making its channels is
            // asking for the race `join` describes.
            if !card.driver_up() || card.shown().is_none() {
                seen_up = None;
                nap(200_000);
                continue;
            }
            let since = *seen_up.get_or_insert_with(Instant::now);
            if since.elapsed() < Duration::from_secs(5) {
                nap(200_000);
                continue;
            }
            card.build();
            first = true;
            last = None;
            misses = 0;
            // Bound and enabled first, then put on the run list (by `join`,
            // below, as on every later round): the order the card was seen
            // to take.
            card.start();
            up = true;
            eprintln!("beemu: the card's picture is being copied off the card itself (channel {CHID})");
        }
        // The driver started over — a reboot, a reset of the card — and
        // took the channel table with it.
        if !card.bound() {
            up = false;
            seen_up = None;
            continue;
        }
        if !card.join() {
            nap(2_000);
            continue;
        }
        let Some(s) = card.shown() else {
            nap(2_000);
            continue;
        };
        // A frame is copied when the display has been given a new one — it
        // is told through the channel whose pointer this reads — and a few
        // times a second regardless, for what is drawn into the buffer on
        // screen without a flip.
        let flips = card.r(0x64_1000);
        if last == Some((s, flips)) && last_copy.elapsed() < Duration::from_millis(250) {
            nap(300);
            continue;
        }
        payload = payload.wrapping_add(1);
        card.push(&card.copy(&s, payload, first));
        let sent = Instant::now();
        while card.sema() != payload && sent.elapsed() < Duration::from_millis(100) {
            if sent.elapsed() < Duration::from_millis(1) {
                std::hint::spin_loop();
            } else {
                nap(100);
            }
        }
        if card.sema() != payload {
            // Most often the driver has just committed its run list; `join`
            // puts that right on the way round. A channel that never
            // answers is left alone rather than fed.
            misses += 1;
            if misses > 50 {
                eprintln!("beemu: the card has stopped answering on channel {CHID}: its picture is no longer copied");
                return;
            }
            nap(20_000);
            continue;
        }
        misses = 0;
        first = false;
        last = Some((s, flips));
        last_copy = Instant::now();
        // SAFETY: within the arena; `shown` checked the length.
        let raw = unsafe { std::slice::from_raw_parts(card.arena.add(DST as usize), s.len as usize) };
        untile(raw, &s, &table, &mut buf);
        number += 1;
        if !said {
            said = true;
            eprintln!("beemu: first frame off the card: {}x{}", s.width, s.height);
        }
        let frame = Frame { number, width: s.width, height: s.height, bytes: std::mem::take(&mut buf) };
        let waiting = share.latest.lock().unwrap_or_else(|e| e.into_inner()).replace(frame);
        buf = match waiting {
            Some(f) => f.bytes,
            None => share.spare.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default(),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pixel of a block has a place of its own, and the frame put
    /// through the layout comes back: a table with two runs in one place
    /// would still draw something, with a sixteenth of it wrong.
    #[test]
    fn a_block_has_a_place_for_every_pixel() {
        let table = tile_table();
        let mut seen = std::collections::HashSet::new();
        for row in &table {
            for &at in row {
                assert_eq!(at % 16, 0, "runs of four pixels start on sixteen bytes");
                assert!(seen.insert(at), "two runs at {at}");
            }
        }
        assert_eq!(seen.len(), 512);
        assert_eq!(*seen.iter().max().unwrap(), 8192 - 16);
        // The corner the layout was pinned by: the first bytes of a block
        // are the start of its third row.
        assert_eq!(table[2][0], 0);
    }

    #[test]
    fn a_frame_put_through_the_layout_comes_back() {
        let table = tile_table();
        let s = Shown { handle: 1, at: 0, len: 2 * 128 * 3 * 64, width: 40, height: 200, columns: 3 };
        let px = |x: usize, y: usize| [x as u8, y as u8, (x ^ y) as u8, 0xFF];
        let mut raw = vec![0u8; s.len as usize];
        for y in 0..200usize {
            for x in 0..40usize {
                let at = (y / 128) * 3 * 8192 + (x / 16) * 8192 + table[y % 128][(x % 16) / 4] as usize + (x % 4) * 4;
                raw[at..at + 4].copy_from_slice(&px(x, y));
            }
        }
        let mut out = Vec::new();
        untile(&raw, &s, &table, &mut out);
        for y in 0..200usize {
            for x in 0..40usize {
                assert_eq!(out[(y * 40 + x) * 4..][..4], px(x, y), "pixel {x},{y}");
            }
        }
    }
}
