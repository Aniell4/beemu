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
/// Where a copied frame lands in the arena: one of two places, by turns,
/// so that one frame can be copied while the one before is untiled.
const DST: u64 = 1 << 20;
const DST_OTHER: u64 = 31 << 20;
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

/// Where a copied pointer picture lands in the arena: a quarter megabyte,
/// clear of the channel's pages below it and the frame above.
const DST_POINTER: u64 = 0x8_0000;
/// The register the driver writes the pointer's place to: the cursor
/// channel of the first head, which on this card is channel 17. It cannot
/// be read back, so the page is trapped and the writes noted.
const POINTER_AT: u64 = 0x65_1084;
/// The pages of BAR0 the guest's accesses must trap on while this runs: the
/// one the run lists are committed through, and the pointer's.
pub const TRAP_PAGES: [u64; 2] = [0x2000, 0x65_1000];

/// What the window, the copying thread and the trapped registers share.
pub struct Share {
    /// The newest frame, until the window takes it.
    pub latest: Mutex<Option<Frame>>,
    /// Buffers the window is done with.
    pub spare: Mutex<Vec<Vec<u8>>>,
    /// Whether anyone is looking: nothing is copied for a hidden window.
    pub wanted: AtomicBool,
    pub quit: AtomicBool,
    /// Where the driver last put the pointer: `y << 16 | x`, each signed.
    pub pointer_at: std::sync::atomic::AtomicU32,
    /// How many times the driver has put it anywhere: what tells a pointer
    /// that has answered a movement from one that has yet to.
    pub pointer_moves: std::sync::atomic::AtomicU32,
    /// The size of the frames being copied, `width << 16 | height`; zero
    /// before the first.
    pub size: std::sync::atomic::AtomicU32,
    /// Whether the card is showing a pointer at all.
    pub pointer_on: AtomicBool,
    /// The pointer's picture, replaced when the card's changes.
    pub pointer: Mutex<Option<Arc<Pointer>>>,
    /// Whether the channel is up: the trapped registers leave the card
    /// alone until it is.
    up: AtomicBool,
    /// Held to read through the PRAMIN window, to move it, or to commit a
    /// run list: the copying thread and a processor's trapped write would
    /// otherwise each find the window where the other had put it.
    lock: Mutex<()>,
    /// The run list the driver believes the copy engine is running: what it
    /// last committed, base register and length. Its reads are answered
    /// with these, not with ours.
    theirs: std::sync::atomic::AtomicU64,
    /// What the driver last wrote to the register a run list's address is
    /// handed over in, with bit 32 set once it has written any.
    their_2270: std::sync::atomic::AtomicU64,
}

impl Share {
    pub fn new() -> Self {
        Self {
            latest: Mutex::new(None),
            spare: Mutex::new(Vec::new()),
            wanted: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            pointer_at: std::sync::atomic::AtomicU32::new(0),
            pointer_moves: std::sync::atomic::AtomicU32::new(0),
            size: std::sync::atomic::AtomicU32::new(0),
            pointer_on: AtomicBool::new(false),
            pointer: Mutex::new(None),
            up: AtomicBool::new(false),
            lock: Mutex::new(()),
            theirs: std::sync::atomic::AtomicU64::new(0),
            their_2270: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

impl Default for Share {
    fn default() -> Self {
        Self::new()
    }
}

/// Steering the guest's pointer to where the host wants it, with a mouse
/// that can only say how far it moved.
///
/// A real mouse cannot be told where to put the pointer, and the emulated
/// one, made a likeness of a real one, cannot either. But the card is told
/// where the pointer is every time it moves, and that is trapped here; so
/// the mouse is moved a part of the way, the pointer is seen to answer, and
/// it is moved again, until the two agree. The guest sees a hand on a mouse.
///
/// A part of the way, not all of it: Windows multiplies a mouse's movement
/// by how fast it is going, by more than three for a fast one, and the whole
/// distance sent at once lands past the mark and comes back past it again.
pub struct Steering {
    answered: u32,
    sent: Instant,
    stirred: bool,
}

impl Default for Steering {
    fn default() -> Self {
        Self { answered: 0, sent: Instant::now(), stirred: false }
    }
}

impl Steering {
    /// How far to move the mouse now, for a pointer wanted at `wanted` (0
    /// to 0x7FFF across and down the screen). Nothing, if it is there, if
    /// the card shows no pointer to steer by, or if the last movement has
    /// not been answered yet and may still be.
    pub fn step(&mut self, share: &Share, wanted: (u16, u16)) -> Option<(i32, i32)> {
        use std::sync::atomic::Ordering::Relaxed;
        let size = share.size.load(Relaxed);
        if size == 0 {
            return None;
        }
        // No pointer to steer by: Windows shows none until a mouse has
        // moved, and hides it again while keys are typed. Waiting for one
        // to appear was waiting for ever; the mouse is stirred instead, a
        // step one way and then the other, until the pointer shows.
        if !share.pointer_on.load(Ordering::Acquire) {
            if self.sent.elapsed() < Duration::from_millis(100) {
                return None;
            }
            self.sent = Instant::now();
            self.stirred = !self.stirred;
            return Some((if self.stirred { 1 } else { -1 }, 0));
        }
        let moves = share.pointer_moves.load(Relaxed);
        // A pointer at the screen's edge, or moved less than a pixel, is
        // not put anywhere new, and would be waited on for ever.
        if moves == self.answered && self.sent.elapsed() < Duration::from_millis(30) {
            return None;
        }
        let at = share.pointer_at.load(Relaxed);
        let have = (i32::from(at as u16 as i16), i32::from((at >> 16) as u16 as i16));
        let (w, h) = ((size >> 16) as i32, (size & 0xFFFF) as i32);
        let want = (i32::from(wanted.0) * w / 0x8000, i32::from(wanted.1) * h / 0x8000);
        let part = |off: i32| match off.abs() {
            0 => 0,
            1..=3 => off.signum(),
            far => off.signum() * (far / 3).clamp(1, 50),
        };
        let by = (part(want.0 - have.0), part(want.1 - have.1));
        if by == (0, 0) {
            return None;
        }
        self.answered = moves;
        self.sent = Instant::now();
        Some(by)
    }
}

/// The pointer's picture: `size` pixels square, as the window wants one —
/// blue, green, red and a spare byte, drawn on black and drawn on white.
pub struct Pointer {
    pub serial: u64,
    pub size: u32,
    pub on_black: Vec<u8>,
    pub on_white: Vec<u8>,
}

/// The guest wrote `val` to the trapped register at `off` in BAR0, and the
/// card has it.
///
/// The pointer's place is noted. A run list committed for the copy engine
/// is followed at once by ours, the driver's with this channel added. The
/// driver commits one whenever its channels on the engine change, and the
/// card then runs that list, which this channel is not on. Noticing from
/// the copying thread a moment later worked, but left a moment in which
/// the list being run was a copy of the driver's *previous* one, naming a
/// channel the driver might just have torn down. Here the copy is taken at
/// the very write that replaces it.
pub fn wrote(card: &Card, share: &Share, off: u64, val: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    match off {
        POINTER_AT => {
            share.pointer_at.store(val, Relaxed);
            share.pointer_moves.fetch_add(1, Relaxed);
        }
        0x2270 => share.their_2270.store(1 << 32 | u64::from(val), Relaxed),
        0x2274 if (val >> 20) & 0xF == RUNL && share.up.load(Ordering::Acquire) => {
            let _held = share.lock.lock().unwrap_or_else(|e| e.into_inner());
            card.join(share);
        }
        _ => {}
    }
}

/// What the guest is to read from the trapped register at `off`, the card
/// having said `real`: the driver's own run list where the card would name
/// ours.
pub fn read(share: &Share, off: u64, real: u32) -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    if !share.up.load(Ordering::Acquire) {
        return real;
    }
    let theirs = share.theirs.load(Relaxed);
    let reg = 0x2280 + u64::from(RUNL) * 8;
    match off {
        0x2270 => match share.their_2270.load(Relaxed) {
            v if v >> 32 != 0 => v as u32,
            _ => real,
        },
        o if o == reg && theirs != 0 => theirs as u32,
        // The length is the driver's; whether a commit is still being
        // taken up is the card's to say.
        o if o == reg + 4 && theirs != 0 => (real & !0xFFFF) | (theirs >> 32) as u32 & 0xFFFF,
        _ => real,
    }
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
    /// The display's objects found lately, by handle: see `object`.
    pub objects: Mutex<Objects>,
}

/// When the list was begun, and for each handle the first and last byte of
/// card memory it stands for.
pub type Objects = (Instant, Vec<(u32, u64, u64)>);

// SAFETY: the mappings last as long as the process. Two threads use them
// through this value — the copying thread, and a processor's thread when a
// trapped write has a run list to follow — and what they could collide over
// (the PRAMIN window, the run list's page of the arena, the commit) is done
// under `Share::lock`.
unsafe impl Send for Card {}
unsafe impl Sync for Card {}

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
        let (at, limit) = self.object(handle)?;
        let len = u64::from(height.div_ceil(128)) * 128 * u64::from(columns) * 64;
        // An object exactly as long as a frame of this size is.
        if limit + 1 - at != len {
            return None;
        }
        // Room for it in either place a frame lands.
        (DST + len <= DST_OTHER && DST_OTHER + len <= self.arena_len as u64)
            .then_some(Shown { handle, at, len, width, height, columns })
    }

    /// The span of card memory the display's object `handle` stands for:
    /// first and last byte. Read through the PRAMIN window, so with
    /// `Share::lock` held; nothing if the window is not where the driver
    /// leaves it, before or after.
    fn object(&self, handle: u32) -> Option<(u64, u64)> {
        // Looked up afresh twice a second, and remembered between: finding
        // a handle is hundreds of reads of the card at a microsecond each,
        // and done for the frame and the pointer on every round it kept a
        // processor more than half busy showing a still desktop.
        let mut known = self.objects.lock().unwrap_or_else(|e| e.into_inner());
        if known.0.elapsed() > Duration::from_millis(500) {
            *known = (Instant::now(), Vec::new());
        }
        if let Some(&(_, at, limit)) = known.1.iter().find(|k| k.0 == handle) {
            return Some((at, limit));
        }
        let found = self.find_object(handle)?;
        known.1.push((handle, found.0, found.1));
        Some(found)
    }

    fn find_object(&self, handle: u32) -> Option<(u64, u64)> {
        if handle == 0 || self.r(0x1700) != WINDOW_HOME {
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
        // In card memory: the low bits say so.
        (flags & 0xFF == 0x49 && limit >= at && self.r(0x1700) == WINDOW_HOME).then_some((at, limit))
    }

    /// The pointer the card is drawing over the frame, if it is drawing
    /// one this can copy: where its picture is in card memory, and how many
    /// pixels square it is.
    ///
    /// The pointer is not in the frame. The display engine lays it over
    /// the frame as it scans out, from a picture of its own that the
    /// driver replaces when the pointer changes shape.
    fn pointer(&self) -> Option<(u64, u32)> {
        let control = self.r(0x64_0480);
        // Shown, and 32-bit with alpha: the only kind seen.
        if control >> 31 == 0 || (control >> 24) & 3 != 1 {
            return None;
        }
        let size = 32u32 << ((control >> 26) & 3);
        let (at, limit) = self.object(self.r(0x64_048C))?;
        let at = at + (u64::from(self.r(0x64_0484)) << 8);
        (at + u64::from(size * size * 4) - 1 <= limit).then_some((at, size))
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
    /// Called with `Share::lock` held: from [`wrote`], at the driver's own
    /// commit, and from the copying thread, which is how the channel gets
    /// on the list the first time and what puts it back should a commit
    /// ever get past the trap.
    fn join(&self, share: &Share) -> bool {
        let reg = 0x2280 + RUNL as usize * 8;
        let base = self.r(reg);
        if base == self.runl_word() {
            return true;
        }
        let n = (self.r(reg + 4) & 0xFFFF) as u64;
        if !(1..=400).contains(&n) || base >> 28 != 0 || self.r(0x1700) != WINDOW_HOME {
            return false;
        }
        share.theirs.store(n << 32 | u64::from(base), Ordering::Relaxed);
        // The card is still taking up the driver's list, if this is on the
        // heels of its commit: one at a time.
        let began = Instant::now();
        while self.r(reg + 4) & 1 << 20 != 0 && began.elapsed() < Duration::from_millis(5) {
            std::hint::spin_loop();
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

    /// The command that copies `rows` rows of `row` bytes out of card
    /// memory at `at`, as they lie there, to `to` in the arena, and then
    /// writes `payload` where this can see it.
    ///
    /// Plain rows on both sides: the card's own untiling does not undo the
    /// layout the display uses for a frame (see `untile`), so the bytes are
    /// taken as they are.
    fn copy(&self, at: u64, to: u64, row: u32, rows: u32, payload: u32, first: bool) -> Vec<u32> {
        let hdr = |method: u32, count: u32| 1 << 29 | count << 16 | 4 << 13 | method >> 2;
        let dst = IOVA + to;
        let mut c = Vec::with_capacity(32);
        if first {
            c.extend([hdr(0x000, 1), CLASS_COPY]);
        }
        // Source in card memory, destination in system memory, both by
        // physical address.
        c.extend([hdr(0x260, 2), 0, 1]);
        c.extend([
            hdr(0x400, 8),
            (at >> 32) as u32,
            at as u32,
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

    /// Queue a copy and wait for the card to say it is done. False if it
    /// has not said so in a tenth of a second.
    fn copied(&self, at: u64, to: u64, row: u32, rows: u32, payload: u32, first: bool) -> bool {
        self.push(&self.copy(at, to, row, rows, payload, first));
        let sent = Instant::now();
        self.wait(payload, sent)
    }

    /// Wait for the card to have written `payload`, or a later one: the
    /// payloads count up and the copies are done in the order queued, so a
    /// later one says this one is done too — which is what is seen when a
    /// frame was queued behind this.
    fn wait(&self, payload: u32, sent: Instant) -> bool {
        let done = || self.sema().wrapping_sub(payload) < 0x8000_0000;
        while !done() && sent.elapsed() < Duration::from_millis(100) {
            if sent.elapsed() < Duration::from_millis(1) {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
        done()
    }
}

/// The pointer's picture as the window wants it, from the card's: `size`
/// pixels square of blue, green, red and alpha, the colours already
/// multiplied by the alpha. On black that is the colours as they are; on
/// white, each with what the alpha lets through of white added.
fn pointer_pictures(raw: &[u8], size: u32) -> (Vec<u8>, Vec<u8>) {
    let n = (size * size) as usize;
    let (mut on_black, mut on_white) = (vec![0u8; n * 4], vec![0u8; n * 4]);
    for i in 0..n {
        let p = &raw[i * 4..i * 4 + 4];
        let through = 255 - u16::from(p[3]);
        for c in 0..3 {
            on_black[i * 4 + c] = p[c];
            on_white[i * 4 + c] = (u16::from(p[c]) + through).min(255) as u8;
        }
    }
    (on_black, on_white)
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

/// Rows of BGRX out of a frame as it lies in card memory, by one thread.
#[cfg(test)]
fn untile(raw: &[u8], s: &Shown, table: &[[u16; 4]; 128], out: &mut Vec<u8>) {
    let (w, h) = (s.width as usize, s.height as usize);
    out.resize(w * h * 4, 0);
    untile_rows(raw, s, table, out, 0);
}

/// Threads that share the untiling of a frame with the one that copies it.
///
/// One thread untiles a 1080p frame in a little over three milliseconds,
/// which on top of the three the card takes to copy it is a hundred and
/// sixty frames a second, not two hundred and forty. Kept, not made for
/// each frame: see `stream::Helpers`, which learned that the hard way.
struct Hands {
    to: Vec<std::sync::mpsc::Sender<Part>>,
    done: std::sync::mpsc::Receiver<()>,
}

/// A run of rows for one thread: the frame as it lies, and where the rows
/// from `first` on go.
struct Part {
    raw: *const u8,
    raw_len: usize,
    shown: Shown,
    out: *mut u8,
    out_len: usize,
    first: usize,
}

// SAFETY: the two spans are borrowed by `Hands::untile` for as long as the
// part is being worked on — it does not return until every part has been
// reported done — and no two parts share a row of the output.
unsafe impl Send for Part {}

impl Hands {
    fn new(count: usize) -> Self {
        let (said, done) = std::sync::mpsc::channel();
        let mut to = Vec::new();
        for _ in 0..count {
            let (tx, rx) = std::sync::mpsc::channel::<Part>();
            let said = said.clone();
            let made = std::thread::Builder::new().name("nv-untile".into()).spawn(move || {
                let table = tile_table();
                for p in rx {
                    // SAFETY: see `Part`.
                    let (raw, out) = unsafe {
                        (std::slice::from_raw_parts(p.raw, p.raw_len), std::slice::from_raw_parts_mut(p.out, p.out_len))
                    };
                    untile_rows(raw, &p.shown, &table, out, p.first);
                    if said.send(()).is_err() {
                        return;
                    }
                }
            });
            if made.is_ok() {
                to.push(tx);
            }
        }
        Self { to, done }
    }

    /// Rows of BGRX out of a frame as it lies in card memory, the rows
    /// shared out between these threads and the caller.
    fn untile(&self, raw: &[u8], s: &Shown, table: &[[u16; 4]; 128], out: &mut Vec<u8>) {
        let (w, h) = (s.width as usize, s.height as usize);
        out.resize(w * h * 4, 0);
        let parts = self.to.len() + 1;
        let share = h.div_ceil(parts);
        let (mine, theirs) = out.split_at_mut((share * w * 4).min(w * h * 4));
        let mut sent = 0;
        for (k, rows) in theirs.chunks_mut(share * w * 4).enumerate() {
            let part = Part {
                raw: raw.as_ptr(),
                raw_len: raw.len(),
                shown: *s,
                out: rows.as_mut_ptr(),
                out_len: rows.len(),
                first: (k + 1) * share,
            };
            // A thread that has gone leaves its rows to the caller.
            match self.to.get(k).map(|t| t.send(part)) {
                Some(Ok(())) => sent += 1,
                _ => untile_rows(raw, s, table, rows, (k + 1) * share),
            }
        }
        untile_rows(raw, s, table, mine, 0);
        for _ in 0..sent {
            if self.done.recv().is_err() {
                break;
            }
        }
    }
}

/// The rows of a frame from `first` on, as many as `out` holds.
///
/// Sixteen bytes at a time, each one load and one store: a row is a
/// hundred and twenty blocks' worth of four such runs, and a frame half a
/// million of them. Copied as checked slices this took ten milliseconds a
/// frame, two frames' time at 240 a second.
fn untile_rows(raw: &[u8], s: &Shown, table: &[[u16; 4]; 128], out: &mut [u8], first: usize) {
    let (w, columns) = (s.width as usize, s.columns as usize);
    let whole = w / 16;
    for (i, row) in out.chunks_exact_mut(w * 4).enumerate() {
        let y = first + i;
        let band = (y / 128) * columns * 8192;
        let places = table[y % 128].map(usize::from);
        // The blocks wholly inside the row, without a check apiece: the
        // furthest byte read is checked here for all of them.
        if whole > 0 {
            assert!(band + (whole - 1) * 8192 + 8192 <= raw.len());
            for bx in 0..whole {
                for (g, &place) in places.iter().enumerate() {
                    // SAFETY: the source run ends inside its block, which
                    // the assertion above put inside `raw`; the destination
                    // run is inside `row`, `whole` blocks of 64 bytes long
                    // at least.
                    unsafe {
                        let from = raw.as_ptr().add(band + bx * 8192 + place).cast::<u128>();
                        let to = row.as_mut_ptr().add(bx * 64 + g * 16).cast::<u128>();
                        to.write_unaligned(from.read_unaligned());
                    }
                }
            }
        }
        // And what is left of a row that does not end on a block.
        for (g, four) in row[whole * 64..].chunks_mut(16).enumerate() {
            let at = band + whole * 8192 + places[g];
            four.copy_from_slice(&raw[at..at + four.len()]);
        }
    }
}

/// Copy frames for as long as the machine runs.
pub fn run(card: Arc<Card>, share: Arc<Share>) {
    let table = tile_table();
    let hands = Hands::new(3);
    // A copy queued ahead of its turn: the frame, the flip count it was
    // queued at, the payload that says it is done, where it lands, when.
    let mut ahead: Option<(Shown, u32, u32, u64, Instant)> = None;
    let mut next_to = DST;
    let nap = |us: u64| std::thread::sleep(Duration::from_micros(us));
    let held =|| share.lock.lock().unwrap_or_else(|e| e.into_inner());
    // The pointer's picture: where it was when last copied, when that was,
    // and the bytes, to tell a new picture from the same one again.
    let mut pointer_from: Option<(u64, u32)> = None;
    let mut pointer_looked = Instant::now();
    let mut pointer_raw: Vec<u8> = Vec::new();
    let mut pointer_serial = 0u64;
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
            let ready = {
                let _held = held();
                card.driver_up() && card.shown().is_some()
            };
            if !ready {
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
            ahead = None;
            misses = 0;
            // Bound and enabled first, then put on the run list (by `join`,
            // below, as on every later round): the order the card was seen
            // to take.
            card.start();
            up = true;
            pointer_from = None;
            share.up.store(true, Ordering::Release);
            eprintln!("beemu: the card's picture is being copied off the card itself (channel {CHID})");
        }
        // The driver started over — a reboot, a reset of the card — and
        // took the channel table with it.
        if !card.bound() {
            up = false;
            seen_up = None;
            share.up.store(false, Ordering::Release);
            share.pointer_on.store(false, Ordering::Release);
            continue;
        }
        let (joined, shown, pointer) = {
            let _held = held();
            (card.join(&share), card.shown(), card.pointer())
        };
        if !joined {
            nap(2_000);
            continue;
        }
        // The pointer: whether there is one, and its picture when that has
        // moved in card memory — the driver keeps two and swaps between
        // them — or twice a second regardless, for one redrawn in place.
        share.pointer_on.store(pointer.is_some(), Ordering::Release);
        if let Some((at, size)) = pointer {
            if pointer_from != Some((at, size)) || pointer_looked.elapsed() > Duration::from_millis(500) {
                payload = payload.wrapping_add(1);
                if card.copied(at, DST_POINTER, size * 4, size, payload, first) {
                    first = false;
                    // SAFETY: within the arena, below where frames land.
                    let raw = unsafe {
                        std::slice::from_raw_parts(card.arena.add(DST_POINTER as usize), (size * size * 4) as usize)
                    };
                    if raw != pointer_raw.as_slice() {
                        pointer_raw.clear();
                        pointer_raw.extend_from_slice(raw);
                        let (on_black, on_white) = pointer_pictures(raw, size);
                        pointer_serial += 1;
                        *share.pointer.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(Arc::new(Pointer { serial: pointer_serial, size, on_black, on_white }));
                    }
                    pointer_from = Some((at, size));
                }
                pointer_looked = Instant::now();
            }
        }
        let Some(s) = shown else {
            nap(2_000);
            continue;
        };
        // A frame is copied when the display has been given a new one — it
        // is told through the channel whose pointer this reads — and a few
        // times a second regardless, for what is drawn into the buffer on
        // screen without a flip.
        let (s, flips, wanted, to, sent) = match ahead.take() {
            // The copy queued while the last frame was being untiled.
            Some(a) => a,
            None => {
                let flips = card.r(0x64_1000);
                if last == Some((s, flips)) && last_copy.elapsed() < Duration::from_millis(250) {
                    nap(300);
                    continue;
                }
                payload = payload.wrapping_add(1);
                next_to = if next_to == DST { DST_OTHER } else { DST };
                card.push(&card.copy(s.at, next_to, 8192, (s.len / 8192) as u32, payload, first));
                (s, flips, payload, next_to, Instant::now())
            }
        };
        if !card.wait(wanted, sent) {
            // A channel that does not answer is left alone rather than fed.
            misses += 1;
            if misses > 50 {
                eprintln!("beemu: the card has stopped answering on channel {CHID}: its picture is no longer copied");
                share.up.store(false, Ordering::Release);
                share.pointer_on.store(false, Ordering::Release);
                return;
            }
            nap(20_000);
            continue;
        }
        misses = 0;
        first = false;
        last = Some((s, flips));
        last_copy = Instant::now();
        // If the display has already moved on, the next frame is asked for
        // now, into the other of two places, and the card copies it while
        // this one is untiled: one after the other they came to five
        // milliseconds a frame, and a frame at 240 a second lasts four.
        let next = {
            let _held = held();
            card.shown()
        };
        let flips_now = card.r(0x64_1000);
        if let Some(n) = next.filter(|n| (*n, flips_now) != (s, flips)) {
            payload = payload.wrapping_add(1);
            next_to = if next_to == DST { DST_OTHER } else { DST };
            card.push(&card.copy(n.at, next_to, 8192, (n.len / 8192) as u32, payload, false));
            ahead = Some((n, flips_now, payload, next_to, Instant::now()));
        }
        // SAFETY: within the arena; `shown` checked the length.
        let raw = unsafe { std::slice::from_raw_parts(card.arena.add(to as usize), s.len as usize) };
        hands.untile(raw, &s, &table, &mut buf);
        number += 1;
        if !said {
            said = true;
            eprintln!("beemu: first frame off the card: {}x{}", s.width, s.height);
        }
        share.size.store(s.width << 16 | s.height, Ordering::Relaxed);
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

    /// How long a 1080p frame takes to untile: `cargo test --release -p
    /// beemu untiling_a_frame -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn untiling_a_frame_takes() {
        let table = tile_table();
        let s = Shown { handle: 1, at: 0, len: 9 * 128 * 120 * 64, width: 1920, height: 1080, columns: 120 };
        let raw: Vec<u8> = (0..s.len).map(|i| i as u8).collect();
        let mut out = Vec::new();
        untile(&raw, &s, &table, &mut out);
        let began = std::time::Instant::now();
        for _ in 0..50 {
            untile(&raw, &s, &table, &mut out);
        }
        eprintln!("untiling 1920x1080: {:.2} ms a frame", began.elapsed().as_secs_f64() * 1000.0 / 50.0);
        let hands = Hands::new(3);
        let began = std::time::Instant::now();
        for _ in 0..50 {
            hands.untile(&raw, &s, &table, &mut out);
        }
        eprintln!("and shared between four threads: {:.2} ms", began.elapsed().as_secs_f64() * 1000.0 / 50.0);
    }

    /// Shared out between threads, a frame comes back the same as untiled
    /// by one: a part given the wrong first row draws a quarter of the
    /// screen from somewhere else.
    #[test]
    fn sharing_the_rows_out_changes_nothing() {
        let table = tile_table();
        let s = Shown { handle: 1, at: 0, len: 3 * 128 * 4 * 64, width: 56, height: 301, columns: 4 };
        let raw: Vec<u8> = (0..s.len).map(|i| (i * 7 + i / 251) as u8).collect();
        let (mut one, mut four) = (Vec::new(), Vec::new());
        untile(&raw, &s, &table, &mut one);
        Hands::new(3).untile(&raw, &s, &table, &mut four);
        assert!(one == four);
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
