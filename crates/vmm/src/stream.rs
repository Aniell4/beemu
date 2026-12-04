//! Frames a program in the guest sends to the window, through guest memory.
//!
//! The guest's own screen is drawn by whatever display driver it has, and
//! for the adapter this machine fits that is the basic one: it is handed
//! finished frames sixty times a second however fast they were made. A
//! program in the guest that has the frames sooner — a capture of a game's
//! own output — can hand them over itself, and this is the receiving end.
//!
//! There is no device for it. The program keeps its frames in ordinary
//! memory of its own, every page of which begins with a tag saying what it
//! is; all of the guest's memory is mapped here already, so the pages are
//! found by reading the start of each. `guest/beemufb/beemufb.h` is the
//! other end and describes the layout.
//!
//! Everything read here was written by the guest and may be anything. The
//! sizes it claims are checked against each other before any is used, and a
//! region is only ever read through the pages that were found for it.

use std::collections::HashMap;

const PAGE: usize = 4096;
const TAG: usize = 32;
const PAYLOAD: usize = PAGE - TAG;
/// "BEEMUFB1", as the bytes lie in memory.
const MAGIC: u64 = u64::from_le_bytes(*b"BEEMUFB1");
/// More pages than any frame this could be for: three buffers of a frame
/// far larger than a screen. A tag claiming more is not believed.
const MAX_PAGES: u32 = 1 << 18;

const fn fourcc(s: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*s)
}

/// How a frame's bytes are laid out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Bgrx,
    Nv12,
    I420,
}

impl Format {
    fn from_fourcc(v: u32) -> Option<Self> {
        match v {
            v if v == fourcc(b"BGRX") => Some(Self::Bgrx),
            v if v == fourcc(b"NV12") => Some(Self::Nv12),
            v if v == fourcc(b"I420") => Some(Self::I420),
            _ => None,
        }
    }

    /// Bytes in one packed frame, or nothing if that is not a size.
    fn frame_bytes(self, w: u32, h: u32) -> Option<usize> {
        let (w, h) = (w as usize, h as usize);
        if w == 0 || h == 0 || w > 16384 || h > 16384 {
            return None;
        }
        Some(match self {
            Self::Bgrx => w * h * 4,
            Self::Nv12 | Self::I420 => w * h + 2 * w.div_ceil(2) * h.div_ceil(2),
        })
    }
}

/// A region found in guest memory: where each of its pages is, and what its
/// header said when it was found.
pub struct Region {
    /// Host address of each page, by its place in the region.
    pages: Vec<*const u8>,
    session: u64,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    frame_bytes: usize,
    buffers: u64,
    buffer_pages: usize,
}

// SAFETY: the pointers are into guest memory, which is mapped for the life
// of the process and only ever read through them; the guest writing it
// meanwhile is the race every reader of guest memory here has, and what is
// read is checked rather than trusted.
unsafe impl Send for Region {}
unsafe impl Sync for Region {}

/// What reading a frame came to.
#[derive(Debug, PartialEq, Eq)]
pub enum Read {
    /// A frame newer than the last one taken, by its number.
    Frame(u64),
    /// Nothing newer yet.
    Same,
    /// The newest frame was being written over while it was copied. The
    /// next look will find another.
    Torn,
    /// The region is not where it was: its program has gone, or the guest
    /// has moved its pages.
    Gone,
}

fn u32_at(p: *const u8, off: usize) -> u32 {
    // SAFETY: callers pass a page in guest memory and an offset within it.
    unsafe { p.add(off).cast::<u32>().read_volatile() }
}

fn u64_at(p: *const u8, off: usize) -> u64 {
    // SAFETY: as above.
    unsafe { p.add(off).cast::<u64>().read_volatile() }
}

impl Region {
    /// Look through `len` bytes of guest memory at `ram` for a region, and
    /// take the most recently made one that is all there.
    ///
    /// # Safety
    /// `ram` must be the host address of `len` bytes of guest memory, mapped
    /// for as long as the returned value lives.
    pub unsafe fn find(ram: *const u8, len: usize) -> Option<Self> {
        // Every page that carries the tag, by the region it says it is of.
        let mut found: HashMap<u64, Vec<(u32, u32, *const u8)>> = HashMap::new();
        for at in (0..len.saturating_sub(PAGE - 1)).step_by(PAGE) {
            // SAFETY: within the mapping, by the caller's word.
            let p = unsafe { ram.add(at) };
            if u64_at(p, 0) != MAGIC {
                continue;
            }
            let (session, index, pages) = (u64_at(p, 8), u32_at(p, 16), u32_at(p, 20));
            if pages == 0 || pages > MAX_PAGES || index >= pages {
                continue;
            }
            found.entry(session).or_default().push((index, pages, p));
        }
        // The latest first: a program that died leaves its region behind,
        // tags and all, and the one started after it is the one meant.
        let mut sessions: Vec<u64> = found.keys().copied().collect();
        sessions.sort_unstable_by(|a, b| b.cmp(a));
        sessions.into_iter().find_map(|s| Self::assemble(s, &found[&s]))
    }

    /// Make a region of the pages found for one session, if they are all
    /// there and its header makes sense.
    fn assemble(session: u64, found: &[(u32, u32, *const u8)]) -> Option<Self> {
        let count = found.first()?.1 as usize;
        let mut pages: Vec<*const u8> = vec![std::ptr::null(); count];
        for &(index, claimed, p) in found {
            if claimed as usize != count {
                return None;
            }
            let slot = &mut pages[index as usize];
            // Two pages claiming one place: the guest moved the page and
            // the old copy still reads as it did. The one stamped with the
            // later frame is the one being written.
            if slot.is_null() || u32_at(p, 24).wrapping_sub(u32_at(*slot, 24)) < 1 << 31 {
                *slot = p;
            }
        }
        if pages.iter().any(|p| p.is_null()) {
            return None;
        }
        let h = pages[0];
        let version = u32_at(h, TAG);
        let format = Format::from_fourcc(u32_at(h, TAG + 4))?;
        let (width, height) = (u32_at(h, TAG + 8), u32_at(h, TAG + 12));
        let frame_bytes = u32_at(h, TAG + 16) as usize;
        let buffers = u32_at(h, TAG + 20) as usize;
        let buffer_pages = u32_at(h, TAG + 24) as usize;
        // What the header says must agree with itself and with the pages
        // there are; every later read leans on it.
        let ok = version == 1
            && format.frame_bytes(width, height) == Some(frame_bytes)
            && (1..=8).contains(&buffers)
            && buffer_pages == frame_bytes.div_ceil(PAYLOAD)
            && count == 1 + buffers * buffer_pages;
        ok.then_some(Self {
            pages,
            session,
            format,
            width,
            height,
            frame_bytes,
            buffers: buffers as u64,
            buffer_pages,
        })
    }

    /// Whether a page is still the page it was when the region was found.
    fn still(&self, index: usize) -> bool {
        let p = self.pages[index];
        u64_at(p, 0) == MAGIC && u64_at(p, 8) == self.session && u32_at(p, 16) as usize == index
    }

    /// The number of the newest frame published; nothing yet is zero.
    pub fn latest(&self) -> u64 {
        u64_at(self.pages[0], TAG + 32)
    }

    /// Copy the newest frame into `out`, if it is newer than `last`.
    pub fn read(&self, last: u64, out: &mut Vec<u8>) -> Read {
        if !self.still(0) {
            return Read::Gone;
        }
        let latest = u64_at(self.pages[0], TAG + 32);
        if latest == 0 || latest == last {
            return Read::Same;
        }
        let first = 1 + (latest % self.buffers) as usize * self.buffer_pages;
        out.clear();
        out.reserve(self.frame_bytes);
        for i in 0..self.buffer_pages {
            let index = first + i;
            let take = PAYLOAD.min(self.frame_bytes - out.len());
            let p = self.pages[index];
            // SAFETY: a page of guest memory, and less than a page from it.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(p.add(TAG), take) });
            // After the copy, not before: the writer stamps a page and then
            // writes it, so a page whose bytes may have changed under the
            // copy has a stamp that already has.
            if !self.still(index) {
                return Read::Gone;
            }
            if u32_at(p, 24) != latest as u32 {
                return Read::Torn;
            }
        }
        Read::Frame(latest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guest memory with a region written into it the way the guest's side
    /// writes one, its pages scattered and out of order.
    struct Guest {
        ram: Vec<u8>,
        /// Where each page of the region is, as a page number in `ram`.
        at: Vec<usize>,
        buffer_pages: usize,
        frame_bytes: usize,
    }

    impl Guest {
        fn new(session: u64, w: u32, h: u32) -> Self {
            let frame_bytes = (w * h * 4) as usize;
            let buffer_pages = frame_bytes.div_ceil(PAYLOAD);
            let pages = 1 + 3 * buffer_pages;
            // Every other page of memory, backwards: nothing here may lean
            // on the region being in order or in one piece.
            let at: Vec<usize> = (0..pages).map(|i| 2 * (pages - i)).collect();
            let mut g = Self { ram: vec![0; (2 * pages + 4) * PAGE], at, buffer_pages, frame_bytes };
            for i in 0..pages {
                let p = g.at[i] * PAGE;
                g.ram[p..p + 8].copy_from_slice(&MAGIC.to_le_bytes());
                g.ram[p + 8..p + 16].copy_from_slice(&session.to_le_bytes());
                g.ram[p + 16..p + 20].copy_from_slice(&(i as u32).to_le_bytes());
                g.ram[p + 20..p + 24].copy_from_slice(&(pages as u32).to_le_bytes());
            }
            let h0 = g.at[0] * PAGE + TAG;
            let fields = [1, fourcc(b"BGRX"), w, h, frame_bytes as u32, 3, buffer_pages as u32, 0];
            for (i, v) in fields.iter().enumerate() {
                g.ram[h0 + i * 4..h0 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            g
        }

        /// Write frame `n`, every byte of it `fill`, and publish it.
        fn frame(&mut self, n: u64, fill: u8) {
            let first = 1 + (n % 3) as usize * self.buffer_pages;
            let mut left = self.frame_bytes;
            for i in 0..self.buffer_pages {
                let p = self.at[first + i] * PAGE;
                self.ram[p + 24..p + 28].copy_from_slice(&(n as u32).to_le_bytes());
                let take = left.min(PAYLOAD);
                self.ram[p + TAG..p + TAG + take].fill(fill);
                left -= take;
            }
            let h0 = self.at[0] * PAGE + TAG;
            self.ram[h0 + 32..h0 + 40].copy_from_slice(&n.to_le_bytes());
        }

        fn find(&self) -> Option<Region> {
            // SAFETY: the vector outlives every use of the region in a test.
            unsafe { Region::find(self.ram.as_ptr(), self.ram.len()) }
        }
    }

    /// A region scattered through memory is found, and its frames read in
    /// order: each new one once, and nothing when there is nothing new.
    #[test]
    fn a_region_is_found_and_its_frames_read() {
        let mut g = Guest::new(7, 64, 48);
        let r = g.find().expect("found");
        assert_eq!((r.format, r.width, r.height), (Format::Bgrx, 64, 48));
        let mut out = Vec::new();
        assert_eq!(r.read(0, &mut out), Read::Same, "nothing published yet");
        g.frame(1, 0x11);
        assert_eq!(r.read(0, &mut out), Read::Frame(1));
        assert_eq!(out.len(), 64 * 48 * 4);
        assert!(out.iter().all(|&b| b == 0x11));
        assert_eq!(r.read(1, &mut out), Read::Same);
        g.frame(2, 0x22);
        assert_eq!(r.read(1, &mut out), Read::Frame(2));
        assert!(out.iter().all(|&b| b == 0x22));
    }

    /// A frame being written over while it is read is not shown: the page
    /// stamps say so.
    #[test]
    fn a_frame_written_over_is_not_shown() {
        let mut g = Guest::new(7, 64, 48);
        g.frame(1, 0x11);
        let r = g.find().expect("found");
        // The writer has come round to frame 1's buffer again and stamped
        // its first page, but has not published frame 4.
        let p = g.at[1 + g.buffer_pages] * PAGE;
        g.ram[p + 24..p + 28].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(r.read(0, &mut Vec::new()), Read::Torn);
    }

    /// A region whose program has gone, its tags wiped, reads as gone and
    /// is not found again; one a dead program left behind loses to a newer.
    #[test]
    fn a_closed_region_is_gone_and_the_newest_is_taken() {
        let mut old = Guest::new(5, 32, 32);
        old.frame(1, 1);
        let mut new = Guest::new(9, 64, 48);
        new.frame(1, 2);
        let mut both = old.ram.clone();
        both.extend_from_slice(&new.ram);
        // SAFETY: `both` outlives the region.
        let r = unsafe { Region::find(both.as_ptr(), both.len()) }.expect("found");
        assert_eq!((r.width, r.height), (64, 48), "the later session");

        let r = old.find().expect("found");
        for &page in &old.at {
            old.ram[page * PAGE..page * PAGE + 8].fill(0);
        }
        assert_eq!(r.read(0, &mut Vec::new()), Read::Gone);
        assert!(old.find().is_none());
    }

    /// A header that does not agree with itself is not believed, whatever
    /// its tags say: the sizes it gives are what every read is bounded by.
    #[test]
    fn a_header_that_lies_is_not_believed() {
        let mut g = Guest::new(7, 64, 48);
        let h0 = g.at[0] * PAGE + TAG;
        g.ram[h0 + 8..h0 + 12].copy_from_slice(&4096u32.to_le_bytes()); // far wider than its pages
        assert!(g.find().is_none());
    }
}
