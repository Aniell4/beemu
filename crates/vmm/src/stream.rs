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
    /// Pages of pointer picture between the header's page and the frames.
    shape_pages: usize,
}

/// The largest pointer picture carried, each way.
const SHAPE_MAX: usize = 128;

/// How many threads gather a large frame. Four: the copy is bound by
/// memory, not arithmetic, and more than a few threads stop helping.
const GATHERERS: usize = 4;

/// Where the guest's pointer is and whether it is showing, and which
/// picture of it is current.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Pointer {
    /// The tip, in the frame's pixels.
    pub x: i32,
    pub y: i32,
    pub showing: bool,
    /// Changes when the picture does.
    pub shape: u32,
}

/// The pointer's picture: blue, green, red and a spare byte a pixel, as
/// drawn on black and as drawn on white. From what is underneath, `d`, a
/// pixel comes out as `b + d * (w - b) / 255`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Shape {
    pub width: u32,
    pub height: u32,
    /// Which pixel of the picture is the pointer's tip.
    pub hot_x: i32,
    pub hot_y: i32,
    pub on_black: Vec<u8>,
    pub on_white: Vec<u8>,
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
        let shape_pages = u32_at(h, TAG + 28) as usize;
        // What the header says must agree with itself and with the pages
        // there are; every later read leans on it.
        let ok = version == 2
            && format.frame_bytes(width, height) == Some(frame_bytes)
            && (1..=8).contains(&buffers)
            && buffer_pages == frame_bytes.div_ceil(PAYLOAD)
            && shape_pages == (2 * SHAPE_MAX * SHAPE_MAX * 4).div_ceil(PAYLOAD)
            && count == 1 + shape_pages + buffers * buffer_pages;
        ok.then_some(Self {
            pages,
            session,
            format,
            width,
            height,
            frame_bytes,
            buffers: buffers as u64,
            buffer_pages,
            shape_pages,
        })
    }

    /// Where the guest's pointer is now.
    pub fn pointer(&self) -> Pointer {
        let h = self.pages[0];
        let at = u64_at(h, TAG + 40);
        Pointer {
            x: at as u32 as i32,
            y: (at >> 32) as u32 as i32,
            showing: u32_at(h, TAG + 48) != 0,
            shape: u32_at(h, TAG + 52),
        }
    }

    /// The pointer's picture, if it is whole: nothing while the guest is in
    /// the middle of changing it, or if what it says of it makes no sense.
    pub fn shape(&self) -> Option<Shape> {
        let h = self.pages[0];
        let serial = u32_at(h, TAG + 52);
        let (width, height) = (u32_at(h, TAG + 56) as usize, u32_at(h, TAG + 60) as usize);
        if !serial.is_multiple_of(2) || width == 0 || height == 0 || width > SHAPE_MAX || height > SHAPE_MAX {
            return None;
        }
        // Both pictures, end to end through the pages' payloads.
        let each = width * height * 4;
        let mut both = Vec::with_capacity(2 * each);
        for page in 1..=self.shape_pages {
            let take = PAYLOAD.min(2 * each - both.len());
            if take == 0 {
                break;
            }
            // SAFETY: a page of guest memory, and less than a page from it.
            both.extend_from_slice(unsafe {
                std::slice::from_raw_parts(self.pages[page].add(TAG), take)
            });
        }
        // Unchanged while it was copied, or it is half of one picture and
        // half of the next.
        if both.len() != 2 * each || u32_at(h, TAG + 52) != serial {
            return None;
        }
        let on_white = both.split_off(each);
        Some(Shape {
            width: width as u32,
            height: height as u32,
            hot_x: u32_at(h, TAG + 64) as i32,
            hot_y: u32_at(h, TAG + 68) as i32,
            on_black: both,
            on_white,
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

    /// Copy a run of a frame's pages into `part`, which begins `from` pages
    /// into the frame whose first page in the region is `first`.
    fn gather(&self, latest: u64, first: usize, from: usize, part: &mut [u8]) -> Read {
        for (i, to) in part.chunks_mut(PAYLOAD).enumerate() {
            let index = first + from + i;
            let p = self.pages[index];
            // SAFETY: a page of guest memory, and at most a page's payload
            // from it.
            to.copy_from_slice(unsafe { std::slice::from_raw_parts(p.add(TAG), to.len()) });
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

    /// Copy the newest frame into `out`, if it is newer than `last`. With
    /// `helpers`, a large frame is gathered by them and the caller together.
    pub fn read(&self, last: u64, out: &mut Vec<u8>, helpers: Option<&Helpers>) -> Read {
        if !self.still(0) {
            return Read::Gone;
        }
        let latest = u64_at(self.pages[0], TAG + 32);
        if latest == 0 || latest == last {
            return Read::Same;
        }
        let first = 1 + self.shape_pages + (latest % self.buffers) as usize * self.buffer_pages;
        // Kept at a frame's length from one call to the next, so this
        // touches nothing when the buffer is one that held a frame before.
        out.resize(self.frame_bytes, 0);

        // A large frame is gathered by several threads at once, each taking
        // a run of pages. One thread took four milliseconds over a screen's
        // worth — two thousand pages from all over guest memory, read while
        // the guest's processors use the same memory — which is the whole
        // of a frame's time at two hundred and forty a second.
        let helpers = helpers.filter(|_| self.frame_bytes >= 1 << 20);
        let hands = 1 + helpers.map_or(0, |h| h.hands.len());
        let share = self.buffer_pages.div_ceil(hands);
        let mut parts = out.chunks_mut(share * PAYLOAD).enumerate();
        let Some((_, mine)) = parts.next() else {
            return Read::Same;
        };
        let mut lent = 0;
        let mut short = false;
        if let Some(h) = helpers {
            for ((n, part), hand) in parts.zip(&h.hands) {
                let job = Job {
                    region: self,
                    latest,
                    first,
                    from: n * share,
                    to: part.as_mut_ptr(),
                    len: part.len(),
                };
                // A helper that has died takes its share with it, and the
                // frame is not whole. Those already given work are still
                // waited for below.
                if hand.work.send(job).is_err() {
                    short = true;
                    break;
                }
                lent += 1;
            }
        }
        let mut read = self.gather(latest, first, 0, mine);
        if short && read != Read::Gone {
            read = Read::Torn;
        }
        // Every helper is waited for before this returns, whatever the
        // others found: they hold pointers into `out` and into this region
        // until they answer.
        if let Some(h) = helpers {
            for hand in &h.hands[..lent] {
                match hand.done.recv() {
                    // Gone outranks torn: one says look again, the other
                    // says there is nothing here to look at.
                    Ok(Read::Gone) => read = Read::Gone,
                    Ok(Read::Torn) | Err(_) if read != Read::Gone => read = Read::Torn,
                    _ => {}
                }
            }
        }
        read
    }
}

/// A share of a frame for a helper to gather.
struct Job {
    region: *const Region,
    latest: u64,
    first: usize,
    from: usize,
    to: *mut u8,
    len: usize,
}

// SAFETY: the pointers are to a region and a buffer that `Region::read`
// keeps borrowed until the helper has answered, and each helper is given a
// part of the buffer no other has.
unsafe impl Send for Job {}

/// One helper: where to send it work, and where it answers.
struct Hand {
    work: std::sync::mpsc::Sender<Job>,
    done: std::sync::mpsc::Receiver<Read>,
}

/// Threads that gather a large frame alongside the caller, kept for as long
/// as this lives.
///
/// Kept, not made for each frame. They were made for each frame at first —
/// three threads, two hundred times a second — and a thread's coming and
/// going changes the process's map of memory: a stack mapped, protected and
/// unmapped, each a moment when no processor of the guest can have a page
/// fault answered, and each unmapping an interrupt to every processor the
/// machine is running on, which pulls a virtual one out of the guest. Ten
/// thousand such interrupts a second, to copy frames a little faster.
pub struct Helpers {
    hands: Vec<Hand>,
}

impl Helpers {
    /// Start the helpers: one fewer than the threads a frame is shared
    /// among, since the caller is the other.
    pub fn new() -> Self {
        let hands = (1..GATHERERS)
            .filter_map(|_| {
                let (work, jobs) = std::sync::mpsc::channel::<Job>();
                let (answer, done) = std::sync::mpsc::channel();
                std::thread::Builder::new()
                    .name("stream-gather".into())
                    .spawn(move || {
                        // Ends when the sender is dropped with this value.
                        for job in jobs {
                            // SAFETY: see `Job`: both are borrowed by the
                            // caller until this answers.
                            let read = unsafe {
                                let part = std::slice::from_raw_parts_mut(job.to, job.len);
                                (*job.region).gather(job.latest, job.first, job.from, part)
                            };
                            if answer.send(read).is_err() {
                                return;
                            }
                        }
                    })
                    .ok()
                    .map(|_| Hand { work, done })
            })
            .collect();
        Self { hands }
    }
}

impl Default for Helpers {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pages of pointer picture in a region.
    const SHAPES: usize = (2 * SHAPE_MAX * SHAPE_MAX * 4).div_ceil(PAYLOAD);

    /// The pointer travels beside the frames: where it is, read whole, and
    /// its picture, read only when the guest is not halfway through
    /// changing it.
    #[test]
    fn the_pointer_and_its_picture_are_read() {
        let mut g = Guest::new(7, 64, 48);
        let r = g.find().expect("found");
        let h0 = g.at[0] * PAGE + TAG;
        // At (300, -2): off the top edge by the height of its hot spot.
        let at = 300u64 | (u64::from((-2i32) as u32) << 32);
        g.ram[h0 + 40..h0 + 48].copy_from_slice(&at.to_le_bytes());
        g.ram[h0 + 48..h0 + 52].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(r.pointer(), Pointer { x: 300, y: -2, showing: true, shape: 0 });
        assert_eq!(r.shape(), None, "no picture has been given");

        // A 40 by 30 picture: large enough that the two pictures together
        // run across pages.
        let (w, hh) = (40usize, 30usize);
        let black: Vec<u8> = (0..w * hh * 4).map(|i| (i % 251) as u8).collect();
        let white: Vec<u8> = (0..w * hh * 4).map(|i| (i % 241) as u8).collect();
        let mut both = black.clone();
        both.extend_from_slice(&white);
        for (i, chunk) in both.chunks(PAYLOAD).enumerate() {
            let p = g.at[1 + i] * PAGE + TAG;
            g.ram[p..p + chunk.len()].copy_from_slice(chunk);
        }
        for (off, v) in [(56, w as u32), (60, hh as u32), (64, 3), (68, 5)] {
            g.ram[h0 + off..h0 + off + 4].copy_from_slice(&v.to_le_bytes());
        }
        g.ram[h0 + 52..h0 + 56].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(r.shape(), None, "an odd serial is a picture being written");
        g.ram[h0 + 52..h0 + 56].copy_from_slice(&2u32.to_le_bytes());
        let s = r.shape().expect("whole");
        assert_eq!((s.width, s.height, s.hot_x, s.hot_y), (40, 30, 3, 5));
        assert_eq!((s.on_black, s.on_white), (black, white));
        assert_eq!(r.pointer().shape, 2);

        // A picture larger than is carried is not believed.
        g.ram[h0 + 56..h0 + 60].copy_from_slice(&4096u32.to_le_bytes());
        assert_eq!(r.shape(), None);
    }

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
            let pages = 1 + SHAPES + 3 * buffer_pages;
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
            let fields =
                [2, fourcc(b"BGRX"), w, h, frame_bytes as u32, 3, buffer_pages as u32, SHAPES as u32];
            for (i, v) in fields.iter().enumerate() {
                g.ram[h0 + i * 4..h0 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            g
        }

        /// Write frame `n`, every byte of it `fill`, and publish it.
        fn frame(&mut self, n: u64, fill: u8) {
            let first = 1 + SHAPES + (n % 3) as usize * self.buffer_pages;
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
        assert_eq!(r.read(0, &mut out, None), Read::Same, "nothing published yet");
        g.frame(1, 0x11);
        assert_eq!(r.read(0, &mut out, None), Read::Frame(1));
        assert_eq!(out.len(), 64 * 48 * 4);
        assert!(out.iter().all(|&b| b == 0x11));
        assert_eq!(r.read(1, &mut out, None), Read::Same);
        g.frame(2, 0x22);
        assert_eq!(r.read(1, &mut out, None), Read::Frame(2));
        assert!(out.iter().all(|&b| b == 0x22));
    }

    /// A frame large enough to be gathered by several threads comes out the
    /// same as one gathered by one: every byte in its place, and a page
    /// written over in any thread's share spoils the whole frame.
    #[test]
    fn a_large_frame_is_gathered_whole_by_several_threads() {
        let mut g = Guest::new(7, 640, 480);
        assert!(g.frame_bytes >= 1 << 20, "large enough to be shared out");
        // Each page filled with its own number, so a page out of place shows.
        let n = 1u64;
        let first = 1 + SHAPES + (n % 3) as usize * g.buffer_pages;
        for i in 0..g.buffer_pages {
            let p = g.at[first + i] * PAGE;
            g.ram[p + 24..p + 28].copy_from_slice(&(n as u32).to_le_bytes());
            g.ram[p + TAG..p + PAGE].fill(i as u8);
        }
        let h0 = g.at[0] * PAGE + TAG;
        g.ram[h0 + 32..h0 + 40].copy_from_slice(&n.to_le_bytes());

        let r = g.find().expect("found");
        let helpers = Helpers::new();
        let mut out = Vec::new();
        assert_eq!(r.read(0, &mut out, Some(&helpers)), Read::Frame(1));
        assert_eq!(out.len(), g.frame_bytes);
        for (i, chunk) in out.chunks(PAYLOAD).enumerate() {
            assert!(chunk.iter().all(|&b| b == i as u8), "page {i} is where it belongs");
        }
        // The last page, which is in the last thread's share.
        let p = g.at[first + g.buffer_pages - 1] * PAGE;
        g.ram[p + 24..p + 28].copy_from_slice(&9u32.to_le_bytes());
        assert_eq!(r.read(0, &mut out, Some(&helpers)), Read::Torn);
        // And the same frame by one thread alone comes to the same.
        g.ram[p + 24..p + 28].copy_from_slice(&1u32.to_le_bytes());
        let mut alone = Vec::new();
        assert_eq!(r.read(0, &mut alone, None), Read::Frame(1));
        assert_eq!(r.read(0, &mut out, Some(&helpers)), Read::Frame(1));
        assert!(alone == out);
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
        let p = g.at[1 + SHAPES + g.buffer_pages] * PAGE;
        g.ram[p + 24..p + 28].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(r.read(0, &mut Vec::new(), None), Read::Torn);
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
        assert_eq!(r.read(0, &mut Vec::new(), None), Read::Gone);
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
