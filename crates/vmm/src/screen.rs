//! The window, on a thread of its own.
//!
//! A display and a processor want the machine for different reasons and at
//! different rates. Driving both from one loop means each waits on the other:
//! the guest is interrupted to draw a frame nobody asked for, and a frame is
//! late because the guest was busy. Interrupting the vCPU on a timer — which
//! is what this replaces — made the guest's execution a function of the host's
//! refresh rate, which is backwards.
//!
//! So the vCPU runs free and this draws beside it. Almost nothing has to be
//! shared to make that work, which is the point:
//!
//! * **The pixels** are guest memory, read directly. A display controller
//!   scanning out of RAM while the processor writes it is what the hardware
//!   does; a torn frame is a torn frame there too, and the next one fixes it.
//!   No lock, and no copy.
//! * **The CRTC state** — where the display starts and where the cursor is —
//!   is two integers, published as atomics.
//! * **Keystrokes** go back the other way down a channel, because the
//!   keyboard controller belongs to the machine and only the vCPU side may
//!   touch it.
//!
//! Nothing else crosses. The device models stay exactly as they were, owned
//! by one thread and unshared, which is why this does not require rewriting
//! them.

use beemu_gpu::{VGA_TEXT_COLS, VGA_TEXT_LEN, VGA_TEXT_ROWS};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

/// One frame of what the display is showing.
pub enum Frame {
    /// A graphics mode: `height` rows of `stride` bytes, `bpp` bits a pixel.
    Graphics {
        width: u32,
        height: u32,
        bpp: u16,
        stride: u32,
        pixels: Vec<u8>,
    },
    /// Text: eighty by twenty-five character and attribute pairs, and where
    /// the cursor is within them.
    Text {
        cells: Vec<u8>,
        /// Row and column, or nothing when the cursor is off.
        cursor: Option<(usize, usize)>,
    },
}

/// What the drawing thread may see of the machine.
pub struct Screen {
    /// Host address of the guest's video memory.
    fb: *mut u8,
    /// The CRTC state, written by the display device the instant the guest
    /// changes it. Polling the device from the machine's loop instead made
    /// the cursor move at whatever rate the guest returned control — about
    /// ten times a second at an idle prompt, which shows as the cursor
    /// trailing the character just typed.
    pub crtc: Arc<beemu_gpu::CrtcShare>,
    /// Host address of video memory, and how much of it there is. This is the
    /// framebuffer a graphics mode is drawn into — a separate span from the
    /// text buffer above, and the one a desktop lives in.
    vram: *mut u8,
    vram_len: usize,
    /// What shape the adapter is currently scanning out, or nothing at all
    /// when it is in text mode. Published by the display device the moment the
    /// guest sets a mode.
    pub mode: Arc<beemu_gpu::vbe::ModeShare>,
    /// Set when the window is closed, so the machine stops.
    pub quit: AtomicBool,
    /// Whether the window's thread exists (shown or hidden).
    window_thread: AtomicBool,
    /// Pulls the machine's processor out of the guest so input is delivered
    /// now. Set once the processor's thread is known.
    waker: std::sync::OnceLock<beemu_kvm::VcpuWaker>,
    /// Whether the window is wanted on screen.
    want_window: AtomicBool,
    /// All of the guest's memory, for finding frames a program in it sends
    /// (see [`crate::stream`]). Nothing, for a machine that has none mapped.
    ram: (*const u8, usize),
    /// The region such a program keeps its frames in, once found.
    stream: std::sync::Mutex<Option<Arc<crate::stream::Region>>>,
    /// Whether a thread is out looking for one.
    seeking: AtomicBool,
    /// The newest frame copied out of the region, waiting for the window.
    fetched: std::sync::Mutex<Option<Fetched>>,
    /// Buffers the window has finished with, to copy the next frames into:
    /// eight megabytes is not allocated two hundred times a second.
    spare: std::sync::Mutex<Vec<Vec<u8>>>,
    /// Set when the region read as gone, so the window hears of it at once
    /// rather than by noticing that frames have stopped.
    stream_gone: AtomicBool,
    /// Frames copied off a passed-through card itself, when there is one
    /// being asked for them: see [`crate::nvscan`].
    scanout: std::sync::OnceLock<Arc<crate::nvscan::Share>>,
    /// Whether those frames are what the window is showing: the threads
    /// that look for and fetch a guest program's frames rest while they are.
    card_live: AtomicBool,
}

/// Whether this round of the window's loop brought no new frame from the
/// card: the last one came before the round began.
fn taken_none(seen: Option<std::time::Instant>, round: std::time::Instant) -> bool {
    seen != Some(round)
}

/// Give the window the card's pointer: its picture if that has changed, and
/// where it is, or that there is none.
fn card_pointer(display: &mut beemu_host_ui::Display, share: &crate::nvscan::Share, have: &mut u64) {
    let picture = share.pointer.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(p) = picture.filter(|p| p.serial != *have) {
        display.set_pointer_picture(p.size, p.size, (0, 0), &p.on_black, &p.on_white);
        *have = p.serial;
    }
    // Two signed sixteen-bit numbers, the row above the column: where the
    // picture's corner is, which is what the card is told — the driver has
    // already taken the hot spot off.
    let at = share.pointer_at.load(Ordering::Relaxed);
    let (x, y) = (i32::from(at as u16 as i16), i32::from((at >> 16) as u16 as i16));
    display.set_pointer((share.pointer_on.load(Ordering::Acquire) && *have != 0).then_some((x, y)));
}

/// A frame copied out of guest memory, whole.
struct Fetched {
    region: Arc<crate::stream::Region>,
    number: u64,
    bytes: Vec<u8>,
}

// SAFETY: `fb` points into a mapping that outlives both threads and is never
// unmapped while either runs. It is only ever read here, and the guest's
// concurrent writes to it are the same race a real display controller has
// with a real processor — a half-drawn frame, corrected by the next one.
unsafe impl Send for Screen {}
unsafe impl Sync for Screen {}

impl Screen {
    /// # Safety
    /// `fb` must be the host address of `VGA_TEXT_LEN` bytes of guest video
    /// memory, live for as long as this value.
    pub unsafe fn new(
        fb: *mut u8,
        crtc: Arc<beemu_gpu::CrtcShare>,
        vram: *mut u8,
        vram_len: usize,
        mode: Arc<beemu_gpu::vbe::ModeShare>,
    ) -> Self {
        Self {
            fb,
            crtc,
            vram,
            vram_len,
            mode,
            quit: AtomicBool::new(false),
            window_thread: AtomicBool::new(false),
            want_window: AtomicBool::new(false),
            waker: std::sync::OnceLock::new(),
            ram: (std::ptr::null(), 0),
            stream: std::sync::Mutex::new(None),
            seeking: AtomicBool::new(false),
            fetched: std::sync::Mutex::new(None),
            spare: std::sync::Mutex::new(Vec::new()),
            stream_gone: AtomicBool::new(false),
            scanout: std::sync::OnceLock::new(),
            card_live: AtomicBool::new(false),
        }
    }

    /// Take the picture from a passed-through card whenever it has one.
    pub fn set_scanout(&self, share: Arc<crate::nvscan::Share>) {
        let _ = self.scanout.set(share);
    }

    /// Say where the guest's memory is, so frames sent through it are found.
    ///
    /// # Safety
    /// `ram` must be the host address of `len` bytes of guest memory, live
    /// for as long as this value.
    pub unsafe fn with_ram(mut self, ram: *const u8, len: usize) -> Self {
        self.ram = (ram, len);
        self
    }

    /// The region a program in the guest is sending frames through, if one
    /// has been found.
    fn stream(&self) -> Option<Arc<crate::stream::Region>> {
        self.stream.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Forget the region: it has gone, or gone quiet.
    fn drop_stream(&self) {
        *self.stream.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Look for a region every couple of seconds for as long as there is a
    /// window and no region, on a thread of its own.
    ///
    /// Looking means reading the first bytes of every page the guest has —
    /// a tenth of a second for eight gigabytes. On the window's thread that
    /// was a frame held for a tenth of a second, every time.
    fn seek_streams(self: &Arc<Self>) {
        if self.ram.1 == 0 || self.seeking.swap(true, Ordering::AcqRel) {
            return;
        }
        let screen = self.clone();
        let spawned = std::thread::Builder::new().name("stream-seek".into()).spawn(move || {
            while !screen.quit.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_secs(2));
                if !screen.want_window.load(Ordering::Acquire)
                    || screen.stream().is_some()
                    || screen.card_live.load(Ordering::Acquire)
                {
                    continue;
                }
                // SAFETY: guest memory, mapped for as long as the screen is:
                // see `with_ram`.
                if let Some(r) = unsafe { crate::stream::Region::find(screen.ram.0, screen.ram.1) } {
                    // Only one that is being written. A program that died
                    // leaves its region behind, tags and last frame and
                    // all, and it would be found again every time: its
                    // last frame flashed up over the screen every two
                    // seconds for as long as the memory went unused.
                    let before = r.latest();
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    if r.latest() == before {
                        continue;
                    }
                    eprintln!(
                        "beemu: frames from the guest: {}x{} {:?}",
                        r.width, r.height, r.format
                    );
                    *screen.stream.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(r));
                }
            }
        });
        if spawned.is_err() {
            self.seeking.store(false, Ordering::Release);
            return;
        }
        let screen = self.clone();
        let _ = std::thread::Builder::new()
            .name("stream-fetch".into())
            .spawn(move || screen.fetch_frames());
    }

    /// Copy each frame out of the region as it is published, for the window
    /// to pick up.
    ///
    /// On a thread of its own because the window's has a deadline. A frame
    /// is gathered from two thousand pages scattered through guest memory,
    /// then uploaded, then shown, and at two hundred and forty frames a
    /// second there are four milliseconds for all of it. Done in turn on
    /// one thread they took longer, and every other frame was missed: a
    /// hundred and forty-five shown of two hundred and forty sent. Here the
    /// gathering of one frame overlaps the showing of the one before.
    fn fetch_frames(&self) {
        use crate::stream::Read;
        let mut region: Option<Arc<crate::stream::Region>> = None;
        let mut last = 0u64;
        let mut buf: Vec<u8> = Vec::new();
        let helpers = crate::stream::Helpers::new();
        let nap = |us| std::thread::sleep(std::time::Duration::from_micros(us));
        while !self.quit.load(Ordering::Relaxed) {
            let Some(r) = self.stream() else {
                region = None;
                nap(50_000);
                continue;
            };
            if !region.as_ref().is_some_and(|s| Arc::ptr_eq(s, &r)) {
                region = Some(r.clone());
                last = 0;
            }
            match r.read(last, &mut buf, Some(&helpers)) {
                Read::Frame(number) => {
                    last = number;
                    let bytes = std::mem::take(&mut buf);
                    let waiting = self
                        .fetched
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .replace(Fetched { region: r, number, bytes });
                    // A frame the window never came for gives its buffer
                    // straight back; otherwise one the window is done with.
                    buf = match waiting {
                        Some(f) => f.bytes,
                        None => self
                            .spare
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .pop()
                            .unwrap_or_default(),
                    };
                }
                // A fraction of a frame's time: long enough to cost nothing,
                // short enough that a frame is not left waiting.
                Read::Same => nap(200),
                Read::Torn => std::thread::yield_now(),
                Read::Gone => {
                    self.stream_gone.store(true, Ordering::Release);
                    nap(20_000);
                }
            }
        }
    }

    /// The visible pixels of a graphics mode, as the display controller sees
    /// them: a view straight into video memory, not a copy of it.
    ///
    /// `origin` is a guest physical address, which is where the adapter says
    /// the top-left pixel is; panning and page-flipping move it without the
    /// mode changing. Returns nothing if the mode describes memory the adapter
    /// does not have, rather than reading past the end of the mapping.
    fn pixels(&self, m: &beemu_gpu::vbe::Mode) -> Option<&[u8]> {
        let offset = m.origin.checked_sub(beemu_gpu::vbe::LFB_BASE)? as usize;
        let needed = (m.height as usize).saturating_mul(m.stride as usize);
        if offset >= self.vram_len || needed == 0 {
            return None;
        }
        let len = needed.min(self.vram_len - offset);
        // SAFETY: within the mapping, which outlives both threads; see the
        // `Send` justification above for the race with the guest drawing.
        Some(unsafe { std::slice::from_raw_parts(self.vram.add(offset), len) })
    }

    /// Say which thread runs the processor that delivers input.
    pub fn set_waker(&self, w: beemu_kvm::VcpuWaker) {
        let _ = self.waker.set(w);
    }

    /// Input has been queued: have the machine deliver it now.
    ///
    /// Without this it waited for the machine's loop to come round on its
    /// own, which a busy guest leaves to the periodic wakeup — a tenth of a
    /// second. Every movement of the mouse arrived up to that late, and the
    /// pointer dragged behind the hand like a machine on a slow link.
    pub fn input_queued(&self) {
        if let Some(w) = self.waker.get() {
            w.wake();
        }
    }

    /// What the adapter is showing, copied out: a graphics mode's visible
    /// pixels as they are in video memory, or the text page it is scanning.
    pub fn frame(&self) -> Frame {
        if let Some(m) = self.mode.get() {
            if let Some(px) = self.pixels(&m) {
                return Frame::Graphics {
                    width: m.width,
                    height: m.height,
                    bpp: m.bpp,
                    stride: m.stride,
                    pixels: px.to_vec(),
                };
            }
        }
        let all = self.snapshot();
        let page = VGA_TEXT_COLS * VGA_TEXT_ROWS * 2;
        let start = (self.crtc.display_start() * 2).min(all.len().saturating_sub(page));
        Frame::Text {
            cells: all[start..start + page].to_vec(),
            cursor: self.crtc.cursor(),
        }
    }

    /// A copy of the visible text, taken as one pass over guest memory.
    fn snapshot(&self) -> Vec<u8> {
        // SAFETY: the mapping is live for this value's lifetime; see the
        // `Send` justification above for the race with the guest.
        let mem = unsafe { std::slice::from_raw_parts(self.fb, VGA_TEXT_LEN as usize) };
        mem.to_vec()
    }
}

/// Run the window until it is closed, drawing at `frame_interval`.
///
/// Returns when the user closes it. A window that `owns_machine` stops the
/// machine as it goes — the machine watches [`Screen::quit`] — which is what
/// closing the only view of a machine started with a window means. One
/// opened later, from the dashboard, is a view onto a machine that was
/// running without it, and closing it just closes it.
pub fn run(
    screen: Arc<Screen>,
    keys: Sender<beemu_host_ui::InputEvent>,
    frame_interval: std::time::Duration,
    owns_machine: bool,
) {
    screen.want_window.store(true, Ordering::Release);
    // One window for the life of the process. Asked for again, the one there
    // is is shown again (see `Display::hide`); two at once would each take
    // every keystroke.
    if screen.window_thread.swap(true, Ordering::AcqRel) {
        return;
    }
    screen.seek_streams();
    run_window(&screen, keys, frame_interval, owns_machine);
}

fn run_window(
    screen: &Screen,
    keys: Sender<beemu_host_ui::InputEvent>,
    frame_interval: std::time::Duration,
    owns_machine: bool,
) {
    use beemu_host_ui::{Display, InputEvent};

    let mut display = match Display::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("beemu: no window ({e}); running without a display");
            // So a later ask can try again, rather than finding a window
            // thread that is not there.
            screen.window_thread.store(false, Ordering::Release);
            return;
        }
    };

    // A device of its own to hold the CRTC state the renderer wants, filled
    // from the published atomics rather than shared with the machine.
    let mut vga = beemu_gpu::VgaText::new();
    let mut visible = true;
    crate::audio::set_audible(true);
    // The region frames are being taken from, the last frame taken, when,
    // and somewhere to copy one to.
    let mut stream: Option<Arc<crate::stream::Region>> = None;
    let mut stream_last = 0u64;
    let mut stream_seen = std::time::Instant::now();
    let mut stream_frame: Vec<u8> = Vec::new();
    // And for the account given when the frames stop: when they began and
    // how many were shown.
    let mut stream_began = stream_seen;
    let mut stream_shown = 0u64;
    // Which picture of the guest's pointer the window has; zero is none.
    let mut stream_shape = 0u32;
    // The last frame copied off a passed-through card, and when it came.
    let mut card_frame: Vec<u8> = Vec::new();
    let mut card_seen: Option<std::time::Instant> = None;
    let mut was_carding = false;
    // Which of the card's pointer pictures the window has; zero is none.
    let mut card_pointer_serial = 0u64;
    let mut sent = false;

    while !screen.quit.load(Ordering::Relaxed) {
        // Hidden, until someone asks for the window again. Nothing is drawn
        // and no input taken meanwhile: the guest's screen costs nothing.
        if !visible {
            if screen.want_window.load(Ordering::Acquire) {
                display.show();
                visible = true;
                crate::audio::set_audible(true);
            } else {
                if let Some(share) = screen.scanout.get() {
                    share.wanted.store(false, Ordering::Release);
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
                continue;
            }
        }
        let frame_start = std::time::Instant::now();
        // As often as the monitor shows a frame, and never less often than
        // asked. A frame the guest has not changed costs a glance at it, not
        // a drawing: see `Display::present_framebuffer`.
        let frame_interval = display.frame_interval().min(frame_interval);

        // Frames a program in the guest is sending take the window over from
        // the adapter for as long as they keep coming: they are the same
        // picture sooner and more often. A second without one and the
        // adapter has it back — the program was closed, or has stopped.
        // A frame copied off a passed-through card comes before either: it
        // is what the card is really showing, which a program in the guest
        // may not be allowed to see (a UAC prompt, the logon screen) and
        // the adapter never does. A second without one and the others have
        // the window back.
        let mut carding = false;
        if let Some(share) = screen.scanout.get() {
            share.wanted.store(true, Ordering::Release);
            let taken = share.latest.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(f) = taken {
                let done = std::mem::replace(&mut card_frame, f.bytes);
                let mut spare = share.spare.lock().unwrap_or_else(|e| e.into_inner());
                if spare.len() < 2 {
                    spare.push(done);
                }
                drop(spare);
                // The pointer before the frame, so the frame is drawn with
                // it where it now is.
                card_pointer(&mut display, share, &mut card_pointer_serial);
                display.present_packed(&card_frame, f.width, f.height, beemu_host_ui::Packed::Bgrx);
                card_seen = Some(frame_start);
            }
            carding = card_seen.is_some_and(|t| frame_start.duration_since(t) < std::time::Duration::from_secs(1));
            if carding != was_carding {
                was_carding = carding;
                // Whichever picture the window had a pointer for, it is
                // not this one's.
                display.clear_pointer();
                card_pointer_serial = 0;
                screen.card_live.store(carding, Ordering::Release);
                if carding {
                    stream = None;
                    screen.drop_stream();
                }
            }
            if carding && taken_none(card_seen, frame_start) {
                // No new frame, but the pointer may have moved.
                card_pointer(&mut display, share, &mut card_pointer_serial);
                display.present_pointer();
            }
        }

        // A program in the guest sending frames is not looked for, and one
        // found is not listened to, while the card's own are shown: they
        // are the same picture, and fetching it twice was a whole
        // processor's work thrown away.
        let mut streaming = false;
        if let Some(r) = screen.stream().filter(|_| !carding) {
            if !stream.as_ref().is_some_and(|s| Arc::ptr_eq(s, &r)) {
                stream = Some(r.clone());
                stream_last = 0;
                stream_seen = frame_start;
                stream_began = frame_start;
                stream_shown = 0;
                stream_shape = 0;
                display.clear_pointer();
            }
            use crate::stream::{Format, Read};
            // The pointer first, so that a frame drawn below is drawn with
            // it where it now is. Its picture is fetched when the guest
            // says it has changed, and asked for again next time round if
            // the guest was still writing it.
            let pointer = r.pointer();
            if pointer.shape != stream_shape {
                if let Some(s) = r.shape() {
                    display.set_pointer_picture(
                        s.width,
                        s.height,
                        (s.hot_x, s.hot_y),
                        &s.on_black,
                        &s.on_white,
                    );
                    stream_shape = pointer.shape;
                }
            }
            display.set_pointer(pointer.showing.then_some((pointer.x, pointer.y)));
            // The newest frame the fetching thread has copied out, if it is
            // of this region and has not been shown.
            let taken = screen
                .fetched
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .filter(|f| Arc::ptr_eq(&f.region, &r));
            let read = match taken {
                Some(f) => {
                    let done = std::mem::replace(&mut stream_frame, f.bytes);
                    let mut spare = screen.spare.lock().unwrap_or_else(|e| e.into_inner());
                    if spare.len() < 2 {
                        spare.push(done);
                    }
                    Read::Frame(f.number)
                }
                None if screen.stream_gone.swap(false, Ordering::AcqRel) => Read::Gone,
                None => Read::Same,
            };
            match read {
                Read::Frame(n) => {
                    stream_last = n;
                    stream_seen = frame_start;
                    stream_shown += 1;
                    let layout = match r.format {
                        Format::Bgrx => beemu_host_ui::Packed::Bgrx,
                        Format::Nv12 => beemu_host_ui::Packed::Nv12,
                        Format::I420 => beemu_host_ui::Packed::I420,
                    };
                    display.present_packed(&stream_frame, r.width, r.height, layout);
                    streaming = true;
                }
                Read::Same | Read::Torn => {
                    streaming = frame_start.duration_since(stream_seen)
                        < std::time::Duration::from_secs(1);
                    // No new frame, but the pointer may have moved.
                    display.present_pointer();
                }
                Read::Gone => {}
            }
            if !streaming {
                // How it went, for whoever is tuning the sending end: the
                // rate shown is the lower of what was sent and what the
                // host's monitor shows.
                let took = stream_seen.duration_since(stream_began).as_secs_f64();
                eprintln!(
                    "beemu: frames from the guest have stopped: {stream_shown} shown in {took:.1} s ({:.0} a second), the last numbered {stream_last}",
                    stream_shown as f64 / took.max(0.001)
                );
                screen.drop_stream();
                stream = None;
                display.clear_pointer();
            }
        }

        // Which of the two the adapter is doing is the guest's choice, and it
        // can change between any two frames — a bootloader draws text, the
        // kernel switches to a framebuffer, and a desktop never goes back.
        match screen.mode.get() {
            _ if streaming || carding => {}
            Some(m) => {
                if let Some(px) = screen.pixels(&m) {
                    display.present_framebuffer(px, m.width, m.height, m.bpp, m.stride);
                }
            }
            None => {
                display.leave_graphics();
                let fb = screen.snapshot();
                vga.set_display_start(screen.crtc.display_start());
                display.present_with_cursor(&vga, &fb, screen.crtc.cursor());
            }
        }

        // Input, once a frame — or, while the window has the pointer, every
        // couple of milliseconds until the next frame is due. Someone aiming
        // with the mouse feels sixteen milliseconds between their hand and
        // the guest hearing of it; a pointer crossing a desktop does not, and
        // is not worth waking for.
        loop {
            for ev in display.poll_events() {
                match ev {
                    InputEvent::Quit if owns_machine => {
                        screen.quit.store(true, Ordering::Relaxed);
                        return;
                    }
                    InputEvent::Quit => {
                        display.hide();
                        screen.want_window.store(false, Ordering::Release);
                        visible = false;
                        crate::audio::set_audible(false);
                    }
                    // Every other kind is input, and the devices that take it
                    // belong to the thread running the machine. Hand it over
                    // rather than reaching for them.
                    other => {
                        if keys.send(other).is_err() {
                            return; // the machine has stopped
                        }
                        sent = true;
                    }
                }
            }
            if std::mem::take(&mut sent) {
                screen.input_queued();
            }
            let Some(rest) = frame_interval.checked_sub(frame_start.elapsed()) else {
                break;
            };
            if !visible || !display.pointer_taken() {
                std::thread::sleep(rest);
                break;
            }
            std::thread::sleep(rest.min(std::time::Duration::from_millis(2)));
        }
    }
}

/// Drain the input the window has sent, on the side that owns the devices.
///
/// Which device gets a keystroke depends on whether a driver has configured
/// the USB one. Both are fitted and the host produces both forms of every key,
/// but only one may be given it — delivering to both types everything twice.
/// USB is where input is meant to arrive; the 8042 is what answers in the
/// window before a driver has loaded, exactly as on real hardware.
pub fn deliver_input(
    rx: &Receiver<beemu_host_ui::InputEvent>,
    kbc: &std::rc::Rc<std::cell::RefCell<beemu_devices::kbc::Kbc8042>>,
    usb: &std::rc::Rc<std::cell::RefCell<beemu_devices::xhci::Xhci>>,
) {
    use beemu_host_ui::InputEvent;
    let on_usb = usb.borrow().configured();
    while let Ok(ev) = rx.try_recv() {
        match ev {
            InputEvent::Scancode(sc) if !on_usb => kbc.borrow_mut().push_scancode(sc),
            InputEvent::Scancode(_) => {}
            InputEvent::KeyboardReport { modifiers, keys } if on_usb => {
                let held: Vec<u8> = keys.iter().copied().filter(|&k| k != 0).collect();
                usb.borrow_mut().keyboard().push_keyboard(modifiers, &held);
            }
            InputEvent::KeyboardReport { .. } => {}
            InputEvent::MouseMove { dx, dy } => {
                usb.borrow_mut().mouse().push_mouse_move(dx, dy)
            }
            InputEvent::MousePosition { x, y } => usb.borrow_mut().mouse().push_mouse_position(x, y),
            InputEvent::MouseButtons(b) => usb.borrow_mut().mouse().push_mouse_buttons(b),
            InputEvent::MouseWheel(w) => usb.borrow_mut().mouse().push_mouse_wheel(w),
            InputEvent::MouseRelative(on) => usb.borrow_mut().mouse().set_relative(on),
            InputEvent::Quit => {}
        }
    }
}

/// Rows and columns, re-exported so the machine side can size things without
/// depending on the gpu crate directly.
pub const ROWS: usize = VGA_TEXT_ROWS;
pub const COLS: usize = VGA_TEXT_COLS;
