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
/// Returns when the user closes it; the machine watches [`Screen::quit`].
pub fn run(
    screen: Arc<Screen>,
    keys: Sender<u8>,
    frame_interval: std::time::Duration,
) {
    use beemu_host_ui::{Display, InputEvent};

    let mut display = match Display::new() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("beemu: no window ({e}); running without a display");
            return;
        }
    };

    // A device of its own to hold the CRTC state the renderer wants, filled
    // from the published atomics rather than shared with the machine.
    let mut vga = beemu_gpu::VgaText::new();

    while !screen.quit.load(Ordering::Relaxed) {
        let frame_start = std::time::Instant::now();

        for ev in display.poll_events() {
            match ev {
                InputEvent::Quit => {
                    screen.quit.store(true, Ordering::Relaxed);
                    return;
                }
                InputEvent::KeyDown(sc) | InputEvent::KeyUp(sc) => {
                    // The machine's keyboard controller belongs to the other
                    // thread; hand the code over rather than reaching for it.
                    if keys.send(sc).is_err() {
                        return; // the machine has stopped
                    }
                }
            }
        }

        // Which of the two the adapter is doing is the guest's choice, and it
        // can change between any two frames — a bootloader draws text, the
        // kernel switches to a framebuffer, and a desktop never goes back.
        match screen.mode.get() {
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

        if let Some(rest) = frame_interval.checked_sub(frame_start.elapsed()) {
            std::thread::sleep(rest);
        }
    }
}

/// Drain keystrokes the window has sent, on the side that owns the keyboard.
pub fn deliver_keys(rx: &Receiver<u8>, kbc: &std::rc::Rc<std::cell::RefCell<beemu_devices::kbc::Kbc8042>>) {
    while let Ok(sc) = rx.try_recv() {
        kbc.borrow_mut().push_scancode(sc);
    }
}

/// Rows and columns, re-exported so the machine side can size things without
/// depending on the gpu crate directly.
pub const ROWS: usize = VGA_TEXT_ROWS;
pub const COLS: usize = VGA_TEXT_COLS;
