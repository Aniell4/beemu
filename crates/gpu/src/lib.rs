//! GPU device and the [`GpuBackend`] seam.
//!
//! Phase 0 implements VGA text mode (80x25, 16 colors) via [`VgaText`]. This is
//! the start of the GPU seam: a framebuffer-only backend now, a Vulkan
//! translation backend in Phase 7, both behind the same guest-facing command
//! surface. `VgaText` implements [`beemu_mem::Mmio`] (so the CPU writes the
//! text buffer through the bus) and [`beemu_devices::Device`] (lifecycle).
//!
//! Phase 1 adds cursor tracking and a teletype method for BIOS INT 10h.
//!
//! [`vbe`] adds the graphics half: a VESA-capable adapter with a linear
//! framebuffer, which is what carries a desktop.

/// The VESA-capable display adapter, and the registers behind it.
pub mod vbe;

use std::cell::RefCell;
use std::rc::Rc;

use beemu_devices::Device;
use std::sync::atomic::{AtomicU32, Ordering};

/// Where a display controller's CRTC state is published for a renderer that
/// runs on another thread: the start of the visible window, and the cursor.
///
/// Two integers, written the moment the guest changes them and read whenever
/// a frame is drawn. Small enough that neither side ever waits.
#[derive(Default)]
pub struct CrtcShare {
    /// Display start address, in cells.
    start: AtomicU32,
    /// Cursor as `(row << 16) | col`, or `u32::MAX` when it is off screen.
    cursor: AtomicU32,
}

impl CrtcShare {
    pub fn store(&self, start: usize, cursor: Option<(usize, usize)>) {
        self.start.store(start as u32, Ordering::Relaxed);
        self.cursor.store(
            match cursor {
                Some((r, c)) => ((r as u32) << 16) | c as u32,
                None => u32::MAX,
            },
            Ordering::Relaxed,
        );
    }

    pub fn display_start(&self) -> usize {
        self.start.load(Ordering::Relaxed) as usize
    }

    pub fn cursor(&self) -> Option<(usize, usize)> {
        match self.cursor.load(Ordering::Relaxed) {
            u32::MAX => None,
            v => Some(((v >> 16) as usize, (v & 0xFFFF) as usize)),
        }
    }
}
use beemu_mem::{Mmio, Pio};

/// VGA text geometry (the visible window).
pub const VGA_TEXT_COLS: usize = 80;
pub const VGA_TEXT_ROWS: usize = 25;
/// Physical address of the VGA text buffer.
pub const VGA_TEXT_BASE: u64 = 0xB8000;
/// Length of the mapped VGA text memory in bytes. The full 32 KiB text window
/// (0xB8000-0xBFFFF) is backed, not just one 80x25 screen, so `vgacon`'s
/// panning scroll and off-screen writes land in real memory instead of being
/// dropped — otherwise scrolled output disappears.
pub const VGA_TEXT_LEN: u64 = 0x8000;
/// Number of character cells the text memory holds (a power of two, so address
/// wrap is a mask).
const VGA_TEXT_CELLS: usize = (VGA_TEXT_LEN as usize) / 2;
/// I/O base of the colour CRTC register pair (index at 0x3D4, data at 0x3D5).
pub const VGA_CRTC_BASE: u16 = 0x3D4;

/// VGA text-mode device: 80x25 visible cells over a 32 KiB text window, each
/// cell one character byte plus one attribute byte (bg high nibble, fg low
/// nibble). Tracks the CRTC display-start and cursor-location registers so the
/// hardware cursor and `vgacon`'s scrolling render correctly, plus the BIOS
/// teletype cursor for INT 10h.
pub struct VgaText {
    /// Where CRTC changes are published for a renderer on another thread.
    share: Option<std::sync::Arc<CrtcShare>>,
    buf: Box<[u8; VGA_TEXT_LEN as usize]>,
    /// CRTC index register (port 0x3D4): selects which register 0x3D5 accesses.
    crtc_index: u8,
    /// Display start address in cells (CRTC 0x0C/0x0D) — the top-left visible
    /// cell. `vgacon` advances this to scroll by panning.
    start_addr: usize,
    /// Hardware cursor address in cells (CRTC 0x0E/0x0F).
    cursor_addr: usize,
    /// Cursor row (0-based), for BIOS teletype.
    pub cursor_row: usize,
    /// Cursor column (0-based), for BIOS teletype.
    pub cursor_col: usize,
    /// Current attribute byte for teletype output.
    pub attr: u8,
}

impl VgaText {
    pub fn new() -> Self {
        Self {
            share: None,
            buf: Box::new([0; VGA_TEXT_LEN as usize]),
            crtc_index: 0,
            start_addr: 0,
            cursor_addr: 0,
            cursor_row: 0,
            cursor_col: 0,
            attr: 0x07, // light gray on black
        }
    }

    /// A shared (reference-counted, interior-mutable) handle, for registering
    /// with the bus and handing to the display simultaneously.
    pub fn shared() -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(Self::new()))
    }

    /// Snapshot of the raw text buffer (char/attr pairs), for the display.
    pub fn buffer(&self) -> &[u8] {
        &self.buf[..]
    }

    /// Publish this device's CRTC state here whenever it changes.
    ///
    /// A renderer on another thread cannot hold the device, and polling it
    /// from the machine's loop makes the cursor move at whatever rate the
    /// guest happens to return control — about ten times a second when it is
    /// idle at a prompt, which is visible as the cursor trailing behind the
    /// character just typed. The pixels do not lag, because they are memory
    /// the renderer reads directly; this gives the cursor the same immediacy.
    pub fn publish_to(&mut self, share: std::sync::Arc<CrtcShare>) {
        share.store(self.start_addr, self.cursor_pos());
        self.share = Some(share);
    }

    fn publish(&self) {
        if let Some(s) = &self.share {
            s.store(self.start_addr, self.cursor_pos());
        }
    }

    /// Set where the visible window starts, for a renderer that was given the
    /// CRTC state rather than the device.
    pub fn set_display_start(&mut self, start: usize) {
        self.start_addr = start;
    }

    /// Where the visible window starts, in cells.
    pub fn display_start(&self) -> usize {
        self.start_addr
    }

    /// Character and attribute of a visible cell, read out of the guest's own
    /// video memory.
    ///
    /// The pixels are not this device's to hold. Video memory is memory: on
    /// real hardware the processor writes the framebuffer at full speed, and
    /// only the CRTC registers are I/O. Keeping a second copy here and
    /// syncing it would be duplicate state — and the sync is what fails to
    /// scale, because a linear framebuffer is megabytes and a text buffer is
    /// four kilobytes only by accident of the mode.
    ///
    /// So the device keeps what is genuinely device state — where the display
    /// starts, where the cursor is, which mode is set — and the caller passes
    /// the memory. Dirty-page tracking, when a graphics mode needs it, then
    /// changes only which parts of that memory are re-read, not who owns it.
    pub fn visible_cell_in(&self, mem: &[u8], row: usize, col: usize) -> (u8, u8) {
        let idx = (self.start_addr + row * VGA_TEXT_COLS + col) & (VGA_TEXT_CELLS - 1);
        let at = idx * 2;
        if at + 1 < mem.len() {
            (mem[at], mem[at + 1])
        } else {
            (b' ', 0x07)
        }
    }

    /// Character + attribute of the visible cell at (row, col), honoring the
    /// CRTC display-start address and wrapping within the text window.
    pub fn visible_cell(&self, row: usize, col: usize) -> (u8, u8) {
        let idx = (self.start_addr + row * VGA_TEXT_COLS + col) & (VGA_TEXT_CELLS - 1);
        (self.buf[idx * 2], self.buf[idx * 2 + 1])
    }

    /// Hardware cursor position within the visible window, if on-screen.
    pub fn cursor_pos(&self) -> Option<(usize, usize)> {
        let rel = self.cursor_addr.wrapping_sub(self.start_addr) & (VGA_TEXT_CELLS - 1);
        (rel < VGA_TEXT_COLS * VGA_TEXT_ROWS).then_some((rel / VGA_TEXT_COLS, rel % VGA_TEXT_COLS))
    }

    /// Apply a write to the currently-selected CRTC data register (port 0x3D5).
    fn write_crtc(&mut self, v: u8) {
        match self.crtc_index {
            0x0C => self.start_addr = (self.start_addr & 0x00FF) | ((v as usize) << 8),
            0x0D => self.start_addr = (self.start_addr & 0xFF00) | v as usize,
            0x0E => self.cursor_addr = (self.cursor_addr & 0x00FF) | ((v as usize) << 8),
            0x0F => self.cursor_addr = (self.cursor_addr & 0xFF00) | v as usize,
            _ => {} // other CRTC registers (mode, timing) have no visible effect here
        }
        // The moment it changes, not the next time the machine's loop looks.
        self.publish();
    }

    /// Write a character at a specific cell.
    pub fn put_char(&mut self, row: usize, col: usize, ch: u8, attr: u8) {
        if row < VGA_TEXT_ROWS && col < VGA_TEXT_COLS {
            let i = (row * VGA_TEXT_COLS + col) * 2;
            self.buf[i] = ch;
            self.buf[i + 1] = attr;
        }
    }

    /// BIOS INT 10h AH=0x0E: teletype output. Print `ch` at the cursor, advance
    /// the cursor, and scroll up if the cursor overflows the last row. Handles
    /// `\r` (0x0D, carriage return), `\n` (0x0A, line feed), and `\b` (0x08,
    /// backspace) as control characters.
    pub fn teletype(&mut self, ch: u8) {
        match ch {
            0x0D => {
                // Carriage return
                self.cursor_col = 0;
            }
            0x0A => {
                // Line feed
                self.cursor_row += 1;
                if self.cursor_row >= VGA_TEXT_ROWS {
                    self.scroll_up();
                    self.cursor_row = VGA_TEXT_ROWS - 1;
                }
            }
            0x08 => {
                // Backspace
                if self.cursor_col > 0 {
                    self.cursor_col -= 1;
                } else if self.cursor_row > 0 {
                    self.cursor_row -= 1;
                    self.cursor_col = VGA_TEXT_COLS - 1;
                }
                let i = (self.cursor_row * VGA_TEXT_COLS + self.cursor_col) * 2;
                self.buf[i] = b' ';
                self.buf[i + 1] = self.attr;
            }
            _ => {
                self.put_char(self.cursor_row, self.cursor_col, ch, self.attr);
                self.cursor_col += 1;
                if self.cursor_col >= VGA_TEXT_COLS {
                    self.cursor_col = 0;
                    self.cursor_row += 1;
                    if self.cursor_row >= VGA_TEXT_ROWS {
                        self.scroll_up();
                        self.cursor_row = VGA_TEXT_ROWS - 1;
                    }
                }
            }
        }
        // Keep the hardware cursor in step so the display shows it in the right
        // place during BIOS-era output (start address is 0 then).
        self.cursor_addr = self.cursor_row * VGA_TEXT_COLS + self.cursor_col;
    }

    /// Scroll the screen up by one row. The top row is lost; the bottom row is
    /// cleared.
    fn scroll_up(&mut self) {
        let row_bytes = VGA_TEXT_COLS * 2;
        // Copy rows 1..ROWS to rows 0..(ROWS-1), shifting everything up one row.
        self.buf.copy_within(row_bytes..VGA_TEXT_ROWS * row_bytes, 0);
        // Clear the last row.
        let last = (VGA_TEXT_ROWS - 1) * row_bytes;
        for col in 0..VGA_TEXT_COLS {
            self.buf[last + col * 2] = b' ';
            self.buf[last + col * 2 + 1] = self.attr;
        }
    }

    /// Clear the screen and reset the cursor to (0, 0).
    pub fn clear(&mut self) {
        for col in 0..VGA_TEXT_COLS {
            for row in 0..VGA_TEXT_ROWS {
                let i = (row * VGA_TEXT_COLS + col) * 2;
                self.buf[i] = b' ';
                self.buf[i + 1] = self.attr;
            }
        }
        self.cursor_row = 0;
        self.cursor_col = 0;
    }
}

impl Default for VgaText {
    fn default() -> Self {
        Self::new()
    }
}

impl Mmio for VgaText {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        let o = offset as usize;
        let mut v: u64 = 0;
        for i in 0..(len as usize) {
            if o + i < self.buf.len() {
                v |= (self.buf[o + i] as u64) << (8 * i);
            }
        }
        v
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        let o = offset as usize;
        for i in 0..(len as usize) {
            if o + i < self.buf.len() {
                self.buf[o + i] = (val >> (8 * i)) as u8;
            }
        }
    }
}

/// CRTC register access at ports 0x3D4 (index) / 0x3D5 (data). `vgacon` uses
/// these to move the hardware cursor and to pan the display when scrolling; a
/// 16-bit write to 0x3D4 carries index in the low byte and data in the high
/// byte (the `outw` form the kernel uses). Registered relative to
/// [`VGA_CRTC_BASE`], so port 0 is 0x3D4 and port 1 is 0x3D5.
impl Pio for VgaText {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            0 => self.crtc_index as u64,
            1 => match self.crtc_index {
                0x0C => ((self.start_addr >> 8) & 0xFF) as u64,
                0x0D => (self.start_addr & 0xFF) as u64,
                0x0E => ((self.cursor_addr >> 8) & 0xFF) as u64,
                0x0F => (self.cursor_addr & 0xFF) as u64,
                _ => 0,
            },
            _ => 0xFF,
        }
    }

    fn pio_write(&mut self, port: u16, len: u8, val: u64) {
        match port {
            0 if len >= 2 => {
                // outw index+data to 0x3D4.
                self.crtc_index = val as u8;
                self.write_crtc((val >> 8) as u8);
            }
            0 => self.crtc_index = val as u8,
            1 => self.write_crtc(val as u8),
            _ => {}
        }
    }
}

impl Device for VgaText {
    fn name(&self) -> &str {
        "VGA text"
    }
    fn reset(&mut self) {
        self.buf.fill(0);
        self.crtc_index = 0;
        self.start_addr = 0;
        self.cursor_addr = 0;
        self.cursor_row = 0;
        self.cursor_col = 0;
        self.attr = 0x07;
    }
}

/// The GPU backend seam. The framebuffer-only Phase 0 path renders directly
/// from `VgaText`; a future Vulkan translation backend (Phase 7) implements
/// this trait to consume the guest's command stream and produce a framebuffer.
pub trait GpuBackend {
    /// Flush pending rendering and present. Phase 7 will translate guest GPU
    /// commands here; Phase 0 just blits the text buffer.
    fn flush(&mut self);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teletype_prints_and_advances() {
        let mut vga = VgaText::new();
        vga.teletype(b'H');
        vga.teletype(b'I');
        assert_eq!(vga.buf[0], b'H');
        assert_eq!(vga.buf[2], b'I');
        assert_eq!(vga.cursor_col, 2);
        assert_eq!(vga.cursor_row, 0);
    }

    #[test]
    fn teletype_wraps_at_end_of_row() {
        let mut vga = VgaText::new();
        vga.cursor_col = VGA_TEXT_COLS - 1;
        vga.teletype(b'X');
        assert_eq!(vga.cursor_col, 0);
        assert_eq!(vga.cursor_row, 1);
    }

    #[test]
    fn teletype_newline_scrolls() {
        let mut vga = VgaText::new();
        vga.cursor_row = VGA_TEXT_ROWS - 1;
        vga.teletype(b'A');
        vga.teletype(0x0A); // newline
        assert_eq!(vga.cursor_row, VGA_TEXT_ROWS - 1);
        // The 'A' should have scrolled to the second-to-last row.
        let row = VGA_TEXT_ROWS - 2;
        assert_eq!(vga.buf[(row * VGA_TEXT_COLS) * 2], b'A');
    }

    #[test]
    fn teletype_carriage_return() {
        let mut vga = VgaText::new();
        vga.teletype(b'A');
        vga.teletype(b'B');
        vga.teletype(0x0D); // CR
        assert_eq!(vga.cursor_col, 0);
        assert_eq!(vga.cursor_row, 0);
    }

    #[test]
    fn teletype_backspace() {
        let mut vga = VgaText::new();
        vga.teletype(b'A');
        vga.teletype(0x08); // backspace
        assert_eq!(vga.cursor_col, 0);
        // The cell should be cleared
        assert_eq!(vga.buf[0], b' ');
    }

    #[test]
    fn clear_resets_screen() {
        let mut vga = VgaText::new();
        vga.teletype(b'X');
        vga.clear();
        assert_eq!(vga.cursor_row, 0);
        assert_eq!(vga.cursor_col, 0);
        assert_eq!(vga.buf[0], b' ');
    }

    #[test]
    fn crtc_start_address_pans_the_visible_window() {
        let mut vga = VgaText::new();
        vga.mmio_write(0, 1, b'A' as u64); // cell 0
        vga.mmio_write(80 * 2, 1, b'B' as u64); // cell 80
        assert_eq!(vga.visible_cell(0, 0).0, b'A');
        // Pan the display start to cell 80 via CRTC 0x0C (high) / 0x0D (low).
        vga.pio_write(0, 1, 0x0C);
        vga.pio_write(1, 1, 0);
        vga.pio_write(0, 1, 0x0D);
        vga.pio_write(1, 1, 80);
        assert_eq!(vga.visible_cell(0, 0).0, b'B', "start address should pan the view");
    }

    #[test]
    fn crtc_cursor_registers_position_the_cursor() {
        let mut vga = VgaText::new();
        let cell = 2 * VGA_TEXT_COLS + 5; // row 2, col 5
        vga.pio_write(0, 1, 0x0E);
        vga.pio_write(1, 1, (cell >> 8) as u64);
        vga.pio_write(0, 1, 0x0F);
        vga.pio_write(1, 1, (cell & 0xFF) as u64);
        assert_eq!(vga.cursor_pos(), Some((2, 5)));
    }

    #[test]
    fn crtc_outw_carries_index_and_data() {
        let mut vga = VgaText::new();
        // outw to 0x3D4: index 0x0F in the low byte, data 42 in the high byte.
        vga.pio_write(0, 2, 0x0F | (42 << 8));
        assert_eq!(vga.cursor_pos(), Some((0, 42)));
    }
}
