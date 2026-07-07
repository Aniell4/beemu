//! GPU device and the [`GpuBackend`] seam.
//!
//! Phase 0 implements VGA text mode (80x25, 16 colors) via [`VgaText`]. This is
//! the start of the GPU seam: a framebuffer-only backend now, a Vulkan
//! translation backend in Phase 7, both behind the same guest-facing command
//! surface. `VgaText` implements [`beemu_mem::Mmio`] (so the CPU writes the
//! text buffer through the bus) and [`beemu_devices::Device`] (lifecycle).
//!
//! Phase 1 adds cursor tracking and a teletype method for BIOS INT 10h.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_devices::Device;
use beemu_mem::Mmio;

/// VGA text geometry.
pub const VGA_TEXT_COLS: usize = 80;
pub const VGA_TEXT_ROWS: usize = 25;
/// Physical address of the VGA text buffer.
pub const VGA_TEXT_BASE: u64 = 0xB8000;
/// Length of the VGA text buffer in bytes (char + attribute per cell).
pub const VGA_TEXT_LEN: u64 = (VGA_TEXT_COLS * VGA_TEXT_ROWS * 2) as u64;

/// VGA text-mode device: 80x25 cells, each one character byte plus one
/// attribute byte (bg high nibble, fg low nibble). Owns the cursor position
/// for BIOS teletype services.
pub struct VgaText {
    buf: [u8; VGA_TEXT_COLS * VGA_TEXT_ROWS * 2],
    /// Cursor row (0-based).
    pub cursor_row: usize,
    /// Cursor column (0-based).
    pub cursor_col: usize,
    /// Current attribute byte for teletype output.
    pub attr: u8,
}

impl VgaText {
    pub fn new() -> Self {
        Self {
            buf: [0; VGA_TEXT_COLS * VGA_TEXT_ROWS * 2],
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
        &self.buf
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

impl Device for VgaText {
    fn name(&self) -> &str {
        "VGA text"
    }
    fn reset(&mut self) {
        self.buf.fill(0);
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
}
