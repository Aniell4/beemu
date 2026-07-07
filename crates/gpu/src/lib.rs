//! GPU device and the [`GpuBackend`] seam.
//!
//! Phase 0 implements VGA text mode (80x25, 16 colors) via [`VgaText`]. This is
//! the start of the GPU seam: a framebuffer-only backend now, a Vulkan
//! translation backend in Phase 7, both behind the same guest-facing command
//! surface. `VgaText` implements [`beemu_mem::Mmio`] (so the CPU writes the
//! text buffer through the bus) and [`beemu_devices::Device`] (lifecycle).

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
/// attribute byte (bg high nibble, fg low nibble).
pub struct VgaText {
    buf: [u8; VGA_TEXT_COLS * VGA_TEXT_ROWS * 2],
}

impl VgaText {
    pub fn new() -> Self {
        Self {
            buf: [0; VGA_TEXT_COLS * VGA_TEXT_ROWS * 2],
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
