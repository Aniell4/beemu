//! The graphics output protocol, on the machine's display adapter.
//!
//! This is the adapter's own firmware driver, the part a card's option ROM
//! would carry: it knows the card's mode registers, behind the I/O BAR the
//! card's configuration space names, and its framebuffer, behind the memory
//! BAR. A loader asks for a mode and draws into memory; the operating system
//! inherits the mode and the framebuffer as they were left.

use crate::arch::{inw, outw};
use crate::efi::*;
use crate::global::Global;
use crate::pci::Function;
use alloc::boxed::Box;

use beemu_uefi::display::{starting_mode, MODES};

/// The monitor's preferred mode, offered after the list when the list does
/// not already have it.
static NATIVE: Global<Option<(u32, u32)>> = Global::new(None);

fn mode_count() -> u32 {
    MODES.len() as u32 + u32::from((*NATIVE.get()).is_some())
}

fn mode_size(n: u32) -> Option<(u32, u32)> {
    match MODES.get(n as usize) {
        Some(&m) => Some(m),
        None if n as usize == MODES.len() => *NATIVE.get(),
        None => None,
    }
}

const DISPI_VIDEO_MEMORY_64K: u16 = 0x0A;
const DISPI_GETCAPS: u16 = 0x02;

const DISPI_XRES: u16 = 1;
const DISPI_YRES: u16 = 2;
const DISPI_BPP: u16 = 3;
const DISPI_ENABLE: u16 = 4;
const DISPI_VIRT_WIDTH: u16 = 6;
const DISPI_ENABLED: u16 = 0x01;
const DISPI_LFB_ENABLED: u16 = 0x40;

#[repr(C)]
pub struct Gop {
    pub proto: GraphicsOutput,
    mode: GraphicsOutputMode,
    info: GraphicsModeInfo,
    io: u16,
}

pub static GOP: Global<Option<*mut Gop>> = Global::new(None);

/// The display, if there is one: (base, width, height, pixels per line).
pub fn screen() -> Option<(*mut u32, u32, u32, u32)> {
    let g = (*GOP.get())?;
    // SAFETY: made by `init`, never freed.
    let g = unsafe { &*g };
    Some((
        g.mode.frame_buffer_base as *mut u32,
        g.info.horizontal_resolution,
        g.info.vertical_resolution,
        g.info.pixels_per_scan_line,
    ))
}

fn reg(io: u16, index: u16, v: u16) {
    outw(io, index);
    outw(io + 2, v);
}

fn reg_read(io: u16, index: u16) -> u16 {
    outw(io, index);
    inw(io + 2)
}

fn info_for(n: u32) -> GraphicsModeInfo {
    let (w, h) = mode_size(n).unwrap_or(MODES[0]);
    GraphicsModeInfo {
        version: 0,
        horizontal_resolution: w,
        vertical_resolution: h,
        pixel_format: PIXEL_BGRX,
        pixel_information: PixelBitmask::default(),
        pixels_per_scan_line: w,
    }
}

/// Find the display and make it the console's screen, in the monitor's
/// preferred mode (`preferred`) where the adapter can show it.
pub fn init(f: &Function, preferred: Option<(u32, u32)>) -> Option<*mut Gop> {
    f.enable();
    let fb = f.bar(0);
    // The register block is the I/O BAR, wherever it is.
    let io = (0..6)
        .map(|i| f.read(0x10 + i * 4))
        .find(|b| b & 1 != 0)
        .map(|b| (b & 0xFFFC) as u16)?;
    if fb == 0 {
        return None;
    }
    // What the adapter can drive, as it says itself.
    reg(io, DISPI_ENABLE, DISPI_GETCAPS);
    let max = (u32::from(reg_read(io, DISPI_XRES)), u32::from(reg_read(io, DISPI_YRES)));
    reg(io, DISPI_ENABLE, 0);
    let vram = u64::from(reg_read(io, DISPI_VIDEO_MEMORY_64K)) * 64 * 1024;
    let (start, native) = starting_mode(preferred, max, vram);
    *NATIVE.get() = native;
    let g = Box::into_raw(Box::new(Gop {
        proto: GraphicsOutput {
            query_mode,
            set_mode,
            blt,
            mode: core::ptr::null_mut(),
        },
        mode: GraphicsOutputMode {
            max_mode: mode_count(),
            mode: 0,
            info: core::ptr::null_mut(),
            size_of_info: core::mem::size_of::<GraphicsModeInfo>(),
            frame_buffer_base: fb,
            frame_buffer_size: 0,
        },
        info: info_for(0),
        io,
    }));
    // SAFETY: just made, and never freed.
    unsafe {
        (*g).proto.mode = &mut (*g).mode;
        (*g).mode.info = &mut (*g).info;
        if set_mode(g.cast(), start) != SUCCESS {
            return None;
        }
    }
    *GOP.get() = Some(g);
    let (w, h) = mode_size(start).unwrap_or_default();
    log!("display: framebuffer {fb:#x}, registers {io:#x}, {w}x{h} (monitor prefers {preferred:?})");
    Some(g)
}

unsafe extern "efiapi" fn query_mode(
    this: *mut GraphicsOutput,
    n: u32,
    size: *mut usize,
    out: *mut *mut GraphicsModeInfo,
) -> Status {
    if this.is_null() || size.is_null() || out.is_null() || n >= mode_count() {
        return INVALID_PARAMETER;
    }
    let info = Box::into_raw(Box::new(info_for(n)));
    // The caller frees it with FreePool, so it has to come from the pool —
    // which the heap is.
    *out = info;
    *size = core::mem::size_of::<GraphicsModeInfo>();
    SUCCESS
}

unsafe extern "efiapi" fn set_mode(this: *mut GraphicsOutput, n: u32) -> Status {
    let Some((w, h)) = mode_size(n).filter(|_| !this.is_null()) else {
        return UNSUPPORTED;
    };
    let g = &mut *(this as *mut Gop);
    reg(g.io, DISPI_ENABLE, 0);
    reg(g.io, DISPI_XRES, w as u16);
    reg(g.io, DISPI_YRES, h as u16);
    reg(g.io, DISPI_BPP, 32);
    reg(g.io, DISPI_ENABLE, DISPI_ENABLED | DISPI_LFB_ENABLED);
    if reg_read(g.io, DISPI_ENABLE) & DISPI_ENABLED == 0 {
        return DEVICE_ERROR;
    }
    let pitch = reg_read(g.io, DISPI_VIRT_WIDTH).max(w as u16) as u32;
    g.info = info_for(n);
    g.info.pixels_per_scan_line = pitch;
    g.mode.mode = n;
    g.mode.frame_buffer_size = (pitch * h * 4) as usize;
    // A mode set clears the screen, as the specification says it does.
    core::ptr::write_bytes(g.mode.frame_buffer_base as *mut u32, 0, (pitch * h) as usize);
    crate::console::screen_changed();
    SUCCESS
}

const BLT_VIDEO_FILL: u32 = 0;
const BLT_VIDEO_TO_BUFFER: u32 = 1;
const BLT_BUFFER_TO_VIDEO: u32 = 2;
const BLT_VIDEO_TO_VIDEO: u32 = 3;

#[allow(clippy::too_many_arguments)]
unsafe extern "efiapi" fn blt(
    this: *mut GraphicsOutput,
    buf: *mut u32,
    op: u32,
    sx: usize,
    sy: usize,
    dx: usize,
    dy: usize,
    w: usize,
    h: usize,
    delta: usize,
) -> Status {
    if this.is_null() || w == 0 || h == 0 {
        return INVALID_PARAMETER;
    }
    let g = &*(this as *mut Gop);
    let fb = g.mode.frame_buffer_base as *mut u32;
    let (sw, sh) = (g.info.horizontal_resolution as usize, g.info.vertical_resolution as usize);
    let pitch = g.info.pixels_per_scan_line as usize;
    // The buffer's own row length, in pixels.
    let stride = if delta == 0 { w } else { delta / 4 };
    let fits = |x: usize, y: usize| x + w <= sw && y + h <= sh;
    match op {
        BLT_VIDEO_FILL => {
            if buf.is_null() || !fits(dx, dy) {
                return INVALID_PARAMETER;
            }
            let px = *buf;
            for row in 0..h {
                let line = fb.add((dy + row) * pitch + dx);
                for col in 0..w {
                    line.add(col).write_volatile(px);
                }
            }
        }
        BLT_VIDEO_TO_BUFFER => {
            if buf.is_null() || !fits(sx, sy) {
                return INVALID_PARAMETER;
            }
            for row in 0..h {
                core::ptr::copy_nonoverlapping(
                    fb.add((sy + row) * pitch + sx),
                    buf.add((dy + row) * stride + dx),
                    w,
                );
            }
        }
        BLT_BUFFER_TO_VIDEO => {
            if buf.is_null() || !fits(dx, dy) {
                return INVALID_PARAMETER;
            }
            for row in 0..h {
                core::ptr::copy_nonoverlapping(
                    buf.add((sy + row) * stride + sx),
                    fb.add((dy + row) * pitch + dx),
                    w,
                );
            }
        }
        BLT_VIDEO_TO_VIDEO => {
            if !fits(sx, sy) || !fits(dx, dy) {
                return INVALID_PARAMETER;
            }
            // Rows in the order that does not overwrite what is still to be
            // read.
            let rows: &mut dyn Iterator<Item = usize> = if dy > sy {
                &mut (0..h).rev()
            } else {
                &mut (0..h)
            };
            for row in rows {
                core::ptr::copy(
                    fb.add((sy + row) * pitch + sx),
                    fb.add((dy + row) * pitch + dx),
                    w,
                );
            }
        }
        _ => return INVALID_PARAMETER,
    }
    SUCCESS
}
