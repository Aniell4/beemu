//! The text console: characters drawn onto the display with the glyphs in
//! flash, and copied to the serial port when the firmware is being debugged.

use crate::efi::*;
use crate::global::Global;
use beemu_uefi::layout::{FLASH_BASE, FONT_OFFSET};

const GLYPH_W: u32 = 8;
const GLYPH_H: u32 = 16;

struct Console {
    cols: u32,
    rows: u32,
    /// Where the text area starts on the screen, in pixels: a mode smaller
    /// than the screen is drawn in the middle of it.
    left: u32,
    top: u32,
    mode: TextOutputMode,
    /// Whether the cursor is drawn on the screen right now.
    cursor_shown: bool,
}

static CON: Global<Console> = Global::new(Console {
    cols: 80,
    rows: 25,
    left: 0,
    top: 0,
    mode: TextOutputMode {
        max_mode: 3,
        mode: 0,
        attribute: 0x07,
        cursor_column: 0,
        cursor_row: 0,
        cursor_visible: 1,
    },
    cursor_shown: false,
});

pub static OUT: Global<SimpleTextOutput> = Global::new(SimpleTextOutput {
    reset,
    output_string,
    test_string,
    query_mode,
    set_mode,
    set_attribute,
    clear_screen,
    set_cursor_position,
    enable_cursor,
    mode: core::ptr::null_mut(),
});

const PALETTE: [u32; 16] = [
    0x000000, 0x0000AA, 0x00AA00, 0x00AAAA, 0xAA0000, 0xAA00AA, 0xAA5500, 0xAAAAAA, 0x555555,
    0x5555FF, 0x55FF55, 0x55FFFF, 0xFF5555, 0xFF55FF, 0xFFFF55, 0xFFFFFF,
];

/// The text modes: 80x25, 80x50 where it fits, and the whole screen.
fn mode_size(n: usize) -> Option<(u32, u32)> {
    let (_, w, h, _) = crate::gop::screen().unwrap_or((core::ptr::null_mut(), 640, 480, 640));
    let (cw, ch) = (w / GLYPH_W, h / GLYPH_H);
    match n {
        0 => Some((80, 25)),
        1 if ch >= 50 && cw >= 80 => Some((80, 50)),
        2 if (cw, ch) != (80, 25) => Some((cw, ch)),
        _ => None,
    }
}

pub fn init() {
    let c = CON.get();
    OUT.get().mode = &mut c.mode;
    // The whole screen, as the boards this machine is modelled on start.
    // SAFETY: the protocol is ours.
    unsafe {
        if set_mode(OUT.ptr(), 2) != SUCCESS {
            set_mode(OUT.ptr(), 0);
        }
    }
}

/// The display changed mode underneath the console: start again on it.
pub fn screen_changed() {
    let c = CON.get();
    let n = c.mode.mode as usize;
    if let Some((cols, rows)) = mode_size(n).or_else(|| mode_size(0)) {
        place(c, cols, rows);
    }
}

fn place(c: &mut Console, cols: u32, rows: u32) {
    let (_, w, h, _) = crate::gop::screen().unwrap_or((core::ptr::null_mut(), 640, 480, 640));
    c.cols = cols;
    c.rows = rows;
    c.left = (w.saturating_sub(cols * GLYPH_W)) / 2;
    c.top = (h.saturating_sub(rows * GLYPH_H)) / 2;
    c.mode.cursor_column = 0;
    c.mode.cursor_row = 0;
    c.cursor_shown = false;
}

fn font() -> &'static [u8] {
    // SAFETY: the glyphs are in flash, mapped for as long as boot services
    // last, and nothing writes them.
    unsafe { core::slice::from_raw_parts((FLASH_BASE + FONT_OFFSET) as *const u8, 256 * 16) }
}

/// The glyph a character is drawn with. Line-drawing characters, which
/// setup screens are made of, become their ASCII shapes.
fn glyph_for(ch: u16) -> u8 {
    match ch {
        0x20..=0x7E => ch as u8,
        0x2500 | 0x2550 => b'-',
        0x2502 | 0x2551 => b'|',
        0x250C..=0x254B | 0x2552..=0x256C => b'+',
        0x2580..=0x2593 | 0x25A0 => b'#',
        0x2191 | 0x25B2 => b'^',
        0x2193 | 0x25BC => b'v',
        0x2190 | 0x25C4 => b'<',
        0x2192 | 0x25BA => b'>',
        0xA0..=0xFF => ch as u8,
        _ => b'?',
    }
}

fn colours(attr: i32) -> (u32, u32) {
    (PALETTE[(attr & 0x0F) as usize], PALETTE[((attr >> 4) & 0x07) as usize])
}

fn draw_cell(c: &Console, col: u32, row: u32, ch: u8, fg: u32, bg: u32) {
    let Some((fb, w, h, pitch)) = crate::gop::screen() else {
        return;
    };
    let x0 = c.left + col * GLYPH_W;
    let y0 = c.top + row * GLYPH_H;
    if x0 + GLYPH_W > w || y0 + GLYPH_H > h {
        return;
    }
    let glyph = &font()[ch as usize * 16..ch as usize * 16 + 16];
    for (dy, bits) in glyph.iter().enumerate() {
        // SAFETY: inside the framebuffer, checked above.
        let line = unsafe { fb.add(((y0 + dy as u32) * pitch + x0) as usize) };
        for dx in 0..GLYPH_W {
            let on = bits & (0x80 >> dx) != 0;
            // SAFETY: as above.
            unsafe { line.add(dx as usize).write_volatile(if on { fg } else { bg }) };
        }
    }
}

/// Draw or take away the cursor: an underline in the cell it is in.
fn cursor(c: &mut Console, show: bool) {
    if c.cursor_shown == show || c.mode.cursor_visible == 0 && show {
        return;
    }
    c.cursor_shown = show;
    let Some((fb, w, h, pitch)) = crate::gop::screen() else {
        return;
    };
    let x0 = c.left + c.mode.cursor_column as u32 * GLYPH_W;
    let y0 = c.top + c.mode.cursor_row as u32 * GLYPH_H + GLYPH_H - 2;
    if x0 + GLYPH_W > w || y0 + 2 > h {
        return;
    }
    let (fg, _) = colours(c.mode.attribute);
    for dy in 0..2 {
        for dx in 0..GLYPH_W {
            // SAFETY: inside the framebuffer, checked above.
            unsafe {
                let p = fb.add(((y0 + dy) * pitch + x0 + dx) as usize);
                p.write_volatile(p.read_volatile() ^ (fg | 0x00FF_FFFF) & 0x00FF_FFFF);
            }
        }
    }
}

fn scroll(c: &Console) {
    let Some((fb, _, _, pitch)) = crate::gop::screen() else {
        return;
    };
    let (_, bg) = colours(c.mode.attribute);
    let line = (GLYPH_H * pitch) as usize;
    for row in 0..c.rows - 1 {
        for y in 0..GLYPH_H {
            let to = ((c.top + row * GLYPH_H + y) * pitch + c.left) as usize;
            // SAFETY: rows of the text area, inside the framebuffer.
            unsafe {
                core::ptr::copy(fb.add(to + line), fb.add(to), (c.cols * GLYPH_W) as usize);
            }
        }
    }
    for y in 0..GLYPH_H {
        let at = ((c.top + (c.rows - 1) * GLYPH_H + y) * pitch + c.left) as usize;
        for x in 0..(c.cols * GLYPH_W) as usize {
            // SAFETY: the last row of the text area.
            unsafe { fb.add(at + x).write_volatile(bg) };
        }
    }
}

fn newline(c: &mut Console) {
    if c.mode.cursor_row as u32 + 1 >= c.rows {
        scroll(c);
    } else {
        c.mode.cursor_row += 1;
    }
}

pub fn put_char(ch: u16) {
    let c = CON.get();
    if crate::serial::enabled() {
        let b = match ch {
            0x0A | 0x0D | 0x08 => ch as u8,
            _ => glyph_for(ch),
        };
        crate::serial::force(format_args!("{}", b as char));
    }
    match ch {
        0x0D => c.mode.cursor_column = 0,
        0x0A => newline(c),
        0x08 => {
            if c.mode.cursor_column > 0 {
                c.mode.cursor_column -= 1;
            }
        }
        _ => {
            if c.mode.cursor_column as u32 >= c.cols {
                c.mode.cursor_column = 0;
                newline(c);
            }
            let (fg, bg) = colours(c.mode.attribute);
            draw_cell(
                c,
                c.mode.cursor_column as u32,
                c.mode.cursor_row as u32,
                glyph_for(ch),
                fg,
                bg,
            );
            c.mode.cursor_column += 1;
        }
    }
}

pub fn print(s: &str) {
    let c = CON.get();
    cursor(c, false);
    for ch in s.encode_utf16() {
        if ch == b'\n' as u16 {
            put_char(0x0D);
        }
        put_char(ch);
    }
    cursor(CON.get(), true);
}

unsafe extern "efiapi" fn reset(this: *mut SimpleTextOutput, _ext: Bool) -> Status {
    set_attribute(this, 0x07);
    clear_screen(this)
}

unsafe extern "efiapi" fn output_string(_this: *mut SimpleTextOutput, s: *const Char16) -> Status {
    if s.is_null() {
        return INVALID_PARAMETER;
    }
    let c = CON.get();
    cursor(c, false);
    let mut p = s;
    while *p != 0 {
        put_char(*p);
        p = p.add(1);
    }
    cursor(CON.get(), true);
    SUCCESS
}

unsafe extern "efiapi" fn test_string(_this: *mut SimpleTextOutput, _s: *const Char16) -> Status {
    SUCCESS
}

unsafe extern "efiapi" fn query_mode(
    _this: *mut SimpleTextOutput,
    n: usize,
    cols: *mut usize,
    rows: *mut usize,
) -> Status {
    if cols.is_null() || rows.is_null() {
        return INVALID_PARAMETER;
    }
    if n >= 3 {
        return UNSUPPORTED;
    }
    match mode_size(n) {
        Some((c, r)) => {
            *cols = c as usize;
            *rows = r as usize;
            SUCCESS
        }
        None => UNSUPPORTED,
    }
}

unsafe extern "efiapi" fn set_mode(this: *mut SimpleTextOutput, n: usize) -> Status {
    let Some((cols, rows)) = mode_size(n) else {
        return UNSUPPORTED;
    };
    let c = CON.get();
    c.mode.mode = n as i32;
    place(c, cols, rows);
    clear_screen(this)
}

unsafe extern "efiapi" fn set_attribute(_this: *mut SimpleTextOutput, attr: usize) -> Status {
    if attr > 0x7F {
        return UNSUPPORTED;
    }
    let c = CON.get();
    cursor(c, false);
    c.mode.attribute = attr as i32;
    cursor(c, true);
    SUCCESS
}

unsafe extern "efiapi" fn clear_screen(_this: *mut SimpleTextOutput) -> Status {
    let c = CON.get();
    if let Some((fb, w, h, pitch)) = crate::gop::screen() {
        let (_, bg) = colours(c.mode.attribute);
        let _ = (w, h);
        for y in 0..c.rows * GLYPH_H {
            let at = ((c.top + y) * pitch + c.left) as usize;
            for x in 0..(c.cols * GLYPH_W) as usize {
                fb.add(at + x).write_volatile(bg);
            }
        }
    }
    c.mode.cursor_column = 0;
    c.mode.cursor_row = 0;
    c.cursor_shown = false;
    cursor(c, true);
    SUCCESS
}

unsafe extern "efiapi" fn set_cursor_position(_this: *mut SimpleTextOutput, col: usize, row: usize) -> Status {
    let c = CON.get();
    if col >= c.cols as usize || row >= c.rows as usize {
        return UNSUPPORTED;
    }
    cursor(c, false);
    c.mode.cursor_column = col as i32;
    c.mode.cursor_row = row as i32;
    cursor(c, true);
    SUCCESS
}

unsafe extern "efiapi" fn enable_cursor(_this: *mut SimpleTextOutput, on: Bool) -> Status {
    let c = CON.get();
    if on == 0 {
        cursor(c, false);
    }
    c.mode.cursor_visible = (on != 0) as u8;
    if on != 0 {
        cursor(c, true);
    }
    SUCCESS
}
