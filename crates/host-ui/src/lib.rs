//! Host frontend: an SDL2 window rendering the VGA text buffer, with keyboard
//! input and a terminal fallback.
//!
//! Phase 1 introduces a [`Display`] struct for live (concurrent with CPU
//! execution) rendering and event polling. The run loop calls
//! [`Display::present`] periodically (~60 fps) and [`Display::poll_events`] to
//! get keyboard input.
//!
//! SDL2's Rust bindings have lifetime parameters that tie the `Font` and
//! `EventPump` to their parent contexts. Since a Display lives for the entire
//! program run, we leak the SDL and TTF contexts to obtain `'static` lifetimes,
//! avoiding complex self-referential struct gymnastics.

use beemu_gpu::{VgaText, VGA_TEXT_COLS, VGA_TEXT_ROWS};

/// The standard VGA 16-color palette (indices 0..16).
const VGA_PALETTE: [(u8, u8, u8); 16] = [
    (0x00, 0x00, 0x00), // 0  black
    (0x00, 0x00, 0xAA), // 1  blue
    (0x00, 0xAA, 0x00), // 2  green
    (0x00, 0xAA, 0xAA), // 3  cyan
    (0xAA, 0x00, 0x00), // 4  red
    (0xAA, 0x00, 0xAA), // 5  magenta
    (0xAA, 0x55, 0x00), // 6  brown
    (0xAA, 0xAA, 0xAA), // 7  light gray
    (0x55, 0x55, 0x55), // 8  dark gray
    (0x55, 0x55, 0xFF), // 9  light blue
    (0x55, 0xFF, 0x55), // 10 light green
    (0x55, 0xFF, 0xFF), // 11 light cyan
    (0xFF, 0x55, 0x55), // 12 light red
    (0xFF, 0x55, 0xFF), // 13 light magenta
    (0xFF, 0xFF, 0x55), // 14 yellow
    (0xFF, 0xFF, 0xFF), // 15 white
];

/// Cell geometry for the SDL window.
const CELL_W: u32 = 9;
const CELL_H: u32 = 16;
const SCALE: u32 = 2;

/// Input event from the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputEvent {
    /// Window close or Escape — the run loop should exit.
    Quit,
    /// XT Set 1 make scancode (key press).
    KeyDown(u8),
    /// XT Set 1 break scancode (key release).
    KeyUp(u8),
}

/// The SDL2 display. Created once; `present` renders the VGA buffer;
/// `poll_events` returns input events.
pub struct Display {
    canvas: sdl2::render::Canvas<sdl2::video::Window>,
    event_pump: sdl2::EventPump,
    /// One composed frame at the text mode's native resolution; the canvas
    /// scales it up to the window in a single blit.
    frame_tex: sdl2::render::Texture<'static>,
    /// Pixels for the frame being composed, RGB24.
    frame: Vec<u8>,
    /// Coverage for each of the 256 code points, `CELL_W * CELL_H` bytes each,
    /// rasterised once at start-up. Rasterising a glyph and creating a GPU
    /// texture for every cell of every frame cost 32 ms a frame — more than
    /// half of all wall-clock time, which the guest was then charged for.
    glyphs: Vec<u8>,
    /// The cells last presented, so an unchanged screen costs nothing. A text
    /// console changes on the order of once a second, not sixty times.
    last_cells: Vec<(u8, u8)>,
    last_cursor: Option<(usize, usize)>,
    /// Set until the first frame has been drawn.
    first: bool,
}

/// Width of the composed frame in pixels.
const FRAME_W: usize = VGA_TEXT_COLS * CELL_W as usize;
/// Height of the composed frame in pixels.
const FRAME_H: usize = VGA_TEXT_ROWS * CELL_H as usize;
/// Bytes per composed pixel (RGB24).
const BPP: usize = 3;

impl Display {
    /// Create the SDL window. Returns Err if SDL or the font can't initialize.
    pub fn new() -> Result<Self, String> {
        // Leak the SDL and TTF contexts to obtain 'static lifetimes. A Display
        // lives for the entire program run, so the leaked memory is never
        // reclaimed — acceptable for a desktop VM frontend.
        let sdl = Box::leak(Box::new(sdl2::init().map_err(|e| e.to_string())?));
        let ttf = Box::leak(Box::new(
            sdl2::ttf::init().map_err(|e| e.to_string())?,
        ));

        let video = sdl.video().map_err(|e| e.to_string())?;
        let win_w = VGA_TEXT_COLS as u32 * CELL_W * SCALE;
        let win_h = VGA_TEXT_ROWS as u32 * CELL_H * SCALE;

        let window = video
            .window("beemu", win_w, win_h)
            .position_centered()
            .build()
            .map_err(|e| e.to_string())?;
        let canvas = window.into_canvas().build().map_err(|e| e.to_string())?;

        let font = load_cell_font(ttf)?;

        let event_pump = sdl.event_pump().map_err(|e| e.to_string())?;
        // Leaked for the same reason as the SDL and TTF contexts above: a
        // texture borrows its creator, and the frame texture has to outlive
        // every call to `present`.
        let texture_creator: &'static sdl2::render::TextureCreator<_> =
            Box::leak(Box::new(canvas.texture_creator()));
        let frame_tex = texture_creator
            .create_texture_streaming(
                sdl2::pixels::PixelFormatEnum::RGB24,
                FRAME_W as u32,
                FRAME_H as u32,
            )
            .map_err(|e| e.to_string())?;

        Ok(Self {
            canvas,
            event_pump,
            frame_tex,
            frame: vec![0; FRAME_W * FRAME_H * BPP],
            glyphs: rasterise_glyphs(&font),
            last_cells: vec![(0, 0); VGA_TEXT_COLS * VGA_TEXT_ROWS],
            last_cursor: None,
            first: true,
        })
    }

    /// Render the current VGA text buffer to the window. Reads the visible
    /// window through the CRTC display-start address (so scrolling shows the
    /// right lines) and draws the hardware cursor.
    ///
    /// The frame is composed in memory from pre-rasterised glyph coverage and
    /// uploaded as one texture. Nothing is allocated per cell, and a screen
    /// that has not changed is not redrawn at all.
    /// `fb` is the guest's video memory. The device supplies the CRTC state
    /// that says how to read it; it does not hold a copy of the pixels.
    pub fn present(&mut self, vga: &VgaText, fb: &[u8]) {
        let cursor = vga.cursor_pos();
        self.present_with_cursor(vga, fb, cursor)
    }

    /// As [`Self::present`], with the cursor supplied separately — for a
    /// renderer on another thread, which is given the CRTC state as values
    /// rather than holding the device that produced them.
    pub fn present_with_cursor(
        &mut self,
        vga: &VgaText,
        fb: &[u8],
        cursor: Option<(usize, usize)>,
    ) {
        let mut changed = self.first || cursor != self.last_cursor;
        for row in 0..VGA_TEXT_ROWS {
            for col in 0..VGA_TEXT_COLS {
                let cell = vga.visible_cell_in(fb, row, col);
                let slot = &mut self.last_cells[row * VGA_TEXT_COLS + col];
                if *slot != cell {
                    *slot = cell;
                    changed = true;
                }
            }
        }
        if !changed {
            return;
        }
        self.first = false;
        self.last_cursor = cursor;

        for row in 0..VGA_TEXT_ROWS {
            for col in 0..VGA_TEXT_COLS {
                let (ch, attr) = self.last_cells[row * VGA_TEXT_COLS + col];
                let fg = VGA_PALETTE[(attr & 0x0F) as usize];
                let bg = VGA_PALETTE[(attr >> 4) as usize];
                let mask = &self.glyphs[glyph_range(ch)];
                for gy in 0..CELL_H as usize {
                    let y = row * CELL_H as usize + gy;
                    let mut o = (y * FRAME_W + col * CELL_W as usize) * BPP;
                    for gx in 0..CELL_W as usize {
                        // Coverage blend, which is what the alpha-blended
                        // glyph gave before: c = bg + (fg - bg) * a.
                        let a = mask[gy * CELL_W as usize + gx] as u32;
                        self.frame[o] = blend(bg.0, fg.0, a);
                        self.frame[o + 1] = blend(bg.1, fg.1, a);
                        self.frame[o + 2] = blend(bg.2, fg.2, a);
                        o += BPP;
                    }
                }
            }
        }

        // Hardware cursor: a light-gray underline on the bottom two scanlines.
        if let Some((row, col)) = cursor {
            let (_, attr) = self.last_cells[row * VGA_TEXT_COLS + col];
            let fg = VGA_PALETTE[(attr & 0x0F) as usize];
            for gy in (CELL_H as usize).saturating_sub(2)..CELL_H as usize {
                let y = row * CELL_H as usize + gy;
                let mut o = (y * FRAME_W + col * CELL_W as usize) * BPP;
                for _ in 0..CELL_W as usize {
                    self.frame[o] = fg.0;
                    self.frame[o + 1] = fg.1;
                    self.frame[o + 2] = fg.2;
                    o += BPP;
                }
            }
        }

        let _ = self.frame_tex.update(None, &self.frame, FRAME_W * BPP);
        self.canvas.clear();
        let _ = self.canvas.copy(&self.frame_tex, None, None);
        self.canvas.present();
    }

    /// Poll SDL events and return input events for the VM.
    pub fn poll_events(&mut self) -> Vec<InputEvent> {
        let mut events = Vec::new();
        for ev in self.event_pump.poll_iter() {
            match ev {
                sdl2::event::Event::Quit { .. } => events.push(InputEvent::Quit),
                sdl2::event::Event::KeyDown {
                    keycode: Some(sdl2::keyboard::Keycode::Escape),
                    ..
                } => events.push(InputEvent::Quit),
                sdl2::event::Event::KeyDown {
                    scancode: Some(sc),
                    ..
                } => {
                    if let Some(xt) = sdl_to_xt1(sc) {
                        events.push(InputEvent::KeyDown(xt));
                    }
                }
                sdl2::event::Event::KeyUp {
                    scancode: Some(sc),
                    ..
                } => {
                    if let Some(xt) = sdl_to_xt1(sc) {
                        events.push(InputEvent::KeyUp(xt | 0x80));
                    }
                }
                _ => {}
            }
        }
        events
    }
}

/// Load the console font at the largest point size whose line box fits a cell.
///
/// Asking for `CELL_H` points gives a font whose ascent plus descent is
/// *taller* than `CELL_H`, and rasterising that into a `CELL_H`-tall mask
/// silently cuts the bottom row off every glyph — which is where the
/// underscore sits, so `x86_64` rendered as `x86 64`.
fn load_cell_font(
    ttf: &'static sdl2::ttf::Sdl2TtfContext,
) -> Result<sdl2::ttf::Font<'static, 'static>, String> {
    let path = find_font()?.ok_or("no monospace font found")?;
    for pts in (6..=CELL_H as u16).rev() {
        let Ok(f) = ttf.load_font(path, pts) else {
            continue;
        };
        let (adv, _) = f.size_of_char('M').unwrap_or((CELL_W, CELL_H));
        if f.height() <= CELL_H as i32 && adv <= CELL_W {
            return Ok(f);
        }
    }
    Err("no usable size for the monospace font".into())
}

/// Byte range of one code point's coverage in the glyph table.
fn glyph_range(ch: u8) -> std::ops::Range<usize> {
    let n = (CELL_W * CELL_H) as usize;
    let at = ch as usize * n;
    at..at + n
}

/// Coverage blend of a foreground over a background channel.
#[inline]
fn blend(bg: u8, fg: u8, a: u32) -> u8 {
    ((bg as u32 * (255 - a) + fg as u32 * a) / 255) as u8
}

/// Rasterise every code point once into a `CELL_W * CELL_H` coverage mask.
///
/// The glyphs are drawn white on black and only their brightness is kept, so
/// one mask serves every foreground/background pair the attribute byte can
/// name.
fn rasterise_glyphs(font: &sdl2::ttf::Font) -> Vec<u8> {
    let n = (CELL_W * CELL_H) as usize;
    let mut out = vec![0u8; 256 * n];
    for ch in 0u8..=255 {
        if !(ch.is_ascii_graphic() || ch == b' ') {
            continue;
        }
        let Ok(surface) = font
            .render_char(ch as char)
            .blended(sdl2::pixels::Color::RGB(255, 255, 255))
        else {
            continue;
        };
        let Ok(surface) = surface.convert_format(sdl2::pixels::PixelFormatEnum::ARGB8888)
        else {
            continue;
        };
        let w = surface.width() as usize;
        let h = surface.height() as usize;
        let pitch = surface.pitch() as usize;
        surface.with_lock(|px: &[u8]| {
            let dst = &mut out[ch as usize * n..(ch as usize + 1) * n];
            for y in 0..h.min(CELL_H as usize) {
                for x in 0..w.min(CELL_W as usize) {
                    // ARGB8888 is byte order B,G,R,A on a little-endian host;
                    // the alpha is the coverage the blend produced.
                    dst[y * CELL_W as usize + x] = px[y * pitch + x * 4 + 3];
                }
            }
        });
    }
    out
}

/// Map SDL2 scancodes to XT Set 1 scancodes for common keys.
fn sdl_to_xt1(sc: sdl2::keyboard::Scancode) -> Option<u8> {
    use sdl2::keyboard::Scancode::*;
    Some(match sc {
        Escape => 0x01,
        Num1 => 0x02,
        Num2 => 0x03,
        Num3 => 0x04,
        Num4 => 0x05,
        Num5 => 0x06,
        Num6 => 0x07,
        Num7 => 0x08,
        Num8 => 0x09,
        Num9 => 0x0A,
        Num0 => 0x0B,
        Minus => 0x0C,
        Equals => 0x0D,
        Backspace => 0x0E,
        Tab => 0x0F,
        Q => 0x10,
        W => 0x11,
        E => 0x12,
        R => 0x13,
        T => 0x14,
        Y => 0x15,
        U => 0x16,
        I => 0x17,
        O => 0x18,
        P => 0x19,
        LeftBracket => 0x1A,
        RightBracket => 0x1B,
        Return => 0x1C,
        LShift => 0x2A,
        RShift => 0x36,
        A => 0x1E,
        S => 0x1F,
        D => 0x20,
        F => 0x21,
        G => 0x22,
        H => 0x23,
        J => 0x24,
        K => 0x25,
        L => 0x26,
        Semicolon => 0x27,
        Apostrophe => 0x28,
        Grave => 0x29,
        Backslash => 0x2B,
        Z => 0x2C,
        X => 0x2D,
        C => 0x2E,
        V => 0x2F,
        B => 0x30,
        N => 0x31,
        M => 0x32,
        Comma => 0x33,
        Period => 0x34,
        Slash => 0x35,
        Space => 0x39,
        LCtrl => 0x1D,
        RCtrl => 0x1D,
        CapsLock => 0x3A,
        F1 => 0x3B,
        F2 => 0x3C,
        F3 => 0x3D,
        F4 => 0x3E,
        F5 => 0x3F,
        F6 => 0x40,
        F7 => 0x41,
        F8 => 0x42,
        F9 => 0x43,
        F10 => 0x44,
        _ => return None,
    })
}

fn find_font() -> Result<Option<&'static str>, String> {
    const CANDIDATES: &[&str] = &[
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    ];
    for c in CANDIDATES {
        if std::path::Path::new(c).exists() {
            return Ok(Some(c));
        }
    }
    Ok(None)
}

/// Terminal fallback: dump the VGA text buffer to stdout. Used when SDL is
/// unavailable or under `BEEMU_HEADLESS`.
pub fn run_terminal(vga: &VgaText, fb: &[u8]) {
    println!("--- beemu VGA text ({VGA_TEXT_COLS}x{VGA_TEXT_ROWS}) ---");
    for row in 0..VGA_TEXT_ROWS {
        let mut line = String::with_capacity(VGA_TEXT_COLS);
        for col in 0..VGA_TEXT_COLS {
            let (ch, _) = vga.visible_cell_in(fb, row, col);
            line.push(if ch.is_ascii_graphic() || ch == b' ' {
                ch as char
            } else {
                ' '
            });
        }
        println!("{}", line.trim_end());
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Every printable glyph must land inside its cell. The underscore is the
    /// canary: it sits on the very bottom row, so a font whose line box is
    /// taller than the cell loses it entirely and `x86_64` renders as
    /// `x86 64`. Descenders are the same failure one row up.
    #[test]
    fn printable_glyphs_are_not_clipped_out_of_their_cell() {
        let Ok(ttf) = sdl2::ttf::init() else {
            eprintln!("SDL_ttf unavailable; skipping");
            return;
        };
        let ttf = Box::leak(Box::new(ttf));
        let Ok(font) = load_cell_font(ttf) else {
            eprintln!("no console font on this host; skipping");
            return;
        };
        let glyphs = rasterise_glyphs(&font);
        for ch in [b'_', b'g', b'y', b'p', b'|', b'M', b'#', b'~'] {
            let ink: u32 = glyphs[glyph_range(ch)].iter().map(|&a| a as u32).sum();
            assert!(ink > 0, "glyph {:?} rasterised to nothing", ch as char);
        }
        // A space must stay blank, or every cell would be a solid block.
        let ink: u32 = glyphs[glyph_range(b' ')].iter().map(|&a| a as u32).sum();
        assert_eq!(ink, 0, "space should have no coverage");
    }
}
