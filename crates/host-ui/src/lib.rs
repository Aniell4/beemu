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

/// Playing the guest's samples on the host.
pub mod audio;

/// The machine manager's screen and key handling.
pub mod manager_ui;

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
    /// The window was closed, or the quit chord was pressed.
    Quit,
    /// The keyboard's state as a USB HID boot report: the modifier bits, and
    /// the keys held down.
    ///
    /// A report rather than an event, because that is what the device sends:
    /// USB does not say "this key went down", it says "these are the keys that
    /// are down now". Working that out belongs here, where the host's key
    /// state already is.
    KeyboardReport { modifiers: u8, keys: [u8; 6] },
    /// Pointer movement since the last one, in whatever units the host uses.
    MouseMove { dx: i32, dy: i32 },
    /// Where the pointer is over the guest's screen, 0 to 32767 across and
    /// down — what an absolute pointer reports.
    MousePosition { x: u16, y: u16 },
    /// Which buttons are held, as the bits a HID mouse report carries.
    MouseButtons(u8),
    /// Wheel movement, positive away from the user.
    MouseWheel(i32),
    /// The window has taken the pointer (`true`) or given it back: from here
    /// on the mouse is to report movement, or position again.
    MouseRelative(bool),
    /// One raw byte for the keyboard controller, in XT Set 1.
    ///
    /// A byte rather than a key, because a key is not always a byte. Everything
    /// the original AT keyboard did not have — the arrows, the editing block,
    /// the right-hand modifiers, the keypad's divide and enter — is sent as an
    /// `E0` prefix followed by a code, and a type that can only carry one byte
    /// cannot say that. The controller wants a stream of bytes anyway, which is
    /// what a keyboard puts on the wire.
    Scancode(u8),
}

/// The escape prefix that introduces a key the original AT keyboard lacked.
pub const XT_EXTENDED: u8 = 0xE0;
/// Added to a make code to give the matching break code.
pub const XT_BREAK: u8 = 0x80;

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
    /// Kept so a graphics mode can be given a texture of its own size when the
    /// guest chooses one. Text mode's is made once and never changes; a
    /// framebuffer's shape is the guest's to pick, and it may pick again.
    texture_creator: &'static sdl2::render::TextureCreator<sdl2::video::WindowContext>,
    /// The texture a graphics mode is drawn through, with the size it was made
    /// for. A mode change builds a new one rather than stretching the old.
    /// And how the bytes it is given are laid out.
    gfx: Option<(u32, u32, Layout, sdl2::render::Texture<'static>)>,
    /// A sample of the last frame uploaded, and when that was: see
    /// [`Self::present_framebuffer`].
    last_sig: u64,
    last_upload: std::time::Instant,
    /// Where guest pixels are converted into what the texture wants. Reused
    /// between frames: at 1080p this is eight megabytes, and allocating it
    /// sixty times a second would cost more than the drawing.
    gfx_buf: Vec<u8>,
    /// The keys currently held, as USB HID usages, in the order they went
    /// down. A USB keyboard reports the set of what is held rather than the
    /// transitions, so the set has to be kept somewhere.
    held: Vec<u8>,
    /// Which mouse buttons are held, as the bits a report carries.
    buttons: u8,
    /// Where in the window the guest's picture is, in drawable pixels: the
    /// largest rectangle of the picture's shape that fits, centred. The
    /// pointer's position is measured against this, so the guest's pointer
    /// lands under the host's whatever the window's size.
    view: sdl2::rect::Rect,
    /// Whether the window fills the screen. It has the pointer for as long
    /// as it does: see [`Self::toggle_fullscreen`].
    fullscreen: bool,
    /// Set between the Enter of Ctrl+Alt+Enter going down and coming up.
    swallow_enter: bool,
    /// The host's pointer: shown, hidden, taken and given back through this.
    mouse: sdl2::mouse::MouseUtil,
    /// Whether the pointer is along the top of the window, where the
    /// full-screen button shows itself.
    hover: bool,
    /// Set between the button being pressed and the mouse button coming up,
    /// a click the guest never saw begin.
    swallow_click: bool,
    /// Until when the way out of full screen is written across the top.
    hint_until: Option<std::time::Instant>,
    /// The guest's pointer, when a program in the guest sends it beside its
    /// frames: its picture, where it is, and where it was last drawn.
    pointer: Option<PointerPicture>,
    pointer_at: Option<(i32, i32)>,
    pointer_drawn: Option<(i32, i32)>,
}

/// The guest's pointer as two textures drawn one over the other: the parts
/// that cover what is under them, and the parts that invert it.
struct PointerPicture {
    covers: sdl2::render::Texture<'static>,
    inverts: sdl2::render::Texture<'static>,
    width: u32,
    height: u32,
    hot_x: i32,
    hot_y: i32,
}

/// How the bytes of a frame are laid out, which decides the texture they go
/// into and whether they are converted on the way.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// A depth the host does not draw as it is; converted a pixel at a time.
    Converted,
    /// Blue, green, red and a spare byte: uploaded as it lies.
    Bgrx,
    /// Luma, then interleaved chroma at half size; the host's graphics card
    /// does the arithmetic.
    Nv12,
    /// Luma, then each chroma plane at half size.
    I420,
}

/// The layouts a frame sent by a program in the guest may have. See
/// [`Display::present_packed`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Packed {
    Bgrx,
    Nv12,
    I420,
}

/// How far down from the window's top edge the pointer brings the
/// full-screen button out, in window coordinates.
const BUTTON_REACH: i32 = 48;
/// The button: its size, and its distance from the top edge. It sits in the
/// middle, not a corner — the corners of a guest's screen are where its own
/// close buttons and menus are, and this would be drawn over them.
const BUTTON_W: i32 = 44;
const BUTTON_H: i32 = 30;
const BUTTON_TOP: i32 = 6;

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

        // Named for the machine when it has a name, so two are told apart.
        let title = match std::env::var("BEEMU_NAME") {
            Ok(n) => format!("{n} — beemu"),
            Err(_) => "beemu".into(),
        };
        let window = video
            .window(&title, win_w, win_h)
            .position_centered()
            .resizable()
            .build()
            .map_err(|e| e.to_string())?;
        // The guest draws its own pointer, and the absolute mouse puts it
        // under the host's; showing both is two arrows, one a frame late.
        sdl.mouse().show_cursor(false);
        // Frames that arrive as luma and chroma are high-definition video's
        // and use its arithmetic; SDL assumes the older standard's unless
        // told, and the reds come out orange.
        // SAFETY: a plain setter, with SDL initialised just above.
        unsafe {
            sdl2::sys::SDL_SetYUVConversionMode(
                sdl2::sys::SDL_YUV_CONVERSION_MODE::SDL_YUV_CONVERSION_BT709,
            );
        }
        // Frames are shown on the monitor's own beat where the host can do
        // that. Timed by sleeping instead, they drift across it: one frame
        // shown twice and the next not at all, a few times a second.
        let canvas = window
            .into_canvas()
            .present_vsync()
            .build()
            .map_err(|e| e.to_string())?;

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
            texture_creator,
            gfx: None,
            last_sig: 0,
            last_upload: std::time::Instant::now(),
            gfx_buf: Vec::new(),
            held: Vec::new(),
            buttons: 0,
            view: sdl2::rect::Rect::new(0, 0, win_w, win_h),
            fullscreen: false,
            swallow_enter: false,
            mouse: sdl.mouse(),
            hover: false,
            swallow_click: false,
            hint_until: None,
            pointer: None,
            pointer_at: None,
            pointer_drawn: None,
        })
    }

    /// How long one frame lasts on the monitor the window is on.
    ///
    /// The guest's picture was looked at sixty times a second whatever the
    /// monitor, so a guest drawing two hundred frames showed sixty of them
    /// on a monitor that could show them all.
    pub fn frame_interval(&self) -> std::time::Duration {
        let hz = self.canvas.window().display_mode().map_or(60, |m| m.refresh_rate);
        std::time::Duration::from_micros(1_000_000 / hz.clamp(30, 500) as u64)
    }

    /// Whether the window has the pointer to itself, and is being given
    /// movement rather than positions. Whoever polls should then poll often:
    /// this is someone aiming with the mouse.
    pub fn pointer_taken(&self) -> bool {
        self.fullscreen
    }

    /// Where the full-screen button is, in window coordinates.
    fn button(&self) -> sdl2::rect::Rect {
        let (ww, _) = self.canvas.window().size();
        sdl2::rect::Rect::new((ww as i32 - BUTTON_W) / 2, BUTTON_TOP, BUTTON_W as u32, BUTTON_H as u32)
    }

    /// The pointer has come to the top of the window, or left it.
    fn set_hover(&mut self, hover: bool) {
        if hover == self.hover {
            return;
        }
        self.hover = hover;
        // The host's pointer is hidden over the guest's screen, which draws
        // its own. Here it is shown: a text console draws none, and a button
        // nobody can see the pointer reach is hard to press.
        self.mouse.show_cursor(hover);
        // The text console draws only what changed, and this is a change.
        self.first = true;
    }

    /// Say how to get out of full screen, for a few seconds after going in.
    ///
    /// There is no pointer to find a button with once the window has taken
    /// it, and the chord is not one anybody guesses: the first person to
    /// press the button had to ask how to get back.
    fn draw_hint(&mut self) {
        let Some(until) = self.hint_until else { return };
        if std::time::Instant::now() >= until {
            self.hint_until = None;
            self.first = true;
            return;
        }
        use sdl2::pixels::Color;
        use sdl2::rect::Rect;
        const TEXT: &[u8] = b"Ctrl+Alt+Enter leaves full screen";
        const ZOOM: i32 = 2;
        let (cw, ch) = (CELL_W as i32 * ZOOM, CELL_H as i32 * ZOOM);
        let (ow, _) = self.canvas.output_size().unwrap_or((0, 0));
        let w = TEXT.len() as i32 * cw;
        let (x0, y0) = ((ow as i32 - w) / 2, 24);
        self.canvas.set_blend_mode(sdl2::render::BlendMode::Blend);
        self.canvas.set_draw_color(Color::RGBA(20, 20, 20, 215));
        let _ = self.canvas.fill_rect(Rect::new(x0 - 16, y0 - 10, (w + 32) as u32, (ch + 20) as u32));
        self.canvas.set_draw_color(Color::RGB(235, 235, 235));
        // The console's own glyphs, one square a covered pixel: a few
        // hundred squares for a few seconds, and no second font to load.
        let mut dots = Vec::new();
        for (i, &c) in TEXT.iter().enumerate() {
            let mask = &self.glyphs[glyph_range(c)];
            for gy in 0..CELL_H as i32 {
                for gx in 0..CELL_W as i32 {
                    if mask[(gy * CELL_W as i32 + gx) as usize] > 110 {
                        dots.push(Rect::new(
                            x0 + i as i32 * cw + gx * ZOOM,
                            y0 + gy * ZOOM,
                            ZOOM as u32,
                            ZOOM as u32,
                        ));
                    }
                }
            }
        }
        let _ = self.canvas.fill_rects(&dots);
        self.canvas.set_blend_mode(sdl2::render::BlendMode::None);
        self.canvas.set_draw_color(Color::RGB(0, 0, 0));
    }

    /// Draw the full-screen button over the frame, if the pointer has
    /// brought it out: a dark tile with the four corners of a screen on it.
    fn draw_button(&mut self) {
        self.draw_hint();
        if !self.hover {
            return;
        }
        use sdl2::pixels::Color;
        use sdl2::rect::Rect;
        // The button is placed in window coordinates, where the pointer is
        // reported; drawing is in pixels, which are more on a scaled display.
        let (ww, _) = self.canvas.window().size();
        let (ow, _) = self.canvas.output_size().unwrap_or((ww, 0));
        let scale = ow as f64 / ww.max(1) as f64;
        let px = |v: i32| (v as f64 * scale).round() as i32;
        let b = self.button();
        let (x0, y0) = (px(b.x()), px(b.y()));
        let (x1, y1) = (px(b.x() + BUTTON_W), px(b.y() + BUTTON_H));
        self.canvas.set_blend_mode(sdl2::render::BlendMode::Blend);
        self.canvas.set_draw_color(Color::RGBA(20, 20, 20, 215));
        let _ = self.canvas.fill_rect(Rect::new(x0, y0, (x1 - x0) as u32, (y1 - y0) as u32));
        self.canvas.set_draw_color(Color::RGB(235, 235, 235));
        let (inset, arm, thick) = (px(8), px(5), px(2).max(1));
        for (cx, sx) in [(x0 + inset, 1), (x1 - inset, -1)] {
            for (cy, sy) in [(y0 + inset, 1), (y1 - inset, -1)] {
                // Each corner is two bars meeting at it, reaching inward.
                let across = Rect::new(cx.min(cx + sx * arm), cy.min(cy + sy * thick), arm as u32, thick as u32);
                let down = Rect::new(cx.min(cx + sx * thick), cy.min(cy + sy * arm), thick as u32, arm as u32);
                let _ = self.canvas.fill_rect(across);
                let _ = self.canvas.fill_rect(down);
            }
        }
        // `clear` paints with the drawing colour; left as it is, the bars
        // around the next frame would be white.
        self.canvas.set_blend_mode(sdl2::render::BlendMode::None);
        self.canvas.set_draw_color(Color::RGB(0, 0, 0));
    }

    /// Where a picture `w` by `h` goes in the window as it is now: as large as
    /// fits with its shape kept, centred, the rest black. Remembered for the
    /// pointer.
    fn fit(&mut self, w: u32, h: u32) -> sdl2::rect::Rect {
        let (ow, oh) = self.canvas.output_size().unwrap_or((w, h));
        let scale = (ow as f64 / w.max(1) as f64).min(oh as f64 / h.max(1) as f64);
        let (vw, vh) = (((w as f64) * scale) as u32, ((h as f64) * scale) as u32);
        self.view = sdl2::rect::Rect::new(
            ((ow - vw.min(ow)) / 2) as i32,
            ((oh - vh.min(oh)) / 2) as i32,
            vw.max(1),
            vh.max(1),
        );
        self.view
    }

    /// Fill the screen, or stop — and take the host's pointer, or give it
    /// back, saying so in `events` for the guest's mouse to follow.
    ///
    /// In a window the guest's pointer follows the host's, by position, so
    /// that the two are one arrow and it can leave the window freely. Filling
    /// the screen there is nowhere to leave to, and what is run that way is
    /// mostly games, which want none of that: they hold their pointer in the
    /// middle and read how far the mouse moved. Given positions, the view
    /// turned until the host's pointer met the edge of the screen and then
    /// stopped. So the pointer is taken — hidden, held in the window, and
    /// reported as raw movement — and the guest's mouse reports movement.
    fn toggle_fullscreen(&mut self, events: &mut Vec<InputEvent>) {
        use sdl2::video::FullscreenType;
        self.fullscreen = !self.fullscreen;
        let _ = self.canvas.window_mut().set_fullscreen(if self.fullscreen {
            FullscreenType::Desktop
        } else {
            FullscreenType::Off
        });
        self.set_hover(false);
        self.mouse.set_relative_mouse_mode(self.fullscreen);
        // The keyboard with it. Otherwise the host's desktop keeps the keys
        // it has bound for itself: Alt+Tab switched the host's windows and
        // the Windows key opened the host's menu, over a guest that fills
        // the screen and was meant to get both. The chord above is the
        // window's own and still leaves.
        self.canvas.window_mut().set_keyboard_grab(self.fullscreen);
        events.push(InputEvent::MouseRelative(self.fullscreen));
        self.hint_until = self
            .fullscreen
            .then(|| std::time::Instant::now() + std::time::Duration::from_secs(5));
        self.first = true;
    }

    /// A pointer at window coordinates `x`, `y`, as a position on the guest's
    /// screen from 0 to 32767 each way — or nothing if it is in the black
    /// bars around the picture.
    fn pointer_at(&self, x: i32, y: i32) -> Option<(u16, u16)> {
        // Events come in window coordinates, the view is in drawable pixels;
        // they differ on a scaled display.
        let (ww, wh) = self.canvas.window().size();
        let (ow, oh) = self.canvas.output_size().unwrap_or((ww, wh));
        let px = x as f64 * ow as f64 / ww.max(1) as f64;
        let py = y as f64 * oh as f64 / wh.max(1) as f64;
        let v = self.view;
        let fx = (px - v.x() as f64) / (v.width().max(2) - 1) as f64;
        let fy = (py - v.y() as f64) / (v.height().max(2) - 1) as f64;
        if !(0.0..=1.0).contains(&fx) || !(0.0..=1.0).contains(&fy) {
            return None;
        }
        Some(((fx * 32767.0).round() as u16, (fy * 32767.0).round() as u16))
    }

    /// The keyboard's state as a boot report.
    ///
    /// The modifiers are a bitmap of the eight that have one, and the rest go
    /// into six slots. More than six held at once is what the boot layout can
    /// carry; the extra are dropped, which is what a real keyboard does too.
    fn keyboard_report(&self) -> InputEvent {
        let mut modifiers = 0u8;
        let mut keys = [0u8; 6];
        let mut n = 0;
        for &usage in &self.held {
            if (0xE0..=0xE7).contains(&usage) {
                modifiers |= 1 << (usage - 0xE0);
            } else if n < keys.len() {
                keys[n] = usage;
                n += 1;
            }
        }
        InputEvent::KeyboardReport { modifiers, keys }
    }

    /// Present a linear framebuffer: a graphics mode, drawn from the guest's
    /// video memory as a display controller scans it.
    ///
    /// `src` is that memory, starting at the first visible pixel. Nothing is
    /// copied out of the guest first — the conversion below reads it once,
    /// straight into the buffer that is uploaded. A frame caught mid-update is
    /// torn, which is what real hardware shows too, and the next one corrects
    /// it.
    pub fn present_framebuffer(&mut self, src: &[u8], w: u32, h: u32, bpp: u16, stride: u32) {
        if w == 0 || h == 0 {
            return;
        }
        // Thirty-two bits a pixel is what every desktop picks, and the
        // guest's bytes are then already a format the host draws: blue,
        // green, red, one spare. They are uploaded as they lie in video
        // memory. Converting each pixel first, as the other depths need,
        // took most of a processor at sixty frames a second — a processor
        // the guest's own were queueing for.
        let direct = bpp == 32
            && stride as usize >= w as usize * 4
            && src.len() >= stride as usize * (h as usize - 1) + w as usize * 4;
        let layout = if direct { Layout::Bgrx } else { Layout::Converted };
        self.draw_frame(src, w, h, bpp, stride, layout);
    }

    /// Present a frame a program in the guest sent, rows packed end to end
    /// in one of the layouts the host draws as it is.
    ///
    /// Nothing if `src` is shorter than a frame of that shape: it came from
    /// the guest, which may say anything about its size.
    pub fn present_packed(&mut self, src: &[u8], w: u32, h: u32, layout: Packed) {
        let (wu, hu) = (w as usize, h as usize);
        let chroma = wu.div_ceil(2) * hu.div_ceil(2) * 2;
        let (layout, need, bpp, stride) = match layout {
            Packed::Bgrx => (Layout::Bgrx, wu * hu * 4, 32, w * 4),
            Packed::Nv12 => (Layout::Nv12, wu * hu + chroma, 12, w),
            Packed::I420 => (Layout::I420, wu * hu + chroma, 12, w),
        };
        if w == 0 || h == 0 || src.len() < need {
            return;
        }
        self.draw_frame(src, w, h, bpp, stride, layout);
    }

    /// Take the guest's pointer picture: `width` by `height` pixels of
    /// blue, green, red and a spare byte, as drawn on black and as drawn on
    /// white.
    ///
    /// The two together say what a pointer does to what is under it. A
    /// pixel the same on both covers; one that came out as the background
    /// is clear; one that came out as the *opposite* of the background
    /// inverts, which is how a text caret shows on any page. Covering and
    /// clearing are ordinary transparency and go in one texture. Inverting
    /// is not, and goes in a second, drawn with a blend that turns what is
    /// under a white pixel into its opposite and leaves the rest alone.
    pub fn set_pointer_picture(
        &mut self,
        width: u32,
        height: u32,
        hot: (i32, i32),
        on_black: &[u8],
        on_white: &[u8],
    ) {
        let n = width as usize * height as usize;
        if n == 0 || width > 512 || height > 512 || on_black.len() < n * 4 || on_white.len() < n * 4 {
            return;
        }
        let made = |creator: &'static sdl2::render::TextureCreator<sdl2::video::WindowContext>| {
            creator.create_texture_static(sdl2::pixels::PixelFormatEnum::RGBA32, width, height)
        };
        let (Ok(mut covers), Ok(mut inverts)) = (made(self.texture_creator), made(self.texture_creator))
        else {
            return;
        };
        // What is under a white pixel becomes its opposite, and what is
        // under a black one stays: src * (1 - dst) + dst * (1 - src).
        // SAFETY: plain calls on a texture made just above.
        let can_invert = unsafe {
            use sdl2::sys::{SDL_BlendFactor as F, SDL_BlendOperation as O};
            let mode = sdl2::sys::SDL_ComposeCustomBlendMode(
                F::SDL_BLENDFACTOR_ONE_MINUS_DST_COLOR,
                F::SDL_BLENDFACTOR_ONE_MINUS_SRC_COLOR,
                O::SDL_BLENDOPERATION_ADD,
                F::SDL_BLENDFACTOR_ZERO,
                F::SDL_BLENDFACTOR_ONE,
                O::SDL_BLENDOPERATION_ADD,
            );
            sdl2::sys::SDL_SetTextureBlendMode(inverts.raw(), mode) == 0
        };
        covers.set_blend_mode(sdl2::render::BlendMode::Blend);

        let (mut cover, mut invert) = (vec![0u8; n * 4], vec![0u8; n * 4]);
        for i in 0..n {
            let (b, w) = (&on_black[i * 4..i * 4 + 3], &on_white[i * 4..i * 4 + 3]);
            // How much of the background showed through, by channel.
            let through = [0, 1, 2].map(|c| i32::from(w[c]) - i32::from(b[c]));
            invert[i * 4 + 3] = 255;
            if through.iter().any(|&t| t < -24) {
                if can_invert {
                    invert[i * 4..i * 4 + 3].fill(255);
                } else {
                    // A host that cannot invert gets grey, which at least
                    // shows on black and on white alike.
                    cover[i * 4..i * 4 + 4].copy_from_slice(&[128, 128, 128, 255]);
                }
                continue;
            }
            let alpha = 255 - (through.iter().sum::<i32>() / 3).clamp(0, 255);
            if alpha == 0 {
                continue;
            }
            // What was drawn on black is the colour already weighted by its
            // opacity; the texture wants it unweighted. And red first.
            for c in 0..3 {
                cover[i * 4 + c] = (i32::from(b[2 - c]) * 255 / alpha).min(255) as u8;
            }
            cover[i * 4 + 3] = alpha as u8;
        }
        let pitch = width as usize * 4;
        if covers.update(None, &cover, pitch).is_err() || inverts.update(None, &invert, pitch).is_err() {
            return;
        }
        self.pointer = Some(PointerPicture { covers, inverts, width, height, hot_x: hot.0, hot_y: hot.1 });
        self.pointer_drawn = None;
    }

    /// Say where the guest's pointer is, in the pixels of the frames being
    /// shown, or that it is hidden.
    pub fn set_pointer(&mut self, at: Option<(i32, i32)>) {
        self.pointer_at = at;
    }

    /// Forget the guest's pointer: whatever sent it has stopped.
    pub fn clear_pointer(&mut self) {
        self.pointer = None;
        self.pointer_at = None;
        self.pointer_drawn = None;
    }

    /// Draw the last frame again if the pointer has moved since it was
    /// drawn. Frames arrive when the guest makes them; the pointer moves
    /// when the hand does, and waiting for a frame to show it is the delay
    /// this exists to remove.
    pub fn present_pointer(&mut self) {
        if self.pointer.is_none() || self.pointer_at == self.pointer_drawn {
            return;
        }
        let view = self.view;
        let Some((_, _, _, tex)) = &self.gfx else {
            return;
        };
        self.canvas.clear();
        let _ = self.canvas.copy(tex, None, Some(view));
        self.draw_pointer();
        self.draw_button();
        self.canvas.present();
    }

    /// Draw the guest's pointer over the frame just copied to the canvas.
    fn draw_pointer(&mut self) {
        self.pointer_drawn = self.pointer_at;
        let (Some(p), Some((x, y)), Some((fw, fh, _, _))) = (&self.pointer, self.pointer_at, &self.gfx)
        else {
            return;
        };
        // The frame is fitted to the window, and the pointer with it.
        let v = self.view;
        let (sx, sy) = (v.width() as f64 / *fw as f64, v.height() as f64 / *fh as f64);
        let to = sdl2::rect::Rect::new(
            v.x() + ((x - p.hot_x) as f64 * sx).round() as i32,
            v.y() + ((y - p.hot_y) as f64 * sy).round() as i32,
            ((p.width as f64 * sx).round() as u32).max(1),
            ((p.height as f64 * sy).round() as u32).max(1),
        );
        let _ = self.canvas.copy(&p.covers, None, Some(to));
        let _ = self.canvas.copy(&p.inverts, None, Some(to));
    }

    fn draw_frame(&mut self, src: &[u8], w: u32, h: u32, bpp: u16, stride: u32, layout: Layout) {
        let direct = layout != Layout::Converted;

        // A mode change gets a texture of its own size, and the window is
        // resized to match rather than scaling a smaller image up.
        let need_new =
            !matches!(self.gfx, Some((tw, th, tl, _)) if tw == w && th == h && tl == layout);

        // The window asks for a frame as often as the host's monitor shows
        // one, which may be four times as often as the guest draws one. A
        // frame that is the last one again is not uploaded: a sparse sample
        // of video memory says whether anything moved. A change too small
        // for the sample to land on — a caret, a clock — waits for the
        // sixtieth of a second below, which is how often every frame used
        // to be drawn.
        let sig = sample(src, w, h, stride);
        let now = std::time::Instant::now();
        if !need_new
            && !std::mem::take(&mut self.first)
            && sig == self.last_sig
            && !self.hover
            && self.hint_until.is_none()
            && now.duration_since(self.last_upload) < std::time::Duration::from_millis(16)
        {
            return;
        }
        self.last_sig = sig;
        self.last_upload = now;

        if need_new {
            let tex = match self.texture_creator.create_texture_streaming(
                match layout {
                    // "RGB888" is SDL's name for a 32-bit word of spare,
                    // red, green, blue — little-endian, the bytes above.
                    Layout::Bgrx => sdl2::pixels::PixelFormatEnum::RGB888,
                    Layout::Converted => sdl2::pixels::PixelFormatEnum::RGB24,
                    Layout::Nv12 => sdl2::pixels::PixelFormatEnum::NV12,
                    Layout::I420 => sdl2::pixels::PixelFormatEnum::IYUV,
                },
                w,
                h,
            ) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("beemu: cannot make a {w}x{h} texture: {e}");
                    return;
                }
            };
            // The window takes the mode's size, unless it is filling the
            // screen; the picture is fitted to whatever the window is.
            if !self.fullscreen {
                // As large as the mode, unless that does not fit the screen
                // the window is on — a guest at the monitor's own resolution
                // is exactly the size of the screen, and a window that size
                // runs under the panel and off the edge. Then the largest
                // that fits, shape kept; full screen shows it pixel for pixel.
                let (mut ww, mut wh) = (w, h);
                let win = self.canvas.window();
                if let Ok(b) = win.display_index().and_then(|i| win.subsystem().display_usable_bounds(i)) {
                    // Room for the window's own frame and title.
                    let (bw, bh) = (b.width().saturating_sub(16), b.height().saturating_sub(48));
                    let scale = (bw as f64 / w as f64).min(bh as f64 / h as f64).min(1.0);
                    ww = (w as f64 * scale) as u32;
                    wh = (h as f64 * scale) as u32;
                }
                let _ = self.canvas.window_mut().set_size(ww.max(1), wh.max(1));
            }
            self.gfx = Some((w, h, layout, tex));
            self.gfx_buf = if direct {
                Vec::new()
            } else {
                vec![0; (w as usize) * (h as usize) * BPP]
            };
            self.first = true;
        }

        let dst_pitch = w as usize * BPP;
        let src_pitch = stride as usize;
        if !direct {
            for y in 0..h as usize {
                let at = y * src_pitch;
                if at >= src.len() {
                    break;
                }
                let line = &src[at..src.len().min(at + src_pitch)];
                let row = &mut self.gfx_buf[y * dst_pitch..(y + 1) * dst_pitch];
                convert_line(line, row, bpp, w as usize);
            }
        }

        let view = self.fit(w, h);
        let Some((_, _, _, tex)) = &mut self.gfx else {
            return;
        };
        let uploaded = if direct {
            tex.update(None, src, src_pitch)
        } else {
            tex.update(None, &self.gfx_buf, dst_pitch)
        };
        if uploaded.is_err() {
            return;
        }
        self.canvas.clear();
        let _ = self.canvas.copy(tex, None, Some(view));
        self.draw_pointer();
        self.draw_button();
        self.canvas.present();
    }

    /// Draw the manager's screen: rows of text, one highlighted.
    ///
    /// The same glyphs and the same composed frame as the guest's console,
    /// because a manager is eight rows of labels and pulling in a widget
    /// toolkit to draw them would be a far larger dependency than the thing
    /// it draws.
    pub fn present_rows(&mut self, rows: &[manager_ui::Row]) {
        self.leave_graphics();
        // Attributes, not colours: the same sixteen-entry palette the console
        // uses, so there is one notion of colour in this crate.
        const NORMAL: u8 = 0x07; // light grey on black
        const SELECTED: u8 = 0x70; // inverted
        const HEADING: u8 = 0x0B; // light cyan

        let mut cells = vec![(b' ', NORMAL); VGA_TEXT_COLS * VGA_TEXT_ROWS];
        for (r, row) in rows.iter().take(VGA_TEXT_ROWS).enumerate() {
            let attr = if row.selected {
                SELECTED
            } else if row.heading {
                HEADING
            } else {
                NORMAL
            };
            // A selected row is highlighted to the width of the screen, not
            // just its text — a highlight that stops at the last character
            // reads as a different kind of thing on every line.
            if row.selected {
                for c in 0..VGA_TEXT_COLS {
                    cells[r * VGA_TEXT_COLS + c] = (b' ', attr);
                }
            }
            // By character, not by byte: the glyphs are one byte each, so
            // walking bytes splits anything non-ASCII into its encoding and
            // draws the pieces as separate garbage characters. Anything
            // outside the font becomes a question mark, which is legible and
            // obviously a substitution.
            for (c, ch) in row.text.chars().take(VGA_TEXT_COLS).enumerate() {
                let byte = if ch.is_ascii() { ch as u8 } else { b'?' };
                cells[r * VGA_TEXT_COLS + c] = (byte, attr);
            }
        }

        if cells == self.last_cells && !self.first {
            return;
        }
        self.last_cells.clone_from(&cells);
        self.first = false;
        self.last_cursor = None;

        for row in 0..VGA_TEXT_ROWS {
            for col in 0..VGA_TEXT_COLS {
                let (ch, attr) = cells[row * VGA_TEXT_COLS + col];
                let fg = VGA_PALETTE[(attr & 0x0F) as usize];
                let bg = VGA_PALETTE[(attr >> 4) as usize];
                let mask = &self.glyphs[glyph_range(ch)];
                for gy in 0..CELL_H as usize {
                    let y = row * CELL_H as usize + gy;
                    let mut o = (y * FRAME_W + col * CELL_W as usize) * BPP;
                    for gx in 0..CELL_W as usize {
                        let a = mask[gy * CELL_W as usize + gx] as u32;
                        self.frame[o] = blend(bg.0, fg.0, a);
                        self.frame[o + 1] = blend(bg.1, fg.1, a);
                        self.frame[o + 2] = blend(bg.2, fg.2, a);
                        o += BPP;
                    }
                }
            }
        }

        let _ = self.frame_tex.update(None, &self.frame, FRAME_W * BPP);
        let view = self.fit(FRAME_W as u32, FRAME_H as u32);
        self.canvas.clear();
        let _ = self.canvas.copy(&self.frame_tex, None, Some(view));
        self.canvas.present();
    }

    /// Poll for the manager's keys, which are named rather than scancodes:
    /// this is a text interface, not a keyboard being emulated.
    pub fn poll_manager_keys(&mut self) -> Vec<manager_ui::Key> {
        use manager_ui::Key;
        let mut out = Vec::new();
        let raw: Vec<_> = self.event_pump.poll_iter().collect();
        for ev in raw {
            match ev {
                sdl2::event::Event::Quit { .. } => out.push(Key::Char('q')),
                sdl2::event::Event::KeyDown {
                    keycode: Some(k),
                    repeat: false,
                    ..
                } => {
                    use sdl2::keyboard::Keycode as K;
                    out.push(match k {
                        K::Up => Key::Up,
                        K::Down => Key::Down,
                        K::Left => Key::Left,
                        K::Right => Key::Right,
                        K::Return | K::KpEnter => Key::Enter,
                        K::Escape => Key::Escape,
                        K::Backspace => Key::Backspace,
                        other => {
                            let name = other.name().to_lowercase();
                            // Single-character keys become themselves; the
                            // rest are ignored rather than guessed at.
                            match name.chars().next() {
                                Some(c) if name.len() == 1 => Key::Char(c),
                                _ => continue,
                            }
                        }
                    });
                }
                _ => {}
            }
        }
        out
    }

    /// Take the window off the screen without destroying it.
    ///
    /// The SDL context is leaked for a `'static` lifetime (see `new`), so a
    /// window cannot be dropped and made again: dropping it left a frozen
    /// window on the screen that nothing drew or closed, and a second
    /// `sdl2::init` in the same process is refused. A window that comes and
    /// goes is the same window, hidden and shown.
    pub fn hide(&mut self) {
        self.canvas.window_mut().hide();
        // Hand the request to the window system now; nothing else will pump
        // events while it is hidden.
        self.event_pump.pump_events();
    }

    /// Put a hidden window back, in front, and draw it in full next frame.
    pub fn show(&mut self) {
        let w = self.canvas.window_mut();
        w.show();
        w.raise();
        self.first = true;
        self.last_cells.clear();
        self.event_pump.pump_events();
    }

    /// Drop graphics-mode state, so the next text frame is drawn afresh into a
    /// window back at the text mode's size.
    pub fn leave_graphics(&mut self) {
        if self.gfx.take().is_some() {
            self.gfx_buf = Vec::new();
            if self.fullscreen {
                self.first = true;
                return;
            }
            let _ = self.canvas.window_mut().set_size(
                VGA_TEXT_COLS as u32 * CELL_W * SCALE,
                VGA_TEXT_ROWS as u32 * CELL_H * SCALE,
            );
            self.first = true;
        }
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
        // The hint over the top goes away by the clock, not by anything the
        // guest draws.
        let mut changed = self.first || cursor != self.last_cursor || self.hint_until.is_some();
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
        let view = self.fit(FRAME_W as u32, FRAME_H as u32);
        self.canvas.clear();
        let _ = self.canvas.copy(&self.frame_tex, None, Some(view));
        self.draw_button();
        self.canvas.present();
    }

    /// Poll SDL events and return input events for the VM.
    pub fn poll_events(&mut self) -> Vec<InputEvent> {
        let mut events = Vec::new();
        // Drained first: building a keyboard report reads state that the
        // pump's iterator borrows, and the two cannot be held at once.
        let raw: Vec<_> = self.event_pump.poll_iter().collect();
        for ev in raw {
            match ev {
                sdl2::event::Event::Quit { .. } => events.push(InputEvent::Quit),
                // Escape belongs to the guest. It used to end the machine,
                // which made it impossible to press in anything running
                // inside — a text editor, a menu, an installer — because
                // reaching for it destroyed the thing you were using it in.
                // Closing the window is how a window is closed; the chord
                // below is for when the guest has taken the pointer and the
                // close button is out of reach.
                sdl2::event::Event::KeyDown {
                    keycode: Some(sdl2::keyboard::Keycode::Q),
                    keymod,
                    ..
                } if keymod.intersects(
                    sdl2::keyboard::Mod::LCTRLMOD | sdl2::keyboard::Mod::RCTRLMOD,
                ) && keymod.intersects(
                    sdl2::keyboard::Mod::LALTMOD | sdl2::keyboard::Mod::RALTMOD,
                ) =>
                {
                    events.push(InputEvent::Quit)
                }
                // Ctrl+Alt+Enter fills the screen and gives it back, as it
                // does in the virtual machine software people already know.
                // Not passed on: the guest has seen Ctrl and Alt go down and
                // will see them come up, and Enter was the window's.
                sdl2::event::Event::KeyDown {
                    keycode: Some(sdl2::keyboard::Keycode::Return),
                    keymod,
                    repeat: false,
                    ..
                } if keymod.intersects(
                    sdl2::keyboard::Mod::LCTRLMOD | sdl2::keyboard::Mod::RCTRLMOD,
                ) && keymod.intersects(
                    sdl2::keyboard::Mod::LALTMOD | sdl2::keyboard::Mod::RALTMOD,
                ) =>
                {
                    self.toggle_fullscreen(&mut events);
                    self.swallow_enter = true;
                }
                // The button at the top of the window does the same. The
                // click is the window's from press to release: the guest
                // would otherwise be clicked wherever its pointer then was.
                sdl2::event::Event::MouseButtonDown {
                    mouse_btn: sdl2::mouse::MouseButton::Left,
                    x,
                    y,
                    ..
                } if self.hover && self.button().contains_point((x, y)) => {
                    self.toggle_fullscreen(&mut events);
                    self.swallow_click = true;
                }
                sdl2::event::Event::MouseButtonUp {
                    mouse_btn: sdl2::mouse::MouseButton::Left,
                    ..
                } if self.swallow_click => self.swallow_click = false,
                sdl2::event::Event::Window {
                    win_event: sdl2::event::WindowEvent::Leave,
                    ..
                } => self.set_hover(false),
                // Repeats are the guest's business, not the host's: the
                // keyboard controller and the guest's own driver decide the
                // rate, and forwarding the host's autorepeat as well would
                // give the guest two of them.
                sdl2::event::Event::KeyDown {
                    scancode: Some(sc),
                    repeat: false,
                    ..
                } => {
                    // Both forms are emitted for every key, and the machine
                    // decides which device to give it to: USB once a driver
                    // has configured it, the 8042 before then. Sending to both
                    // at once would type everything twice.
                    if let Some(usage) = sdl_to_hid(sc) {
                        if !self.held.contains(&usage) {
                            self.held.push(usage);
                        }
                        events.push(self.keyboard_report());
                    }
                    if let Some((extended, code)) = sdl_to_xt1(sc) {
                        if extended {
                            events.push(InputEvent::Scancode(XT_EXTENDED));
                        }
                        events.push(InputEvent::Scancode(code));
                    }
                }
                // The release of the Enter that toggled full screen, which the
                // guest never saw pressed.
                sdl2::event::Event::KeyUp {
                    scancode: Some(sdl2::keyboard::Scancode::Return),
                    ..
                } if self.swallow_enter => self.swallow_enter = false,
                sdl2::event::Event::KeyUp {
                    scancode: Some(sc),
                    ..
                } => {
                    if let Some(usage) = sdl_to_hid(sc) {
                        self.held.retain(|&u| u != usage);
                        events.push(self.keyboard_report());
                    }
                    if let Some((extended, code)) = sdl_to_xt1(sc) {
                        if extended {
                            events.push(InputEvent::Scancode(XT_EXTENDED));
                        }
                        events.push(InputEvent::Scancode(code | XT_BREAK));
                    }
                }
                // Both forms: where the pointer is, for the absolute pointer an
                // operating system drives, and how far it moved, for the boot
                // mouse a BIOS reads. The device reports whichever it is.
                //
                // With the pointer taken there is no position, only movement:
                // the host holds its pointer still and reports what the mouse
                // did.
                sdl2::event::Event::MouseMotion { x, y, xrel, yrel, .. } => {
                    if !self.fullscreen {
                        self.set_hover((0..BUTTON_REACH).contains(&y));
                        if let Some((ax, ay)) = self.pointer_at(x, y) {
                            events.push(InputEvent::MousePosition { x: ax, y: ay });
                        }
                    }
                    if xrel != 0 || yrel != 0 {
                        events.push(InputEvent::MouseMove { dx: xrel, dy: yrel });
                    }
                }
                // A resized window has to be drawn again in full; the text
                // console otherwise draws only what changed, which is nothing.
                sdl2::event::Event::Window {
                    win_event: sdl2::event::WindowEvent::SizeChanged(..),
                    ..
                } => self.first = true,
                sdl2::event::Event::MouseButtonDown { mouse_btn, .. } => {
                    self.buttons |= mouse_bit(mouse_btn);
                    events.push(InputEvent::MouseButtons(self.buttons));
                }
                sdl2::event::Event::MouseButtonUp { mouse_btn, .. } => {
                    self.buttons &= !mouse_bit(mouse_btn);
                    events.push(InputEvent::MouseButtons(self.buttons));
                }
                sdl2::event::Event::MouseWheel { y, .. } => {
                    if y != 0 {
                        events.push(InputEvent::MouseWheel(y));
                    }
                }
                // The window losing focus means the host stops telling us
                // about releases, so anything held would stay held for ever —
                // a stuck modifier makes every later keystroke wrong.
                sdl2::event::Event::Window {
                    win_event: sdl2::event::WindowEvent::FocusLost,
                    ..
                } => {
                    if !self.held.is_empty() {
                        self.held.clear();
                        events.push(self.keyboard_report());
                    }
                    if self.buttons != 0 {
                        self.buttons = 0;
                        events.push(InputEvent::MouseButtons(0));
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

/// A number that changes when the picture does: eight bytes read every
/// couple of hundred, on every fourth row. A few thousand reads against the
/// eight million bytes of the frame, which is the point of it.
fn sample(src: &[u8], w: u32, h: u32, stride: u32) -> u64 {
    let (w, h, stride) = (w as usize, h as usize, stride as usize);
    let mut sig = (w as u64) << 32 | h as u64;
    for y in (0..h).step_by(4) {
        let row = y * stride;
        // Staggered from row to row, so that a thin upright line is met
        // somewhere on its way down.
        let mut x = (y * 29) % 232;
        while x + 8 <= w * 4 {
            let Some(b) = src.get(row + x..row + x + 8) else {
                return sig;
            };
            let v = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            sig = (sig.rotate_left(5) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x += 232;
        }
    }
    sig
}

/// Convert one scanline of guest video memory into the RGB24 the texture
/// wants.
///
/// The depths are the ones a VESA adapter offers, and each names its own byte
/// order. The guest writes little-endian words, so what looks like "RGB" in a
/// register is BGR in memory — getting that backwards produces a picture that
/// is recognisable but with red and blue swapped, which is exactly the kind of
/// wrong that survives a casual look.
fn convert_line(src: &[u8], dst: &mut [u8], bpp: u16, width: usize) {
    let bytes = match bpp {
        8 => 1,
        15 | 16 => 2,
        24 => 3,
        _ => 4,
    };
    for x in 0..width {
        let s = x * bytes;
        let d = x * BPP;
        if s + bytes > src.len() || d + BPP > dst.len() {
            break;
        }
        let (r, g, b) = match bpp {
            // 5-6-5 packed little-endian, expanded so that all-ones maps to
            // 255 rather than 248 — a gradient that never quite reaches white
            // is the giveaway for shifting alone.
            16 => {
                let v = u16::from_le_bytes([src[s], src[s + 1]]);
                let r = ((v >> 11) & 0x1F) as u8;
                let g = ((v >> 5) & 0x3F) as u8;
                let b = (v & 0x1F) as u8;
                ((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2))
            }
            // 5-5-5 with the top bit unused.
            15 => {
                let v = u16::from_le_bytes([src[s], src[s + 1]]);
                let r = ((v >> 10) & 0x1F) as u8;
                let g = ((v >> 5) & 0x1F) as u8;
                let b = (v & 0x1F) as u8;
                ((r << 3) | (r >> 2), (g << 3) | (g >> 2), (b << 3) | (b >> 2))
            }
            // Eight-bit modes are palette-indexed, and the palette lives in
            // the DAC, which is not modelled yet. Nothing a desktop uses asks
            // for one — Linux and Windows both pick a direct-colour mode — so
            // rather than invent colours this shows intensity and stays
            // legible until the DAC exists.
            8 => (src[s], src[s], src[s]),
            // Three and four byte modes are both blue-green-red in memory;
            // the fourth byte is padding, not alpha to blend with.
            _ => (src[s + 2], src[s + 1], src[s]),
        };
        dst[d] = r;
        dst[d + 1] = g;
        dst[d + 2] = b;
    }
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

/// Which bit of a HID mouse report a button is.
fn mouse_bit(b: sdl2::mouse::MouseButton) -> u8 {
    use sdl2::mouse::MouseButton::*;
    match b {
        Left => 1,
        Right => 2,
        Middle => 4,
        _ => 0,
    }
}

/// Map an SDL scancode to a USB HID usage, from the keyboard usage page.
///
/// These are not the XT codes with a different spelling: the two tables were
/// drawn up decades apart and agree almost nowhere. USB numbers the letters
/// from `a` at 4 in alphabetical order, which the XT set does not, and puts
/// the modifiers in a block of their own at 0xE0 so a report can carry them
/// as a bitmap.
fn sdl_to_hid(sc: sdl2::keyboard::Scancode) -> Option<u8> {
    use sdl2::keyboard::Scancode::*;
    Some(match sc {
        A => 0x04, B => 0x05, C => 0x06, D => 0x07, E => 0x08, F => 0x09,
        G => 0x0A, H => 0x0B, I => 0x0C, J => 0x0D, K => 0x0E, L => 0x0F,
        M => 0x10, N => 0x11, O => 0x12, P => 0x13, Q => 0x14, R => 0x15,
        S => 0x16, T => 0x17, U => 0x18, V => 0x19, W => 0x1A, X => 0x1B,
        Y => 0x1C, Z => 0x1D,
        Num1 => 0x1E, Num2 => 0x1F, Num3 => 0x20, Num4 => 0x21, Num5 => 0x22,
        Num6 => 0x23, Num7 => 0x24, Num8 => 0x25, Num9 => 0x26, Num0 => 0x27,
        Return => 0x28,
        Escape => 0x29,
        Backspace => 0x2A,
        Tab => 0x2B,
        Space => 0x2C,
        Minus => 0x2D,
        Equals => 0x2E,
        LeftBracket => 0x2F,
        RightBracket => 0x30,
        Backslash => 0x31,
        Semicolon => 0x33,
        Apostrophe => 0x34,
        Grave => 0x35,
        Comma => 0x36,
        Period => 0x37,
        Slash => 0x38,
        CapsLock => 0x39,
        F1 => 0x3A, F2 => 0x3B, F3 => 0x3C, F4 => 0x3D, F5 => 0x3E, F6 => 0x3F,
        F7 => 0x40, F8 => 0x41, F9 => 0x42, F10 => 0x43, F11 => 0x44, F12 => 0x45,
        PrintScreen => 0x46,
        ScrollLock => 0x47,
        Pause => 0x48,
        Insert => 0x49,
        Home => 0x4A,
        PageUp => 0x4B,
        Delete => 0x4C,
        End => 0x4D,
        PageDown => 0x4E,
        Right => 0x4F,
        Left => 0x50,
        Down => 0x51,
        Up => 0x52,
        NumLockClear => 0x53,
        KpDivide => 0x54,
        KpMultiply => 0x55,
        KpMinus => 0x56,
        KpPlus => 0x57,
        KpEnter => 0x58,
        Kp1 => 0x59, Kp2 => 0x5A, Kp3 => 0x5B, Kp4 => 0x5C, Kp5 => 0x5D,
        Kp6 => 0x5E, Kp7 => 0x5F, Kp8 => 0x60, Kp9 => 0x61, Kp0 => 0x62,
        KpPeriod => 0x63,
        Application => 0x65,
        // The modifiers, which a report carries as bits rather than in a key
        // slot. Their order here is the order of those bits.
        LCtrl => 0xE0,
        LShift => 0xE1,
        LAlt => 0xE2,
        LGui => 0xE3,
        RCtrl => 0xE4,
        RShift => 0xE5,
        RAlt => 0xE6,
        RGui => 0xE7,
        _ => return None,
    })
}

/// Map an SDL scancode to XT Set 1: whether it needs the `E0` prefix, and the
/// code itself.
///
/// The layout is the original AT keyboard's, and everything added since — the
/// arrow cluster, the editing block above it, the right-hand modifiers, the
/// keypad's divide and enter, the GUI keys — was fitted in by reusing an
/// existing code behind an escape prefix. So the arrows share codes with the
/// keypad's digits and are told apart only by that prefix; a key map that
/// leaves it out gives the guest a `7` where the user pressed `Home`.
fn sdl_to_xt1(sc: sdl2::keyboard::Scancode) -> Option<(bool, u8)> {
    use sdl2::keyboard::Scancode::*;
    // The keys that need the prefix, listed apart so the table below stays a
    // plain list of codes.
    let extended = matches!(
        sc,
        RCtrl
            | RAlt
            | Insert
            | Delete
            | Home
            | End
            | PageUp
            | PageDown
            | Up
            | Down
            | Left
            | Right
            | KpDivide
            | KpEnter
            | LGui
            | RGui
            | Application
    );
    let code = sdl_xt1_code(sc)?;
    Some((extended, code))
}

fn sdl_xt1_code(sc: sdl2::keyboard::Scancode) -> Option<u8> {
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
        F11 => 0x57,
        F12 => 0x58,
        LAlt => 0x38,
        // Right Alt and Right Ctrl share their left counterpart's code and are
        // told apart by the prefix above.
        RAlt => 0x38,
        NumLockClear => 0x45,
        ScrollLock => 0x46,

        // The editing block and arrows, which reuse the keypad's codes.
        Home => 0x47,
        Up => 0x48,
        PageUp => 0x49,
        Left => 0x4B,
        Right => 0x4D,
        End => 0x4F,
        Down => 0x50,
        PageDown => 0x51,
        Insert => 0x52,
        Delete => 0x53,

        // The keypad proper, which uses those same codes without a prefix.
        Kp7 => 0x47,
        Kp8 => 0x48,
        Kp9 => 0x49,
        KpMinus => 0x4A,
        Kp4 => 0x4B,
        Kp5 => 0x4C,
        Kp6 => 0x4D,
        KpPlus => 0x4E,
        Kp1 => 0x4F,
        Kp2 => 0x50,
        Kp3 => 0x51,
        Kp0 => 0x52,
        KpPeriod => 0x53,
        KpMultiply => 0x37,
        KpDivide => 0x35,
        KpEnter => 0x1C,

        LGui => 0x5B,
        RGui => 0x5C,
        Application => 0x5D,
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
mod key_tests {
    use super::*;
    use sdl2::keyboard::Scancode;

    /// The arrows and the editing block share their codes with the keypad and
    /// are told apart only by the escape prefix. Without it the guest is given
    /// a digit where the user pressed a cursor key — which does not look like
    /// a missing key, it looks like the wrong one.
    #[test]
    fn the_arrows_are_extended_and_the_keypad_is_not() {
        for (key, code) in [
            (Scancode::Up, 0x48),
            (Scancode::Down, 0x50),
            (Scancode::Left, 0x4B),
            (Scancode::Right, 0x4D),
            (Scancode::Home, 0x47),
            (Scancode::End, 0x4F),
            (Scancode::Insert, 0x52),
            (Scancode::Delete, 0x53),
        ] {
            assert_eq!(sdl_to_xt1(key), Some((true, code)), "{key:?}");
        }
        for (key, code) in [
            (Scancode::Kp8, 0x48),
            (Scancode::Kp2, 0x50),
            (Scancode::Kp4, 0x4B),
            (Scancode::Kp6, 0x4D),
            (Scancode::Kp7, 0x47),
            (Scancode::Kp1, 0x4F),
            (Scancode::Kp0, 0x52),
            (Scancode::KpPeriod, 0x53),
        ] {
            assert_eq!(sdl_to_xt1(key), Some((false, code)), "{key:?}");
        }
    }

    /// The right-hand modifiers reuse the left ones' codes behind the prefix.
    #[test]
    fn the_right_hand_modifiers_share_their_codes() {
        assert_eq!(sdl_to_xt1(Scancode::LCtrl), Some((false, 0x1D)));
        assert_eq!(sdl_to_xt1(Scancode::RCtrl), Some((true, 0x1D)));
        assert_eq!(sdl_to_xt1(Scancode::LAlt), Some((false, 0x38)));
        assert_eq!(sdl_to_xt1(Scancode::RAlt), Some((true, 0x38)));
    }

    /// Escape is a key the guest gets, not a way to end the machine. It was
    /// the latter, which made it unpressable in anything running inside.
    #[test]
    fn escape_is_a_key() {
        assert_eq!(sdl_to_xt1(Scancode::Escape), Some((false, 0x01)));
    }

    /// A break code is the make code with the top bit set, and keeps its
    /// prefix — a release the guest never sees leaves the key stuck down.
    #[test]
    fn a_release_is_the_make_code_with_the_break_bit() {
        let (extended, code) = sdl_to_xt1(Scancode::Left).unwrap();
        assert!(extended);
        assert_eq!(code | XT_BREAK, 0xCB);
    }

    /// The keys a desktop needs that the original AT keyboard did not have.
    #[test]
    fn the_modern_keys_are_present() {
        for key in [
            Scancode::F11,
            Scancode::F12,
            Scancode::LGui,
            Scancode::PageUp,
            Scancode::PageDown,
            Scancode::KpEnter,
            Scancode::KpDivide,
            Scancode::NumLockClear,
        ] {
            assert!(sdl_to_xt1(key).is_some(), "no code for {key:?}");
        }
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
