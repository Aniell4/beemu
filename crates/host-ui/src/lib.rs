//! Host frontend: an SDL2 window rendering the VGA text buffer, with a
//! terminal fallback if SDL or the font can't be initialized.
//!
//! Phase 0 renders a *snapshot*: the CPU runs to completion (until `HLT`),
//! then the display opens with the final framebuffer and stays until the user
//! closes the window. Interactive (concurrent CPU + display) mode arrives in
//! Phase 1 when the guest handles keyboard input.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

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

/// Render the current VGA text buffer. Always dumps to the terminal first (so
/// output is visible in headless contexts), then opens an SDL window unless
/// `BEEMU_HEADLESS` is set.
pub fn run(vga: Rc<RefCell<VgaText>>) {
    run_terminal(&vga);
    if std::env::var("BEEMU_HEADLESS").is_ok() {
        return;
    }
    match try_sdl(&vga) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("beemu: SDL display unavailable ({e}).");
        }
    }
}

fn try_sdl(vga: &Rc<RefCell<VgaText>>) -> Result<(), String> {
    let sdl = sdl2::init().map_err(|e| e.to_string())?;
    let video = sdl.video().map_err(|e| e.to_string())?;

    // Cell geometry. 9x16 monospace cells, scaled up 2x for readability.
    const CELL_W: u32 = 9;
    const CELL_H: u32 = 16;
    const SCALE: u32 = 2;
    let win_w = VGA_TEXT_COLS as u32 * CELL_W * SCALE;
    let win_h = VGA_TEXT_ROWS as u32 * CELL_H * SCALE;

    let window = video
        .window("beemu", win_w, win_h)
        .position_centered()
        .build()
        .map_err(|e| e.to_string())?;
    let mut canvas = window
        .into_canvas()
        .build()
        .map_err(|e| e.to_string())?;

    let ttf = sdl2::ttf::init().map_err(|e| e.to_string())?;
    let font = find_font()?
        .and_then(|p| ttf.load_font(p, CELL_H as u16).ok())
        .ok_or("no monospace font found")?;

    let texture_creator = canvas.texture_creator();

    // Render the snapshot once.
    let buf = vga.borrow().buffer().to_vec();
    canvas.set_draw_color(sdl2::pixels::Color::BLACK);
    canvas.clear();
    for row in 0..VGA_TEXT_ROWS {
        for col in 0..VGA_TEXT_COLS {
            let i = (row * VGA_TEXT_COLS + col) * 2;
            let ch = buf[i];
            let attr = buf[i + 1];
            let fg = VGA_PALETTE[(attr & 0x0F) as usize];
            let bg = VGA_PALETTE[(attr >> 4) as usize];
            let dst = sdl2::rect::Rect::new(
                (col as u32 * CELL_W * SCALE) as i32,
                (row as u32 * CELL_H * SCALE) as i32,
                CELL_W * SCALE,
                CELL_H * SCALE,
            );
            canvas.set_draw_color(sdl2::pixels::Color::RGB(bg.0, bg.1, bg.2));
            canvas.fill_rect(dst).map_err(|e| e.to_string())?;
            if ch.is_ascii_graphic() || ch == b' ' {
                let surface = font
                    .render_char(ch as char)
                    .blended(sdl2::pixels::Color::RGB(fg.0, fg.1, fg.2))
                    .map_err(|e| e.to_string())?;
                let tex = texture_creator
                    .create_texture_from_surface(&surface)
                    .map_err(|e| e.to_string())?;
                let dest = sdl2::rect::Rect::new(
                    dst.x(),
                    dst.y(),
                    surface.width() * SCALE,
                    surface.height() * SCALE,
                );
                canvas.copy(&tex, None, Some(dest)).map_err(|e| e.to_string())?;
            }
        }
    }
    canvas.present();

    // Hold the window until the user closes it or presses Escape.
    let mut events = sdl.event_pump().map_err(|e| e.to_string())?;
    'running: loop {
        for ev in events.poll_iter() {
            match ev {
                sdl2::event::Event::Quit { .. }
                | sdl2::event::Event::KeyDown {
                    keycode: Some(sdl2::keyboard::Keycode::Escape),
                    ..
                } => break 'running,
                _ => {}
            }
        }
        std::thread::sleep(Duration::from_millis(16));
    }
    Ok(())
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

fn run_terminal(vga: &Rc<RefCell<VgaText>>) {
    let borrow = vga.borrow();
    let buf = borrow.buffer();
    println!("--- beemu VGA text ({VGA_TEXT_COLS}x{VGA_TEXT_ROWS}) ---");
    for row in 0..VGA_TEXT_ROWS {
        let mut line = String::with_capacity(VGA_TEXT_COLS);
        for col in 0..VGA_TEXT_COLS {
            let i = (row * VGA_TEXT_COLS + col) * 2;
            let ch = buf[i];
            line.push(if ch.is_ascii_graphic() || ch == b' ' {
                ch as char
            } else {
                ' '
            });
        }
        println!("{line}");
    }
}
