//! A running machine's controls, on a socket beside it.
//!
//! A machine is a process, and the things a person does to a machine from
//! outside — look at its screen, type at it, press its power button — have to
//! reach that process from another one: the dashboard, or anything else on
//! this host. So each running machine keeps a directory under the user's
//! runtime directory, named for its process, holding its name and a socket.
//!
//! The socket speaks lines:
//!
//! | request                  | does                                   |
//! |--------------------------|----------------------------------------|
//! | `screen`                 | answers with the frame, below          |
//! | `power`                  | presses the power button               |
//! | `reset`                  | presses the reset button               |
//! | `off`                    | switches the machine off at the wall   |
//! | `window`                 | opens a native window onto the screen  |
//! | `kbd <mods> <usage>...`  | the USB keyboard's state, as a report  |
//! | `sc <byte>...`           | bytes from the PS/2 keyboard, in hex   |
//! | `move <dx> <dy>`         | moves the mouse (after `rel 1`)        |
//! | `pos <x> <y>`            | puts the pointer at x, y of 0..32767   |
//! | `rel <0 or 1>`           | the mouse reports movement, or position|
//! | `buttons <bits>`         | the mouse buttons held                 |
//! | `wheel <n>`              | turns the wheel                        |
//!
//! Everything but `screen` answers `ok` or `err <why>`. A frame is a header
//! line, `gfx <width> <height> <bpp> <stride> <length>` or
//! `text <row> <col> <length>` (`-` for a cursor that is off), and then that
//! many bytes: the pixels as video memory holds them, or the text page's
//! character and attribute pairs.
//!
//! Keystrokes go in both forms, as the window sends them: the machine gives
//! each to whichever keyboard the guest's driver is actually reading.
//!
//! Nothing here is a network service. The directory is the user's own and
//! closed to everyone else, and the socket is a file in it.

use crate::screen::{Frame, Screen};
use beemu_host_ui::InputEvent;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::mpsc::Sender;
use std::sync::Arc;

/// What only the machine's own loop can do, because it owns the devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// Press the power button: the guest is asked to shut down.
    PowerButton,
    /// Press the reset button.
    Reset,
    /// Cut the power, without asking the guest.
    PowerOff,
    /// Write the interrupt controllers' state to the log: what to look at
    /// when the guest has stopped answering a device it is still running.
    Interrupts,
}

/// Where every running machine keeps its controls.
pub fn runtime_dir() -> PathBuf {
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(d) => PathBuf::from(d).join("beemu"),
        // SAFETY: getuid cannot fail.
        None => std::env::temp_dir().join(format!("beemu-{}", unsafe { libc::getuid() })),
    }
}

/// A machine's controls, open for as long as this value lives.
pub struct Controls {
    dir: PathBuf,
}

impl Controls {
    /// Open this process's controls.
    pub fn open(
        screen: Arc<Screen>,
        input: Sender<InputEvent>,
        commands: Sender<Command>,
        frame_interval: std::time::Duration,
    ) -> io::Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        let base = runtime_dir();
        std::fs::create_dir_all(&base)?;
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700))?;
        let dir = base.join(std::process::id().to_string());
        std::fs::create_dir_all(&dir)?;
        let name = std::env::var("BEEMU_NAME").unwrap_or_else(|_| "beemu".into());
        std::fs::write(dir.join("name"), &name)?;
        // A machine restarting itself is the same process, exec'd again, and
        // finds its old socket still there; binding would fail on it.
        let sock = dir.join("ctl");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock)?;
        std::thread::Builder::new()
            .name("controls".into())
            .spawn(move || {
                for conn in listener.incoming().flatten() {
                    let (s, i, c) = (screen.clone(), input.clone(), commands.clone());
                    std::thread::spawn(move || serve(conn, s, &i, &c, frame_interval));
                }
            })?;
        Ok(Self { dir })
    }
}

impl Drop for Controls {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn serve(
    conn: UnixStream,
    screen: Arc<Screen>,
    input: &Sender<InputEvent>,
    commands: &Sender<Command>,
    frame_interval: std::time::Duration,
) {
    let Ok(mut out) = conn.try_clone() else { return };
    let reader = BufReader::new(conn);
    for line in reader.lines() {
        let Ok(line) = line else { return };
        let reply = match line.trim() {
            "screen" => {
                if write_frame(&mut out, &screen.frame()).is_err() {
                    return;
                }
                continue;
            }
            // A native window onto the running machine: the same one a
            // machine started with a display has, drawing straight from video
            // memory. The browser's console copies every frame through HTTP
            // and is a long way behind it. Closing it leaves the machine
            // running; asking again while one is open does nothing.
            "window" => {
                let (s, i) = (screen.clone(), input.clone());
                std::thread::Builder::new()
                    .name("window".into())
                    .spawn(move || crate::screen::run(s, i, frame_interval, false))
                    .map(|_| ())
                    .map_err(|e| e.to_string())
            }
            other => match request(other) {
                Ok(Request::Command(c)) => send(commands, c),
                Ok(Request::Input(evs)) => {
                    let r = evs.into_iter().try_for_each(|e| send(input, e));
                    screen.input_queued();
                    r
                }
                Err(e) => Err(e),
            },
        };
        let text = match reply {
            Ok(()) => "ok\n".to_string(),
            Err(e) => format!("err {e}\n"),
        };
        if out.write_all(text.as_bytes()).is_err() {
            return;
        }
    }
}

fn send<T>(to: &Sender<T>, what: T) -> Result<(), String> {
    to.send(what).map_err(|_| "the machine has stopped".to_string())
}

/// A request, understood.
#[derive(Debug, PartialEq)]
enum Request {
    Command(Command),
    Input(Vec<InputEvent>),
}

fn request(line: &str) -> Result<Request, String> {
    let mut words = line.split_whitespace();
    let verb = words.next().unwrap_or_default();
    let nums = |words: std::str::SplitWhitespace, radix: u32| -> Result<Vec<i64>, String> {
        words
            .map(|w| i64::from_str_radix(w, radix).map_err(|_| format!("not a number: {w}")))
            .collect()
    };
    Ok(match verb {
        "power" => Request::Command(Command::PowerButton),
        "reset" => Request::Command(Command::Reset),
        "off" => Request::Command(Command::PowerOff),
        "irqchip" => Request::Command(Command::Interrupts),
        "kbd" => {
            let n = nums(words, 10)?;
            let (&mods, held) = n.split_first().ok_or("kbd needs the modifiers")?;
            let mut keys = [0u8; 6];
            for (k, &u) in keys.iter_mut().zip(held) {
                *k = u as u8;
            }
            Request::Input(vec![InputEvent::KeyboardReport { modifiers: mods as u8, keys }])
        }
        "sc" => Request::Input(nums(words, 16)?.into_iter().map(|b| InputEvent::Scancode(b as u8)).collect()),
        "move" => match nums(words, 10)?[..] {
            [dx, dy] => Request::Input(vec![InputEvent::MouseMove { dx: dx as i32, dy: dy as i32 }]),
            _ => return Err("move needs dx and dy".into()),
        },
        "pos" => match nums(words, 10)?[..] {
            [x, y] => Request::Input(vec![InputEvent::MousePosition {
                x: x.clamp(0, 32767) as u16,
                y: y.clamp(0, 32767) as u16,
            }]),
            _ => return Err("pos needs x and y".into()),
        },
        "buttons" => match nums(words, 10)?[..] {
            [b] => Request::Input(vec![InputEvent::MouseButtons(b as u8)]),
            _ => return Err("buttons needs one number".into()),
        },
        "rel" => match nums(words, 10)?[..] {
            [on] => Request::Input(vec![InputEvent::MouseRelative(on != 0)]),
            _ => return Err("rel needs 0 or 1".into()),
        },
        "wheel" => match nums(words, 10)?[..] {
            [w] => Request::Input(vec![InputEvent::MouseWheel(w as i32)]),
            _ => return Err("wheel needs one number".into()),
        },
        other => return Err(format!("unknown request {other:?}")),
    })
}

fn write_frame(out: &mut impl Write, f: &Frame) -> io::Result<()> {
    match f {
        Frame::Graphics { width, height, bpp, stride, pixels } => {
            writeln!(out, "gfx {width} {height} {bpp} {stride} {}", pixels.len())?;
            out.write_all(pixels)
        }
        Frame::Text { cells, cursor } => {
            let (r, c) = match cursor {
                Some((r, c)) => (r.to_string(), c.to_string()),
                None => ("-".into(), "-".into()),
            };
            writeln!(out, "text {r} {c} {}", cells.len())?;
            out.write_all(cells)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_are_understood() {
        assert_eq!(request("power"), Ok(Request::Command(Command::PowerButton)));
        assert_eq!(request("off"), Ok(Request::Command(Command::PowerOff)));
        assert_eq!(
            request("kbd 2 4 5"),
            Ok(Request::Input(vec![InputEvent::KeyboardReport {
                modifiers: 2,
                keys: [4, 5, 0, 0, 0, 0]
            }]))
        );
        assert_eq!(
            request("sc e0 48"),
            Ok(Request::Input(vec![InputEvent::Scancode(0xE0), InputEvent::Scancode(0x48)]))
        );
        assert_eq!(
            request("move -3 7"),
            Ok(Request::Input(vec![InputEvent::MouseMove { dx: -3, dy: 7 }]))
        );
        assert_eq!(request("rel 1"), Ok(Request::Input(vec![InputEvent::MouseRelative(true)])));
        assert!(request("move 1").is_err());
        assert!(request("launch missiles").is_err());
    }

    #[test]
    fn a_text_frame_says_where_the_cursor_is() {
        let mut out = Vec::new();
        write_frame(&mut out, &Frame::Text { cells: vec![b'A', 7], cursor: Some((3, 4)) }).unwrap();
        assert_eq!(out, b"text 3 4 2\nA\x07");
        let mut out = Vec::new();
        write_frame(&mut out, &Frame::Text { cells: vec![], cursor: None }).unwrap();
        assert_eq!(out, b"text - - 0\n");
    }
}
