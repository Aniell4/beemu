//! beemu — the VM binary. Wires memory, devices, CPU, timing, and the host
//! display into an interactive machine.
//!
//! Usage:
//!   beemu                     — boot the built-in Phase 3 kernel
//!   beemu <disk-image>        — boot from a disk image file (raw or ISO)
//!   BEEMU_HEADLESS=1 beemu    — headless mode (terminal output, no SDL window)

use beemu::bios;
use beemu::linux_boot;

use std::cell::{Cell, RefCell};
use std::env;
use std::rc::Rc;
use std::time::{Duration, Instant};

use beemu_cpu::{CpuBackend, CpuError, Interpreter, StopReason};
use beemu_devices::{Hpet, IntelHostBridge, IoApic, IrqController, Kbc8042, Lapic, PciHostBridge, Pic, Pit, Port61, Rtc, Uart16550};
use beemu_gpu::{VgaText, VGA_CRTC_BASE, VGA_TEXT_BASE, VGA_TEXT_LEN};
use beemu_host_ui::{run_terminal, Display, InputEvent};
use beemu_mem::{PhysBus, Pio, PioBus, PioBusImpl};
use beemu_platform::MachineProfile;
use beemu_timing::VirtualClock;

use bios::BiosServices;
use beemu_cpu::regs::{RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15};

/// How much memory the machine is holding, as opposed to how much the host
/// has given it.
///
/// A machine that grows without bound looks, from outside, exactly like one
/// whose guest is using its memory — and the guest's memory is supposed to be
/// large. Counting what this process itself holds separates the two, which is
/// the difference between "the guest asked for three gigabytes" and "the
/// emulator is leaking and will be killed in ninety seconds".
mod heap {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LIVE: AtomicUsize = AtomicUsize::new(0);

    pub struct Counted;

    // SAFETY: every method forwards to the system allocator unchanged; the
    // counters are the only addition and do not affect the returned pointers.
    unsafe impl GlobalAlloc for Counted {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            LIVE.fetch_add(layout.size(), Ordering::Relaxed);
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            LIVE.fetch_add(new_size.wrapping_sub(layout.size()), Ordering::Relaxed);
            unsafe { System.realloc(ptr, layout, new_size) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            LIVE.fetch_add(layout.size(), Ordering::Relaxed);
            unsafe { System.alloc_zeroed(layout) }
        }
    }

    /// Bytes this process is holding, not counting the guest's own memory —
    /// that is mapped from the kernel and never passes through here.
    pub fn live_bytes() -> usize {
        LIVE.load(Ordering::Relaxed)
    }
}

#[global_allocator]
static ALLOCATOR: heap::Counted = heap::Counted;

/// Embedded Phase-3 kernel (fallback when no disk image is provided).
const PHASE3_MBR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/phase3.bin"));

/// Real-mode MBR load address.
const MBR_LOAD: u64 = 0x7C00;

/// How large the hard disk claims to be when one is not sized explicitly.
/// It costs nothing until written, so the number only has to be big enough
/// not to get in the way.
const DEFAULT_DISK_GIB: u64 = 16;

/// Read `n` bytes from `offset` in a file, without reading anything else.
///
/// Used to look at the handful of structures on an installation medium that
/// say where its boot image is. Those are sixteen bytes in a file that may be
/// five gigabytes, and reading the file to find them is the difference
/// between a machine that starts at once and one that spends a minute and
/// five gigabytes of memory before it begins.
fn read_at(path: &str, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; n];
    let mut got = 0;
    while got < n {
        match f.read(&mut buf[got..])? {
            0 => break,
            k => got += k,
        }
    }
    buf.truncate(got);
    Ok(buf)
}

/// Read at most `n` bytes from the front of a file, without minding that it
/// may be shorter — or very much longer.
fn read_prefix(path: &str, n: usize) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; n];
    let mut got = 0;
    while got < n {
        match f.read(&mut buf[got..])? {
            0 => break,
            k => got += k,
        }
    }
    buf.truncate(got);
    Ok(buf)
}

/// The disk on the SATA controller, if one was asked for.
fn sata_disk() -> Option<Box<dyn beemu_devices::disk::Disk>> {
    use beemu_devices::disk::{Disk, SparseImage, SECTOR};
    let path = env::var("BEEMU_SATA").ok()?;
    let gib: u64 = env::var("BEEMU_SATA_GIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_DISK_GIB);
    match SparseImage::open(std::path::Path::new(&path), gib * 1024 * 1024 * 1024 / SECTOR) {
        Ok(image) => {
            let have = image.sectors() * SECTOR / (1024 * 1024 * 1024);
            let used = image.allocated_bytes().unwrap_or(0) / (1024 * 1024);
            println!("beemu: sata {path} ({have} GiB, {used} MiB in use)");
            Some(Box::new(image))
        }
        Err(e) => {
            eprintln!("beemu: cannot open the SATA image {path}: {e}");
            None
        }
    }
}

/// Another hard disk, named by `BEEMU_DISK`.
///
/// This was the disk on the secondary IDE channel when the machine had IDE
/// channels. It is a SATA disk like the other now, and the variable is kept
/// so that a machine defined with it still has its disk. `BEEMU_DISK_GIB`
/// sizes a new image — an existing one keeps the size it already has, since
/// the guest has a partition table describing that size.
fn second_disk() -> Option<Box<dyn beemu_devices::disk::Disk>> {
    let path = env::var("BEEMU_DISK").ok()?;
    let gib: u64 = env::var("BEEMU_DISK_GIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_DISK_GIB);
    let sectors = gib * 1024 * 1024 * 1024 / beemu_devices::disk::SECTOR;

    match beemu_devices::disk::SparseImage::open(std::path::Path::new(&path), sectors) {
        Ok(image) => {
            use beemu_devices::disk::Disk;
            let have = image.sectors() * beemu_devices::disk::SECTOR / (1024 * 1024 * 1024);
            let used = image.allocated_bytes().unwrap_or(0) / (1024 * 1024);
            println!("beemu: disk {path} ({have} GiB, {used} MiB in use)");
            Some(Box::new(image))
        }
        Err(e) => {
            eprintln!("beemu: cannot open the disk image {path}: {e}");
            None
        }
    }
}

/// What the display adapter says it is.
///
/// The class code is what decides the adapter's *role* — every operating
/// system finds its primary display by looking for a VGA-compatible
/// controller — but the vendor and device decide which driver tries to bind,
/// and that is a real trade-off rather than a free choice.
///
/// Claiming to be the integrated graphics of the machine profile beemu
/// otherwise presents would be the most convincing answer, and it is the wrong
/// one: Windows and Linux would both load the vendor's real driver, which
/// would then talk to a command engine, display pipes and power wells that are
/// not there. A display that is claimed and then not driven is a black screen.
///
/// So the adapter answers as a real card that no current driver claims: a
/// Tseng Labs ET6000, a PCI VGA card with a VESA BIOS and a linear
/// framebuffer, which is all this adapter is either. Windows has no driver
/// for it and runs it with its Basic Display Adapter; Linux has none in the
/// kernel and runs it through the firmware's framebuffer. Both are the
/// generic VESA path, which is the path this adapter actually implements.
///
/// It used to answer as `1234:1111`, which gets Linux's `bochs-drm` and real
/// kernel modesetting for nothing — and is the identity of an emulator's
/// display, readable by anything that lists the bus. `BEEMU_GPU_ID=1234:1111`
/// brings that back for a guest where modesetting matters more than what the
/// machine admits to.
const DISPLAY_VENDOR: u16 = 0x100C;
const DISPLAY_DEVICE: u16 = 0x3208;

/// The display's identity, with `BEEMU_GPU_ID=vvvv:dddd` overriding it.
fn display_identity() -> (u16, u16) {
    let Ok(text) = std::env::var("BEEMU_GPU_ID") else {
        return (DISPLAY_VENDOR, DISPLAY_DEVICE);
    };
    match parse_pci_id(&text) {
        Some(id) => id,
        None => {
            eprintln!("beemu: BEEMU_GPU_ID={text} is not vvvv:dddd in hex; ignoring it");
            (DISPLAY_VENDOR, DISPLAY_DEVICE)
        }
    }
}

/// A PCI identity written the way `lspci -n` prints one.
fn parse_pci_id(text: &str) -> Option<(u16, u16)> {
    let (vendor, device) = text.trim().split_once(':')?;
    Some((
        u16::from_str_radix(vendor, 16).ok()?,
        u16::from_str_radix(device, 16).ok()?,
    ))
}

/// Safety cap per batch of instructions before yielding to the event loop.
const BATCH_SIZE: u64 = 500_000;
/// Safety cap so a runaway guest can't loop forever.
const MAX_INSTRUCTIONS: u64 = 10_000_000_000;
/// Target frame rate for display updates.
const FRAME_INTERVAL: Duration = Duration::from_millis(16);

/// PCI mechanism-1 config address / data ports.
const PCI_CONFIG_ADDRESS: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

/// RAM size for disk-image boot (256 MB).
const RAM_SIZE_DISK: usize = 256 * 1024 * 1024;
/// RAM size for built-in kernel boot (4 MB — enough for page tables).
const RAM_SIZE_BUILTIN: usize = 4 * 1024 * 1024;
/// RAM size for direct kernel bring-up (512 MB — room to decompress + initrd).
const RAM_SIZE_KERNEL: usize = 512 * 1024 * 1024;

/// Whether an image is an ISO 9660 filesystem — the "CD001" identifier in the
/// primary volume descriptor at sector 16 of a 2048-byte-sectored medium.
fn is_iso9660(image: &[u8]) -> bool {
    image.len() >= 0x8801 && &image[0x8001..0x8006] == b"CD001"
}

/// Set-1 scancode for a printable character, or `None` if it has no key.
///
/// Only the unshifted keys a login needs are covered — the point is to be able
/// to drive a console session without a window, so a headless run can prove
/// that a keystroke reaches a getty and comes back as an echoed character.
fn scancode_for(c: char) -> Option<(u8, bool)> {
    const ROWS: [(&str, u8); 4] = [
        ("1234567890-=", 0x02),
        ("qwertyuiop[]", 0x10),
        ("asdfghjkl;'", 0x1E),
        ("zxcvbnm,./", 0x2C),
    ];
    for (row, base) in ROWS {
        if let Some(i) = row.find(c.to_ascii_lowercase()) {
            return Some((base + i as u8, c.is_ascii_uppercase()));
        }
    }
    // The shifted characters, which share a key with an unshifted one. These
    // were missing, and their absence was silent: a character with no
    // scancode is skipped, so a typed command arrived subtly different from
    // the one written. `ls /sys/bus/pci/devices/*/uevent` became
    // `ls /sys/bus/pci/devices//uevent`, and a path with a colon in it lost
    // the colon — which reads as the guest being wrong rather than the
    // keyboard being incomplete.
    const SHIFTED: [(char, u8); 21] = [
        ('!', 0x02),
        ('@', 0x03),
        ('#', 0x04),
        ('$', 0x05),
        ('%', 0x06),
        ('^', 0x07),
        ('&', 0x08),
        ('*', 0x09),
        ('(', 0x0A),
        (')', 0x0B),
        ('_', 0x0C),
        ('+', 0x0D),
        ('{', 0x1A),
        ('}', 0x1B),
        (':', 0x27),
        ('"', 0x28),
        ('~', 0x29),
        ('|', 0x2B),
        ('<', 0x33),
        ('>', 0x34),
        ('?', 0x35),
    ];
    if let Some((_, sc)) = SHIFTED.iter().find(|(k, _)| *k == c) {
        return Some((*sc, true));
    }
    match c {
        '\n' => Some((0x1C, false)), // Enter
        ' ' => Some((0x39, false)),
        '\t' => Some((0x0F, false)),
        '`' => Some((0x29, false)),
        '\\' => Some((0x2B, false)),
        _ => None,
    }
}

#[cfg(test)]
mod key_tests {
    use super::scancode_for;

    /// Keys with names, and modifiers on them. Without these a script cannot
    /// press the ones that have no character, which is how an installer's
    /// console is opened and how a list is moved through.
    #[test]
    fn named_keys_and_modifiers_parse() {
        use super::parse_keys;
        let keys = parse_keys("{SHIFT+F10}a{UP}{ENTER}{ALT+N}");
        assert_eq!(keys.len(), 5);
        assert_eq!(keys[0].code, 0x44, "F10");
        assert!(keys[0].shift, "with shift held");
        assert!(!keys[0].extended);
        // A plain letter with a modifier on it: how a button named by its own
        // underlined letter is pressed.
        assert_eq!(keys[4].code, 0x31, "the letter n");
        assert!(keys[4].alt, "with alt held");
        assert_eq!(keys[1].code, 0x1E, "the letter a");
        assert_eq!(keys[2].code, 0x48, "up");
        assert!(keys[2].extended, "sent with the prefix byte");
        assert_eq!(keys[3].code, 0x1C, "enter");

        // The key that opens a desktop's run box, and control.
        let run = parse_keys("{WIN+R}{CTRL+C}");
        assert!(run[0].win && !run[0].ctrl, "the Windows key, alone");
        assert_eq!(run[0].code, 0x13, "with the letter r");
        assert!(run[1].ctrl && !run[1].win);

        // A brace that opens nothing is text, not a swallowed key.
        assert_eq!(parse_keys("a{b").len(), 3);
        // And an unknown name is dropped rather than typed as its letters.
        assert!(parse_keys("{NOSUCHKEY}").is_empty());
    }

    /// Both keyboards have to be able to press the same key, because which one
    /// the guest is listening to is the guest's choice and not the script's.
    #[test]
    fn every_scripted_key_exists_on_both_keyboards() {
        use super::{parse_keys, usage_for_scancode};
        let script = "abcz019-=[];',./ \n\t`\\{F1}{F10}{F12}{UP}{DOWN}{LEFT}{RIGHT}{ESC}{TAB}{DEL}{HOME}{END}{BKSP}";
        let keys = parse_keys(script);
        assert!(keys.len() > 25, "the script produced keys");
        for k in keys {
            assert!(
                usage_for_scancode(k.code).is_some(),
                "scan code {:#04x} has no USB equivalent",
                k.code
            );
        }
    }

    /// Every character a test might type has to have a key. One that does not
    /// is dropped in silence, and the command the guest runs is not the one
    /// that was written.
    #[test]
    fn the_characters_shell_commands_need_all_have_keys() {
        for c in "abcxyz0189-=[];',./ \n\t`\\!@#$%^&*()_+{}:\"~|<>?".chars() {
            assert!(scancode_for(c).is_some(), "no key for {c:?}");
        }
    }

    /// Shifted characters share a key with an unshifted one, and must say so.
    #[test]
    fn shifted_characters_share_their_keys() {
        for (shifted, plain) in [('*', '8'), (':', ';'), ('|', '\\'), ('?', '/')] {
            let (a, shift) = scancode_for(shifted).unwrap();
            let (b, _) = scancode_for(plain).unwrap();
            assert_eq!(a, b, "{shifted:?} and {plain:?} are the same key");
            assert!(shift, "{shifted:?} needs shift");
        }
    }
}

/// Queue `text` as keystrokes in the keyboard controller: each character as a
/// make/break pair, shifted where the character needs it.
fn type_text(kbc: &Rc<RefCell<Kbc8042>>, text: &str) {
    for k in parse_keys(text) {
        send_key(kbc, k);
    }
}

/// Press and release one key on the keyboard controller.
fn send_key(kbc: &Rc<RefCell<Kbc8042>>, k: Key) {
    const LEFT_SHIFT: u8 = 0x2A;
    const EXTENDED: u8 = 0xE0;
    if k.code == 0 {
        return; // a wait
    }
    const LEFT_ALT: u8 = 0x38;
    const LEFT_CTRL: u8 = 0x1D;
    const LEFT_WIN: u8 = 0x5B;
    let mut kbc = kbc.borrow_mut();
    if k.shift {
        kbc.push_scancode(LEFT_SHIFT);
    }
    if k.alt {
        kbc.push_scancode(LEFT_ALT);
    }
    if k.ctrl {
        kbc.push_scancode(LEFT_CTRL);
    }
    if k.win {
        // One of the keys added later, so it carries the prefix too.
        kbc.push_scancode(EXTENDED);
        kbc.push_scancode(LEFT_WIN);
    }
    // The prefix goes with each half of the key, press and release alike.
    if k.extended {
        kbc.push_scancode(EXTENDED);
    }
    kbc.push_scancode(k.code);
    if k.extended {
        kbc.push_scancode(EXTENDED);
    }
    kbc.push_scancode(k.code | 0x80);
    if k.win {
        kbc.push_scancode(EXTENDED);
        kbc.push_scancode(LEFT_WIN | 0x80);
    }
    if k.ctrl {
        kbc.push_scancode(LEFT_CTRL | 0x80);
    }
    if k.alt {
        kbc.push_scancode(LEFT_ALT | 0x80);
    }
    if k.shift {
        kbc.push_scancode(LEFT_SHIFT | 0x80);
    }
}

/// One key press, as the keyboard sends it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    /// The set-1 scan code.
    code: u8,
    /// Whether shift is held for it.
    shift: bool,
    /// Whether alt is held for it.
    ///
    /// A user interface names its buttons with an underlined letter and
    /// expects alt and that letter; reaching them by counting tab presses
    /// instead means knowing the tab order of a window nobody here can see.
    alt: bool,
    /// Whether control is held for it.
    ctrl: bool,
    /// Whether the Windows key is held for it.
    ///
    /// The way into a desktop that has no command line on screen: `{WIN+R}`
    /// opens a box that runs whatever is typed next, which is how a script
    /// asks a graphical guest a question and gets the answer written to disk.
    win: bool,
    /// Whether it is one of the keys the original layout had no code for and
    /// which are sent with a prefix byte.
    extended: bool,
}

/// Turn a script into keys.
///
/// Plain characters are themselves; anything in braces is a key with a name —
/// `{F10}`, `{UP}`, `{ESC}` — optionally with modifiers, as `{SHIFT+F10}`.
/// Without this there is no way to type the keys that have no character, and
/// those are most of what drives an installer: the function keys that open a
/// console, the arrows that move a selection.
fn parse_keys(script: &str) -> Vec<Key> {
    let mut out = Vec::new();
    let mut rest = script;
    while !rest.is_empty() {
        if let Some(tail) = rest.strip_prefix('{') {
            if let Some(end) = tail.find('}') {
                let (name, after) = tail.split_at(end);
                rest = &after[1..];
                let mut shift = false;
                let mut alt = false;
                let mut ctrl = false;
                let mut win = false;
                let mut key = name;
                for part in name.split('+') {
                    if part.eq_ignore_ascii_case("shift") {
                        shift = true;
                    } else if part.eq_ignore_ascii_case("alt") {
                        alt = true;
                    } else if part.eq_ignore_ascii_case("ctrl") {
                        ctrl = true;
                    } else if part.eq_ignore_ascii_case("win") {
                        win = true;
                    } else {
                        key = part;
                    }
                }
                // A named key, or a plain character with modifiers on it —
                // `{ALT+N}` is how a button gets pressed by its own name.
                let found = named_key(key).or_else(|| {
                    let c = key.chars().next()?;
                    (key.chars().count() == 1)
                        .then(|| scancode_for(c).map(|(code, _)| (code, false)))
                        .flatten()
                });
                if let Some((code, extended)) = found {
                    out.push(Key { code, shift, alt, ctrl, win, extended });
                }
                continue;
            }
        }
        let c = rest.chars().next().expect("not empty");
        rest = &rest[c.len_utf8()..];
        if let Some((code, shift)) = scancode_for(c) {
            out.push(Key { code, shift, alt: false, ctrl: false, win: false, extended: false });
        }
    }
    out
}

/// The keys that have names rather than characters.
fn named_key(name: &str) -> Option<(u8, bool)> {
    let n = name.to_ascii_uppercase();
    // The function keys, which are numbered but not contiguous: eleven and
    // twelve were added later and sit apart from the first ten.
    if let Some(d) = n.strip_prefix('F') {
        if let Ok(i) = d.parse::<u8>() {
            return match i {
                1..=10 => Some((0x3A + i, false)),
                11 => Some((0x57, false)),
                12 => Some((0x58, false)),
                _ => None,
            };
        }
    }
    match n.as_str() {
        // Not a key: a round spent pressing nothing. Scripts need it because
        // what they drive takes time to appear — a console opens, a page
        // loads — and the alternative is padding with a key that does nothing
        // *here*, which is a key that does something somewhere else. Padding
        // with escape, to wait for a console to open, cancelled the dialog
        // that was going to open it.
        "WAIT" => Some((0, false)),
        "ENTER" | "RETURN" => Some((0x1C, false)),
        "TAB" => Some((0x0F, false)),
        "ESC" => Some((0x01, false)),
        "SPACE" => Some((0x39, false)),
        "BKSP" => Some((0x0E, false)),
        // The arrows and the block above them: the same codes as the keypad,
        // told apart by the prefix byte.
        "UP" => Some((0x48, true)),
        "DOWN" => Some((0x50, true)),
        "LEFT" => Some((0x4B, true)),
        "RIGHT" => Some((0x4D, true)),
        "HOME" => Some((0x47, true)),
        "END" => Some((0x4F, true)),
        "DEL" => Some((0x53, true)),
        _ => None,
    }
}

/// The USB usage code for a set-1 scan code.
///
/// The two numberings have no relation to each other, so this is a table and
/// not a calculation. Only the keys a script can produce are here.
fn usage_for_scancode(code: u8) -> Option<u8> {
    // The rows of the main block, in the order the scan codes run.
    const ROWS: [(u8, &str); 4] = [
        (0x02, "1234567890-="),
        (0x10, "qwertyuiop[]"),
        (0x1E, "asdfghjkl;'"),
        (0x2C, "zxcvbnm,./"),
    ];
    for (base, row) in ROWS {
        if code >= base && ((code - base) as usize) < row.len() {
            let c = row.as_bytes()[(code - base) as usize] as char;
            return usage_for(c).map(|(u, _)| u);
        }
    }
    Some(match code {
        0x01 => 0x29, // escape
        0x0E => 0x2A, // backspace
        0x0F => 0x2B, // tab
        0x1C => 0x28, // enter
        0x29 => 0x35, // grave
        0x2B => 0x31, // backslash
        0x39 => 0x2C, // space
        0x3B..=0x44 => 0x3A + (code - 0x3B), // F1 to F10
        0x57 => 0x44,                        // F11
        0x58 => 0x45,                        // F12
        0x47 => 0x4A,                        // home
        0x48 => 0x52,                        // up
        0x4B => 0x50,                        // left
        0x4D => 0x4F,                        // right
        0x4F => 0x4D,                        // end
        0x50 => 0x51,                        // down
        0x53 => 0x4C,                        // delete
        _ => return None,
    })
}

/// The USB usage code for a character, and whether it needs shift.
///
/// A different numbering from the scan codes above, and unavoidably so: the
/// two keyboards this machine has speak different languages, and which one a
/// guest listens to is the guest's choice.
fn usage_for(c: char) -> Option<(u8, bool)> {
    let plain = |u: u8| Some((u, false));
    match c {
        'a'..='z' => plain(0x04 + (c as u8 - b'a')),
        'A'..='Z' => Some((0x04 + (c as u8 - b'A'), true)),
        '1'..='9' => plain(0x1E + (c as u8 - b'1')),
        '0' => plain(0x27),
        '\n' | '\r' => plain(0x28),
        '\x1b' => plain(0x29),
        '\x08' => plain(0x2A),
        '\t' => plain(0x2B),
        ' ' => plain(0x2C),
        '-' => plain(0x2D),
        '=' => plain(0x2E),
        '[' => plain(0x2F),
        ']' => plain(0x30),
        '\\' => plain(0x31),
        ';' => plain(0x33),
        '\'' => plain(0x34),
        '`' => plain(0x35),
        ',' => plain(0x36),
        '.' => plain(0x37),
        '/' => plain(0x38),
        '!' => Some((0x1E, true)),
        '@' => Some((0x1F, true)),
        '#' => Some((0x20, true)),
        '$' => Some((0x21, true)),
        '%' => Some((0x22, true)),
        '^' => Some((0x23, true)),
        '&' => Some((0x24, true)),
        '*' => Some((0x25, true)),
        '(' => Some((0x26, true)),
        ')' => Some((0x27, true)),
        '_' => Some((0x2D, true)),
        '+' => Some((0x2E, true)),
        ':' => Some((0x33, true)),
        '"' => Some((0x34, true)),
        '?' => Some((0x38, true)),
        _ => None,
    }
}

/// Press and release one key on the USB keyboard.
///
/// Which keyboard a scripted keystroke goes to has to follow the guest. A
/// guest that has bound the USB one is not listening to the 8042 at all, and
/// typing there is not a slow delivery — it is silence, which looks exactly
/// like input being broken.
///
/// The scan code is translated back to a usage code, because the script that
/// produced it does not know or care which keyboard the guest ended up
/// listening to.
fn type_key_usb(usb: &Rc<RefCell<beemu_devices::xhci::Xhci>>, k: Key) {
    const SHIFT: u8 = 0x02; // left shift, in the report's modifier byte
    const ALT: u8 = 0x04;
    if k.code == 0 {
        return; // a wait
    }
    let Some(usage) = usage_for_scancode(k.code) else {
        return;
    };
    const CTRL: u8 = 0x01;
    const WIN: u8 = 0x08;
    let mods = if k.shift { SHIFT } else { 0 }
        | if k.alt { ALT } else { 0 }
        | if k.ctrl { CTRL } else { 0 }
        | if k.win { WIN } else { 0 };
    let mut usb = usb.borrow_mut();
    let kbd = usb.keyboard();
    kbd.push_keyboard(mods, &[usage]);
    kbd.push_keyboard(mods, &[]);
    if mods != 0 {
        kbd.push_keyboard(0, &[]);
    }
}

/// Make the processor's identification describe this processor.
///
/// The leaves come from the host, and two fields in them are the identity of
/// the core that answered rather than a property of the model: the initial
/// APIC identifier in leaf 1, and the wider one leaf 0x0B and 0x1F carry. Left
/// alone they report whichever host core the thread happened to be running on.
///
/// That is wrong twice over. It leaks the host — the value changes between
/// runs, and between one run and the next scheduling decision, which nothing
/// on real hardware does. And it is inconsistent with the local APIC, which
/// answers with the identifier the tables gave it. An operating system that
/// notices calls it a firmware bug and carries on, then programs its interrupt
/// routing to deliver to a processor with the identifier CPUID gave — a
/// processor that does not exist. Every interrupt so routed is simply never
/// delivered, and the guest reports losing them one device at a time.
/// Restart the machine, as pressing its reset button would.
///
/// The machine is built once, inline, on the way to the run loop, and there is
/// no way back to the start of that from here — so the process replaces
/// itself with a fresh copy of itself, which is what a reset does anyway. RAM,
/// device state and the processor all come back as they were at power-on, and
/// nothing can be left behind half-configured, because there is nothing left.
/// The disks persist because they are files.
///
/// An operating system that cannot restart the machine cannot finish
/// installing itself: Windows' installer writes its image, asks for a restart
/// and, told nothing happened, halts — no output, no interrupts, no exits, a
/// blank screen that looks exactly like a crash.
/// Where the firmware keeps what it records about itself, as a linear address.
///
/// Inside the extended BIOS data area, because low memory is not the
/// firmware's: a master boot record relocates itself to 0x0600 and runs from
/// there, so notes kept at 0x0600 are written over the code that is calling
/// in. Must match `DBG_SEG` in the firmware.
const DBG: u64 = 0x9_F800;

/// The machine described on the command line, made into the environment the
/// rest of start-up reads, with only the positional arguments left.
///
/// A command line with no options is returned as it is: the image path alone
/// has always been enough, and everything else came from the environment.
fn machine_command_line(args: Vec<String>) -> Vec<String> {
    if !args.iter().skip(1).any(|a| a.starts_with("--")) {
        return args;
    }
    let mut c = beemu::config::MachineConfig::from_env();
    // Disks named here replace the environment's rather than adding to them.
    // A restart runs this again with the variables the first run exported,
    // and adding would attach every disk twice.
    if args.iter().any(|a| a == "--sata" || a == "--disk") {
        c.disks.clear();
    }
    let rest = c.apply_args(args[1..].to_vec());
    if let Some(bad) = rest.iter().find(|a| a.starts_with("--")) {
        eprintln!("beemu: unknown option {bad}");
        std::process::exit(2);
    }
    c.export_env();
    println!("beemu: {}", c.summary());
    std::iter::once(args[0].clone()).chain(rest).collect()
}

/// Do what a passed-through card has asked for since the last round: map
/// its memory, route its MSI. It needs the virtual machine, which only the
/// run loop has.
/// The source identifier the I/O APIC's interrupts carry, 00:1E.7, as the
/// DMAR names it.
const IOAPIC_SOURCE: u16 = (0x1E << 3) | 7;
/// The passed-through card's requester identifier, behind its root port.
const CARD_SOURCE: u16 = 0x0400;
/// Who drives an I/O APIC pin: beemu's own devices, through the line sink,
/// and the passed-through card's line.
const PIN_DEVICES: u8 = 0;
const PIN_CARD: u8 = 1;

/// Interrupt delivery on a machine whose I/O APIC is beemu's (a KVM split
/// irqchip, for interrupt remapping).
///
/// A pin or a device only records a message; this delivers it, with the bus
/// in hand, because a remapped message names an entry in a table in guest
/// memory. It also keeps the kernel's routing table in step: the kernel
/// reports the EOI of a level-triggered vector only if a route for an I/O
/// APIC pin names it, so the routes are rebuilt — before anything is
/// delivered — whenever a redirection entry, the remapping table, or the
/// card's MSI changes. Delivered first, a level interrupt acknowledged before
/// its route arrived left its pin's remote IRR set for good.
/// Send the messages the NVMe drive has raised: each is its own write to
/// the interrupt window, so it goes through the remapping unit under the
/// drive's name, as the card's does. Looked at after every access and not
/// only after a command, because unmasking a vector that is owed a message
/// sends it, and that is a register write with no command in it.
fn send_drive_messages(
    drive: &RefCell<beemu_devices::nvme::Nvme>,
    bus: &dyn beemu_mem::Bus,
    iommu: &RefCell<beemu::iommu::Iommu>,
    irq: &beemu_kvm::IrqHandle,
) {
    for (address, data) in drive.borrow_mut().take_messages() {
        let remapped = iommu.borrow_mut().remap(bus, address, data, beemu::iommu::RID_NVME);
        if beemu_mem::debug_flag!("BEEMU_IRQDBG") {
            eprintln!("beemu: nvme message {address:#x}/{data:#x} -> {remapped:x?}");
        }
        if let Some((address, data)) = remapped {
            if let Err(e) = irq.signal_msi(address, data) {
                eprintln!("beemu: the drive could not interrupt: {e}");
            }
        }
    }
}

struct SplitIrq {
    ioapic: Rc<RefCell<beemu::ioapic::IoApic>>,
    irq: beemu_kvm::IrqHandle,
    /// The card's MSI as it programmed it, before remapping.
    card_msi: Option<(u64, u32)>,
    card_msi_stale: bool,
    /// The card's line: its pin, the eventfd the host signals when it fires
    /// (and masks it), and the one that unmasks it again.
    card_line: Option<(usize, std::os::fd::RawFd, std::os::fd::RawFd)>,
}

impl SplitIrq {
    /// Deliver what the I/O APIC has raised, re-arm the card's line after
    /// its EOI, and rebuild the routes first if they are stale.
    fn deliver(&mut self, bus: &dyn beemu_mem::Bus, iommu: &RefCell<beemu::iommu::Iommu>) {
        let stale = self.ioapic.borrow_mut().take_routes_stale()
            | iommu.borrow_mut().take_irq_routes_stale()
            | std::mem::take(&mut self.card_msi_stale);
        if stale {
            self.rebuild_routes(bus, iommu);
        }
        let messages = self.ioapic.borrow_mut().take_messages();
        for m in messages {
            let remapped = iommu.borrow_mut().remap(bus, m.address, m.data, IOAPIC_SOURCE);
            if beemu_mem::debug_flag!("BEEMU_IRQDBG") {
                eprintln!(
                    "beemu: pin {} {:#x}/{:#x} -> {remapped:x?}",
                    m.pin, m.address, m.data
                );
            }
            if let Some((address, data)) = remapped {
                if let Err(e) = self.irq.signal_msi(address, data) {
                    eprintln!("beemu: pin {} could not interrupt: {e}", m.pin);
                }
            }
        }
        let resampled = self.ioapic.borrow_mut().take_resampled();
        for (pin, source) in resampled {
            if let Some((card_pin, _, unmask)) = self.card_line {
                if source == PIN_CARD && pin == card_pin {
                    let one = 1u64.to_ne_bytes();
                    // SAFETY: writing eight bytes to an eventfd we own.
                    unsafe { libc::write(unmask, one.as_ptr().cast(), 8) };
                }
            }
        }
    }

    /// The card's line fired: hold its pin until the guest acknowledges it.
    fn poll_card_line(&mut self) {
        let Some((pin, trigger, _)) = self.card_line else { return };
        let mut count = [0u8; 8];
        // SAFETY: a non-blocking read of eight bytes from an eventfd we own.
        let n = unsafe { libc::read(trigger, count.as_mut_ptr().cast(), 8) };
        if n == 8 {
            self.ioapic.borrow_mut().set_line(pin, PIN_CARD, true);
        }
    }

    fn rebuild_routes(&mut self, bus: &dyn beemu_mem::Bus, iommu: &RefCell<beemu::iommu::Iommu>) {
        let mut routes = Vec::new();
        for m in self.ioapic.borrow().routes() {
            if let Some((a, d)) = iommu.borrow_mut().remap(bus, m.address, m.data, IOAPIC_SOURCE) {
                routes.push((u32::from(m.pin), a, d));
            }
        }
        if let Some((address, data)) = self.card_msi {
            if let Some((a, d)) = iommu.borrow_mut().remap(bus, address, data, CARD_SOURCE) {
                routes.push((beemu::passthrough::Passthrough::msi_gsi(), a, d));
            }
        }
        if beemu_mem::debug_flag!("BEEMU_IRQDBG") {
            eprintln!("beemu: routes {routes:x?}");
        }
        if let Err(e) = self.irq.set_split_routes(&routes) {
            eprintln!("beemu: interrupt routes not installed: {e}");
        }
    }
}

fn serve_passthrough(
    vm: &mut beemu_kvm::Vm,
    p: &Rc<RefCell<beemu::passthrough::Passthrough>>,
    msi_wired: &mut bool,
    split: Option<&RefCell<SplitIrq>>,
) {
    use beemu::passthrough::{Need, Passthrough};
    for need in p.borrow_mut().take_needs() {
        match need {
            Need::Map(host, at, len) => {
                // SAFETY: the card's own mapping, kept for as long as the
                // device is, which is the life of the machine.
                if let Err(e) = unsafe { vm.map_device_memory(at, len, host) } {
                    eprintln!("beemu: passthrough: cannot map {len:#x} at {at:#x}: {e}");
                }
            }
            Need::Msi(Some((address, data))) => {
                // With remapping, the message may name a remapping table
                // entry: it is routed as translated, when interrupts are
                // next delivered with the bus in hand.
                if let Some(s) = split {
                    let mut s = s.borrow_mut();
                    s.card_msi = Some((address, data));
                    s.card_msi_stale = true;
                } else if let Err(e) = vm.set_msi_routes(&[(Passthrough::msi_gsi(), address, data)]) {
                    eprintln!("beemu: passthrough: cannot route the MSI: {e}");
                    continue;
                }
                if !*msi_wired {
                    match p.borrow_mut().msi_eventfd() {
                        Ok(fd) => match vm.irqfd(fd, Passthrough::msi_gsi(), None) {
                            Ok(()) => *msi_wired = true,
                            Err(e) => eprintln!("beemu: passthrough: MSI irqfd: {e}"),
                        },
                        Err(e) => eprintln!("beemu: passthrough: MSI: {e}"),
                    }
                }
                println!("beemu: passthrough: MSI to {address:#x} data {data:#x}");
            }
            Need::Msi(None) => {
                p.borrow_mut().msi_off();
                *msi_wired = false;
                if let Some(s) = split {
                    let mut s = s.borrow_mut();
                    s.card_msi = None;
                    s.card_msi_stale = true;
                }
            }
        }
    }
}

fn restart_machine(why: &str) -> ! {
    use std::os::unix::process::CommandExt;
    println!("beemu: {why} — restarting the machine");
    // Anything the run left on the terminal belongs to the run that is over.
    use std::io::Write;
    let _ = std::io::stdout().flush();
    // The running image itself, not its name. A name stops being true the
    // moment the binary is rebuilt underneath a running machine — the old
    // file is unlinked, the path resolves to "beemu (deleted)", and a guest
    // that asks for a restart partway through an installation gets "No such
    // file or directory" instead.
    let own_image = std::path::PathBuf::from("/proc/self/exe");
    let exe = if own_image.exists() {
        own_image
    } else {
        env::current_exe().unwrap_or_else(|_| "beemu".into())
    };
    let args: Vec<String> = env::args().skip(1).collect();
    // The hardware path's wakeup timer would otherwise outlive this process
    // and kill the next one before it has a handler for it.
    beemu_kvm::stop_periodic_interrupt();
    // A restart resets the TPM as it resets everything else, and the next
    // machine's TPM needs the state this one's still has locked.
    beemu_devices::tpm::swtpm::power_off();
    // A key script is a sequence of steps through one boot, and the restarted
    // machine is not at the screen those steps were written for. Carried over,
    // the script that drove an installer to its restart is typed again into
    // whatever comes up next — the same installer, started over, or the
    // half-installed system's first boot.
    let e = std::process::Command::new(exe)
        // Still called what it was called, so the restarted machine is the
        // same line in a process listing rather than one named for a link.
        .arg0(env::args().next().unwrap_or_else(|| "beemu".into()))
        .args(&args)
        .env_remove("BEEMU_KEYS")
        .exec();
    eprintln!("beemu: the machine could not be restarted: {e}");
    std::process::exit(1);
}

/// Make the processor's identification describe processor `id` of `count`.
///
/// The topology is cores, one thread each: a board's firmware lets its owner
/// set how many cores are active and switch Hyper-Threading off, and this is
/// that machine. The leaves come from the host and describe the *host's*
/// topology — twenty threads on ten cores — which a guest with four
/// processors in its tables and four in its counts would be told by every
/// one of those processors.
#[cfg(test)]
mod topology_tests {
    use super::identify_cpu;
    use beemu_kvm::ioctl::KvmCpuidEntry2;

    fn leaf(function: u32, index: u32, eax: u32) -> KvmCpuidEntry2 {
        KvmCpuidEntry2 { function, index, flags: 1, eax, ebx: 0, ecx: 0, edx: 0, padding: [0; 3] }
    }

    /// Twenty processors are ten cores of two threads, as the i9-10850K
    /// whose name the guest is given: the topology leaf says two threads to
    /// a core and twenty to the package, and the caches below the last level
    /// are shared by a core's two threads.
    #[test]
    fn twenty_processors_are_ten_cores_of_two_threads() {
        let mut leaves = vec![leaf(1, 0, 0), leaf(4, 1, 1 << 5), leaf(4, 3, 3 << 5)];
        identify_cpu(&mut leaves, 5, 20);
        let find = |f: u32, i: u32| leaves.iter().find(|l| l.function == f && l.index == i).unwrap();
        let smt = find(0x0B, 0);
        assert_eq!((smt.eax, smt.ebx, (smt.ecx >> 8) & 0xFF), (1, 2, 1), "two threads a core");
        let core = find(0x0B, 1);
        assert_eq!((core.ebx, (core.ecx >> 8) & 0xFF), (20, 2), "twenty in the package");
        assert_eq!(core.edx, 5, "each knows its own identifier");
        let l1 = find(4, 1);
        assert_eq!((l1.eax >> 14) & 0xFFF, 1, "L1 shared by the core's two threads");
        assert_eq!((l1.eax >> 26) + 1, 16, "cores in a 32-identifier package");
        let l3 = find(4, 3);
        assert_eq!((l3.eax >> 14) & 0xFFF, 31, "L3 shared by the package");
    }
}

/// Processor feature bits the kernel clears from CPUID although the
/// instruction still runs: MONITOR/MWAIT (ECX 3), Enhanced SpeedStep (7),
/// thermal monitor 2 (8), silicon debug (11), xTPR (14), ACPI (EDX 22),
/// thermal monitor (EDX 29), pending break enable (EDX 31).
const MONITOR_BIT: u32 = 1 << 3;
const EST_BIT: u32 = 1 << 7;
const TM2_BIT: u32 = 1 << 8;
const SDBG_BIT: u32 = 1 << 11;
const XTPR_BIT: u32 = 1 << 14;
const ACPI_BIT: u32 = 1 << 22;
const TM_BIT: u32 = 1 << 29;
const PBE_BIT: u32 = 1 << 31;

/// Whether the processor's own leaves are copied over the kernel's. Off is
/// the pre-change behaviour and is useful when a boot regresses.
const HOST_LEAVES: bool = true;
/// The power-management leaf. Kept separate: it changes which power registers
/// the guest programs, and is the first suspect for a boot regression.
const HOST_POWER_LEAF: bool = true;

fn identify_cpu(leaves: &mut Vec<beemu_kvm::ioctl::KvmCpuidEntry2>, id: u8, count: u32) {
    // Identifiers are handed out in a power-of-two space, as they are on the
    // silicon, so the widths below are what a mask of an identifier needs.
    let space = count.max(1).next_power_of_two();
    let core_bits = space.trailing_zeros();
    // Two threads to a core when there is an even number of processors, as
    // with Hyper-Threading: identifiers 2n and 2n+1 are one core, which is
    // how the host's own processor numbers them. A processor named i9-10850K
    // — ten cores, twenty threads — that showed eight single-threaded cores
    // was a mismatch detectors look for by name.
    let threads: u32 = if count >= 2 && count.is_multiple_of(2) { 2 } else { 1 };
    let thread_bits = threads.trailing_zeros();
    for leaf in leaves.iter_mut() {
        match leaf.function {
            // Leaf 0: the maximum basic leaf and the vendor. The vendor is
            // the host's already; the maximum has to cover the frequency
            // leaves added below, which a kernel with no use for them may not
            // list at all.
            0 => {
                if HOST_LEAVES {
                    let host = core::arch::x86_64::__cpuid(0);
                    leaf.eax = host.eax.max(0x16);
                }
            }
            // Leaf 1: the initial APIC identifier is the top byte of EBX, how
            // many identifiers the package has the byte below it, and ECX bit
            // 31 says "you are under a hypervisor". Real hardware never sets
            // that bit, and this machine does not either — the whole point of
            // these devices being real ones is that nothing a guest can ask
            // says otherwise.
            //
            // Several feature bits are the processor's but the kernel clears
            // them from what it is willing to run (MONITOR is the pointed
            // one: it masks the bit while still executing the instruction).
            // A guest reading a tenth-generation processor's leaves and
            // finding its monitor feature gone has found a hypervisor, so the
            // bits that do not depend on a kernel model are copied from the
            // host.
            1 => {
                let host = core::arch::x86_64::__cpuid(1);
                leaf.ebx = (leaf.ebx & 0x0000_FFFF) | (u32::from(id) << 24) | (space << 16);
                leaf.ecx &= !(1 << 31);
                if HOST_LEAVES {
                    leaf.ecx |= host.ecx & (MONITOR_BIT | EST_BIT | TM2_BIT | SDBG_BIT | XTPR_BIT);
                    leaf.edx |= host.edx & (ACPI_BIT | TM_BIT | PBE_BIT);
                }
                // "More than one logical processor in the package."
                if count > 1 {
                    leaf.edx |= 1 << 28;
                } else {
                    leaf.edx &= !(1 << 28);
                }
            }
            // Leaf 4, the caches: how many cores the package has, and how
            // many processors share each cache. The first two levels are a
            // core's own, shared by its threads; the last level is the
            // package's.
            4 => {
                let level = (leaf.eax >> 5) & 0x7;
                let sharing = if level >= 3 { space - 1 } else { threads - 1 };
                let cores = (space / threads).max(1);
                leaf.eax = (leaf.eax & 0x0000_3FFF) | ((cores - 1) << 26) | (sharing << 14);
            }
            // Leaf 6, power management: the kernel leaves it at ARAT alone
            // and zeros the rest, while the processor carries the digital
            // thermal sensor, turbo and hardware P-state bits here. Windows
            // and the hypervisor read it to decide which power registers to
            // program.
            6 if HOST_LEAVES && HOST_POWER_LEAF => {
                let host = core::arch::x86_64::__cpuid(leaf.function);
                leaf.eax = host.eax;
                leaf.ebx = host.ebx;
                leaf.ecx = host.ecx & 0x9; // coordination feedback and energy bias
                leaf.edx = 0;
            }
            // Structured extended features: nothing the processor does not
            // report itself. The kernel adds what it can emulate, and on
            // Intel that is UMIP: this tenth-generation part has none, the
            // guest was told it had, and Windows set CR4.UMIP, a bit that
            // cannot be set on the real chip. A feature the model's own
            // data sheet does not list is a mismatch for anything that
            // knows the model, and here it could be read back from CR4 too.
            7 if HOST_LEAVES && leaf.index == 0 => {
                let host = core::arch::x86_64::__cpuid_count(7, 0);
                leaf.ebx &= host.ebx;
                leaf.ecx &= host.ecx;
                leaf.edx &= host.edx;
            }
            // Extended features: EAX is the processor's, EDX keeps the
            // kernel's support with the AMD-only aliases removed. A
            // tenth-generation Intel part does not advertise 3DNow.
            0x8000_0001 if HOST_LEAVES => {
                let host = core::arch::x86_64::__cpuid(0x8000_0001);
                leaf.eax = host.eax;
                leaf.edx &= !((1 << 22) | (1 << 30) | (1 << 31));
            }
            // Address sizes: the physical address width flag byte reads zero
            // on these parts, and the rest is the host's.
            0x8000_0008 if HOST_LEAVES => {
                let host = core::arch::x86_64::__cpuid(0x8000_0008);
                leaf.eax &= !0x00FF_0000;
                leaf.ebx &= host.ebx;
            }
            // Frequency leaves: the kernel lists them and leaves them zero.
            // A brand string that says 3.60GHz above a base frequency of
            // 0 MHz is a contradiction in two adjacent leaves.
            0x15 | 0x16 if HOST_LEAVES => {
                let host = core::arch::x86_64::__cpuid(leaf.function);
                leaf.eax = host.eax;
                leaf.ebx = host.ebx;
                leaf.ecx = host.ecx;
                leaf.edx = host.edx;
            }
            // The brand string: the processor's name, forty-eight characters
            // across three leaves. The kernel lists these leaves as
            // supported and leaves them empty, expecting whoever runs the
            // guest to write a name in — so the guest had a processor with
            // no name. Linux printed its model as "06/a5" and Windows showed
            // a blank, on a machine whose every table names the chip. The
            // name is the host's, because the processor is.
            0x8000_0002..=0x8000_0004 => {
                let host = core::arch::x86_64::__cpuid(leaf.function);
                leaf.eax = host.eax;
                leaf.ebx = host.ebx;
                leaf.ecx = host.ecx;
                leaf.edx = host.edx;
            }
            _ => {}
        }
    }
    // The frequency leaves are wanted even where the kernel does not list
    // them: a leaf added out of order is rejected by the kernel, so the
    // leaves are put in order at the end.
    if HOST_LEAVES {
        for function in [0x15, 0x16] {
            if !leaves.iter().any(|l| l.function == function) {
                let host = core::arch::x86_64::__cpuid(function);
                leaves.push(beemu_kvm::ioctl::KvmCpuidEntry2 {
                    function,
                    index: 0,
                    flags: 0,
                    eax: host.eax,
                    ebx: host.ebx,
                    ecx: host.ecx,
                    edx: host.edx,
                    padding: [0; 3],
                });
            }
        }
    }

    // The paravirtual range, 0x4000_0000 up: the kernel offers its guests a
    // name and a menu of shortcuts there. Real hardware has nothing at those
    // leaves, so neither does this machine. Linux loses its paravirtual
    // clock and takes the timers the machine actually has, which is the
    // correct trade — a guest that can tell it is being run is a guest that
    // behaves differently from the machine being modelled.
    leaves.retain(|l| !(0x4000_0000..0x5000_0000).contains(&l.function));

    // The topology leaf, written whole: a thread level with one thread, a
    // core level with every processor, then the level that ends the list.
    // Each carries the full-width identifier in EDX.
    //
    // Whole, because the kernel offers only the first level of it — the
    // threads — and expects the rest to be supplied. Left at that, the list
    // ended after the thread level, and Linux took each processor for a
    // package of its own: four sockets of one core each, on a board with one
    // socket.
    leaves.retain(|l| l.function != 0x0B && l.function != 0x1F);
    for (index, eax, ebx, kind) in [
        (0, thread_bits, threads, 1), // threads in a core
        (1, core_bits, count, 2),     // cores in the package
        (2, 0, 0, 0),             // no further level
    ] {
        leaves.push(beemu_kvm::ioctl::KvmCpuidEntry2 {
            function: 0x0B,
            index,
            flags: 1, // the subleaf is significant
            eax,
            ebx,
            ecx: (kind << 8) | index,
            edx: u32::from(id),
            padding: [0; 3],
        });
    }
    leaves.sort_unstable_by_key(|l| (l.function, l.index));
}

#[cfg(test)]
mod host_leaf_tests {
    use super::*;
    use beemu_kvm::ioctl::KvmCpuidEntry2;

    fn entry(function: u32, index: u32, eax: u32, ebx: u32, ecx: u32, edx: u32) -> KvmCpuidEntry2 {
        KvmCpuidEntry2 {
            function,
            index,
            flags: 0,
            eax,
            ebx,
            ecx,
            edx,
            padding: [0; 3],
        }
    }

    fn sample() -> Vec<KvmCpuidEntry2> {
        vec![
            entry(0, 0, 0x16, 0x756E6547, 0x6C65746E, 0x49656E69),
            // Hypervisor bit set and VMX set, as the kernel hands them out.
            entry(1, 0, 0x0009_06A5, 0, (1 << 31) | (1 << 5), 0),
            entry(4, 0, 0x0000_0121, 0x01C0_003F, 0x3F, 1),
            // The kernel's leaf 6: ARAT alone.
            entry(6, 0, 0x4, 0, 0, 0),
            entry(0xA, 0, 0x0730_0402, 0, 0, 0),
            entry(0x15, 0, 0, 0, 0, 0),
            entry(0x16, 0, 0, 0, 0, 0),
            entry(0x4000_0000, 0, 0, 0x4B4D_564B, 0x564B_4D56, 0x0000_0000),
            entry(0x8000_0001, 0, 0, 0, 0, 0),
            entry(0x8000_0008, 0, 0x0000_302E, 0, 0, 0),
        ]
    }

    fn find(leaves: &[KvmCpuidEntry2], function: u32) -> &KvmCpuidEntry2 {
        leaves
            .iter()
            .find(|l| l.function == function)
            .expect("leaf present")
    }

    /// The monitor feature is the processor's; the kernel clears the bit
    /// while still running the instruction, so the machine puts it back.
    #[test]
    fn masked_processor_features_are_restored() {
        let mut leaves = sample();
        identify_cpu(&mut leaves, 0, 4);
        let one = find(&leaves, 1);
        assert_ne!(one.ecx & MONITOR_BIT, 0, "MONITOR");
        assert_eq!(one.ecx & (1 << 31), 0, "hypervisor bit cleared");
        assert_ne!(one.ecx & (1 << 5), 0, "VMX kept");
    }

    /// The power and frequency leaves are the processor's, and distinct
    /// values (not the kernel's zeros) are what makes them believable.
    #[test]
    fn host_leaves_are_filled_in() {
        let mut leaves = sample();
        identify_cpu(&mut leaves, 0, 4);
        let host6 = core::arch::x86_64::__cpuid(6);
        if HOST_POWER_LEAF {
            assert_eq!(find(&leaves, 6).eax, host6.eax);
        }
        let host15 = core::arch::x86_64::__cpuid(0x15);
        let host16 = core::arch::x86_64::__cpuid(0x16);
        assert_eq!(find(&leaves, 0x15).eax, host15.eax);
        assert_eq!(find(&leaves, 0x16).eax, host16.eax);
        assert!(find(&leaves, 0).eax >= 0x16);
    }

    /// The kernel offers features it can emulate (UMIP, on Intel). The guest
    /// is told only what the processor reports, so a guest cannot find a
    /// feature the chip does not have, or switch one on and pay for it.
    #[test]
    fn no_extended_feature_the_processor_lacks() {
        let mut leaves = sample();
        let at = leaves.iter().position(|l| l.function > 7).expect("a later leaf");
        leaves.insert(at, entry(7, 0, 0, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF));
        identify_cpu(&mut leaves, 0, 4);
        let host = core::arch::x86_64::__cpuid_count(7, 0);
        let seven = find(&leaves, 7);
        assert_eq!((seven.ebx, seven.ecx, seven.edx), (host.ebx, host.ecx, host.edx));
    }

    /// The kernel rejects leaves out of order, and the paravirtual range is
    /// not the processor's.
    #[test]
    fn leaves_are_sorted_and_paravirt_is_gone() {
        let mut leaves = sample();
        identify_cpu(&mut leaves, 0, 4);
        assert!(leaves
            .windows(2)
            .all(|w| (w[0].function, w[0].index) < (w[1].function, w[1].index)));
        assert!(!leaves.iter().any(|l| l.function == 0x4000_0000));
    }

    /// The extended feature leaf stops advertising AMD's aliases on an Intel
    /// processor, and the physical address flag byte is zero.
    #[test]
    fn intel_extended_leaves_have_no_amd_aliases() {
        let mut leaves = sample();
        if core::arch::x86_64::__cpuid(0).eax == 0 {
            return;
        }
        leaves.iter_mut().for_each(|l| l.edx = 0xFFFF_FFFF);
        identify_cpu(&mut leaves, 0, 4);
        assert_eq!(find(&leaves, 0x8000_0001).edx & (1 << 31), 0);
        assert_eq!(find(&leaves, 0x8000_0001).edx & (1 << 30), 0);
        assert_eq!(find(&leaves, 0x8000_0001).edx & (1 << 22), 0);
        assert_eq!(find(&leaves, 0x8000_0008).eax & 0x00FF_0000, 0);
    }
}

/// Follow the page tables the guest has installed, from a virtual address to
/// the physical one it names.
///
/// Once a guest is in long mode its instruction pointer says nothing on its
/// own: the address is virtual, what can be read here is physical, and the
/// mapping between them is a structure only the guest knows about. A guest
/// that has stopped making progress has stopped at some particular
/// instruction, and without this there is no way to see which — the address
/// alone is a number with no memory behind it.
fn walk_page_tables(bus: &beemu_mem::PhysBus, cr3: u64, virt: u64) -> Option<u64> {
    /// The address bits of a table entry: bits 12 through 51.
    const ADDR: u64 = 0x000F_FFFF_FFFF_F000;
    const PRESENT: u64 = 1 << 0;
    /// Set on an entry that maps a large page rather than naming a table.
    const LARGE: u64 = 1 << 7;

    let read64 = |at: u64| -> u64 {
        match bus.ram_view(at, 8).try_into() {
            Ok(b) => u64::from_le_bytes(b),
            // Off the end of the window this can reach. Reading zero says
            // "not present", which stops the walk rather than following a
            // table entry invented out of nothing.
            Err(_) => 0,
        }
    };

    let mut table = cr3 & ADDR;
    for level in (0..4).rev() {
        let index = (virt >> (12 + level * 9)) & 0x1FF;
        let entry = read64(table + index * 8);
        if entry & PRESENT == 0 {
            return None;
        }
        // A large page ends the walk early, and the leftover address bits are
        // the offset into it rather than into a 4 KiB page.
        if level > 0 && entry & LARGE != 0 {
            let mask = (1u64 << (12 + level * 9)) - 1;
            return Some((entry & ADDR & !mask) | (virt & mask));
        }
        table = entry & ADDR;
    }
    Some(table | (virt & 0xFFF))
}

/// The machine, as the ACPI tables will describe it.
///
/// The routing is read back out of the devices rather than written down
/// beside them, because a list kept by hand is a second statement of the same
/// fact and the two drift. It drifted immediately: a hand-written table that
/// omitted the disk controller left Linux reporting `can't derive routing for
/// PCI INT A`, refusing the interrupt, and booting to an emergency shell with
/// no disk — the machine was correct, the description of it was not.
///
/// Asking through the configuration ports is also exactly what firmware does,
/// and means anything fitted later is described without this being touched.
fn machine_description(
    pio: &mut PioBusImpl,
    tpm: bool,
    iommu: bool,
    remapping: bool,
    cpus: u32,
) -> beemu::acpi::Machine {
    let mut pci_irqs = Vec::new();
    // FNV-1a over what is fitted: the same machine, the same number.
    struct Fnv(u32);
    impl Fnv {
        fn add(&mut self, v: u32) {
            for b in v.to_le_bytes() {
                self.0 = (self.0 ^ u32::from(b)).wrapping_mul(0x0100_0193);
            }
        }
    }
    let mut signature = Fnv(0x811C_9DC5);
    signature.add(cpus);
    for slot in 0..32u8 {
        // Every function of the slot, not only the first. The audio
        // controller is function 3 of a device whose function 0 is a bridge
        // with no interrupt at all; looking only at function 0 found the
        // bridge, concluded the slot needed no route, and would have left the
        // sound card with an interrupt pin wired to nothing.
        for function in 0..8u8 {
            let at = |off: u8| {
                0x8000_0000u32
                    | (u32::from(slot) << 11)
                    | (u32::from(function) << 8)
                    | u32::from(off & 0xFC)
            };

            pio.pio_write32(PCI_CONFIG_ADDRESS, at(0x00));
            let id = pio.pio_read32(PCI_CONFIG_DATA);
            if id == 0xFFFF_FFFF {
                continue; // nothing at this function
            }
            signature.add(u32::from(slot) << 8 | u32::from(function));
            signature.add(id);

            // A bridge interrupts on behalf of the card behind it: the
            // card's pin reaches the interrupt controller as one of the
            // bridge's, and an operating system looks the route up under the
            // bridge's slot. So for a bridge, the pin and line to describe
            // are the card's — the one device on the bus the bridge leads
            // to. Without this the network card, once it was put in a slot,
            // had a pin that led nowhere any table mentioned.
            pio.pio_write32(PCI_CONFIG_ADDRESS, at(0x0C));
            let is_bridge = (pio.pio_read32(PCI_CONFIG_DATA) >> 16) & 0x7F == 1;
            let interrupt_at = if is_bridge {
                pio.pio_write32(PCI_CONFIG_ADDRESS, at(0x18));
                let secondary = (pio.pio_read32(PCI_CONFIG_DATA) >> 8) & 0xFF;
                // The card in the slot is part of what the machine is.
                pio.pio_write32(PCI_CONFIG_ADDRESS, 0x8000_0000u32 | (secondary << 16));
                signature.add(pio.pio_read32(PCI_CONFIG_DATA));
                0x8000_0000u32 | (secondary << 16) | 0x3C
            } else {
                at(0x3C)
            };
            pio.pio_write32(PCI_CONFIG_ADDRESS, interrupt_at);
            let intr = pio.pio_read32(PCI_CONFIG_DATA);
            let line = intr as u8;
            let pin = (intr >> 8) as u8;
            // A device with no pin raises no interrupt and needs no route.
            // One with a pin and no usable line is a device this machine has
            // wired nowhere, and saying so is better than inventing a line
            // for it.
            if pin == 0 || line == 0 || line >= 16 {
                continue;
            }
            // Every function here drives INTA and nothing else, and no slot
            // holds two that interrupt, so all four pins of the slot name the
            // line that function uses. Listing only the pin in use is what
            // produced the failure above, in a different guest.
            pci_irqs.push((slot, [line; 4]));
            break;
        }
    }

    beemu::acpi::Machine {
        cpus: cpus as u8,
        pci_hole: beemu::firmware::PCI_HOLE as u32,
        pci_irqs,
        tpm,
        iommu,
        interrupt_remapping: remapping,
        // The cards that do DMA and sit on the root bus. The network card
        // is behind the chipset's root port, so the port's whole hierarchy
        // is the scope. The passed-through GPU is not here (see
        // `acpi::dmar`).
        dma_devices: [
            beemu::acpi::DmaDevice { devfn: 0x10, behind_bridge: false }, // 00:02.0 display
            beemu::acpi::DmaDevice { devfn: 0xA0, behind_bridge: false }, // 00:14.0 xHCI
            beemu::acpi::DmaDevice { devfn: 0xB8, behind_bridge: false }, // 00:17.0 SATA
            beemu::acpi::DmaDevice { devfn: 0xFB, behind_bridge: false }, // 00:1F.3 audio
            beemu::acpi::DmaDevice { devfn: 0xE0, behind_bridge: true },  // 00:1C.0 port to 02:00.0
        ]
        .into_iter()
        // And the port the NVMe drive is behind, when there is one. The
        // drive's reads go through the unit like every other device's
        // here; left out of this list, Windows took the drive for one the
        // unit does not guard, gave it no tables, and every read the drive
        // made of its own command queue was refused. It read a queue of
        // zeroes, answered nothing Windows had asked, and Windows restarted
        // at the spinning logo for want of its system disk.
        .chain(
            env::var_os("BEEMU_NVME")
                .map(|_| beemu::acpi::DmaDevice { devfn: 0xE8, behind_bridge: true }), // 00:1D.0 port to 03:00.0
        )
        .collect(),
        hardware_signature: signature.0,
    }
}

/// Where a machine's TPM keeps what it keeps across power cycles.
///
/// A TPM belongs to the board, not the disk, but the disk is the nearest
/// thing this program has to the board's identity: it is what the SMBIOS
/// serial numbers are drawn from as well. So each boot disk has a TPM of its
/// own, and keys sealed by the system on that disk stay unsealable by it.
/// Without a disk it is one TPM per user. `BEEMU_TPM_STATE` names it
/// outright.
///
/// The state lives in the user's home and not beside the image. That was
/// the first place it went, and on a distribution that confines `swtpm` —
/// Ubuntu's AppArmor profile lets it write under the home directory, `/tmp`
/// and libvirt's directories, and nowhere else — an image on any other
/// drive gave a TPM that could not create its own lock file. Windows saw
/// a TPM in failure mode and said so in its event log.
fn tpm_state_dir(boot_image: Option<&str>) -> std::path::PathBuf {
    if let Ok(dir) = env::var("BEEMU_TPM_STATE") {
        return dir.into();
    }
    machine_state("tpm", boot_image)
}

/// Where a machine's part of something is kept, under
/// `~/.local/share/beemu/<what>/`: named for the disk it boots, which is
/// what a machine is, or `default` for a machine with none.
fn machine_state(what: &str, boot_image: Option<&str>) -> std::path::PathBuf {
    use std::hash::{Hash, Hasher};
    let home = env::var("HOME").unwrap_or_else(|_| ".".into());
    let root = std::path::Path::new(&home).join(".local/share/beemu").join(what);
    let Some(image) = env::var("BEEMU_SATA").ok().or(boot_image.map(String::from)) else {
        return root.join("default");
    };
    // Named for the image so a person can tell which is which, and for the
    // image's full path so two images with the same name are two machines.
    let path = std::fs::canonicalize(&image).unwrap_or_else(|_| image.clone().into());
    let mut h = std::collections::hash_map::DefaultHasher::new();
    path.hash(&mut h);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().replace(',', "_"))
        .unwrap_or_else(|| "disk".into());
    root.join(format!("{name}-{:08x}", h.finish() as u32))
}

/// Where the UEFI variable store is kept: `BEEMU_NVRAM`, or beside the
/// machine's other state.
fn nvram_path(boot_image: Option<&str>) -> std::path::PathBuf {
    if let Ok(f) = env::var("BEEMU_NVRAM") {
        return f.into();
    }
    // Appended, not set as the extension: the name already has a dot in it
    // ("win10.img-c7e6c0e2"), and setting the extension replaced everything
    // after it — the hash that keeps two disks of the same name apart.
    let mut name = machine_state("nvram", boot_image).into_os_string();
    name.push(".bin");
    name.into()
}

/// The variable store's contents and the open file behind them. A store that
/// does not exist yet is erased flash, all ones; one that cannot be opened is
/// still a store, for this run only, which is said.
fn open_nvram(path: &std::path::Path) -> (Vec<u8>, Option<std::fs::File>) {
    let len = beemu_uefi::layout::NVRAM_LEN as usize;
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path);
    let mut store = vec![0xFFu8; len];
    match file {
        Ok(f) => {
            use std::os::unix::fs::FileExt;
            let have = f.metadata().map(|m| m.len()).unwrap_or(0) as usize;
            if have >= len {
                let _ = f.read_exact_at(&mut store, 0);
            } else {
                // New: erased, as a new part is.
                let _ = f.write_all_at(&store, 0);
            }
            (store, Some(f))
        }
        Err(e) => {
            eprintln!("beemu: the variable store {} cannot be kept: {e}", path.display());
            (store, None)
        }
    }
}

/// Start the TPM's engine and measure the platform into it, as the first code
/// on a board does before anything else runs. `None` — with the reason said
/// — when the engine cannot be had; the machine then has a TPM that fails
/// every command, which is what a board with a broken one has.
fn start_tpm(
    state: &std::path::Path,
    firmware_version: &str,
    uefi: bool,
) -> Option<(beemu_devices::tpm::Engine, Option<beemu_devices::tpm::log::EventLog>)> {
    use beemu_devices::tpm::{log, swtpm::Swtpm, Engine};
    let mut engine = match Swtpm::start(state) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("beemu: tpm: {e}");
            return None;
        }
    };
    // UEFI firmware measures itself, as a board's does, and keeps its own
    // log. Measuring here as well would put every one of its measurements on
    // top of a second, different account of the same boot.
    if uefi {
        return Some((Engine::spawn(Box::new(engine)), None));
    }
    match log::measure_boot(&mut engine, beemu::firmware::image(), firmware_version) {
        Ok(measured) => Some((Engine::spawn(Box::new(engine)), Some(measured))),
        Err(e) => {
            eprintln!("beemu: tpm: the boot could not be measured: {e}");
            None
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    // Called what it is, even when it was started as /proc/self/exe.
    beemu_kvm::set_process_name("beemu");

    // The manager is a different program wearing the same binary: it lists
    // machines and starts them, and starting one runs this binary again with
    // that machine's arguments. Keeping it one executable means the manager
    // cannot launch a different build from the one it is part of.
    if args.iter().any(|a| a == "--manager") {
        let library = beemu::manager::default_library();
        let exe = env::current_exe().unwrap_or_else(|_| "beemu".into());
        println!("beemu: machines in {}", library.display());
        if let Err(e) = beemu::manager::run(&library, &exe) {
            eprintln!("beemu: the manager could not open a window: {e}");
            std::process::exit(1);
        }
        return;
    }
    // The dashboard: the same library, in a browser, with the running
    // machines' screens and power buttons. See `dashboard`.
    if args.iter().any(|a| a == "--dashboard") {
        // By path, not by image: the dashboard runs for days, and a rebuild
        // underneath it leaves its own image named "beemu (deleted)", which
        // starts nothing. The path is the new build, which is what a machine
        // started after a rebuild should run.
        let exe = env::current_exe()
            .map(|p| {
                let s = p.to_string_lossy();
                s.strip_suffix(" (deleted)").map(std::path::PathBuf::from).unwrap_or_else(|| p.clone())
            })
            .unwrap_or_else(|_| "beemu".into());
        let port = args
            .iter()
            .position(|a| a == "--port")
            .and_then(|i| args.get(i + 1))
            .and_then(|p| p.parse().ok())
            .unwrap_or(beemu::dashboard::DEFAULT_PORT);
        if let Err(e) = beemu::dashboard::serve(&beemu::manager::default_library(), &exe, port) {
            eprintln!("beemu: the dashboard could not start: {e}");
            std::process::exit(1);
        }
        return;
    }
    let args = machine_command_line(args);

    // Developer bring-up path (opt-in): boot a Linux bzImage directly through
    // our own boot-protocol loader. This does NOT hardcode Linux into the
    // machine — it is a CPU-validation harness like QEMU's `-kernel`. The normal
    // path (below) is OS-agnostic: our firmware boots whatever the disk holds.
    let kernel_path = env::var("BEEMU_KERNEL").ok();
    // A disk image given as the positional argument is attached either way:
    // with a kernel it skips the firmware and bootloader, which turns a
    // twenty-minute reproduction into a three-minute one when the bug being
    // chased is in what the guest does *after* it has a disk.
    let disk_path = if args.len() >= 2 {
        Some(args[1].as_str())
    } else {
        None
    };

    let profile = MachineProfile::intel_q370_coffee_lake();
    println!("beemu: target profile = {}", profile.name);

    // Load the boot image, if one was given.
    //
    // Only optical media is read in full: the boot record has to be parsed out
    // of it and a disc is small enough to hold. A hard-disk image is left on
    // the host and opened — reading a sixteen-gigabyte disk into memory to look
    // at its first sector is exactly what the sparse image exists to avoid, and
    // it would cost more memory than the machine has.
    let mut boot_is_optical = false;
    let disk_data: Vec<u8> = if let Some(path) = disk_path {
        println!("beemu: loading disk image from {path}");
        // Enough to recognise the medium: the primary volume descriptor of an
        // ISO 9660 image sits at sector sixteen.
        let head = match read_prefix(path, 64 * 1024) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("beemu: failed to read disk image: {e}");
                std::process::exit(1);
            }
        };
        boot_is_optical = is_iso9660(&head);
        if boot_is_optical {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            println!(
                "beemu: optical image, {} MiB ({} sectors) — opened, not loaded",
                size / (1024 * 1024),
                size / 2048
            );
            head
        } else {
            // Not read: the controller opens it below. What is kept is the
            // first sector, which is the part the firmware looks at.
            println!("beemu: opening {path} as a hard disk");
            head
        }
    } else {
        println!("beemu: no disk image specified, booting built-in Phase 3 kernel");
        Vec::new()
    };

    let booting_kernel = kernel_path.is_some();
    // A machine with a hard disk and no disc still boots through the
    // firmware — off the disk, which is how every machine works once
    // something has been installed on it. Without this, an installed system
    // could only ever be started with its installation media still fitted,
    // and the machine would reinstall itself on every restart.
    let booting_disk = !disk_data.is_empty() || (!booting_kernel && env::var_os("BEEMU_SATA").is_some());
    let ram_size = if booting_kernel {
        RAM_SIZE_KERNEL
    } else if booting_disk {
        RAM_SIZE_DISK
    } else {
        RAM_SIZE_BUILTIN
    };
    // How much memory the machine has, in megabytes. The default suits the
    // software engines, where every megabyte is emulated; on hardware the
    // guest's memory costs nothing to run and a modern kernel wants more.
    let ram_size = env::var("BEEMU_RAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb * 1024 * 1024)
        .unwrap_or(ram_size);

    // Physical address space (RAM).
    //
    // Under hardware virtualisation the guest writes RAM directly, with no
    // dispatch through us, so the bytes must live in the mapping handed to
    // the kernel — and firmware, device transfers and debug reads all have to
    // see that same memory. Everything downstream of here is identical either
    // way: the same devices, the same firmware, the same boot path.
    let kvm_requested = env::var("BEEMU_KVM").is_ok();
    // A guest that runs the hypervisor (VBS/HVCI) is timed differently: the
    // secure kernel's TSC synchronisation does not survive the compensated
    // clock. The host module takes the switch; a stock kernel has no such
    // parameter and keeps its ordinary timing.
    if kvm_requested {
        let vbs = env::var("BEEMU_VBS").is_ok_and(|v| v == "on" || v == "1");
        let setting = if vbs { "N" } else { "Y" };
        match std::fs::write("/sys/module/kvm_intel/parameters/lab_cpuid_compensate", setting)
        {
            Ok(()) if vbs => eprintln!(
                "beemu: VBS guest: CPUID timing compensation off on the host module"
            ),
            Ok(()) => {}
            Err(e) => eprintln!("beemu: CPUID timing compensation not set: {e}"),
        }
    }
    // How many processors: `BEEMU_CPUS`, four if it is not given, never more
    // than the host can run at once. One is a machine nobody has bought in
    // fifteen years, and the count every check for a virtual machine looks at
    // first. Only the hardware path has more than one; the interpreter runs
    // one processor.
    // A restarted machine starts on the one processor its first run was
    // pinned to: let go of that before anything is counted or made.
    beemu_kvm::roam();
    let cpus: u32 = if kvm_requested {
        let host = beemu_kvm::host_processors() as u32;
        env::var("BEEMU_CPUS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .clamp(1, host.min(64))
    } else {
        1
    };
    // Each on a host processor of its own (`BEEMU_PIN`), planned here
    // because no thread has been made yet: see `plan_pinning`.
    if kvm_requested && env::var_os("BEEMU_PIN").is_some() {
        match beemu_kvm::plan_pinning(cpus) {
            Ok(said) => println!("beemu: {said}"),
            Err(why) => eprintln!("beemu: processors not pinned: {why}"),
        }
    }
    let guest_mem = if kvm_requested {
        match beemu_kvm::GuestMemory::new(ram_size) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!("beemu: cannot allocate guest memory for KVM: {e}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };
    let mut bus = match &guest_mem {
        // SAFETY: the mapping is owned by `guest_mem`, which outlives the bus
        // and the machine built on it.
        Some(m) => unsafe { PhysBus::with_external_ram(m.as_ptr(), m.len()) },
        None => PhysBus::new(ram_size),
    };
    // RAM stops at the 32-bit device windows and resumes above 4 GiB. The
    // memory map tells the guest so and the hardware path maps it so; the bus
    // has to agree, or a device handed a buffer above 4 GiB cannot find it.
    bus.split_at(beemu::firmware::PCI_HOLE);

    // The chipset's DMA remapping unit. Only the hardware path fits one: a
    // Windows guest is what has a driver for it, and the passed-through
    // card's DMA is resolved by the host before beemu sees it.
    // `BEEMU_IOMMU=off` leaves it out, for a guest whose recovery image
    // chokes on it.
    let iommu_fitted = kvm_requested
        && !env::var("BEEMU_IOMMU").is_ok_and(|v| v == "off" || v == "0");
    let iommu = Rc::new(RefCell::new(beemu::iommu::Iommu::new()));
    if iommu_fitted {
        bus.register_mmio(
            beemu::iommu::BASE,
            beemu::iommu::LEN,
            iommu.clone() as Rc<RefCell<dyn beemu_mem::Mmio>>,
        );
    }

    // VGA text device at 0xB8000.
    let vga: Rc<RefCell<VgaText>> = VgaText::shared();
    // Video memory is left as plain RAM rather than trapped as MMIO. The
    // processor writes a framebuffer at full speed on real hardware, and
    // trapping it costs a round trip per byte — a single `rep movsw`
    // scrolling one line becomes thousands of them. The device keeps the CRTC
    // state that says how to read that memory; the display reads the memory.
    let _ = VGA_TEXT_LEN;

    // The graphics half of the display: a VESA-capable adapter with a linear
    // framebuffer, which is what a desktop is drawn into.
    //
    // Its video memory is one allocation used two ways. Under hardware
    // virtualisation it is handed to the kernel as a memory slot, so the guest
    // draws straight into it with nothing in the way — a trap per store would
    // be millions of round trips for a single frame. For the software
    // backends the same bytes are reached through the bus, which costs an
    // interpreter nothing, since it has no round trip to pay in the first
    // place. Either way the window thread reads that one allocation, exactly
    // as a display controller scans out of video memory while software writes
    // it.
    let vram_mem = match beemu_kvm::GuestMemory::new(beemu_gpu::vbe::VRAM_BYTES as usize) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("beemu: cannot allocate video memory: {e}");
            std::process::exit(1);
        }
    };
    // Which machine this is. With the host's processor in the guest, the
    // board and chipset are the host's too, so the three agree; otherwise
    // they are the profile's, which goes with the profile's processor.
    let processor = if kvm_requested {
        beemu::smbios::Processor::host()
    } else {
        beemu::smbios::Processor::profile()
    };
    let (chipset, board) = match kvm_requested
        .then(|| beemu::identity::host(processor.signature))
        .flatten()
    {
        Some((c, b)) => {
            println!("beemu: this machine is a {} {}", b.vendor, b.name);
            (Some(c), b)
        }
        None => (None, beemu::identity::Board::profile()),
    };
    let display_id = display_identity();
    // The Bochs identity is a promise of the Bochs interface: Linux's driver
    // for it binds on the one and then goes looking for the other.
    let bochs_display = display_id == (0x1234, 0x1111);
    let gpu: Rc<RefCell<beemu_gpu::vbe::Display>> = Rc::new(RefCell::new(
        // Bus 0, device 2, function 0.
        {
            let d = beemu_gpu::vbe::Display::new(0, display_id.0, display_id.1);
            if bochs_display {
                d.with_bochs_interface()
            } else {
                d
            }
        },
    ));

    // Reachable through the bus for the software backends. Under KVM the same
    // allocation is given to the kernel as a memory slot instead, so this
    // registration would only ever get in the way — a trap the guest must not
    // take.
    if guest_mem.is_none() {
        // SAFETY: the mapping is owned by `vram_mem`, which outlives the bus
        // and everything built on it.
        let vram = unsafe {
            beemu_gpu::vbe::Vram::new(vram_mem.as_ptr(), beemu_gpu::vbe::VRAM_BYTES as usize)
        };
        bus.register_mmio(
            beemu_gpu::vbe::LFB_BASE,
            beemu_gpu::vbe::VRAM_BYTES,
            Rc::new(RefCell::new(vram)),
        );
    }

    // Port I/O bus with all devices.
    let mut pio = PioBusImpl::new();

    // PIC (8259A interrupt controller).
    let pic: Rc<RefCell<Pic>> = Rc::new(RefCell::new(Pic::new()));
    pio.register(0x20, 2, pic.clone());
    // Slave PIC (IRQ 8-15, cascaded onto the master's IRQ 2): the disk lives
    // on IRQ 14, so without it storage interrupts never reach the guest.
    pio.register(
        0xA0,
        2,
        Rc::new(RefCell::new(beemu_devices::pic::PicSlavePort::new(pic.clone()))),
    );

    // UART (serial port COM1 at 0x3F8, IRQ 4). BEEMU_STDIN pre-loads received
    // bytes so a scripted session can be fed to a serial console/shell.
    let uart: Rc<RefCell<Uart16550>> = Rc::new(RefCell::new(Uart16550::com1(pic.clone())));
    if let Ok(input) = env::var("BEEMU_STDIN") {
        // Interpret literal "\n" as newlines for convenience.
        uart.borrow_mut().push_rx_str(&input.replace("\\n", "\n"));
    }
    pio.register(0x3F8, 8, uart.clone());

    // PIT (8253 timer at 0x40).
    let pit: Rc<RefCell<Pit>> = Rc::new(RefCell::new(Pit::new(pic.clone())));
    pio.register(0x40, 4, pit.clone());
    // The PCH decodes the same timer a second time at 0x50 to 0x53 (the
    // host lists it as "timer1"). With nothing there the four ports float
    // at 0xFF, and a counter that reads back at 0x50 is one of the things a
    // program that knows the chipset can look for.
    pio.register(0x50, 4, pit.clone());

    // KBC (8042 keyboard controller). The real chip decodes only the data port
    // (0x60) and the command/status port (0x64) — 0x61 belongs to System Control
    // Port B, so it must not be swallowed by this range.
    let kbc: Rc<RefCell<Kbc8042>> = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    pio.register(0x60, 1, kbc.clone());
    pio.register(
        0x64,
        1,
        Rc::new(RefCell::new(beemu_devices::kbc::KbcCommandPort::new(kbc.clone()))),
    );

    // BEEMU_KEYS types a string on the keyboard once the guest has settled.
    // "Settled" rather than a fixed instruction count because the console a
    // getty puts on tty1 appears late in a boot and flushes its input queue
    // when it opens the terminal — anything typed earlier is discarded. A
    // guest sitting at a prompt is idle, so waiting for a stretch of idle
    // outer-loop iterations lands the keystrokes where a person would type
    // them. BEEMU_KEYS_AT sets an optional instruction floor as well.
    let keys_text = env::var("BEEMU_KEYS").ok().map(|s| s.replace("\\n", "\n"));
    let keys_at: u64 = env::var("BEEMU_KEYS_AT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    /// Consecutive halted outer-loop iterations (each ~1 ms) after which the
    /// guest counts as waiting for input. A guest at a prompt still wakes for
    /// every timer tick, so what distinguishes it is going straight back to
    /// sleep each time.
    const KEYS_IDLE_SETTLE: u32 = 3000;
    /// How many times to retype. A boot has its own multi-second pauses, and a
    /// terminal flushes anything typed before it was opened, so the text is
    /// offered again on each new idle stretch until the attempts run out.
    const KEYS_MAX_ATTEMPTS: u32 = 24;
    let mut keys_idle: u32 = 0;
    let mut keys_attempts: u32 = 0;
    let keys_enabled = keys_text.is_some();

    // System Control Port B (0x61): PIT channel 2 gate/OUT + refresh toggle.
    // Linux polls this while calibrating the TSC against the PIT.
    let port61: Rc<RefCell<Port61>> = Rc::new(RefCell::new(Port61::new(pit.clone())));
    pio.register(Port61::PORT, 1, port61.clone());

    // The registers ACPI's tables name. They have to exist before the tables
    // do: a guest reads the FADT, finds these addresses in it, and starts
    // using them without checking that anything answers.
    //
    // Its timer reads whichever clock the rest of the machine's timers run on:
    // the host's under hardware virtualisation, where the guest's cycle
    // counter is the host's too, and the machine's own otherwise.
    let acpi_pm: Rc<RefCell<beemu_devices::AcpiPm>> = Rc::new(RefCell::new(if kvm_requested {
        beemu_devices::AcpiPm::on_host_clock()
    } else {
        beemu_devices::AcpiPm::new()
    }));
    pio.register(
        beemu_devices::acpi_pm::PM_BASE,
        beemu_devices::acpi_pm::PM_LEN,
        acpi_pm.clone(),
    );

    // VGA CRTC registers (0x3D4 index / 0x3D5 data): the hardware cursor and
    // `vgacon`'s scroll start-address. Same device as the 0xB8000 text memory.
    pio.register(VGA_CRTC_BASE, 2, vga.clone());

    // The index/data pair the firmware sets graphics modes through. This is
    // beemu's own path to its own adapter, not something a guest is expected
    // to know: what a guest sees is the VESA service the firmware builds on
    // top of it.
    // It sits where the card's I/O address register says it does.
    pio.register(
        beemu_gpu::vbe::REGISTER_BASE,
        beemu_gpu::vbe::REGISTER_PORTS,
        gpu.clone() as Rc<RefCell<dyn Pio>>,
    );
    // A guest that was promised a Bochs display gets that interface too, at
    // the ports its driver looks for. Registered as registers rather than a
    // span of bytes: both ports are sixteen bits wide and they sit one byte
    // apart, so a word access to the data port is one register read and not
    // two bytes, the second of which belongs to nobody.
    if bochs_display {
        pio.register_wide(
            beemu_gpu::vbe::BOCHS_INDEX_PORT,
            2,
            Rc::new(RefCell::new(beemu_gpu::vbe::BochsPorts(gpu.clone()))),
        );
    }

    // PCI host bridge.
    let pci_hb: Rc<RefCell<PciHostBridge>> = Rc::new(RefCell::new(PciHostBridge::new()));
    pci_hb.borrow_mut().register(Box::new(match chipset {
        Some(c) => IntelHostBridge::new().with_identity(c.host_bridge),
        None => IntelHostBridge::new(),
    }));
    // The bridge the legacy devices are described as sitting behind.
    pci_hb.borrow_mut().register(Box::new(match chipset {
        Some(c) => beemu_devices::LpcBridge::new().with_identity(c.lpc),
        None => beemu_devices::LpcBridge::new(),
    }));
    // The TPM: the chipset's firmware TPM, with `swtpm` behind it doing the
    // cryptography. Measured here, before anything has run, as the first code
    // on a board measures it; the log goes into memory with the ACPI tables.
    // `BEEMU_TPM=off` leaves it out, for a machine whose board has none.
    // Which firmware the board has: `BEEMU_FIRMWARE=uefi` for UEFI, in flash
    // at the top of the address space; the BIOS in the low megabyte
    // otherwise. UEFI runs under hardware virtualisation only for now — the
    // interpreter has no flash part to fetch from.
    let uefi = env::var("BEEMU_FIRMWARE").is_ok_and(|v| v.eq_ignore_ascii_case("uefi"));
    if uefi && !kvm_requested {
        eprintln!("beemu: the UEFI firmware needs BEEMU_KVM");
        std::process::exit(1);
    }
    // Interrupt remapping, and with it beemu's own I/O APIC in place of the
    // kernel's (see `beemu::ioapic`). Only with UEFI: a BIOS machine boots
    // through real mode, where interrupts come from the 8259 through the
    // processor's ExtINT, and that stays with the kernel's PIC.
    if iommu_fitted && uefi {
        iommu.borrow_mut().offer_interrupt_remapping();
    }
    let tpm_fitted = env::var("BEEMU_TPM").map_or(true, |v| v != "off" && v != "0");
    let mut tpm_log = None;
    if tpm_fitted {
        use beemu_devices::tpm::{Identity, Tpm, CRB_BASE, CRB_LEN};
        let boot_disk = disk_path.filter(|_| booting_disk && !boot_is_optical);
        let state = tpm_state_dir(boot_disk);
        let engine = start_tpm(&state, &board.bios_version, uefi).map(|(engine, measured)| {
            tpm_log = measured;
            engine
        });
        if engine.is_some() {
            println!("beemu: tpm, state in {}", state.display());
        }
        // The board's TPM, as the host's own reports itself when it can be
        // asked; Intel's firmware TPM otherwise.
        let identity = if chipset.is_some() {
            Identity::host_or_default()
        } else {
            Identity::intel_ptt()
        };
        bus.register_mmio(
            CRB_BASE,
            CRB_LEN,
            Rc::new(RefCell::new(Tpm::new(engine, identity))),
        );
    }

    // The chipset's small functions: the SMBus controller, with nothing on
    // its bus, and the shared SRAM. Nothing depends on either, and every
    // board of the family lists both.
    {
        use beemu_devices::smbus::{SharedSram, SmBus, SmBusPci, IO_BASE, IO_PORTS};
        let smbus = match chipset.and_then(|c| c.smbus) {
            Some(id) => SmBus::new().with_identity(id),
            None => SmBus::new(),
        };
        let smbus = Rc::new(RefCell::new(smbus));
        pio.register(IO_BASE, IO_PORTS, smbus.clone());
        pci_hb.borrow_mut().register(Box::new(SmBusPci(smbus)));
        pci_hb.borrow_mut().register(Box::new(match chipset.and_then(|c| c.shared_sram) {
            Some(id) => SharedSram::new().with_identity(id),
            None => SharedSram::new(),
        }));
    }
    // The SPI controller, which the firmware writes its flash through. A
    // UEFI machine connects it to the flash part once that exists, below.
    let spi = {
        use beemu_devices::spi::{Spi, SpiPci, BAR_LEN, SPIBAR};
        let spi = match chipset.and_then(|c| c.spi) {
            Some(id) => Spi::new().with_identity(id),
            None => Spi::new(),
        };
        let spi = Rc::new(RefCell::new(spi));
        pci_hb.borrow_mut().register(Box::new(SpiPci(spi.clone())));
        bus.register_mmio(SPIBAR, BAR_LEN, spi.clone());
        spi
    };
    // The display, so an operating system can find it and read where its
    // framebuffer is. A VGA-compatible controller in config space is how both
    // Linux and Windows decide which device is the machine's screen.
    //
    // It is a card, so it is in a slot: the graphics port at 00:01.0, with
    // the card on the bus behind it. The port forwards what the card
    // occupies — its framebuffer, its register block, and the legacy VGA
    // ranges that make it the display the machine starts on.
    {
        use beemu_devices::pci::{RootPort, Windows, SLOT_GRAPHICS_PORT};
        use beemu_gpu::vbe::{LFB_BASE, REGISTER_BASE, VRAM_BYTES};
        let port = RootPort::new(SLOT_GRAPHICS_PORT, 0x1901, 1, 2);
        let port = match chipset.and_then(|c| c.graphics_port) {
            Some(id) => port.with_identity(id),
            None => port,
        };
        pci_hb.borrow_mut().register(Box::new(port.with_card(
            Box::new(beemu_gpu::vbe::DisplayPci(gpu.clone())),
            Windows {
                io: Some((REGISTER_BASE & 0xF000, REGISTER_BASE | 0x0FFF)),
                memory: None,
                prefetchable: Some((LFB_BASE as u32, (LFB_BASE + VRAM_BYTES - 1) as u32)),
                vga: true,
            },
        )));
    }

    // The USB controller, and the keyboard and mouse on it. This is where
    // input is meant to arrive: the 8042 above is what answers before a driver
    // has loaded, which is the same job it does on real hardware.
    let usb = Rc::new(RefCell::new(
        // 00:14.0, where the chipset has it.
        {
            let x = beemu_devices::xhci::Xhci::new(beemu_devices::pci::SLOT_XHCI);
            match chipset {
                Some(c) => x.with_identity(c.xhci),
                None => x,
            }
        }
        .with_irq(pic.clone(), beemu_devices::xhci::DEFAULT_IRQ),
    ));
    // The keyboard and mouse as likenesses of ones plugged into this host
    // (`BEEMU_KBDLIKE`, `BEEMU_MOUSELIKE`: vendor and product, `046d:c53f`),
    // where that was asked for and the device is there to be read.
    for (var, what) in [("BEEMU_KBDLIKE", "keyboard"), ("BEEMU_MOUSELIKE", "mouse")] {
        let Some(id) = env::var(var).ok().filter(|v| !v.is_empty()) else { continue };
        let made = beemu::usblike::from_host(&id).and_then(|l| {
            let mut usb = usb.borrow_mut();
            if what == "keyboard" { usb.keyboard().be_like(l) } else { usb.mouse().be_like(l) }
        });
        match made {
            Ok(()) => println!("beemu: the {what} is a likeness of this computer's {id}"),
            Err(why) => eprintln!("beemu: the {what} stays the plain one: {why}"),
        }
    }
    pci_hb
        .borrow_mut()
        .register(Box::new(beemu_devices::xhci::XhciPci(usb.clone())));
    bus.register_mmio(
        beemu_devices::xhci::DEFAULT_BAR,
        beemu_devices::xhci::BAR_LEN,
        usb.clone(),
    );

    // The network card, and the interface behind it. Without an interface the
    // card is still fitted and its driver still binds — it simply reports no
    // link, which is a machine with an unplugged cable rather than a machine
    // whose network mysteriously does not exist.
    // A machine defined with no network has the card and no cable.
    let unplugged = env::var("BEEMU_NETWORK").is_ok_and(|v| v == "none");
    let opened = if unplugged {
        Err(std::io::Error::other("network: none, so no interface"))
    } else {
        beemu_devices::tap::Tap::open("beemu0")
    };
    let tap = match opened {
        Ok(mut t) => {
            // This is the interface the guest sits behind, so it is the one
            // that gets an address, forwarding and translation — and a DHCP
            // server, so the guest finds all of that out without being told.
            t.provision_host();
            println!("beemu: network on {}", t.name());
            Some(t)
        }
        Err(e) => {
            eprintln!("beemu: {e}");
            None
        }
    };
    let nic = Rc::new(RefCell::new(
        beemu_devices::e1000::E1000::new(
            // The only device on its bus: see the slot it is put in, below.
            0,
            // An address from Intel's own block, as the card it claims to be
            // would carry. The obvious alternative, a locally administered
            // one, is what every virtual machine uses, and the prefix this
            // had (52:54:00) is the single best-known of them. Colliding with
            // a real card is not a risk: the guest's link is routed, not
            // bridged, so no other card ever sees this address.
            [0x00, 0x1B, 0x21, 0xBE, 0xEE, 0x00],
            tap,
        )
        .with_irq(pic.clone(), 11),
    ));
    // A card as well, in the chipset's first slot at 00:1C.0.
    {
        use beemu_devices::e1000::DEFAULT_BAR;
        use beemu_devices::pci::{RootPort, Windows, SLOT_ROOT_PORT};
        let port = RootPort::new(SLOT_ROOT_PORT, 0xA338, 2, 5);
        let port = match chipset.and_then(|c| c.root_port) {
            Some(id) => port.with_identity(id),
            None => port,
        };
        pci_hb.borrow_mut().register(Box::new(port.with_card(
            Box::new(beemu_devices::e1000::E1000Pci(nic.clone())),
            Windows {
                // The megabyte the card's registers are in.
                memory: Some((DEFAULT_BAR as u32 & 0xFFF0_0000, DEFAULT_BAR as u32 | 0x000F_FFFF)),
                ..Windows::default()
            },
        )));
    }
    bus.register_mmio(
        beemu_devices::e1000::DEFAULT_BAR,
        beemu_devices::e1000::BAR_LEN,
        nic.clone(),
    );

    // A real card of the host's, handed over whole: `BEEMU_PASSTHROUGH` names
    // it (`0000:01:00.0`). It goes in a slot of its own — the chipset's root
    // port at 00:1B.0 — with every byte of guest RAM mapped for it, because
    // the card reads and writes guest memory itself.
    let passthrough = match env::var("BEEMU_PASSTHROUGH") {
        Ok(name) if kvm_requested => {
            let mem = guest_mem.as_ref().expect("hardware guest memory");
            let low = (ram_size as u64).min(beemu::firmware::PCI_HOLE);
            let mut ranges = vec![(0, low, mem.as_ptr())];
            if ram_size as u64 > low {
                // SAFETY: inside the guest memory mapping.
                ranges.push((0x1_0000_0000, ram_size as u64 - low, unsafe { mem.as_ptr().add(low as usize) }));
            }
            // On the line the network card's slot shares; the card moves to
            // MSI once its driver is up.
            match beemu::passthrough::Passthrough::open(&name, 4 << 16, &ranges, 10) {
                Ok(p) => {
                    println!("beemu: passthrough {name}: {:?}", p.bars);
                    let p = Rc::new(RefCell::new(p));
                    let (pref, mem_window) = p.borrow().windows();
                    let port = beemu_devices::pci::RootPort::new(0x1B << 11, 0xA340, 4, 17);
                    pci_hb.borrow_mut().register(Box::new(port.with_card(
                        Box::new(beemu::passthrough::PassthroughPci(p.clone())),
                        beemu_devices::pci::Windows {
                            io: p.borrow().io_window(),
                            memory: mem_window,
                            prefetchable: pref,
                            vga: false,
                        },
                    )));
                    for (at, len) in p.borrow().traps() {
                        bus.register_mmio(
                            at,
                            len,
                            Rc::new(RefCell::new(beemu::passthrough::Traps(p.clone(), at))),
                        );
                    }
                    for b in p.borrow().bars.iter().filter(|b| b.io) {
                        pio.register(
                            b.at as u16,
                            b.size as u16,
                            Rc::new(RefCell::new(beemu::passthrough::IoBar(p.clone(), b.index))),
                        );
                    }
                    Some(p)
                }
                // Not fatal: the same machine is started on a host booted to
                // play games, where the card is the host's. It runs without
                // it then, as a desktop runs with its card taken out.
                Err(e) => {
                    eprintln!("beemu: passthrough {name}: {e}; starting without it");
                    None
                }
            }
        }
        _ => None,
    };
    // One region covering 0xCF8-0xCFF: the address register and the data
    // register are two halves of the same device, and the bus hands the
    // device an offset within the region.
    pio.register(0xCF8, 8, pci_hb.clone());
    // And the same functions by address, as a PCI Express machine reaches
    // them, at the window the host bridge's PCIEXBAR and the MCFG table name.
    bus.register_mmio(
        beemu_devices::pci::ECAM_BASE,
        beemu_devices::pci::ECAM_LEN,
        Rc::new(RefCell::new(beemu_devices::pci::Ecam(pci_hb.clone()))),
    );

    // The image named on the command line, as the drive it belongs in.
    //
    // An ISO is optical media, so it goes in the optical drive: a guest that
    // finds a disc uses its optical path (read-only, a table of contents,
    // 2048-byte blocks) instead of treating the image as a hard disk it
    // could write to. Anything else is a hard disk, and is the one the
    // machine boots.
    //
    // Both go on the SATA controller, below. There is no IDE controller: the
    // chipset this machine claims never had one, and the one that used to be
    // here — a PIIX3, with the disc on its primary channel because that was
    // the only path the firmware could boot through — was a part fifteen
    // years older than the board around it.
    type Drive = Box<dyn beemu_devices::disk::Disk>;
    let mut optical_disc: Option<Drive> = None;
    let mut boot_disk: Option<Drive> = None;
    if let Some(path) = disk_path.filter(|_| booting_disk) {
        use beemu_devices::disk::SparseImage;
        let at = std::path::Path::new(path);
        if boot_is_optical {
            println!("beemu: attaching the image as a SATA optical drive");
            // Opened, not loaded: a disc is read a few hundred megabytes at a
            // time out of something that may be five gigabytes.
            match SparseImage::open_read_only(at) {
                Ok(image) => optical_disc = Some(Box::new(image)),
                Err(e) => {
                    eprintln!("beemu: cannot open {path}: {e}");
                    std::process::exit(1);
                }
            }
        } else {
            // Opened rather than loaded, and writable: booting from an
            // installed system means writing to it as it runs.
            match SparseImage::open(at, 0) {
                Ok(image) => boot_disk = Some(Box::new(image)),
                Err(e) => {
                    eprintln!("beemu: cannot open {path}: {e}");
                    std::process::exit(1);
                }
            }
        }
    }

    // The sound card. Its samples go to the host's speakers if there are any;
    // if there are not, the card still works — streams run, positions advance,
    // interrupts fire — which is a machine with nothing plugged into the jack
    // rather than a machine with no sound card.
    let hda = Rc::new(RefCell::new(
        // 00:1F.3, a function of the same device as the LPC bridge.
        {
            let h = beemu_devices::hda::Hda::new(beemu_devices::pci::SLOT_AUDIO);
            match chipset {
                Some(c) => h.with_identity(c.audio),
                None => h,
            }
        }
            .with_irq(pic.clone(), beemu_devices::hda::DEFAULT_IRQ),
    ));
    // Always fitted; whether anything is heard follows the window (see
    // `audio::set_audible`), which a machine started without one may be
    // given later.
    hda.borrow_mut()
        .set_sink(Box::new(beemu::audio::HostSink::new()));
    if env::var("BEEMU_HEADLESS").is_err() {
        beemu::audio::set_audible(true);
    }
    pci_hb
        .borrow_mut()
        .register(Box::new(beemu_devices::hda::HdaPci(hda.clone())));
    bus.register_mmio(
        beemu_devices::hda::DEFAULT_BAR,
        beemu_devices::hda::BAR_LEN,
        hda.clone(),
    );

    // The SATA controller, which is what a machine of this decade has and
    // what Windows' installer looks for. Every drive is on it.
    //
    // The first port is the disk the firmware calls drive 0x80 and boots: an
    // image named on the command line if it is a disk, else `BEEMU_SATA`,
    // else `BEEMU_DISK`. The second port is the optical drive, when there is
    // a disc. Whatever disks are left over follow, where an operating
    // system finds them and the firmware does not look.
    let mut disks: Vec<Drive> = boot_disk
        .into_iter()
        .chain(sata_disk())
        .chain(second_disk())
        .collect();
    let first = if disks.is_empty() { None } else { Some(disks.remove(0)) };
    // How large it is, for the firmware to answer questions about. Taken
    // before the controller takes ownership of the disk, which is the last
    // point at which anything here can ask.
    let sata_sectors = first.as_ref().map(|d| d.sectors()).unwrap_or(0);
    // The disk the machine boots, on an NVMe drive in an M.2 slot instead
    // of the SATA controller's first port (`BEEMU_NVME`): where a machine
    // of this decade keeps its system, and several times quicker to reach.
    let (first, nvme_disk) = if env::var_os("BEEMU_NVME").is_some() { (None, first) } else { (first, None) };
    let mut ports: Vec<Option<Drive>> = vec![first, None];
    ports.extend(disks.into_iter().map(Some));
    let ahci = Rc::new(RefCell::new(
        // 00:17.0.
        {
            // Serial numbers from the disk the machine boots, as the board's
            // are: kept for as long as the disk is, and nobody else's.
            let seed = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                env::var("BEEMU_SATA").ok().hash(&mut h);
                "drive".hash(&mut h);
                h.finish()
            };
            if let Some(odd) = ports.iter().flatten().map(|d| d.sectors()).find(|s| {
                !beemu_devices::ahci::REAL_DRIVE_SECTORS.iter().any(|m| m.0 == *s)
            }) {
                eprintln!(
                    "beemu: a disk of {odd} sectors is no size the drive it reports as was made in: the guest sees a 500GB drive of another size"
                );
            }
            let a = beemu_devices::ahci::Ahci::new(beemu_devices::pci::SLOT_SATA, ports).with_serials_from(seed);
            let a = match optical_disc {
                Some(disc) => a.with_optical(1, disc),
                None => a,
            };
            match chipset {
                Some(c) => a.with_identity(c.sata),
                None => a,
            }
        }
            .with_irq(pic.clone(), beemu_devices::ahci::DEFAULT_IRQ),
    ));
    pci_hb
        .borrow_mut()
        .register(Box::new(beemu_devices::ahci::AhciPci(ahci.clone())));
    bus.register_mmio(
        beemu_devices::ahci::DEFAULT_BAR,
        beemu_devices::ahci::BAR_LEN,
        ahci.clone(),
    );
    // The NVMe drive, in the slot behind the chipset's root port at
    // 00:1D.0: a card on a bus of its own, as an M.2 drive is.
    let nvme = nvme_disk.map(|disk| {
        use beemu_devices::nvme::{Nvme, NvmePci, BAR_LEN, DEFAULT_BAR, DEFAULT_IRQ};
        use beemu_devices::pci::{RootPort, Windows};
        let seed = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            env::var("BEEMU_SATA").ok().hash(&mut h);
            "nvme".hash(&mut h);
            h.finish()
        };
        let drive = Rc::new(RefCell::new(
            Nvme::new(3 << 16, disk).with_serial_from(seed).with_irq(pic.clone(), DEFAULT_IRQ),
        ));
        let port = RootPort::new(0x1D << 11, 0xA330, 3, 9);
        pci_hb.borrow_mut().register(Box::new(port.with_card(
            Box::new(NvmePci(drive.clone())),
            Windows {
                // The megabyte the drive's registers are in.
                memory: Some((DEFAULT_BAR as u32 & 0xFFF0_0000, DEFAULT_BAR as u32 | 0x000F_FFFF)),
                ..Windows::default()
            },
        )));
        bus.register_mmio(DEFAULT_BAR, BAR_LEN, drive.clone());
        drive
    });

    // A20 gate / System Control port A (port 0x92).
    // Uses shared Cell<bool> for A20 state and reset request.
    let a20_state: Rc<Cell<bool>> = Rc::new(Cell::new(true)); // A20 enabled by BIOS
    let a20_port: Rc<RefCell<A20Port>> = Rc::new(RefCell::new(A20Port::new(a20_state.clone())));
    let reset_requested = a20_port.borrow().reset_requested.clone();
    pio.register(0x92, 1, a20_port.clone());

    // Real-time clock and CMOS RAM. The guest has no other source for the wall
    // clock: Linux reads these registers before it mounts anything, and what it
    // finds becomes the system time. It is seeded from the host's clock, and
    // from then on advances on guest time like every other timer.
    // In deterministic mode the power-on time is part of the machine's
    // definition: the guest reads it back through the RTC during clock
    // initialisation, so a wall-clock value here leaked real time into runs
    // that were otherwise replayable — two identical commands minutes apart
    // agreed for nine hundred million instructions and then parted at
    // exactly the kernel's mach_get_cmos_time().
    let host_unix = if env::var("BEEMU_DET_TSC").is_ok() {
        // 2024-01-01 00:00:00 UTC, an arbitrary fixed power-on moment.
        1_704_067_200
    } else {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    };
    let rtc: Rc<RefCell<Rtc>> = Rc::new(RefCell::new(Rtc::new(
        host_unix,
        ram_size as u64,
        pic.clone(),
    )));
    pio.register(Rtc::BASE, Rtc::PORTS, rtc.clone());

    // LAPIC (MMIO at 0xFEE00000).
    let lapic: Rc<RefCell<Lapic>> = Rc::new(RefCell::new(Lapic::new()));
    bus.register_mmio(Lapic::BASE, 0x1000, lapic.clone());

    // IOAPIC (MMIO at 0xFEC00000), the interpreter's. A machine with
    // interrupt remapping has beemu's own chipset part there instead (see
    // `beemu::ioapic`), and the bus answers with the first region that
    // matches: registered regardless, this one took every access, and the
    // real one never saw Windows program a single pin.
    let ioapic: Rc<RefCell<IoApic>> = Rc::new(RefCell::new(IoApic::new(lapic.clone())));
    if !iommu.borrow().remaps_interrupts() {
        bus.register_mmio(IoApic::BASE, 0x1000, ioapic.clone());
    }

    // HPET (MMIO at 0xFED00000).
    let hpet: Rc<RefCell<Hpet>> = Rc::new(RefCell::new(Hpet::new(pic.clone())));
    bus.register_mmio(Hpet::BASE, 0x1000, hpet.clone());

    let mut flash: Option<beemu_kvm::GuestMemory> = None;
    // Where a UEFI machine's tables go: below its firmware, at the top of
    // the memory under 4 GiB.
    let uefi_tables = uefi.then(|| {
        beemu_uefi::layout::tables_base((ram_size as u64).min(beemu::firmware::PCI_HOLE))
    });

    // Set up the CPU and load the boot sector.
    let mut cpu = Interpreter::new();
    let is_iso;
    // If resuming from a snapshot, `instructions` starts here (skips the loader).
    let mut snap_start_instr: u64 = 0;

    if booting_kernel {
        is_iso = false;
        if let Ok(snapf) = env::var("BEEMU_SNAP_LOAD") {
            // Resume a previously-captured state (e.g. right after the guest's
            // self-decompression) instead of re-running the whole boot.
            let (regs, ram, instr) = load_snapshot(&snapf);
            cpu.regs = regs;
            bus.restore_ram(&ram);
            snap_start_instr = instr;
            println!(
                "beemu: resumed from snapshot {snapf} at instr {instr}, rip={:#018x} cr0={:#x}",
                cpu.regs.rip, cpu.regs.cr0
            );
        } else {
            let kpath = kernel_path.as_deref().unwrap();
            let kernel = std::fs::read(kpath).unwrap_or_else(|e| {
                eprintln!("beemu: failed to read kernel {kpath}: {e}");
                std::process::exit(1);
            });
            let initrd = env::var("BEEMU_INITRD").ok().map(|p| {
                std::fs::read(&p).unwrap_or_else(|e| {
                    eprintln!("beemu: failed to read initrd {p}: {e}");
                    std::process::exit(1);
                })
            }).unwrap_or_default();
            let cmdline = env::var("BEEMU_CMDLINE").unwrap_or_else(|_| {
                "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 console=tty0 nokaslr".to_string()
            });
            println!(
                "beemu: loading Linux bzImage {kpath} ({} bytes), initrd {} bytes",
                kernel.len(), initrd.len()
            );
            println!("beemu: cmdline = {cmdline:?}");
            match linux_boot::load_bzimage(&mut cpu, &mut bus, &kernel, &initrd, &cmdline, ram_size) {
                Ok(entry) => println!("beemu: kernel entry {entry:#x}, boot_params 0x10000"),
                Err(e) => {
                    eprintln!("beemu: bzImage load failed: {e}");
                    std::process::exit(1);
                }
            }
        }
    } else if booting_disk {
        // Detect ISO 9660 images (El Torito boot) vs raw disk images. With no
        // image at all there is no disc in the drive, and the firmware falls
        // through its boot order to the hard disk.
        let image_path = disk_path.unwrap_or("");
        is_iso = boot_is_optical;

        // Resolve where the boot image lives — but do not load it. Reading it
        // in is the firmware's job, through the disk controller, exactly as
        // it would be on a machine that had no emulator underneath it. The
        // VMM only answers the question firmware cannot: which sector.
        // The El Torito catalogue's own sector and the image's length in
        // 512-byte units, both of which the loader asks the firmware for.
        let mut boot_catalog: u32 = 0;
        let mut boot_virt_sectors: u16 = 0;
        let (boot_image_sector, boot_sector_count) = if is_iso {
            println!("beemu: ISO 9660 image detected, parsing El Torito boot record");
            // Read the two places that matter rather than the whole disc.
            // An installation medium is gigabytes; reading it to look at
            // sixteen bytes is the same mistake the hard-disk path used to
            // make, and on a Windows image it is five gigabytes of it.
            //
            // The Boot Record Volume Descriptor is at sector 17 (0x8800), and
            // names the boot catalogue; the initial entry is 0x20 into that.
            let brvd = read_at(image_path, 0x8800, 0x50).unwrap_or_default();
            let boot_catalog_sector = brvd
                .get(0x47..0x4B)
                .and_then(|b| b.try_into().ok())
                .map(u32::from_le_bytes)
                .unwrap_or(0);
            let entry = read_at(
                image_path,
                boot_catalog_sector as u64 * 0x800 + 0x20,
                0x20,
            )
            .unwrap_or_default();
            let sector = entry
                .get(0x08..0x0C)
                .and_then(|b| b.try_into().ok())
                .map(u32::from_le_bytes)
                .unwrap_or(0);
            // The count is in 512-byte virtual sectors; the medium's own
            // sectors are 2048, which is what the firmware reads.
            let virtual_sectors = entry
                .get(0x06..0x08)
                .and_then(|b| b.try_into().ok())
                .map(u16::from_le_bytes)
                .unwrap_or(0);
            let iso_sectors = (virtual_sectors as u32 * 512).div_ceil(0x800).max(1) as u16;
            println!(
                "beemu: El Torito boot image at ISO sector {sector}, \
                 {iso_sectors} sectors for the firmware to load"
            );
            boot_catalog = boot_catalog_sector;
            boot_virt_sectors = virtual_sectors;
            (sector, iso_sectors)
        } else {
            println!("beemu: raw disk image, the firmware will load its MBR");
            (0, 1)
        };

        // Install the firmware and tell it about the machine. It builds the
        // IVT, the BIOS data area and the video state itself, then loads the
        // boot image through the disk controller — all as guest code, which
        // is what lets the same firmware serve the interpreter, the JIT and
        // hardware virtualisation without any of them intercepting anything.
        // A UEFI machine has none of this: its firmware is in flash, at the
        // top of the address space, and finds its boot device for itself.
        if !uefi {
            beemu::firmware::install(
                &mut bus,
                ram_size as u64,
                Some(beemu::firmware::BootImage {
                    lba: boot_image_sector,
                    sectors: boot_sector_count,
                    drive: if is_iso { 0xE0 } else { 0x80 },
                    catalog_sector: boot_catalog,
                    virt_sectors: boot_virt_sectors,
                }),
            );
        }

        beemu::firmware::set_hard_disk_size(&mut bus, sata_sectors);
        // And the disc's own size, in its own blocks. The firmware answers
        // for both drives and has to answer differently about each.
        let cd_blocks = if is_iso {
            disk_path
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| m.len() / 2048)
                .unwrap_or(0)
        } else {
            0
        };
        beemu::firmware::set_optical_size(&mut bus, cd_blocks);

        // The machine's description of itself. Its serial numbers are drawn
        // from the disk it boots, so a machine keeps them for as long as it
        // keeps its disk and no two machines share them.
        {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            env::var("BEEMU_SATA").ok().hash(&mut h);
            if env::var_os("BEEMU_SATA").is_none() {
                disk_path.hash(&mut h);
            }
            let smbios = beemu::smbios::Machine {
                ram_bytes: ram_size as u64,
                cpu: processor.clone(),
                board: board.clone(),
                cores: cpus as u8,
                seed: h.finish(),
            };
            match uefi_tables {
                Some(base) => beemu::smbios::install_at(
                    &mut bus,
                    &smbios,
                    base + beemu_uefi::layout::SMBIOS_OFFSET,
                ),
                None => beemu::smbios::install(&mut bus, &smbios),
            }
        }
        println!(
            "beemu: firmware drives — disk {sata_sectors} sectors, disc {cd_blocks} blocks"
        );

        // And the tables describing everything the firmware cannot answer a
        // question about. These are written from the machine that was
        // assembled above rather than from a constant, because their whole
        // purpose is to carry the facts that differ between machines — which
        // line a card's interrupt pin reaches, where the memory window starts.
        let remapping = iommu.borrow().remaps_interrupts();
        let machine = machine_description(&mut pio, tpm_fitted, iommu_fitted, remapping, cpus);
        let routed: Vec<String> = machine
            .pci_irqs
            .iter()
            .map(|(slot, lines)| format!("{slot:02}:{}", lines[0]))
            .collect();
        println!("beemu: acpi tables, pci interrupts [{}]", routed.join(" "));
        let rsdp = match uefi_tables {
            Some(base) => beemu::acpi::install_at(&mut bus, &machine, base),
            None => beemu::acpi::install(&mut bus, &machine),
        };
        if let Some(base) = uefi_tables {
            let handoff = beemu::uefi::handoff(&beemu::uefi::Machine {
                ram_bytes: ram_size as u64,
                rsdp,
                smbios: base + beemu_uefi::layout::SMBIOS_OFFSET,
                tables: base,
                cpus,
                debug: env::var_os("BEEMU_UEFIDBG").is_some(),
                // Off unless asked for, as on the host board this machine
                // takes its keys from: enrolled, and not enforcing.
                secure_boot: env::var("BEEMU_SECUREBOOT").is_ok_and(|v| v == "on" || v == "1"),
                monitor: beemu::uefi::monitor_mode(),
            });
            let keys = beemu::uefi::host_keys();
            if keys.is_none() {
                eprintln!("beemu: no Secure Boot keys on the host; the firmware starts in setup mode");
            }
            let font = beemu::firmware::host_font().map(|(_, glyphs)| glyphs);
            // The variable store, as this machine last left it.
            let store_path = nvram_path(disk_path.filter(|_| booting_disk && !boot_is_optical));
            let (store, store_file) = open_nvram(&store_path);
            let part = beemu::uefi::flash(&handoff, font.as_deref(), Some(&store), keys.as_deref());
            let mem = beemu_kvm::GuestMemory::new(part.len()).expect("memory for the flash part");
            // SAFETY: the mapping is `part.len()` bytes, freshly made and
            // not yet shared with anything.
            unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), mem.as_ptr(), part.len()) };
            // SAFETY: `mem` is handed to the machine below and lives as long
            // as the controller does; the guest only reads it.
            spi.borrow_mut().attach(unsafe {
                beemu_devices::spi::Part::new(
                    mem.as_ptr(),
                    mem.len(),
                    {
                        use beemu_uefi::layout::{NVRAM_LEN, NVRAM_OFFSET};
                        NVRAM_OFFSET as usize..(NVRAM_OFFSET + NVRAM_LEN) as usize
                    },
                    store_file,
                )
            });
            flash = Some(mem);
            println!(
                "beemu: UEFI firmware, {} KiB; variables in {}",
                beemu::uefi::image().len() / 1024,
                store_path.display()
            );
        }
        // The boot's measurements, where the TPM2 table says they are. The
        // rest of the area is left zero, which is where a log reader stops.
        if let Some(measured) = &tpm_log {
            let len = beemu::acpi::TPM_LOG_LEN as usize;
            let mut area = measured.bytes().to_vec();
            area.resize(len.max(area.len()), 0);
            area.truncate(len);
            let at = uefi_tables.map_or(beemu::acpi::TPM_LOG_BASE, beemu::acpi::tpm_log_at);
            beemu_mem::Bus::write_bytes(&mut bus, at, &area);
        }

        // Power-on state: the reset vector, exactly where the silicon starts.
        // Selector 0xF000 gives a real-mode base of 0xF0000, so the reset
        // vector is at 0xFFFF0 — the last sixteen bytes of the ROM, which is
        // where the far jump into the firmware sits.
        cpu.regs.seg.cs = 0xF000;
        cpu.regs.rip = 0xFFF0;
        cpu.regs.seg.ds = 0;
        cpu.regs.seg.es = 0;
        cpu.regs.seg.ss = 0;
        cpu.regs.set_gpr16(4, 0x7000);
    } else {
        is_iso = false;
        // Boot the built-in Phase 3 kernel.
        assert!(PHASE3_MBR.len() == 512, "built-in MBR must be 512 bytes");
        bus.load_ram(MBR_LOAD, PHASE3_MBR);

        // Set up PAE page tables for long mode (identity-map first 2MB).
        let pml4e = (0x11000u64 | 0x03).to_le_bytes();
        let pdpe = (0x12000u64 | 0x03).to_le_bytes();
        let pde = (0x83u64).to_le_bytes();
        bus.load_ram(0x10000, &pml4e);
        bus.load_ram(0x11000, &pdpe);
        bus.load_ram(0x12000, &pde);

        cpu.regs.seg.cs = 0;
        cpu.regs.rip = MBR_LOAD;
        cpu.regs.seg.ds = 0;
        cpu.regs.seg.es = 0;
        cpu.regs.seg.ss = 0;
        cpu.regs.set_gpr16(4, 0x7C00); // SP
    }

    // Install BIOS services (INT 10h, 11h, 12h, 13h, 15h, 16h, IRQs).
    let ram_size_for_bios = ram_size;
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), ram_size_for_bios);
    // The software BIOS answers through the interpreter's own instruction
    // dispatch, so on hardware it is not in the path at all — and giving it a
    // disk means reading the whole image into memory. For a DVD that is nearly
    // five gigabytes held for a service nothing will call, which is how a
    // machine given three gigabytes of guest memory came to be using eight and
    // was killed by the host part way through booting.
    if booting_disk && !kvm_requested {
        let disk_copy = std::fs::read(disk_path.unwrap()).unwrap_or_default();
        let disk_is_iso = is_iso9660(&disk_copy);
        bios.set_disk(disk_copy, disk_is_iso);
    }

    // The direct-kernel path applies BEEMU_SNAP_LOAD before loading the
    // bzImage; do the same for the disk/ISO path now that the firmware and
    // BIOS disk state are in place. The snapshot replaces regs + RAM, so
    // everything loaded above (MBR, IVT, ROM stubs) is superseded by the
    // captured image; device state stays fresh.
    if !booting_kernel {
        if let Ok(snapf) = env::var("BEEMU_SNAP_LOAD") {
            let (regs, ram, instr) = load_snapshot(&snapf);
            cpu.regs = regs;
            bus.restore_ram(&ram);
            snap_start_instr = instr;
            println!(
                "beemu: resumed from snapshot {snapf} at instr {instr}, rip={:#018x} cr0={:#x}",
                cpu.regs.rip, cpu.regs.cr0
            );
        }
    }
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut clock = VirtualClock::new();
    // Waiting out a halted guest in real time is what a boot actually spends
    // its time on. Unless asked for real-time fidelity, hand the guest the time
    // it is waiting for instead of sleeping through it.
    let realtime_idle = env::var("BEEMU_REALTIME").is_ok();
    let mut idle_skip = Duration::ZERO;
    // How often the outer loop runs. Each pass takes a timestamp, ticks four
    // devices and borrows several RefCells, so what matters is not its cost but
    // how many instructions it is amortised over. Blocks end at control flow,
    // so a JIT that returns here per block pays it far more often.
    let mut loop_iters: u64 = 0;
    let phases_on = env::var("BEEMU_PHASES").is_ok();
    let mut next_phase: u64 = 1_000_000_000;
    let phase_t0 = Instant::now();

    // Initialize the PIC.
    {
        use beemu_devices::pic::{ICW1_ICW4, ICW4_8086};
        let mut p = pic.borrow_mut();
        p.pio_write(0, 1, ICW1_ICW4 as u64);
        p.pio_write(1, 1, 0x08);
        p.pio_write(1, 1, ICW4_8086 as u64);
        p.pio_write(1, 1, 0x00);
    }

    // Program the PIT for the default ~18.2 Hz tick, as firmware would:
    // reload 0 = 65536 counts of the 1.193182 MHz input clock (54.9 ms).
    // Offsets are relative to the region base (0x40), matching the Pio contract.
    {
        use beemu_devices::pit::{CH0, MODE_CMD};
        let mut p = pit.borrow_mut();
        p.pio_write(MODE_CMD, 1, 0x34u64); // ch0, lo/hi, mode 2, binary
        p.pio_write(CH0, 1, 0x00);
        p.pio_write(CH0, 1, 0x00);
    }

    // Display: try SDL, fall back to terminal.
    let headless = env::var("BEEMU_HEADLESS").is_ok();
    // Under hardware virtualisation the window is opened by its own thread,
    // beside the guest rather than inside its loop, so none is made here.
    let mut display = if headless || kvm_requested {
        None
    } else {
        match Display::new() {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("beemu: SDL display unavailable ({e}); using terminal.");
                None
            }
        }
    };

    // Interactive run loop.
    let mut instructions: u64 = snap_start_instr;
    // Last RIP an idle HLT was logged at, so a guest idling in its HLT loop
    // (e.g. a shell blocked on read) logs once instead of once per timer wake.
    let mut last_hlt_rip: u64 = u64::MAX;
    // Snapshot save trigger: dump regs+RAM to BEEMU_SNAP_SAVE when the instruction
    // counter first reaches BEEMU_SNAP_AT (decimal), then keep running.
    let snap_save = env::var("BEEMU_SNAP_SAVE").ok();
    let snap_at: Option<u64> = env::var("BEEMU_SNAP_AT").ok().and_then(|s| s.parse().ok());
    let mut snap_done = false;
    let irq_dbg = env::var("BEEMU_IRQDBG").is_ok();
    let mut irqs_delivered: u64 = 0;
    let mut halted = false;
    let mut errored = false;
    // Host time spent rendering and polling since the timers were last
    // advanced. It is taken off the guest's clock rather than handed to it —
    // see `VirtualClock::charge_host_overhead`.
    let mut host_overhead = Duration::ZERO;
    let mut last_frame = Instant::now();
    let mut last_tick = Instant::now();
    let mut last_tick_instr: u64 = snap_start_instr;
    let det_tsc = env::var("BEEMU_DET_TSC").is_ok();
    let mut last_terminal_print = Instant::now();

    // Lightweight always-on ring buffer of (instr#, cs, rip, op0, op1) for crash
    // context — cheap to push, formatted only on a fault. Verbose per-instruction
    // logging is opt-in via BEEMU_TRACE.
    // A fixed ring with a wrapping index: this is written for every retired
    // instruction, and a VecDeque's push/pop pair showed up in the profile as
    // a measurable share of the outer loop.
    let trace_on = env::var("BEEMU_TRACE").is_ok();
    let progress_on = trace_on || env::var("BEEMU_PROGRESS").is_ok();
    let rsp_trap = env::var("BEEMU_RSPTRAP").is_ok();
    let parse_hex = |k: &str, dflt: u64| -> u64 {
        env::var(k).ok().and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()).unwrap_or(dflt)
    };
    let trace_lo = parse_hex("BEEMU_TRACE_LO", 0);
    let trace_hi = parse_hex("BEEMU_TRACE_HI", u64::MAX);
    let valtrap = env::var("BEEMU_VALTRAP").ok()
        .or_else(|| env::var("BEEMU_VALANY").ok())
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
    let valtrap_any = env::var("BEEMU_VALANY").is_ok();
    let rip_trap: Option<u64> = env::var("BEEMU_RIPTRAP").ok()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
    // BEEMU_RIPTRAP_AFTER=<decimal instr count>: only arm the RIPTRAP past this
    // many instructions, so a trap on an address hit in early setup can instead
    // catch a *later* (e.g. stuck-loop) occurrence.
    let riptrap_after: u64 = env::var("BEEMU_RIPTRAP_AFTER").ok()
        .and_then(|s| s.parse().ok()).unwrap_or(0);
    // BEEMU_STACKTRAP: trip the first time user code (CPL 3) tries to execute
    // from the high user-address range (the stack / anonymous mappings). A
    // non-PIE static binary only ever runs from its fixed low text, so reaching
    // 0x7000_0000_0000+ means a corrupted return address or function pointer —
    // the trace ring buffer then shows the control transfer that got there.
    let stack_trap = env::var("BEEMU_STACKTRAP").is_ok();
    let stop_after: Option<u64> = env::var("BEEMU_STOPAFTER")
        .ok()
        .and_then(|s| s.parse().ok());
    let trunc_at: Option<u64> = env::var("BEEMU_TRUNCAT").ok()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
    let mut valtrap_hit = false;
    // BEEMU_CR3LOG: log the first time each distinct address-space PGD is loaded
    // into CR3 (deduped across the PTI kernel/user pair by masking bit 12), with
    // the instruction count, rip and cs. Traces address-space creation across
    // fork/exec — if a fork never produces a NEW PGD, the child shares the
    // parent's mm. BEEMU_CR3LOG_AT (decimal) starts logging only past that
    // instruction count, to skip the boot's setup churn and focus on the fork.
    let cr3log = env::var("BEEMU_CR3LOG").is_ok();
    let cr3log_at: u64 = env::var("BEEMU_CR3LOG_AT").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut seen_pgd: std::collections::HashSet<u64> = std::collections::HashSet::new();
    // Consecutive PGD-base tracking: past cr3log_at, log every time the running
    // address space changes (PTI kernel/user pairs collapsed via bit 12), marking
    // whether that PGD was seen before — so a fork's parent<->child switching is
    // visible even when the child reuses a recycled PGD.
    let mut prev_pgd: u64 = u64::MAX;
    // BEEMU_FAST turns off the crash-context ring and the runaway detector, both
    // of which now live in the CPU — `Interpreter::tracing` reads the switch
    // directly, so there is nothing for the run loop to decide.
    let mut next_progress: u64 = 20_000_000;
    // Whether the CPU may run a whole batch on its own. Each of these debug
    // facilities has to look at every instruction as it retires, so any of them
    // puts the run loop back in charge of stepping one at a time. The crash
    // ring and the runaway detector are not in this list: they moved into the
    // CPU, so they cost nothing here and stay on either way.
    let batched = !cr3log
        && !trace_on
        && !rsp_trap
        && !stack_trap
        && rip_trap.is_none()
        && valtrap.is_none()
        && snap_save.is_none();
    // The bootloader self-reset heuristic is checked inside the batch instead
    // of keeping every disc boot — the case that matters most — stepping one
    // instruction at a time through the run loop.
    cpu.watch_iso_reset = is_iso;

    // Hardware virtualisation runs the guest on the real CPU. Everything
    // above this point is shared — the same devices, the same firmware, the
    // same boot image — because the only thing that changes is what executes
    // instructions. The software engines remain the reference: they are
    // reproducible, and the deterministic differential can be run against
    // them, neither of which is true of silicon.
    if let Some(mem) = guest_mem {
        run_on_hardware(
            mem,
            &mut bus,
            &mut pio,
            ram_size as u64,
            pic.clone(),
            &mut clock,
            vga.clone(),
            headless,
            kbc.clone(),
            keys_text.clone(),
            nic.clone(),
            vram_mem,
            gpu.clone(),
            usb.clone(),
            hda.clone(),
            ahci.clone(),
            nvme.clone(),
            acpi_pm.clone(),
            rtc.clone(),
            hpet.clone(),
            pci_hb.clone(),
            iommu.clone(),
            pit.clone(),
            cpus,
            flash,
            passthrough,
        );
        return;
    }

    loop {
        // 0. If errored, stop everything.
        if errored {
            break;
        }

        // 1. Deliver pending interrupts (only if not errored).
        if !errored && cpu.regs.get_flag(beemu_cpu::regs::IF) {
            let lapic_vec = lapic.borrow_mut().ack_interrupt();
            let (vec, src) = match lapic_vec {
                Some(v) => (Some(v), "lapic"),
                None => (pic.borrow_mut().ack_interrupt(), "pic"),
            };
            if let Some(vec) = vec {
                if irq_dbg && irqs_delivered < 12 {
                    let (irr, imr, isr) = pic.borrow().debug_state();
                    eprintln!(
                        "beemu: IRQ vector={vec:#04x} src={src} pic(irr={irr:#04x},imr={imr:#04x},isr={isr:#04x}) at instr={instructions} rip={:#018x}",
                        cpu.regs().rip
                    );
                }
                irqs_delivered += 1;
                let cs_before_int = cpu.regs().seg.cs;
                let rip_before_int = cpu.regs().rip;
                if let Err(e) = cpu.interrupt(&mut bus, &mut pio, vec) {
                    eprintln!("beemu: interrupt delivery error: {e}");
                    break;
                }
                let cs_after_int = cpu.regs().seg.cs;
                if irq_dbg && cs_after_int != cs_before_int {
                    eprintln!("beemu: INT vec={:#04x} cs {cs_before_int:#06x}->{cs_after_int:#06x} rip_before={rip_before_int:#018x} rip_after={:#018x}",
                        vec, cpu.regs().rip);
                }
                halted = false;
            }
        }

        // 2. Execute a batch of instructions.
        // Sync A20 state from the shared Cell to the CPU.
        cpu.regs.a20_enabled = a20_state.get();
        if !halted && batched {
            // Nothing here needs to look at every instruction, so let the CPU
            // run a whole run of them without coming back. The checks that do
            // have to happen per instruction — the crash-context ring, the
            // runaway detector, interrupt latency — moved into `run_upto`.
            let mut budget = BATCH_SIZE;
            if let Some(limit) = stop_after {
                budget = budget.min(limit.saturating_sub(instructions));
            }
            budget = budget.min(MAX_INSTRUCTIONS.saturating_sub(instructions));
            if budget == 0 {
                eprintln!("beemu: stopping after {instructions} instructions (BEEMU_STOPAFTER)");
                dump_guest_memory(&mut cpu, &bus);
                // Break, not `halted = true`: the machine is not halted, the
                // run is over. Pretending it halted left the loop live — the
                // next timer interrupt un-halted it, the exhausted budget
                // printed this line again, and the process spun forever. With
                // IF clear it also tripped the dead-halt diagnostic, which
                // made an artificial stop look like a wedged guest.
                break;
            } else {
                let pending = || {
                    pic.borrow().pending_irqs() || lapic.borrow().pending_vector.is_some()
                };
                let (n, res) =
                    cpu.run_upto(&mut bus, &mut pio, &mut clock, budget as u32, &pending);
                instructions += n as u64;
                match res {
                    Ok(StopReason::Done) => {}
                    Ok(StopReason::Hlt) => halted = true,
                    Err(e) => {
                        eprintln!("beemu: CPU error: {e}");
                        dump_trace_paged(&mut cpu, &bus);
                        errored = true;
                    }
                }
                if cpu.iso_reset {
                    cpu.iso_reset = false;
                    eprintln!(
                        "=== ISO bootloader self-reset at instruction {instructions} ==="
                    );
                    errored = true;
                }
                if cpu.runaway {
                    cpu.runaway = false;
                    eprintln!(
                        "beemu: RUNAWAY — executing uniform data @ rip={:#018x} (bad branch). \
                         Trace below shows the offending branch:",
                        cpu.regs().rip
                    );
                    dump_trace_paged(&mut cpu, &bus);
                    errored = true;
                }
            }
        } else if !halted {
            for batch_pos in 0..BATCH_SIZE {
                // Interrupts are delivered by the outer loop, so a full batch
                // between checks would leave a raised line waiting hundreds of
                // thousands of instructions. Devices driven one byte per
                // interrupt — a 16450-style UART, the keyboard — then make no
                // progress at all: the serial driver times out and re-arms
                // forever, and the guest's console output never goes out.
                // Leave the batch as soon as something is pending so delivery
                // stays close to when the device asserted the line.
                if batch_pos & 0xFF == 0
                    && batch_pos != 0
                    && cpu.regs.get_flag(beemu_cpu::regs::IF)
                    && (pic.borrow().pending_irqs()
                        || lapic.borrow().pending_vector.is_some())
                {
                    break;
                }
                if !snap_done {
                    if let (Some(ref f), Some(at)) = (&snap_save, snap_at) {
                        if instructions >= at {
                            save_snapshot(f, cpu.regs(), bus.ram(), instructions);
                            snap_done = true;
                        }
                    }
                }
                // BEEMU_STOPAFTER=<decimal>: stop after this many instructions.
                // Profilers cost tens of times the runtime, so a profiling run
                // needs a slice of the boot rather than all of it.
                if let Some(limit) = stop_after {
                    if instructions >= limit {
                        eprintln!("beemu: stopping after {instructions} instructions (BEEMU_STOPAFTER)");
                        halted = true;
                        break;
                    }
                }
                if instructions >= MAX_INSTRUCTIONS {
                    eprintln!("beemu: instruction cap reached ({MAX_INSTRUCTIONS})");
                    halted = true;
                    break;
                }

                let cs_before = cpu.regs().seg.cs;
                let rip_before = cpu.regs().rip;

                // BEEMU_CR3LOG: trace address-space (PGD) activity. Before the
                // cr3log_at threshold, only log each PGD the first time it runs
                // (a cheap boot-wide overview). Past the threshold, log every
                // consecutive change of the running PGD (the fork window), so the
                // parent<->child switching pattern is visible.
                if cr3log {
                    let pgd = (cpu.regs().cr3 & 0x000F_FFFF_FFFF_F000) & !0x1000;
                    let first = seen_pgd.insert(pgd);
                    if instructions >= cr3log_at {
                        if pgd != prev_pgd {
                            prev_pgd = pgd;
                            eprintln!(
                                "[CR3] instr={instructions} PGD={pgd:#x}{} raw_cr3={:#x} rip={rip_before:#x} cs={cs_before:#x}",
                                if first { " NEW" } else { "" },
                                cpu.regs().cr3
                            );
                        }
                    } else if first {
                        eprintln!(
                            "[CR3] instr={instructions} PGD={pgd:#x} NEW raw_cr3={:#x} rip={rip_before:#x} cs={cs_before:#x}",
                            cpu.regs().cr3
                        );
                    }
                }

                // Verbose trace (opt-in). BEEMU_TRACE_LO/HI restrict tracing to a
                // RIP window (hex), keeping it fast enough to reach deep code.
                if trace_on && rip_before >= trace_lo && rip_before < trace_hi {
                    let r = cpu.regs();
                    eprintln!(
                        "TRACE {instructions}: rip={rip_before:#018x} rax={:#x} rcx={:#x} rdx={:#x} rbx={:#x} rbp={:#x} rsp={:#x} rsi={:#x} rdi={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
                        r.gpr[RAX], r.gpr[RCX], r.gpr[RDX], r.gpr[RBX], r.gpr[RBP], r.gpr[RSP], r.gpr[RSI], r.gpr[RDI], r.gpr[R8], r.gpr[R9], r.gpr[R10], r.gpr[R11], r.gpr[R12], r.gpr[R13], r.gpr[R14], r.gpr[R15]
                    );
                }

                // ISO-boot-only heuristic: a third-party bootloader jumping back
                // to 0x0000:0x7C00 after POST means it self-reset (retry loop).
                if is_iso && rip_before == 0x7C00 && cs_before == 0 && instructions > 100_000 {
                    eprintln!("=== ISO bootloader self-reset at instruction {instructions} ===");
                    errored = true;
                    break;
                }

                match cpu.step(&mut bus, &mut pio, &mut clock) {
                    Ok(StopReason::Done) => {
                        // RSP-sanity trap: during early boot the stack lives in
                        // low RAM; a wild RSP means an instruction corrupted it.
                        if rsp_trap && (cpu.regs.gpr[RSP] < 0x1000 || (cpu.regs.gpr[RSP] >= ram_size as u64 && cpu.regs.gpr[RSP] < 0xFFFF_0000_0000_0000)) {
                            eprintln!(
                                "beemu: RSP went wild ({:#x}) at instr @ cs={cs_before:#06x} rip={rip_before:#018x}",
                                cpu.regs.gpr[RSP]
                            );
                            dump_trace_paged(&mut cpu, &bus);
                            errored = true;
                            break;
                        }
                        // Value trap: catch the instruction that first sets a GPR
                        // to BEEMU_VALTRAP (e.g. a specific error code) — pinpoints
                        // where a computed value first goes wrong.
                        // BEEMU_VALTRAP: fire when a RET returns the value (error
                        // propagation). BEEMU_VALANY: fire when it first appears in
                        // any low GPR (find where a value is computed).
                        // BEEMU_TRUNCTRAP: catch the instruction that truncates a
                        // 64-bit kernel pointer to 32 bits. In long mode a pointer
                        // register holding 0x8xxxxxxx with a zero upper half is
                        // almost always a sign-extension/width bug, so stop there
                        // and dump the trace.
                        // BEEMU_TRUNCAT=<hex rip>: when execution reaches that RIP
                        // with a pointer register holding a truncated kernel address
                        // (upper half zero, bit 31 set), stop and dump the trace so
                        // the ring buffer shows which caller produced it.
                        // BEEMU_RIPTRAP=<hex rip>: stop the first time execution
                        // reaches this address and dump the ring buffer, which shows
                        // the control transfer that got us there.
                        if let Some(at) = rip_trap {
                            if !valtrap_hit && cpu.regs().rip == at && instructions >= riptrap_after {
                                valtrap_hit = true;
                                let r = cpu.regs();
                                eprintln!("beemu: RIPTRAP reached {at:#018x} (instr {instructions})");
                                eprintln!("  rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x} rbp={:#x} rsp={:#x}",
                                    r.gpr[RAX], r.gpr[RBX], r.gpr[RCX], r.gpr[RDX], r.gpr[RSI], r.gpr[RDI], r.gpr[RBP], r.gpr[RSP]);
                                eprintln!("  r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
                                    r.gpr[R8], r.gpr[R9], r.gpr[R10], r.gpr[R11], r.gpr[R12], r.gpr[R13], r.gpr[R14], r.gpr[R15]);
                                let (phys, faulted) = cpu.debug_translate(&bus, at);
                                eprintln!("  cr3={:#x} translate(rip)={phys:#x} faulted={faulted}", cpu.regs().cr3);
                                dump_watch_state(&mut cpu, &bus);
                                dump_pointer_windows(&mut cpu, &bus);
                                dump_guest_memory(&mut cpu, &bus);
                                dump_trace_paged(&mut cpu, &bus);
                                errored = true;
                                break;
                            }
                        }
                        if stack_trap && !valtrap_hit
                            && cpu.regs().seg.cs & 3 == 3
                            && cpu.regs().rip >= 0x7000_0000_0000
                            && cpu.regs().rip < 0x0000_8000_0000_0000
                        {
                            valtrap_hit = true;
                            eprintln!(
                                "beemu: STACKTRAP user code executing at {:#018x} (instr {instructions}) rsp={:#x} cr3={:#x} — corrupted return address/pointer (slot ~= rsp-8)",
                                cpu.regs().rip, cpu.regs().gpr[RSP], cpu.regs().cr3
                            );
                            dump_trace_paged(&mut cpu, &bus);
                            errored = true;
                            break;
                        }
                        if let Some(at) = trunc_at {
                            if !valtrap_hit && cpu.regs().rip == at {
                                let r = cpu.regs();
                                for (name, v) in
                                    [("rdi", r.gpr[RDI]), ("rsi", r.gpr[RSI]), ("rdx", r.gpr[RDX]), ("rcx", r.gpr[RCX])]
                                {
                                    if v >> 32 == 0 && v & 0x8000_0000 != 0 {
                                        valtrap_hit = true;
                                        eprintln!(
                                            "beemu: TRUNCAT {name}={v:#x} entering {at:#018x} (instr {instructions})"
                                        );
                                        dump_trace_paged(&mut cpu, &bus);
                                        errored = true;
                                        break;
                                    }
                                }
                                if errored { break; }
                            }
                        }
                        if let Some(v) = valtrap {
                            let r = cpu.regs();
                            let hit = if valtrap_any {
                                r.gpr[RAX] == v || r.gpr[RCX] == v || r.gpr[RDX] == v || r.gpr[RBX] == v
                                    || r.gpr[RSI] == v || r.gpr[RDI] == v || r.gpr[R8] == v || r.gpr[R9] == v
                                    || r.gpr[R10] == v || r.gpr[R11] == v
                            } else {
                                cpu.debug_read_linear(&bus, rip_before) == 0xC3
                                    && cpu.regs().gpr[RAX] == v
                            };
                            if hit && !valtrap_hit {
                                valtrap_hit = true;
                                eprintln!("beemu: VALTRAP {v:#x} @ rip={rip_before:#018x} (instr {instructions})");
                                dump_trace_paged(&mut cpu, &bus);
                                errored = true;
                                break;
                            }
                        }
                        if bus.take_watch_hit() {
                            eprintln!("WATCH: written by instr {instructions} rip={rip_before:#018x}");
                        }
                        instructions += 1;
                    }
                    Ok(StopReason::Hlt) => {
                        if !halted && rip_before != last_hlt_rip {
                            last_hlt_rip = rip_before;
                            eprintln!(
                                "beemu: HLT @ cs={cs_before:#06x} rip={rip_before:#018x} IF={} instr={instructions}",
                                cpu.regs().get_flag(beemu_cpu::regs::IF)
                            );
                            if let Ok(spec) = env::var("BEEMU_DUMP") {
                                // spec = "addr:len" hex; dump raw bytes to a file for disasm.
                                let parts: Vec<&str> = spec.split(':').collect();
                                let addr = u64::from_str_radix(parts[0].trim_start_matches("0x"), 16).unwrap_or(0);
                                let len = parts.get(1).and_then(|s| s.parse::<u64>().ok()).unwrap_or(64);
                                let mut out = Vec::with_capacity(len as usize);
                                for i in 0..len {
                                    out.push(beemu_mem::Bus::read8(&bus, addr + i));
                                }
                                let _ = std::fs::write("/tmp/beemu_dump.bin", &out);
                                eprintln!("beemu: dumped {len} bytes @ {addr:#x} to /tmp/beemu_dump.bin");
                            }
                            if env::var("BEEMU_HLTTRACE").is_ok() {
                                dump_trace_paged(&mut cpu, &bus);
                            }
                        }
                        halted = true;
                        break;
                    }
                    Err(CpuError::Unimplemented { ip, opcode, note }) => {
                        eprintln!(
                            "beemu: unimplemented @{ip:#018x}: opcode {opcode:#06x} ({note})"
                        );
                        dump_guest_memory(&mut cpu, &bus);
                        dump_trace_paged(&mut cpu, &bus);
                        errored = true;
                        break;
                    }
                    Err(CpuError::TripleFault { first, second, ip }) => {
                        // Real hardware asserts shutdown here and the chipset
                        // resets. Stopping instead is the useful behaviour for
                        // an emulator: a reset loop would bury the guest state
                        // that explains why the machine died.
                        eprintln!(
                            "beemu: TRIPLE FAULT @{ip:#018x} — #{second:#04x} raised while \
                             delivering the double fault caused by #{first:#04x}"
                        );
                        eprintln!(
                            "  the guest's #DF handler could not be entered: check its IDT gate, \
                             its IST stack in the TSS, and cr3={:#x}",
                            cpu.regs().cr3
                        );
                        dump_guest_memory(&mut cpu, &bus);
                        dump_trace_paged(&mut cpu, &bus);
                        errored = true;
                        break;
                    }
                    Err(e) => {
                        eprintln!("beemu: CPU error: {e}");
                        dump_trace_paged(&mut cpu, &bus);
                        halted = true;
                        break;
                    }
                }
            }
        }

        // Periodic progress heartbeat (opt-in) — shows the guest is advancing
        // through code rather than spinning, without gigabytes of trace.
        if progress_on
            && instructions >= next_progress {
                eprintln!(
                    "beemu: progress {}M instrs, cs={:#06x} rip={:#018x} cr0={:#010x}",
                    instructions / 1_000_000, cpu.regs().seg.cs, cpu.regs().rip, cpu.regs().cr0
                );
                if irq_dbg {
                    let (irr, imr, isr) = pic.borrow().debug_state();
                    let (prog, reload, counter, mode) = pit.borrow().debug_channel0();
                    eprintln!(
                        "  IF={} pic irr={irr:#04x} imr={imr:#04x} isr={isr:#04x} | pit ch0 programmed={prog} reload={reload} counter={counter} mode={mode} | irqs={irqs_delivered}",
                        cpu.regs().get_flag(beemu_cpu::regs::IF)
                    );
                }
                next_progress = instructions + 20_000_000;
            }

        // 2b. Handle fast reset via port 0x92.
        if reset_requested.get() {
            reset_requested.set(false);
            eprintln!("beemu: fast reset — reinitializing CPU to real mode");
            // Reset CPU to real mode entry state (BIOS reset vector).
            // RAM contents are preserved (ISOLINUX relies on this —
            // ldlinux.c32 stays loaded in high memory after reset).
            cpu.regs.cr0 = 0;
            cpu.regs.efer = 0;
            cpu.regs.seg.cs = 0;
            cpu.regs.rip = MBR_LOAD;
            cpu.regs.seg.ds = 0;
            cpu.regs.seg.es = 0;
            cpu.regs.seg.ss = 0;
            cpu.regs.set_gpr16(4, 0x7C00); // SP
            cpu.regs.set_gpr8(2, if is_iso { 0xE0 } else { 0x80 }); // DL
            cpu.regs.rflags = 0x0002;
            cpu.regs.set_flag(beemu_cpu::regs::IF, true);
            cpu.regs.a20_enabled = true;
            cpu.tlb.flush();
            // Invalidate all segment caches.
            for i in 0..6u8 {
                cpu.regs.seg_cache_mut(i).valid = false;
            }
            halted = false;
            // Re-populate IVT stubs (they might have been overwritten).
            for vec in 0..256u32 {
                let stub_ip = (vec * 4) as u16;
                let ivt_entry = [
                    (stub_ip & 0xFF) as u8,
                    (stub_ip >> 8) as u8,
                    0x00, 0xF0,
                ];
                bus.load_ram((vec * 4) as u64, &ivt_entry);
                let stub_phys = 0xF0000u64 + stub_ip as u64;
                let stub_code = [0xCD, vec as u8, 0xCF];
                bus.load_ram(stub_phys, &stub_code);
            }
        }

        loop_iters += 1;
        // Where a boot's wall time goes, phase by phase (BEEMU_PHASES): one
        // line per billion instructions with the wall clock beside it, so a
        // gap against another build can be placed in decompression, kernel or
        // userspace instead of argued about.
        if phases_on && instructions >= next_phase {
            next_phase += 1_000_000_000;
            eprintln!(
                "PHASE {}G instrs at {:.0}s wall",
                instructions / 1_000_000_000,
                phase_t0.elapsed().as_secs_f64()
            );
        }
        // 3. Tick timers. In deterministic mode (BEEMU_DET_TSC) the elapsed time
        // is derived from the retired-instruction count instead of wall-clock, so
        // interrupt timing — and thus the whole boot — replays identically. The
        // rate below is a plausible ~1 GHz-equivalent (1 ns per instruction) which
        // keeps timer ticks frequent enough without swamping the guest.
        let now = Instant::now();
        let elapsed_nanos = if det_tsc {
            // Guest time advances with the instructions the guest retires, so
            // a faster emulator finishes the guest's own waits sooner instead
            // of burning more spin iterations inside the same real second.
            // A halted guest retires nothing, which would stop time and mean
            // the timer meant to wake it never fires, so the idle skip is
            // added here too — it is the only thing that moves while halted.
            let d = instructions.saturating_sub(last_tick_instr)
                * beemu_timing::det_rate()
                + idle_skip.as_nanos() as u64;
            last_tick_instr = instructions;
            idle_skip = Duration::ZERO;
            d
        } else {
            let elapsed =
                now.duration_since(last_tick).saturating_sub(host_overhead) + idle_skip;
            last_tick = now;
            host_overhead = Duration::ZERO;
            idle_skip = Duration::ZERO;
            elapsed.as_nanos() as u64
        };
        pit.borrow_mut().tick(elapsed_nanos);
        rtc.borrow_mut().tick(elapsed_nanos);
        lapic.borrow_mut().tick(elapsed_nanos);
        hpet.borrow_mut().tick(elapsed_nanos);
        acpi_pm.borrow_mut().tick(elapsed_nanos);

        // A guest that has asked to be turned off has finished: it has flushed
        // what it was going to flush and is waiting for the power to go. The
        // alternative is that it sits in the loop it entered after the request
        // and looks like a hang.
        if acpi_pm.borrow_mut().take_request() == beemu_devices::PowerRequest::PowerOff {
            println!("beemu: the guest asked to be powered off");
            break;
        }
        if pci_hb.borrow_mut().take_reset() {
            restart_machine("the guest reset the chipset");
        }
        if kbc.borrow_mut().take_reset() {
            restart_machine("the guest pulsed the keyboard controller's reset line");
        }

        // 3b. Deliver any scripted keystrokes once the guest has gone quiet.
        if keys_enabled && keys_attempts < KEYS_MAX_ATTEMPTS && instructions >= keys_at {
            if halted {
                keys_idle += 1;
            } else {
                keys_idle = 0;
            }
            if keys_idle >= KEYS_IDLE_SETTLE {
                if let Some(text) = &keys_text {
                    keys_attempts += 1;
                    println!(
                        "beemu: guest idle at {instructions} instructions — typing {} keystrokes (attempt {keys_attempts})",
                        text.chars().count()
                    );
                    type_text(&kbc, text);
                }
                keys_idle = 0;
            }
        }

        // 4. Poll host events.
        let host_t0 = Instant::now();
        let mut should_quit = false;
        if let Some(d) = &mut display {
            for ev in d.poll_events() {
                match ev {
                    InputEvent::Quit => should_quit = true,
                    // Which device gets a keystroke depends on whether a
                    // driver has configured the USB one; the host produces
                    // both forms of every key and only one may be delivered,
                    // or the guest is typed at twice.
                    InputEvent::Scancode(sc) if !usb.borrow().configured() => {
                        kbc.borrow_mut().push_scancode(sc);
                    }
                    InputEvent::KeyboardReport { modifiers, keys }
                        if usb.borrow().configured() =>
                    {
                        let held: Vec<u8> = keys.iter().copied().filter(|&k| k != 0).collect();
                        usb.borrow_mut().keyboard().push_keyboard(modifiers, &held);
                    }
                    InputEvent::MouseMove { dx, dy } => {
                        usb.borrow_mut().mouse().push_mouse_move(dx, dy)
                    }
                    InputEvent::MousePosition { x, y } => {
                        usb.borrow_mut().mouse().push_mouse_position(x, y)
                    }
                    InputEvent::MouseButtons(b) => {
                        usb.borrow_mut().mouse().push_mouse_buttons(b)
                    }
                    InputEvent::MouseWheel(w) => usb.borrow_mut().mouse().push_mouse_wheel(w),
                    InputEvent::MouseRelative(on) => usb.borrow_mut().mouse().set_relative(on),
                    InputEvent::Scancode(_) | InputEvent::KeyboardReport { .. } => {}
                }
            }
        }

        // 5. Render.
        if let Some(d) = &mut display {
            if now.duration_since(last_frame) >= FRAME_INTERVAL {
                d.present(&vga.borrow(), bus.ram_view(VGA_TEXT_BASE, VGA_TEXT_LEN as usize));
                last_frame = now;
            }
        } else if headless
            && now.duration_since(last_terminal_print) >= Duration::from_secs(5) {
                run_terminal(&vga.borrow(), bus.ram_view(VGA_TEXT_BASE, VGA_TEXT_LEN as usize));
                last_terminal_print = now;
            }
        // Charged the moment it is incurred, not at the next tick: the TSC is
        // read straight off the clock, so deferring the subtraction would let
        // it run ahead and then step *backwards* when the charge landed. A
        // backwards TSC is worse than a fast one — Linux disqualifies the
        // clocksource over it.
        let host_d = host_t0.elapsed();
        clock.charge_host_overhead(host_d);
        host_overhead += host_d;

        if should_quit {
            break;
        }

        // 6. A HLT with interrupts disabled can only be woken by NMI/SMI, which
        // we don't deliver — treat it as a terminal dead halt (guest errored or
        // finished) and stop immediately rather than busy-looping.
        if halted && !cpu.regs.get_flag(beemu_cpu::regs::IF) {
            eprintln!("beemu: dead halt (HLT with IF=0) @ rip={:#018x} — stopping", cpu.regs().rip);
            let r = cpu.regs();
            eprintln!("  rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x} rbp={:#x} rsp={:#x}",
                r.gpr[RAX], r.gpr[RBX], r.gpr[RCX], r.gpr[RDX], r.gpr[RSI], r.gpr[RDI], r.gpr[RBP], r.gpr[RSP]);
            eprintln!("  r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
                r.gpr[R8], r.gpr[R9], r.gpr[R10], r.gpr[R11], r.gpr[R12], r.gpr[R13], r.gpr[R14], r.gpr[R15]);
            dump_trace_paged(&mut cpu, &bus);
            break;
        }
        // Otherwise, if halted with nothing pending, idle until an interrupt.
        if halted && !pic.borrow().pending_irqs() && lapic.borrow().pending_vector.is_none() {
            // Nothing can run until a timer fires. Either wait for it, or grant
            // the guest that millisecond and let the timers fire now — both
            // the TSC and the device timers move together, so the guest cannot
            // tell the difference from having waited.
            if realtime_idle {
                std::thread::sleep(Duration::from_millis(1));
            } else {
                idle_skip += Duration::from_millis(1);
                clock.skip_idle(Duration::from_millis(1));
            }
        }
    }

    // Translation statistics: the TLB hit rate says whether page walks are
    // where the time goes before any effort is spent making them cheaper.
    if env::var("BEEMU_TLBSTAT").is_ok() {
        let total = cpu.instr_count;
        if total > 0 {
            eprintln!(
                "beemu: rollback points taken for {} of {total} instructions ({:.1}%)",
                cpu.snapshots_taken,
                cpu.snapshots_taken as f64 * 100.0 / total as f64
            );
            eprintln!(
                "beemu: run loop {loop_iters} iterations for {total} instructions ({:.1} per iteration)",
                total as f64 / loop_iters.max(1) as f64
            );
            if cpu.jit.enabled {
                eprintln!(
                    "beemu: jit {} blocks compiled, {} entered, {} native instrs, \
                     {} page invalidations",
                    cpu.jit.compiled,
                    cpu.jit.entered,
                    cpu.jit.native_instrs,
                    cpu.jit.invalidations
                );
                let refused = beemu_cpu::jit::compile::refused_opcodes();
                let top: Vec<String> = refused
                    .iter()
                    .take(12)
                    .map(|&(op, n)| format!("{op:#06x}:{n}"))
                    .collect();
                eprintln!("beemu: jit refused opcodes (commonest first) {}", top.join(" "));
                let ex = beemu_cpu::jit::compile::executed_fallbacks();
                if !ex.is_empty() {
                    let top: Vec<String> =
                        ex.iter().take(12).map(|&(op, n)| format!("{op:#06x}:{n}")).collect();
                    eprintln!("beemu: jit executed fallbacks {}", top.join(" "));
                }
                eprintln!(
                    "beemu: jit segment-prefixed fallbacks {}",
                    beemu_cpu::jit::compile::seg_fallbacks()
                );
                let ran = cpu.jit.ran_native + cpu.jit.ran_fallback;
                eprintln!(
                    "beemu: jit ran {} instrs in blocks ({:.1} per entry, {:.1}% native), \
                     {:.1}% of all instructions",
                    ran,
                    ran as f64 / cpu.jit.entered.max(1) as f64,
                    cpu.jit.ran_native as f64 * 100.0 / ran.max(1) as f64,
                    ran as f64 * 100.0 / total as f64
                );
            }
            eprintln!(
                "beemu: prefetch refills {} ({:.1} instructions per refill)",
                cpu.ifetch_refills,
                total as f64 / cpu.ifetch_refills.max(1) as f64
            );
        }
        let (hits, misses) = cpu.tlb.stats();
        let total = hits + misses;
        let rate = if total == 0 { 0.0 } else { hits as f64 * 100.0 / total as f64 };
        eprintln!(
            "beemu: TLB {hits} hits, {misses} misses ({rate:.2}% hit rate) over {instructions} instructions"
        );
    }

    // Final screen dump.
    if headless {
        run_terminal(&vga.borrow(), bus.ram_view(VGA_TEXT_BASE, VGA_TEXT_LEN as usize));
    }

    println!(
        "beemu: halted after {instructions} instructions, tsc={:#x}, rip={:#018x}",
        clock.tsc(),
        cpu.regs().rip
    );
}

/// Report the full mapping state of the `BEEMU_WATCH` address: which leaf
/// page-table entry maps it, that entry's value, the physical address it
/// resolves to, and the bytes stored there. Printed at a RIPTRAP hit so a
/// value that "reverted" can be traced to either the data being overwritten
/// or the page being remapped — including remaps that install an entirely
/// new page-table page, which a watch on the old entry cannot see.
fn dump_watch_state(cpu: &mut Interpreter, bus: &beemu_mem::PhysBus) {
    let Some(w) = env::var("BEEMU_WATCH")
        .ok()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    else {
        return;
    };
    let pte_addr = cpu.debug_leaf_pte_addr(bus, w);
    let pte_val = pte_addr.map(|p| {
        beemu_mem::Bus::read32(bus, p) as u64 | ((beemu_mem::Bus::read32(bus, p + 4) as u64) << 32)
    });
    let (phys, faulted) = cpu.debug_translate(bus, w);
    let mut bytes = [0u8; 8];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = cpu.debug_read_linear(bus, w + i as u64);
    }
    eprintln!(
        "  [watch {w:#x}] pte@{pte_addr:x?} = {pte_val:x?} phys={phys:#x} faulted={faulted} bytes={}",
        bytes.iter().map(|b| format!("{b:02x} ")).collect::<String>()
    );
    // The reads above translate through the TLB, so they show what the guest
    // *would* see. Re-read straight from the frame named by the page tables:
    // a mismatch means the TLB is serving a mapping the tables no longer have.
    if let Some(pte) = pte_val {
        let true_phys = (pte & 0x000F_FFFF_FFFF_F000) | (w & 0xFFF);
        let raw: String = (0..8)
            .map(|i| format!("{:02x} ", beemu_mem::Bus::read8(bus, true_phys + i)))
            .collect();
        eprintln!("  [watch {w:#x}] page-table frame phys={true_phys:#x} bytes={raw}");
    }
}

/// On a RIPTRAP hit, hexdump a small window at every GPR that looks like a
/// pointer. Chasing pointer arguments (e.g. a string passed on the stack or
/// return addresses in a stack frame) otherwise costs one extra
/// deterministic re-run per hop. With paging enabled the values are treated
/// as linear addresses and read through the guest's page tables.
fn dump_pointer_windows(cpu: &mut Interpreter, bus: &beemu_mem::PhysBus) {
    let paging = cpu.regs().cr0 & (1 << 31) != 0;
    let r = *cpu.regs();
    let ram = bus.ram_size() as u64;
    let named = [
        ("rax", r.gpr[RAX]), ("rbx", r.gpr[RBX]), ("rcx", r.gpr[RCX]), ("rdx", r.gpr[RDX]),
        ("rsi", r.gpr[RSI]), ("rdi", r.gpr[RDI]), ("rbp", r.gpr[RBP]), ("rsp", r.gpr[RSP]),
        ("r8", r.gpr[R8]), ("r9", r.gpr[R9]), ("r10", r.gpr[R10]), ("r11", r.gpr[R11]),
        ("r12", r.gpr[R12]), ("r13", r.gpr[R13]), ("r14", r.gpr[R14]), ("r15", r.gpr[R15]),
    ];
    for (name, v) in named {
        if v == 0 || (!paging && v + 64 > ram) {
            continue;
        }
        let mut bytes = [0u8; 64];
        let mut readable = true;
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = if paging {
                cpu.debug_read_linear(bus, v + i as u64)
            } else {
                beemu_mem::Bus::read8(bus, v + i as u64)
            };
        }
        // With paging, an unmapped pointer reads as all one value — skip it.
        if paging && (bytes.iter().all(|&b| b == 0) || bytes.iter().all(|&b| b == 0xFF)) {
            readable = false;
        }
        if !readable {
            continue;
        }
        let hex: String = bytes.iter().map(|b| format!("{b:02x} ")).collect();
        let ascii: String = bytes
            .iter()
            .map(|&b| if (0x20..0x7f).contains(&b) { b as char } else { '.' })
            .collect();
        eprintln!("  [{name}] {v:#010x}: {hex}");
        eprintln!("  [{name}] ascii: {ascii}");
    }
    // Chase the return address at the top of the stack into a code window:
    // after a wild jump/call the bytes just BEFORE the return address are the
    // call site — dumping them here avoids a re-run, which matters once
    // interrupt-timing entropy makes userspace layout differ between runs.
    if paging {
        let mut ret = 0u64;
        for i in 0..8 {
            ret |= (cpu.debug_read_linear(bus, r.gpr[RSP] + i) as u64) << (i * 8);
        }
        if ret > 0x1000 {
            let start = ret - 32;
            let mut bytes = [0u8; 48];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = cpu.debug_read_linear(bus, start + i as u64);
            }
            let hex: String = bytes.iter().map(|b| format!("{b:02x} ")).collect();
            eprintln!("  [callsite] {start:#010x} (ret-32): {hex}");
        }
    }
}

/// Dump windows of guest memory to `/tmp/beemu_dump_<addr>.bin` for disassembly.
///
/// `BEEMU_DUMP=addr:len[,addr:len...]`  — `addr` is a *physical* address
/// (hex, decimal `len`).
/// `BEEMU_DUMPV=addr:len[,addr:len...]` — `addr` is a *linear/virtual*
/// address, read through the guest's current page tables. Once the guest
/// installs its own page tables the kernel's virtual addresses no longer map
/// at a fixed offset from physical, so this is the only way to see the code
/// actually being executed (including anything the guest has self-patched,
/// such as alternatives and static calls).
/// Run the guest on the physical CPU.
///
/// The machine is already built: devices registered, firmware installed, boot
/// image located. This gives that machine's memory to the kernel, starts a
/// vCPU at the reset vector, and answers every exit out of the guest with the
/// same bus and port map the interpreter uses.
///
/// The interrupt controllers and the timer are the kernel's, not beemu's.
/// That is the single reason this is fast: a timer tick and its
/// acknowledgement cost no exit to userspace at all, where beemu's own models
/// would cost several. It is also the one place the machine is visibly not
/// ours, which is why the software backends stay the reference.
#[allow(clippy::too_many_arguments)]
fn run_on_hardware(
    mem: beemu_kvm::GuestMemory,
    bus: &mut beemu_mem::PhysBus,
    pio: &mut PioBusImpl,
    ram_size: u64,
    pic: Rc<RefCell<beemu_devices::Pic>>,
    clock: &mut VirtualClock,
    vga: Rc<RefCell<VgaText>>,
    headless: bool,
    kbc: Rc<RefCell<Kbc8042>>,
    keys_text: Option<String>,
    nic: Rc<RefCell<beemu_devices::e1000::E1000>>,
    vram: beemu_kvm::GuestMemory,
    gpu: Rc<RefCell<beemu_gpu::vbe::Display>>,
    usb: Rc<RefCell<beemu_devices::xhci::Xhci>>,
    hda: Rc<RefCell<beemu_devices::hda::Hda>>,
    ahci: Rc<RefCell<beemu_devices::ahci::Ahci>>,
    nvme: Option<Rc<RefCell<beemu_devices::nvme::Nvme>>>,
    acpi_pm: Rc<RefCell<beemu_devices::AcpiPm>>,
    rtc: Rc<RefCell<Rtc>>,
    hpet: Rc<RefCell<Hpet>>,
    pci_hb: Rc<RefCell<PciHostBridge>>,
    iommu: Rc<RefCell<beemu::iommu::Iommu>>,
    pit: Rc<RefCell<Pit>>,
    cpus: u32,
    flash: Option<beemu_kvm::GuestMemory>,
    passthrough: Option<Rc<RefCell<beemu::passthrough::Passthrough>>>,
) {
    use beemu_kvm::machine::{reset_vcpu, reset_vcpu_at_top, Stop};

    let kvm = match beemu_kvm::Kvm::open() {
        Ok(k) => k,
        Err(e) => {
            eprintln!("beemu: /dev/kvm unavailable: {e}");
            std::process::exit(1);
        }
    };
    let mut vm = kvm.create_vm().expect("create vm");
    // With interrupt remapping the I/O APIC is beemu's (see `beemu::ioapic`),
    // and so is the interval timer: the kernel's can only deliver through
    // the kernel's I/O APIC. Without it, all three are the kernel's.
    let split = iommu.borrow().remaps_interrupts();
    let ioapic = Rc::new(RefCell::new(beemu::ioapic::IoApic::new()));
    if split {
        vm.create_split_irqchip().expect("split irqchip");
        bus.register_mmio(
            beemu::ioapic::BASE,
            beemu::ioapic::LEN,
            ioapic.clone() as Rc<RefCell<dyn beemu_mem::Mmio>>,
        );
        pit.borrow_mut().use_host_clock();
    } else {
        vm.create_irqchip().expect("in-kernel irqchip");
        vm.create_pit().expect("in-kernel timer");
    }
    // The chipset's registers are the machine's to answer, not the host
    // kernel's to refuse. Without this, a read of any register the kernel has
    // no model of is answered with a fault — and Windows reads several before
    // it can survive one.
    if let Err(e) = vm.route_unknown_msrs_to_userspace() {
        eprintln!("beemu: kernel will fault unknown MSR reads itself: {e}");
    }
    // The guest is shown the processor's MONITOR bit; let it have the
    // instruction that goes with it.
    if let Err(e) = vm.let_guest_mwait() {
        eprintln!("beemu: MWAIT will return at once in the guest: {e}");
    }
    // There is no hypervisor to call on real hardware, and asking for one
    // faults. Answered, the call says what the machine is.
    if let Err(e) = vm.fault_hypercalls() {
        eprintln!("beemu: hypercalls will be answered by the kernel: {e}");
    }

    // All of it is memory, including the video window and the ROM area.
    //
    // Leaving the framebuffer unmapped so writes trapped out to the VGA model
    // was the obvious thing and it was badly wrong: every character cost a
    // round trip out of the guest, and a single `rep movsw` scrolling one
    // line — which is how software scrolls — cost 3,840 of them, a read and a
    // write per word. Video memory is memory on real hardware, so it is
    // memory here; the display is drawn by copying it out before a frame.
    // SAFETY: `mem` outlives the VM — both are dropped when this returns, and
    // the vCPU cannot run after that.
    //
    // RAM stops at the 32-bit device hole and resumes above 4 GiB, which is
    // what the memory map handed to the guest already says and what a real
    // machine with more than about three gigabytes does. Mapping it as one
    // flat span instead put guest RAM straight through the device windows: the
    // framebuffer's slot then overlapped it and the kernel refused the second
    // region outright, which is the honest failure — the quiet version would
    // have been RAM and a device answering for the same address.
    let low_len = ram_size.min(beemu::firmware::PCI_HOLE);
    // SAFETY: `mem` outlives the VM — both are dropped when this returns, and
    // the vCPU cannot run after that.
    unsafe {
        vm.set_user_memory_region(0, low_len, mem.as_ptr())
            .expect("map guest memory");
        if ram_size > low_len {
            vm.set_user_memory_region(
                0x1_0000_0000,
                ram_size - low_len,
                mem.as_ptr().add(low_len as usize),
            )
            .expect("map guest memory above 4 GiB");
        }
    }

    // Video memory, on the same terms and for the same reason. A framebuffer
    // is written by the processor a pixel at a time; trapping that would put a
    // round trip on every store, and a single full-screen frame at 1080p is
    // two million of them. Handed over as memory, drawing costs the guest
    // exactly what it costs on real hardware, and the window thread reads the
    // result while it happens — which is what scanout is.
    // SAFETY: `vram` outlives the VM, and its only other reader is the window
    // thread, which does not write it.
    unsafe {
        vm.set_user_memory_region(
            beemu_gpu::vbe::LFB_BASE,
            beemu_gpu::vbe::VRAM_BYTES,
            vram.as_ptr(),
        )
        .expect("map video memory");
    }

    // A passed-through card: its memory into the guest, and its line
    // interrupt to the guest's line, held until the guest acknowledges it.
    let mut msi_wired = false;
    let split_irq = split.then(|| {
        Rc::new(RefCell::new(SplitIrq {
            ioapic: ioapic.clone(),
            irq: vm.irq_handle(),
            card_msi: None,
            card_msi_stale: false,
            card_line: None,
        }))
    });
    if let Some(p) = &passthrough {
        if let Err(e) = p.borrow_mut().start() {
            eprintln!("beemu: passthrough: cannot start the card: {e}");
            std::process::exit(1);
        }
        serve_passthrough(&mut vm, p, &mut msi_wired, split_irq.as_deref());
        let pb = p.borrow();
        if let Some((trigger, resample)) = &pb.intx {
            use std::os::fd::AsRawFd;
            if let Some(s) = &split_irq {
                // The kernel resamples a line only on its own I/O APIC.
                // Here the pin is held when the host signals the card's
                // line, and let go — and the host told to unmask it — on
                // the pin's EOI.
                let pin = usize::from(pb.line);
                ioapic.borrow_mut().resample_on_eoi(pin, PIN_CARD);
                s.borrow_mut().card_line = Some((pin, trigger.as_raw_fd(), resample.as_raw_fd()));
            } else if let Err(e) = vm.irqfd(trigger.as_raw_fd(), u32::from(pb.line), Some(resample.as_raw_fd())) {
                eprintln!("beemu: passthrough: line irqfd: {e}");
            }
        }
    }

    // The UEFI firmware's flash part, at the top of the 32-bit space where a
    // board's is, read-only: a store to it leaves the guest, as a store to a
    // flash chip does nothing. Writing it is the SPI controller's business,
    // which writes this same memory.
    let flash_mem = flash.inspect(|m| {
        // SAFETY: `m` is kept alive beside `mem` for as long as the VM runs.
        unsafe {
            vm.set_readonly_memory_region(beemu_uefi::layout::FLASH_BASE, m.len() as u64, m.as_ptr())
                .expect("map the flash part");
        }
    });

    // Devices still raise interrupts through beemu's PIC; forward them to the
    // controller that is actually live.
    let irq = vm.irq_handle();
    // What every line is being held at. A level-triggered line left asserted
    // is invisible from outside with an in-kernel interrupt controller: the
    // guest re-enters the handler for ever without a single exit, so it looks
    // neither halted nor busy — it looks like nothing at all. This is the one
    // place that can say which line it is.
    let lines = Rc::new(Cell::new(0u32));
    let held = lines.clone();
    let irq_view = vm.irq_handle();
    let drive_irq = vm.irq_handle();
    let sink_ioapic = split.then(|| ioapic.clone());
    pic.borrow_mut().set_line_sink(Box::new(move |line, level| {
        let bit = 1u32 << u32::from(line & 31);
        held.set(if level {
            held.get() | bit
        } else {
            held.get() & !bit
        });
        // Interrupt n is the I/O APIC's input n: the board has no override,
        // the MADT says none (see `acpi::madt`).
        match &sink_ioapic {
            Some(io) => io.borrow_mut().set_line(usize::from(line), PIN_DEVICES, level),
            None => {
                let _ = irq.set_level(u32::from(line), level);
            }
        }
    }));

    // The window runs beside the guest, not inside its loop. What crosses is
    // guest video memory (read directly, as a display controller reads it),
    // two integers of CRTC state, and keystrokes coming back — the device
    // models stay here, owned by this thread and unshared.
    let (key_tx, key_rx) = std::sync::mpsc::channel::<beemu_host_ui::InputEvent>();
    // SAFETY: the framebuffer is inside the mapping, which outlives both
    // threads: this function owns it and does not return while the window is
    // up.
    let crtc = std::sync::Arc::new(beemu_gpu::CrtcShare::default());
    vga.borrow_mut().publish_to(crtc.clone());
    let screen = std::sync::Arc::new(unsafe {
        beemu::screen::Screen::new(
            mem.as_ptr().add(VGA_TEXT_BASE as usize),
            crtc,
            vram.as_ptr(),
            vram.len(),
            gpu.borrow().mode_share(),
        )
        .with_ram(mem.as_ptr(), mem.len())
    });
    // The card's own picture, copied off it by a channel beside its
    // driver's (`BEEMU_NVSCAN`): what shows a UAC prompt or a logon screen,
    // which nothing running in the guest is allowed to capture.
    let mut card_share: Option<std::sync::Arc<beemu::nvscan::Share>> = None;
    let mut steering = beemu::nvscan::Steering::default();
    if std::env::var_os("BEEMU_NVSCAN").is_some() {
        match passthrough.as_ref().and_then(|p| p.borrow().scan_card()) {
            Some(card) => {
                let card = std::sync::Arc::new(card);
                let share = std::sync::Arc::new(beemu::nvscan::Share::new());
                card_share = Some(share.clone());
                screen.set_scanout(share.clone());
                if let Some(p) = &passthrough {
                    p.borrow_mut().set_scan(share.clone());
                }
                let spawned =
                    std::thread::Builder::new().name("nv-scanout".into()).spawn(move || beemu::nvscan::run(card, share));
                if let Err(e) = spawned {
                    eprintln!("beemu: no thread to copy the card's picture: {e}");
                }
            }
            None => eprintln!("beemu: BEEMU_NVSCAN wants a started NVIDIA card and an arena for it; there is none"),
        }
    }

    // The machine's controls, for a dashboard or anything else on this host
    // that wants to see the screen, type, or press the power button. Kept
    // alive to the end of the run: dropping it takes the controls away.
    let (control_tx, control_rx) = std::sync::mpsc::channel();
    let _controls = beemu::control::Controls::open(screen.clone(), key_tx.clone(), control_tx, FRAME_INTERVAL)
        .map_err(|e| eprintln!("beemu: no control socket: {e}"))
        .ok();
    let ui = if headless {
        None
    } else {
        let s = screen.clone();
        Some(std::thread::spawn(move || {
            beemu::screen::run(s, key_tx, FRAME_INTERVAL, true);
        }))
    };

    // Still needed, but only so a halted guest cannot hold the thread for
    // ever — the window no longer depends on it.
    // SAFETY: called once, before any vCPU runs.
    unsafe {
        beemu_kvm::interrupt_periodically(100_000).expect("periodic wakeup");
    }

    // A frame arriving on the wire wakes the machine rather than waiting for
    // the next turn of the run loop. Without this the card is looked at once
    // per periodic wakeup, and the guest's round trip to its own host is the
    // wakeup period rather than the microsecond the wire actually costs.
    //
    // The thread only *waits*; it never touches the card. Reading a frame
    // means writing it into a descriptor the guest owns, which needs the bus,
    // and the bus belongs to the thread running the machine. So this waits for
    // readability, pulls the vCPU out of its guest, and parks until that
    // thread has drained the wire — which stops it spinning on a descriptor
    // that stays readable until someone reads it.
    let vcpu = vm.create_vcpu(0).expect("create vcpu");
    // A vCPU starts with no CPUID at all, and a kernel that asks what it is
    // running on is told so little that it concludes i486 and refuses to
    // boot. Give it the leaves this kernel supports.
    let host_leaves = kvm.supported_cpuid();
    let identify = |vcpu: &beemu_kvm::Vcpu, id: u32| match &host_leaves {
        Ok(leaves) => {
            let mut leaves = leaves.clone();
            identify_cpu(&mut leaves, id as u8, cpus);
            // A guest that is to run Hyper-V (which VBS and HVCI are built
            // on) needs the virtualization instructions exposed. The kernel
            // exposes them only while nesting is switched on; with it off the
            // guest has the leaves but they lie, and the failure is inside
            // Windows rather than here.
            if id == 0 {
                let has = |function: u32, bit: u32| {
                    leaves
                        .iter()
                        .find(|l| l.function == function)
                        .is_some_and(|l| l.ecx & (1 << bit) != 0)
                };
                if !has(1, 5) && !has(0x8000_0001, 2) {
                    eprintln!(
                        "beemu: virtualization is not exposed to the guest (kvm nested=0?); \
                         VBS and HVCI will not be available in it"
                    );
                }
            }
            // `BEEMU_CPUIDDBG`: the topology each processor is told, which
            // is the first thing to read when a guest counts its processors
            // differently from how many it was given.
            if id == 0 && env::var_os("BEEMU_CPUIDDBG").is_some() {
                for l in leaves.iter().filter(|l| matches!(l.function, 0 | 1 | 4 | 0xB | 0x1F)) {
                    eprintln!(
                        "beemu: cpuid {:#x}.{} flags {} = {:08x} {:08x} {:08x} {:08x}",
                        l.function, l.index, l.flags, l.eax, l.ebx, l.ecx, l.edx
                    );
                }
            }
            vcpu.set_cpuid2(&leaves).expect("set cpuid");
            if let Err(e) = vcpu.setup_machine_check() {
                eprintln!("beemu: could not set the machine-check capabilities on processor {id}: {e}");
            }
            // Firmware on a board with virtualization switched on locks it on.
            // Without that, Hyper-V sees VMX in CPUID and still will not
            // launch, so VBS reports the hypervisor unavailable.
            let vmx = leaves.iter().any(|l| l.function == 1 && l.ecx & (1 << 5) != 0);
            if vmx {
                if let Err(e) = vcpu.enable_vmx() {
                    eprintln!("beemu: could not enable VMX on processor {id}: {e}");
                }
                if let Err(e) = vcpu.hide_nested_apicv() {
                    eprintln!("beemu: could not narrow VMX on processor {id}: {e}");
                }
            }
            // Firmware programs the memory types on every processor before
            // any loader runs; see `firmware::mtrrs`.
            let phys_bits = leaves
                .iter()
                .find(|l| l.function == 0x8000_0008)
                .map_or(36, |l| l.eax as u8);
            if let Err(e) = vcpu.set_msrs(&beemu::firmware::mtrrs(phys_bits)) {
                eprintln!("beemu: could not set the memory types on processor {id}: {e}");
            }
        }
        Err(e) => eprintln!("beemu: could not read supported CPUID: {e}"),
    };
    identify(&vcpu, 0);
    // The other processors, made now with the first so that the kernel
    // starts all their clocks together. They wait, as a real machine's do,
    // for the first to wake them with INIT and SIPI — which the kernel's
    // interrupt controller handles, so nothing here has to.
    let others: Vec<beemu_kvm::Vcpu> = (1..cpus)
        .map(|id| {
            let v = vm.create_vcpu(id).expect("create vcpu");
            identify(&v, id);
            v
        })
        .collect();

    // A frame arriving on the wire wakes the machine, rather than being found
    // on the next turn of the run loop. Without this the card is looked at
    // once per periodic wakeup, and the guest's round trip to its own host
    // costs the wakeup period rather than the microseconds the wire does.
    //
    // The watching thread never touches the card: a frame has to be written
    // into a descriptor the guest owns, and guest memory belongs to the thread
    // running the machine. It waits for readability, pulls the vCPU out, and
    // parks until that thread has drained the wire.
    if let Err(e) = vcpu.allow_wakeups() {
        eprintln!("beemu: could not arrange vCPU wakeups: {e}");
    }
    // The passed-through card's line wakes the machine as the wire does, so
    // its interrupt costs the microseconds the host takes to signal it, not
    // the wait for the next periodic wakeup.
    let card_trigger = split_irq.as_ref().and_then(|s| s.borrow().card_line).map(|(_, t, _)| t);
    let card_waker = card_trigger.and_then(|fd| {
        beemu_kvm::VcpuWaker::for_current_thread()
            .wake_on_readable(fd)
            .map_err(|e| eprintln!("beemu: could not watch the card's line: {e}"))
            .ok()
    });
    let net_waker = nic.borrow().tap_fd().and_then(|fd| {
        beemu_kvm::VcpuWaker::for_current_thread()
            .wake_on_readable(fd)
            .map_err(|e| eprintln!("beemu: could not watch the network: {e}"))
            .ok()
    });
    if flash_mem.is_some() {
        reset_vcpu_at_top(&vcpu).expect("reset state");
    } else {
        reset_vcpu(&vcpu).expect("reset state");
    }
    let msrs = std::sync::Arc::new(std::sync::Mutex::new(beemu_kvm::machine::MsrState::new()));
    let mut machine = beemu_kvm::machine::Machine::new(vcpu, msrs.clone());

    // The other processors on threads of their own. What they ask of the
    // devices arrives here and is answered in the loop below.
    let (to_machine, from_processors) = std::sync::mpsc::channel();
    let this_thread = beemu_kvm::VcpuWaker::for_current_thread();
    // Input from the window and the controls wakes this thread, as frames
    // from the wire do, rather than waiting for the periodic wakeup.
    screen.set_waker(this_thread);
    beemu::audio::keep_time(this_thread);
    // The disks read and write on threads of their own from here on, and
    // bring this thread round when they have finished something.
    ahci.borrow().set_notify(Box::new(move || this_thread.wake()));
    if let Some(n) = &nvme {
        n.borrow().set_notify(Box::new(move || this_thread.wake()));
    }
    for (i, v) in others.into_iter().enumerate() {
        if let Err(e) =
            beemu_kvm::machine::processors::start(
                i as u32 + 1,
                v,
                to_machine.clone(),
                this_thread,
                msrs.clone(),
            )
        {
            eprintln!("beemu: processor {} could not be started: {e}", i + 1);
        }
    }
    drop(to_machine);
    let mut processor_accesses: u64 = 0;

    println!(
        "beemu: running on hardware (KVM), {} MiB, {cpus} processor{}",
        ram_size >> 20,
        if cpus == 1 { "" } else { "s" }
    );
    let start = Instant::now();
    let dbg = env::var("BEEMU_KVMDBG").is_ok();
    if env::var("BEEMU_PIODBG").is_ok() {
        pio.trace();
    }
    let mut rounds: u64 = 0;
    // How long to leave the guest alone before typing at it. Nothing here
    // counts instructions, so `BEEMU_KEYS_AT` has nothing to measure against
    // and this is the hardware path's equivalent.
    let keys_after: u64 = env::var("BEEMU_KEYS_AFTER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    // Keys waiting to be typed, and when the last one went.
    let mut keys_queue: std::collections::VecDeque<Key> = std::collections::VecDeque::new();
    let mut last_key = Instant::now();
    let mut last_draw = Instant::now();
    // When the clocks below were last told how much time had passed.
    let mut last_tick = Instant::now();
    // The high-precision counter is read to measure microseconds, and a round
    // here is a tenth of a second — far too coarse to advance it in steps. It
    // reads the host's clock instead; the rounds only look for a comparator
    // that has been passed.
    hpet.borrow_mut().use_host_clock();
    // Scripted keystrokes go in once the guest has settled — which on
    // hardware means it has halted for a stretch rather than retired a
    // number of instructions, because nothing here counts instructions.
    let mut idle_rounds: u32 = 0;
    let mut exits_seen: u64 = 0;
    let mut keys_sent = 0u32;
    // How long the guest must go without touching a device before scripted
    // keystrokes are sent. A round ends at the periodic wakeup, a tenth of a
    // second, so this is about three seconds.
    //
    // It has to be longer than any pause the boot legitimately makes, and the
    // boot makes one: the loader waits about a second at its own prompt.
    // Typing into that prompt sends "root" as a boot label, which does not
    // exist, and the machine never reaches a kernel at all — so a threshold
    // chosen to make the measurement finish sooner stopped it finishing.
    const KEYS_IDLE_ROUNDS: u32 = 30;
    const KEYS_MAX: u32 = 3;
    let mut sci_asserted = false;

    // The first processor runs on this thread, and goes to its own host
    // processor only now: every thread this one made above was to stay on
    // the cores left over, and a thread stays where its maker was.
    beemu_kvm::pin_processor(0);

    'run: loop {
        if dbg && rounds.is_multiple_of(16) {
            let t = start.elapsed().as_secs_f64();
            let ex = machine.pio_exits + machine.mmio_exits;
            eprintln!(
                "beemu: kvm {t:.1}s {ex} exits ({:.0}/s) {rounds} rounds ({:.0}/s) \
                 holding {} MiB",
                ex as f64 / t.max(1e-9),
                rounds as f64 / t.max(1e-9),
                heap::live_bytes() >> 20,
            );
        }
        if dbg && (rounds < 8 || rounds.is_multiple_of(64)) {
            if let (Ok(r), Ok(s)) = (machine.vcpu.regs(), machine.vcpu.sregs()) {
                eprintln!(
                    "beemu: kvm round {rounds} {} cs={:#06x}:{:#x} (base {:#x}) \
                     ax={:#x} sp={:#x} cr0={:#x} pio={} mmio={} hlt={}",
                    beemu_kvm::machine::mode_of(&s),
                    s.cs.selector,
                    r.rip,
                    s.cs.base,
                    r.rax,
                    r.rsp,
                    s.cr0,
                    machine.pio_exits,
                    machine.mmio_exits,
                    machine.halts
                );
                // Whether the guest could take an interrupt if one arrived. A
                // guest spinning with them off is doing its own work; one
                // spinning with them on is waiting for hardware — and if it
                // waits for ever, the hardware owed one and never delivered.
                eprintln!(
                    "beemu: kvm rflags={:#x} if={} cr8={:#x}",
                    r.rflags,
                    (r.rflags >> 9) & 1,
                    s.cr8,
                );
                // The stack. A kernel that has given up says why in the
                // arguments of the call it gave up with, and those are here
                // and nowhere else — the screen may never have been told.
                if s.cr0 & (1 << 31) != 0 {
                    let words: Vec<String> = (0..48)
                        .filter_map(|i| {
                            let phys = walk_page_tables(bus, s.cr3, r.rsp + i * 8)?;
                            let b = bus.ram_view(phys, 8);
                            let w = u64::from_le_bytes(b.try_into().ok()?);
                            Some(format!("{w:x}"))
                        })
                        .collect();
                    eprintln!("beemu: kvm stack [{}]", words.join(" "));

                    // Which module the guest is executing, and where in it.
                    // The image starts with 'MZ' on a page boundary somewhere
                    // below the instruction pointer, and the offset from
                    // there is a place in a binary that can be read offline —
                    // which turns "it spins at this address" into the name of
                    // the function it spins in.
                    let here = s.cs.base + r.rip;
                    let base = (0..0x4000u64).find_map(|i| {
                        let page = (here & !0xFFF) - i * 0x1000;
                        let phys = walk_page_tables(bus, s.cr3, page)?;
                        (bus.ram_view(phys, 2) == b"MZ").then_some(page)
                    });
                    match base {
                        Some(b) => eprintln!(
                            "beemu: kvm module base {b:#x}, rip at +{:#x}",
                            here - b
                        ),
                        None => eprintln!("beemu: kvm module base not found below rip"),
                    }
                }
                // The bytes under the instruction pointer. A guest that is
                // spinning tells you almost nothing from its registers and
                // everything from the loop it is spinning in, and there is no
                // other way to see that from outside.
                let virt = s.cs.base + r.rip;
                // With paging on the address has to be followed through the
                // guest's own tables first, and once it has been the address
                // worth printing is both of them: the virtual one identifies
                // the code, the physical one is where it actually is.
                let at = if s.cr0 & (1 << 31) != 0 {
                    walk_page_tables(bus, s.cr3, virt)
                } else {
                    Some(virt)
                };
                match at {
                    Some(phys) => {
                        let code = bus.ram_view(phys, 24);
                        let hex: Vec<String> =
                            code.iter().map(|b| format!("{b:02x}")).collect();
                        eprintln!("beemu: kvm code @{virt:#x} ({phys:#x}) {}", hex.join(" "));
                    }
                    None => eprintln!("beemu: kvm code @{virt:#x} is not mapped"),
                }
                // What the guest last asked the disk service for. A rejected
                // call touches no device, so this is the only place it shows.
                let t = bus.ram_view(DBG + 0x0F0, 6);
                let calls = u16::from_le_bytes([t[4], t[5]]);
                let log = bus.ram_view(DBG + 0x100, 96);
                let seq: Vec<String> = (0..calls.min(24) as usize)
                    .map(|i| {
                        format!(
                            "{:04x}/{:02x}",
                            u16::from_le_bytes([log[i * 4], log[i * 4 + 1]]),
                            log[i * 4 + 2]
                        )
                    })
                    .collect();
                let c = bus.ram_view(DBG + 0x0F8, 8);
                eprintln!(
                    "beemu: int13={calls} hd={} int10={} int15={} int16={} lastvideo={:#06x}",
                    bus.ram_view(DBG + 0x0F6, 1)[0],
                    u16::from_le_bytes([c[0], c[1]]),
                    u16::from_le_bytes([c[2], c[3]]),
                    u16::from_le_bytes([c[4], c[5]]),
                    u16::from_le_bytes([c[6], c[7]]),
                );
                // The BIOS tick, straight out of the BDA. A guest waiting on
                // time polls this in memory and makes no exit at all while it
                // does, so a machine stuck in one looks completely idle from
                // out here — the counter is the only thing that says whether
                // the wait can ever end.
                eprintln!("beemu: ahci {}", ahci.borrow().debug_state());
                if let Some(t) = pio.traced() {
                    let busiest: Vec<String> = t
                        .counts
                        .iter()
                        .take(10)
                        .map(|(p, c)| format!("{p:#06x}x{c}"))
                        .collect();
                    let last: Vec<String> =
                        t.recent.iter().map(|p| format!("{p:04x}")).collect();
                    eprintln!("beemu: ports busiest [{}]", busiest.join(" "));
                    eprintln!("beemu: ports recent [{}]", last.join(" "));
                }
                let bda = bus.ram_view(0x46C, 8);
                let ring = bus.ram_view(0x41A, 4);
                eprintln!(
                    "beemu: bda disks={} ticks={} rollover={} kb_flags={:#04x} \
                     kb_head={:#06x} kb_tail={:#06x} int16_last={:#06x}",
                    bus.ram_view(0x475, 1)[0],
                    u32::from_le_bytes([bda[0], bda[1], bda[2], bda[3]]),
                    bda[4],
                    bus.ram_view(0x417, 1)[0],
                    u16::from_le_bytes([ring[0], ring[1]]),
                    u16::from_le_bytes([ring[2], ring[3]]),
                    {
                        let x = bus.ram_view(DBG + 0x16C, 2);
                        u16::from_le_bytes([x[0], x[1]])
                    },
                );
                let v = bus.ram_view(DBG + 0x180, 80);
                let vseq: Vec<String> = (0..u16::from_le_bytes([c[0], c[1]]).min(40) as usize)
                    .map(|i| format!("{:04x}", u16::from_le_bytes([v[i * 2], v[i * 2 + 1]])))
                    .collect();
                eprintln!("beemu: int10 seq [{}]", vseq.join(" "));
                eprintln!("beemu: int13 seq [{}]", seq.join(" "));
                // The sectors most recently asked for, oldest first. A guest
                // that has stopped reading stopped somewhere, and where is the
                // part that names the file it could not load.
                let ring = bus.ram_view(DBG + 0x1E0, 8 * 16);
                let next = {
                    let x = bus.ram_view(DBG + 0x1D8, 2);
                    u16::from_le_bytes([x[0], x[1]]) as usize
                };
                let shown = 8.min(next);
                let lbas: Vec<String> = (0..shown)
                    .map(|i| {
                        let at = ((next - shown + i) & 0x07) * 16;
                        let p = &ring[at..at + 16];
                        let w = |k: usize| u16::from_le_bytes([p[k], p[k + 1]]);
                        // size/count/destination/LBA, laid out as the packet is
                        format!(
                            "[sz{:02x} n{} {:04x}:{:04x} lba{}]",
                            p[0],
                            w(2),
                            w(6),
                            w(4),
                            u64::from(w(8))
                                | u64::from(w(10)) << 16
                                | u64::from(w(12)) << 32
                                | u64::from(w(14)) << 48,
                        )
                    })
                    .collect();
                // Which disk services the guest has used, and how often. The
                // sequence above is only the first two dozen calls and those
                // are all firmware's own; this is everything, for the whole
                // run, and it is what says whether a service was ever asked
                // for at all.
                let hist = bus.ram_view(0xEF000, 1024);
                let used: Vec<String> = (0..256)
                    .map(|f| (f, u16::from_le_bytes([hist[f * 2], hist[f * 2 + 1]])))
                    .filter(|&(_, n)| n != 0)
                    .map(|(f, n)| format!("{f:02x}x{n}"))
                    .collect();
                eprintln!("beemu: int13 functions [{}]", used.join(" "));
                let refused: Vec<String> = (0..256)
                    .map(|f| {
                        (
                            f,
                            u16::from_le_bytes([hist[0x200 + f * 2], hist[0x200 + f * 2 + 1]]),
                        )
                    })
                    .filter(|&(_, n)| n != 0)
                    .map(|(f, n)| format!("{f:02x}x{n}"))
                    .collect();
                eprintln!("beemu: int13 refused [{}]", refused.join(" "));
                let f = bus.ram_view(DBG + 0x1DC, 4);
                eprintln!(
                    "beemu: int13 reads={next} failed={} lastfail={:#06x} recent [{}]",
                    u16::from_le_bytes([f[0], f[1]]),
                    u16::from_le_bytes([f[2], f[3]]),
                    lbas.join(" "),
                );
                // What the firmware handed back for the hard disk's first
                // sector. The kernel checksums the same sector through its
                // own driver and will not call the two the same disk unless
                // the sums agree — and a machine whose boot disk cannot be
                // named is one whose installer refuses every drive on it.
                let s = bus.ram_view(DBG + 0x1D0, 8);
                eprintln!(
                    "beemu: hd sector handed back {} times, sum={:#010x} first={:#010x}",
                    u16::from_le_bytes(bus.ram_view(DBG + 0x1DA, 2).try_into().unwrap()),
                    u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                    u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
                );
                {
                    let h = lines.get();
                    let names: Vec<String> = (0..16)
                        .filter(|i| h & (1 << i) != 0)
                        .map(|i| i.to_string())
                        .collect();
                    eprintln!("beemu: irq lines held [{}]", names.join(" "));
                    // And what the controllers themselves think, which is
                    // not the same question: a line nobody here is holding
                    // can still be one the kernel believes is asserted.
                    for (chip, name) in [(0, "master"), (1, "slave")] {
                        if let Ok((irr, imr, isr, elcr, base)) = irq_view.pic_state(chip) {
                            eprintln!(
                                "beemu: pic {name} irr={irr:#04x} imr={imr:#04x} \
                                 isr={isr:#04x} elcr={elcr:#04x} vectors from {base:#04x}"
                            );
                        }
                    }
                    // Without paging the stack is where the registers say,
                    // and the top of it is the frame of whatever was
                    // interrupted — which names the code that is waiting.
                    let unpaged = machine
                        .vcpu
                        .sregs()
                        .ok()
                        .filter(|now| now.cr0 & (1 << 31) == 0);
                    if let Some(now) = unpaged {
                        let top = bus.ram_view(now.ss.base + (r.rsp & 0xFFFF), 24);
                        let words: Vec<String> = top
                            .chunks(2)
                            .map(|w| format!("{:04x}", u16::from_le_bytes([w[0], w[1]])))
                            .collect();
                        eprintln!("beemu: kvm stack16 [{}]", words.join(" "));
                    }
                }
                let m = bus.ram_view(DBG + 0x168, 4);
                // Where the guest actually drew. Text and graphics are
                // different memory, and a guest painting into one while the
                // adapter scans out the other looks exactly like a guest that
                // drew nothing at all.
                let text = bus.ram_view(VGA_TEXT_BASE, 80 * 25 * 2);
                let ink = text
                    .chunks(2)
                    .filter(|c| c[0] != 0 && c[0] != b' ')
                    .count();
                // SAFETY: the mapping outlives the machine; this reads what
                // the guest may be writing, which is what scanout does.
                let px = unsafe { std::slice::from_raw_parts(vram.as_ptr(), 1 << 20) };
                let lit = px.iter().filter(|b| **b != 0).count();
                // What the guest painted, whether or not the adapter is
                // scanning it out. A guest that draws into one memory while
                // the display shows another looks exactly like one that drew
                // nothing, and the only way to tell them apart is to look.
                if let Ok(path) = env::var("BEEMU_DUMPFB") {
                    // SAFETY: as above.
                    let all =
                        unsafe { std::slice::from_raw_parts(vram.as_ptr(), 1024 * 768 * 4) };
                    let _ = std::fs::write(path, all);
                }
                let all = bus.ram_view(DBG + 0x170, 12);
                let modes: Vec<String> = (0..u16::from_le_bytes([m[2], m[3]]).min(6) as usize)
                    .map(|i| format!("{:04x}", u16::from_le_bytes([all[i * 2], all[i * 2 + 1]])))
                    .collect();
                eprintln!(
                    "beemu: vbe setmode [{}] last={:#06x} | text ink={ink} vram nonzero={lit}",
                    modes.join(" "),
                    u16::from_le_bytes([m[0], m[1]])
                );
                // And what it says. A loader that gives up writes the reason
                // to the text screen, and the count above says only that it
                // wrote something — never what.
                for (n, line) in text.chunks(80 * 2).enumerate() {
                    let s: String = line
                        .chunks(2)
                        .map(|c| match c[0] {
                            0x20..=0x7E => c[0] as char,
                            _ => ' ',
                        })
                        .collect();
                    if !s.trim().is_empty() {
                        eprintln!("beemu: text {n:2}| {}", s.trim_end());
                    }
                }
            }
        }
        rounds += 1;

        // The clocks. The interrupt controllers and the interval timer belong
        // to the kernel here, but the real-time clock and the high-precision
        // timer are still ours and still have to be told that time has passed
        // — nothing else does it on this path, and a device that keeps time by
        // being told about it otherwise reports that no time has passed at
        // all. The counters that need finer resolution than a round read the
        // host's clock themselves; this pass is what notices a comparator has
        // been reached.
        let elapsed = {
            let now = Instant::now();
            let d = now.duration_since(last_tick);
            last_tick = now;
            d.as_nanos() as u64
        };
        rtc.borrow_mut().tick(elapsed);
        hpet.borrow_mut().tick(elapsed);
        acpi_pm.borrow_mut().tick(elapsed);
        // With the kernel's timer gone, the interval timer is beemu's, and
        // keeps the host's time (see `Pit::use_host_clock`).
        if split {
            pit.borrow_mut().sync();
        }
        if acpi_pm.borrow_mut().take_request() == beemu_devices::PowerRequest::PowerOff {
            println!("beemu: the guest asked to be powered off");
            break;
        }
        // The power button, from whoever is holding the machine's controls.
        while let Ok(c) = control_rx.try_recv() {
            match c {
                beemu::control::Command::PowerButton => {
                    println!("beemu: the power button was pressed");
                    acpi_pm.borrow_mut().raise(beemu_devices::acpi_pm::STS_PWRBTN);
                }
                beemu::control::Command::Reset => restart_machine("the reset button was pressed"),
                beemu::control::Command::PowerOff => {
                    println!("beemu: switched off at the wall");
                    break 'run;
                }
                beemu::control::Command::Interrupts => {
                    let h = lines.get();
                    let held: Vec<String> =
                        (0..24).filter(|i| h & (1 << i) != 0).map(|i| i.to_string()).collect();
                    eprintln!("beemu: irq lines held [{}]", held.join(" "));
                    if split {
                        let io = ioapic.borrow();
                        for (pin, sources) in io.held().iter().enumerate() {
                            let e = io.entry(pin);
                            if e & (1 << 16) == 0 || *sources != 0 {
                                eprintln!(
                                    "beemu: ioapic pin {pin}: entry {e:#018x} held by {sources:#04b}"
                                );
                            }
                        }
                    }
                    if let Ok((irr, table)) = irq_view.ioapic_state() {
                        eprintln!("beemu: ioapic irr={irr:#x}");
                        for (pin, e) in table.iter().enumerate().filter(|(_, e)| **e != 1 << 16) {
                            eprintln!(
                                "beemu: ioapic pin {pin}: vector {} dest {:#x}{}{}{}{}",
                                e & 0xFF,
                                e >> 56,
                                if e & (1 << 15) != 0 { " level" } else { " edge" },
                                if e & (1 << 16) != 0 { " masked" } else { "" },
                                if e & (1 << 14) != 0 { " remote-irr" } else { "" },
                                if e & (1 << 12) != 0 { " send-pending" } else { "" },
                            );
                        }
                    }
                    for (chip, name) in [(0, "master"), (1, "slave")] {
                        if let Ok((irr, imr, isr, elcr, base)) = irq_view.pic_state(chip) {
                            eprintln!(
                                "beemu: pic {name} irr={irr:#04x} imr={imr:#04x} \
                                 isr={isr:#04x} elcr={elcr:#04x} vectors from {base:#04x}"
                            );
                        }
                    }
                    // Keyboard and mouse both reach Windows over USB, so a
                    // guest that has stopped taking input is usually a
                    // controller waiting on something.
                    eprintln!("beemu: xhci {}", usb.borrow().summary());
                    if std::env::var("BEEMU_USBDBG").is_ok() {
                        eprintln!("beemu: usb {}", beemu_devices::xhci::trace_text());
                    }
                }
            }
        }
        // The SCI follows the fixed events: held while one is both raised
        // and enabled, as the chipset holds it. Without this a power button
        // press set a status bit no interrupt ever announced, and the guest
        // never knew to shut down.
        let sci = acpi_pm.borrow().sci_pending();
        if sci != sci_asserted {
            sci_asserted = sci;
            pic.borrow_mut().set_line(beemu::acpi::SCI_IRQ, sci);
        }
        if pci_hb.borrow_mut().take_reset() {
            restart_machine("the guest reset the chipset");
        }
        if kbc.borrow_mut().take_reset() {
            restart_machine("the guest pulsed the keyboard controller's reset line");
        }

        // A budget rather than an unbounded run: the host still has a screen
        // to draw and keys to deliver, and a guest that touches no device
        // would otherwise never come back.
        // A doorbell means the guest has queued a frame and expects it to go
        // now. Servicing it inside the round matters because the guest halts
        // immediately afterwards, and a halted guest under an in-kernel
        // interrupt controller does not leave the guest at all — so the next
        // chance to look would be the periodic wakeup, a hundred milliseconds
        // later, which is what the round trip to the host used to cost.
        let nic_for_service = std::rc::Rc::clone(&nic);
        let usb_for_service = std::rc::Rc::clone(&usb);
        let ahci_for_service = std::rc::Rc::clone(&ahci);
        let nvme_for_service = nvme.clone();
        let drive_irq_for_service = drive_irq.clone();
        let hda_for_service = std::rc::Rc::clone(&hda);
        let iommu_for_service = iommu.clone();
        let split_for_service = split_irq.clone();
        // The timers above, the SCI and anything else this round raised are
        // delivered before the guest runs again: a halted guest makes no exit
        // that would deliver them.
        if let Some(s) = &split_irq {
            s.borrow_mut().deliver(bus, &iommu);
        }
        let mut serviced = move |bus: &mut dyn beemu_mem::Bus| {
            // The remapping unit's invalidation queue, first: a guest that
            // queued a wait descriptor is spinning on memory for its status
            // word and makes no further exits until it is written.
            if iommu_for_service.borrow().wants_service() {
                iommu_for_service.borrow_mut().service(bus);
            }
            if beemu_devices::e1000::doorbell_rang() {
                let mut dma = beemu::iommu::DmaBus::new(
                    bus,
                    iommu_for_service.clone(),
                    beemu::iommu::RID_E1000,
                );
                nic_for_service.borrow_mut().kick(&mut dma);
            }
            // A doorbell is how a driver says there is work on a ring, and it
            // is answered here for the same reason as the card's: the write
            // itself has no bus to walk the ring through.
            if usb_for_service.borrow().wants_service() {
                let mut dma = beemu::iommu::DmaBus::new(
                    bus,
                    iommu_for_service.clone(),
                    beemu::iommu::RID_XHCI,
                );
                usb_for_service.borrow_mut().service(&mut dma);
            }
            // And the disk controller, for the same reason. Leaving this out
            // is not a slow disk, it is a hung one: the driver sets a slot's
            // bit and waits for the controller to clear it, and a controller
            // that is never asked to run never clears anything. The guest
            // stopped dead while probing storage.
            if ahci_for_service.borrow().wants_service() {
                let mut dma = beemu::iommu::DmaBus::new(
                    bus,
                    iommu_for_service.clone(),
                    beemu::iommu::RID_AHCI,
                );
                ahci_for_service.borrow_mut().service(&mut dma);
            }
            // The NVMe drive likewise: its doorbell is the only thing a
            // command costs the guest, and a doorbell not answered here is
            // a command that waits for the next thing to bring the machine
            // round.
            if let Some(n) = nvme_for_service.as_ref().filter(|n| n.borrow().wants_service()) {
                let mut dma = beemu::iommu::DmaBus::new(bus, iommu_for_service.clone(), beemu::iommu::RID_NVME);
                n.borrow_mut().service(&mut dma);
            }
            if let Some(n) = &nvme_for_service {
                send_drive_messages(n, bus, &iommu_for_service, &drive_irq_for_service);
            }
            // And the sound card, which owes samples whenever a stream is
            // running — that is a debt to the wall clock rather than to
            // anything the guest did, so nothing else would bring the machine
            // round to pay it.
            if hda_for_service.borrow().wants_service() {
                let mut dma = beemu::iommu::DmaBus::new(
                    bus,
                    iommu_for_service.clone(),
                    beemu::iommu::RID_HDA,
                );
                hda_for_service.borrow_mut().service(&mut dma);
            }
            // Whatever this access raised, or acknowledged, delivered now
            // with the bus in hand (see `SplitIrq`).
            if let Some(s) = &split_for_service {
                s.borrow_mut().deliver(bus, &iommu_for_service);
            }
        };
        // What the other processors have been waiting on, before and after
        // this one runs: each request pulled this processor out of its guest
        // to be here.
        let (served, stopped) =
            beemu_kvm::machine::processors::serve(&from_processors, bus, pio, &mut serviced);
        processor_accesses += served;
        if let Some((cpu, why, reset)) = stopped {
            if reset {
                restart_machine(&format!("processor {cpu} took {why}"));
            }
            eprintln!("beemu: processor {cpu} stopped: {why}");
            break;
        }
        match machine.run(bus, pio, 4096, &mut serviced) {
            Ok(Stop::Halted) => {
                // Halted with interrupts enabled: the guest is idle until a
                // timer tick, which the kernel's PIT will deliver. Nothing to
                // do but re-enter, which blocks in the kernel until then.
            }
            Ok(Stop::Budget) => {}
            Ok(Stop::Shutdown) => {
                println!("beemu: guest shut down");
                // A triple fault, which is a processor with nowhere left to
                // go: where it was is the only clue, so it is always said.
                if let (Ok(r), Ok(s)) = (machine.vcpu.regs(), machine.vcpu.sregs()) {
                    println!(
                        "beemu: at {} cs={:#x} (base {:#x}) rip={:#x} rsp={:#x} \
                         cr0={:#x} cr3={:#x} cr4={:#x} efer={:#x}",
                        beemu_kvm::machine::mode_of(&s),
                        s.cs.selector,
                        s.cs.base,
                        r.rip,
                        r.rsp,
                        s.cr0,
                        s.cr3,
                        s.cr4,
                        s.efer
                    );
                }
                break;
            }
            Ok(Stop::Failed(why)) => {
                eprintln!("beemu: {why}");
                break;
            }
            Err(e) => {
                eprintln!("beemu: KVM error: {e}");
                break;
            }
        }
        clock.advance_instructions(4096);

        // "Settled" means the guest has stopped *working*, not that it has gone
        // completely silent. The periodic wakeup makes every round end the same
        // way whether the guest is busy or idle, so the stop reason says
        // nothing and the exit count has to.
        //
        // It is a rate rather than a total. Requiring absolute silence worked
        // only while the machine had no display: a console with a blinking
        // cursor damages a region twice a second, and the driver answers each
        // one by writing the panning registers, so an idle prompt now ticks
        // along at a couple of exits per round forever and never once looks
        // still. A real machine at an idle prompt does the same.
        const IDLE_EXITS_PER_ROUND: u64 = 8;
        let exits_now = machine.pio_exits + machine.mmio_exits + processor_accesses;
        if exits_now - exits_seen <= IDLE_EXITS_PER_ROUND {
            idle_rounds += 1;
        } else {
            idle_rounds = 0;
        }
        exits_seen = exits_now;

        if let Some(text) = &keys_text {
            // Settling is the signal, and a deadline is the backstop.
            //
            // "Idle" only ever meant "has stopped touching devices", which an
            // installed system never quite does: sshd, crond and acpid keep a
            // trickle going for ever, so a machine sitting at a login prompt
            // waiting to be typed at looked busy and was never typed at. The
            // deadline makes the harness deterministic on any guest rather
            // than only on the quiet ones.
            const KEYS_DEADLINE: Duration = Duration::from_secs(75);
            // Nothing is typed before this. A guest that takes minutes to
            // reach the prompt being aimed at is typed into while it is still
            // booting otherwise, and the keystrokes are simply gone — which
            // reads as input not working at all rather than as bad timing.
            let floor = Duration::from_secs(keys_after);
            let settled = idle_rounds >= KEYS_IDLE_ROUNDS;
            // A script with a time on it starts at that time; the deadline is
            // the backstop for one without, where "the guest has gone quiet"
            // is the only signal and may never come.
            let overdue = keys_sent == 0
                && start.elapsed() >= if keys_after == 0 { KEYS_DEADLINE } else { floor };
            // Retyping is for a prompt that may not have been listening yet —
            // a console that flushes its input when it opens. A script with a
            // time on it is a sequence of steps instead, and sending it again
            // does not repeat the steps, it carries on from wherever the last
            // pass left off: an installer driven forwards through four pages
            // and then driven backwards through them again.
            let attempts = if keys_after == 0 { KEYS_MAX } else { 1 };
            if start.elapsed() >= floor && (settled || overdue) && keys_sent < attempts {
                keys_sent += 1;
                // Onto whichever keyboard the guest has actually bound. A
                // guest that has brought up the USB one has stopped reading
                // the 8042, and typing there reaches nothing at all.
                let on_usb = usb.borrow().configured();
                println!(
                    "beemu: {} — typing {} keystrokes on the {} keyboard",
                    if settled { "guest idle" } else { "waited long enough" },
                    text.chars().count(),
                    if on_usb { "USB" } else { "PS/2" },
                );
                // Queued rather than delivered in one go. A user interface
                // takes keys as events with time between them; handed a whole
                // string in a single instant it may coalesce them, and the
                // ones after the first are lost with no sign that anything
                // was typed at all.
                let parsed = parse_keys(text);
                println!(
                    "beemu: script is {} keys ({} of them presses)",
                    parsed.len(),
                    parsed.iter().filter(|k| k.code != 0).count()
                );
                keys_queue.extend(parsed);
                idle_rounds = 0;
            }
        }

        // One key every so often, measured against the clock rather than
        // against turns of this loop. A turn takes as long as the guest makes
        // it take — anything from a millisecond to a tenth of a second — so
        // pacing by turns makes a script's timing depend on what the guest
        // happens to be doing, and a script written against one run is
        // mistimed on the next.
        // As many as are owed, not one a turn: a turn ends after a budget of
        // guest exits, so a busy guest turns this loop slowly and a script
        // paced one key per turn slows to a crawl exactly when the thing it
        // is driving is working hardest.
        // Slow enough that the guest keeps up. Sending faster does not lose
        // anything — the controller queues it — but the guest's own input
        // handling is the bottleneck, and a script that outruns it has no
        // idea how far behind the screen is when it decides to look.
        const KEY_INTERVAL: Duration = Duration::from_millis(120);
        while !keys_queue.is_empty() && last_key.elapsed() >= KEY_INTERVAL {
            last_key += KEY_INTERVAL;
            if let Some(k) = keys_queue.pop_front() {
                if usb.borrow().configured() {
                    type_key_usb(&usb, k);
                } else {
                    send_key(&kbc, k);
                }
            }
        }
        if keys_queue.is_empty() {
            // Nothing owed, so the next key starts its interval from now
            // rather than from whenever the queue last ran dry.
            last_key = Instant::now();
        }

        // The display state needs no handing over: the device writes it the
        // moment the guest changes it. Only keystrokes come back this way,
        // because the keyboard controller is the machine's and only this
        // thread may touch it.
        beemu::screen::deliver_input(&key_rx, &kbc, &usb);
        // A mouse that is a likeness of a real one cannot be told where the
        // pointer should be, so it is steered there by what the card says
        // of where the pointer is: a movement, once the last has been
        // collected. The pointer's answer comes as a trapped write, which
        // brings this loop round again for the next.
        if let Some(share) = &card_share {
            let mut usb = usb.borrow_mut();
            let mouse = usb.mouse();
            if let Some(wanted) = mouse.wanted().filter(|_| !mouse.has_report()) {
                if let Some((dx, dy)) = steering.step(share, wanted) {
                    mouse.steer(dx, dy);
                }
            }
        }
        if let Some(p) = &passthrough {
            serve_passthrough(&mut vm, p, &mut msi_wired, split_irq.as_deref());
        }
        // Send what the guest has queued and take in what has arrived. The
        // register write that queues a frame cannot do this itself: it
        // answers a register access and has no bus to read descriptors
        // through.
        {
            let mut dma = beemu::iommu::DmaBus::new(bus, iommu.clone(), beemu::iommu::RID_E1000);
            nic.borrow_mut().kick(&mut dma);
        }
        // Input and port changes arrive from outside the guest, so nothing the
        // guest does would bring the machine round to deliver them.
        if usb.borrow().wants_service() {
            let mut dma = beemu::iommu::DmaBus::new(bus, iommu.clone(), beemu::iommu::RID_XHCI);
            usb.borrow_mut().service(&mut dma);
        }
        // And the sound card's samples, which are owed to the clock: the
        // audio clock below ends a round every few milliseconds while a
        // stream plays, for exactly this.
        if hda.borrow().wants_service() {
            let mut dma = beemu::iommu::DmaBus::new(bus, iommu.clone(), beemu::iommu::RID_HDA);
            hda.borrow_mut().service(&mut dma);
        }
        // And what the disks have finished, which they woke this thread to
        // have collected: nothing the guest does would bring it round, since
        // the guest is waiting for exactly this.
        if ahci.borrow().wants_service() {
            let mut dma = beemu::iommu::DmaBus::new(bus, iommu.clone(), beemu::iommu::RID_AHCI);
            ahci.borrow_mut().service(&mut dma);
        }
        if let Some(n) = nvme.as_ref().filter(|n| n.borrow().wants_service()) {
            let mut dma = beemu::iommu::DmaBus::new(bus, iommu.clone(), beemu::iommu::RID_NVME);
            n.borrow_mut().service(&mut dma);
        }
        if let Some(n) = &nvme {
            send_drive_messages(n, bus, &iommu, &drive_irq);
        }
        // The wire has been drained, so whoever is watching it may wait again.
        if let Some(t) = &net_waker {
            t.unpark();
        }
        // The card's line, likewise: taken up into its pin, delivered, and
        // its watcher let go.
        if let Some(s) = &split_irq {
            s.borrow_mut().poll_card_line();
            s.borrow_mut().deliver(bus, &iommu);
        }
        if let Some(t) = &card_waker {
            t.unpark();
        }
        if dbg && rounds.is_multiple_of(16) {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!(
                "beemu: nic regs r={} w={} last={:#x} tx={} rx={}",
                beemu_devices::e1000::REG_READS.load(Relaxed),
                beemu_devices::e1000::REG_WRITES.load(Relaxed),
                beemu_devices::e1000::LAST_REG.load(Relaxed),
                nic.borrow().tx_frames,
                nic.borrow().rx_frames,
            );
            if nic.borrow().tx_dropped > 0 {
                eprintln!("beemu: nic dropped {} frames on write", nic.borrow().tx_dropped);
            }
            if hda.borrow().played_bytes > 0 {
                eprintln!("beemu: audio {} bytes played", hda.borrow().played_bytes);
            }
            if std::env::var("BEEMU_USBDBG").is_ok() {
                eprintln!("beemu: usb {}", beemu_devices::xhci::trace_text());
            }
            eprintln!("beemu: net wakes {}", beemu_kvm::VcpuWaker::wakes());
            eprintln!("beemu: nic {}", nic.borrow().ring_state());
        }
        if screen.quit.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }

        if headless && last_draw.elapsed() >= Duration::from_secs(5) {
            run_terminal(
                &vga.borrow(),
                bus.ram_view(VGA_TEXT_BASE, VGA_TEXT_LEN as usize),
            );
            last_draw = Instant::now();
        }
    }

    // Tell the window to close, and wait for it: it borrows guest memory,
    // which is dropped when this returns.
    screen.quit.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = ui {
        let _ = h.join();
    }

    let secs = start.elapsed().as_secs_f64();
    println!(
        "beemu: hardware run ended after {secs:.1}s, {} port exits, {} MMIO exits, {} halts",
        machine.pio_exits, machine.mmio_exits, machine.halts
    );
}

fn dump_guest_memory(cpu: &mut Interpreter, bus: &beemu_mem::PhysBus) {
    let (specs, virt) = match (env::var("BEEMU_DUMPV"), env::var("BEEMU_DUMP")) {
        (Ok(s), _) => (s, true),
        (_, Ok(s)) => (s, false),
        _ => return,
    };
    for spec in specs.split(',') {
        let parts: Vec<&str> = spec.split(':').collect();
        let addr = u64::from_str_radix(parts[0].trim_start_matches("0x"), 16).unwrap_or(0);
        let len = parts.get(1).and_then(|s| s.parse::<u64>().ok()).unwrap_or(64);
        let mut out = Vec::with_capacity(len as usize);
        for i in 0..len {
            out.push(if virt {
                cpu.debug_read_linear(bus, addr.wrapping_add(i))
            } else {
                beemu_mem::Bus::read8(bus, addr.wrapping_add(i))
            });
        }
        let path = format!("/tmp/beemu_dump_{addr:x}.bin");
        let _ = std::fs::write(&path, &out);
        let kind = if virt { "linear" } else { "physical" };
        eprintln!("beemu: dumped {len} bytes @ {kind} {addr:#x} to {path}");
    }
}

/// Snapshot magic: format v1 = magic, instr#, regs (raw POD bytes), RAM.
const SNAP_MAGIC: &[u8; 8] = b"BEEMUSN1";

/// Serialize CPU registers + RAM to a file so a long boot (e.g. the ~1B-instr
/// self-decompression) can be resumed instantly. `Regs` is `#[derive(Copy)]` POD,
/// so a raw byte view round-trips within the same build. Device state is left
/// fresh — at the snapshot point (kernel entry) the guest re-initializes devices.
fn save_snapshot(path: &str, regs: &beemu_cpu::regs::Regs, ram: &[u8], instrs: u64) {
    let rb = unsafe {
        std::slice::from_raw_parts(
            regs as *const beemu_cpu::regs::Regs as *const u8,
            std::mem::size_of::<beemu_cpu::regs::Regs>(),
        )
    };
    let mut buf = Vec::with_capacity(ram.len() + rb.len() + 32);
    buf.extend_from_slice(SNAP_MAGIC);
    buf.extend_from_slice(&instrs.to_le_bytes());
    buf.extend_from_slice(&(rb.len() as u64).to_le_bytes());
    buf.extend_from_slice(rb);
    buf.extend_from_slice(&(ram.len() as u64).to_le_bytes());
    buf.extend_from_slice(ram);
    match std::fs::write(path, &buf) {
        Ok(_) => eprintln!("beemu: snapshot saved to {path} ({} bytes) at instr {instrs}", buf.len()),
        Err(e) => eprintln!("beemu: snapshot save failed: {e}"),
    }
}

/// Load a snapshot written by [`save_snapshot`]. Returns (regs, ram, instr#).
fn load_snapshot(path: &str) -> (beemu_cpu::regs::Regs, Vec<u8>, u64) {
    let buf = std::fs::read(path).expect("read snapshot");
    assert_eq!(&buf[0..8], SNAP_MAGIC, "bad snapshot magic");
    let instrs = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let regs_len = u64::from_le_bytes(buf[16..24].try_into().unwrap()) as usize;
    assert_eq!(regs_len, std::mem::size_of::<beemu_cpu::regs::Regs>(), "snapshot regs size mismatch (rebuilt?)");
    let mut regs = beemu_cpu::regs::Regs::default();
    unsafe {
        std::ptr::copy_nonoverlapping(
            buf[24..24 + regs_len].as_ptr(),
            &mut regs as *mut beemu_cpu::regs::Regs as *mut u8,
            regs_len,
        );
    }
    let ram_off = 24 + regs_len;
    let ram_len = u64::from_le_bytes(buf[ram_off..ram_off + 8].try_into().unwrap()) as usize;
    let ram = buf[ram_off + 8..ram_off + 8 + ram_len].to_vec();
    (regs, ram, instrs)
}

/// Dump the instruction ring buffer, reading each recorded RIP's opcode bytes
/// through the guest's current page tables. Recording the bytes as the guest
/// ran would cost two page walks per instruction; the addresses are enough,
/// and the code they point at is still there when a fault stops the machine.
fn dump_trace_paged(cpu: &mut Interpreter, bus: &dyn beemu_mem::Bus) {
    // Cloned so the ring can be read while the CPU is borrowed to translate
    // each recorded address. It is a crash path; the copy costs nothing that
    // matters.
    let buf = cpu.trace.clone();
    eprintln!("=== last {} instructions before fault ===", buf.len());
    for (n, cs, rip) in buf.iter() {
        let b0 = cpu.debug_read_linear(bus, rip);
        let b1 = cpu.debug_read_linear(bus, rip.wrapping_add(1));
        eprintln!("  {n}: cs={cs:#06x} rip={rip:#018x} op={b0:02x}{b1:02x}");
    }
    eprintln!("=== end trace ===");
}

/// System Control port A (port 0x92): A20 gate control + fast reset.
/// Bit 0 = A20 enable. Bit 1 = fast reset (resets the CPU).
struct A20Port {
    val: u8,
    a20_state: Rc<Cell<bool>>,
    reset_requested: Rc<Cell<bool>>,
}

impl A20Port {
    fn new(a20_state: Rc<Cell<bool>>) -> Self {
        Self {
            val: 0,
            a20_state,
            reset_requested: Rc::new(Cell::new(false)),
        }
    }
}

impl beemu_mem::Pio for A20Port {
    fn pio_read(&mut self, _port: u16, _len: u8) -> u64 {
        self.val as u64
    }
    fn pio_write(&mut self, _port: u16, _len: u8, val: u64) {
        let v = val as u8;
        let a20 = v & 1 != 0;
        let reset = v & 2 != 0;
        self.val = v;
        self.a20_state.set(a20);
        if reset {
            self.reset_requested.set(true);
            eprintln!("A20: RESET requested (port 0x92 = {:#04x})", v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The override is typed by hand, in the form `lspci -n` prints. A value
    /// that does not parse must not quietly become some other card.
    #[test]
    fn a_display_identity_is_read_as_lspci_writes_it() {
        assert_eq!(parse_pci_id("1234:1111"), Some((0x1234, 0x1111)));
        assert_eq!(parse_pci_id(" 100c:3208\n"), Some((0x100C, 0x3208)));
        assert_eq!(parse_pci_id("1234"), None);
        assert_eq!(parse_pci_id("12345:1111"), None);
        assert_eq!(parse_pci_id("vga:card"), None);
    }

    /// The scancode table has to agree with set 1, or a scripted keystroke
    /// arrives as a different character than the one asked for.
    #[test]
    fn scancodes_match_set_one() {
        assert_eq!(scancode_for('q'), Some((0x10, false)));
        assert_eq!(scancode_for('a'), Some((0x1E, false)));
        assert_eq!(scancode_for('z'), Some((0x2C, false)));
        assert_eq!(scancode_for('1'), Some((0x02, false)));
        assert_eq!(scancode_for('0'), Some((0x0B, false)));
        assert_eq!(scancode_for('R'), Some((0x13, true)), "shifted");
        assert_eq!(scancode_for('\n'), Some((0x1C, false)));
        assert_eq!(scancode_for(' '), Some((0x39, false)));
        assert_eq!(scancode_for('\u{1}'), None);
    }
}
