//! The keyboard, through the 8042: what answers before any USB driver has
//! loaded, on this machine as on the boards it is modelled on.

use crate::arch::{inb, outb};
use crate::efi::*;
use crate::global::Global;
use core::ffi::c_void;

const DATA: u16 = 0x60;
const STATUS: u16 = 0x64;

const SCAN_UP: u16 = 1;
const SCAN_DOWN: u16 = 2;
const SCAN_RIGHT: u16 = 3;
const SCAN_LEFT: u16 = 4;
const SCAN_HOME: u16 = 5;
const SCAN_END: u16 = 6;
const SCAN_INSERT: u16 = 7;
const SCAN_DELETE: u16 = 8;
const SCAN_PAGE_UP: u16 = 9;
const SCAN_PAGE_DOWN: u16 = 0x0A;
const SCAN_F1: u16 = 0x0B;
const SCAN_F11: u16 = 0x15;
const SCAN_F12: u16 = 0x16;
const SCAN_ESC: u16 = 0x17;

const SHIFT_VALID: u32 = 0x8000_0000;
const RIGHT_SHIFT: u32 = 0x01;
const LEFT_SHIFT: u32 = 0x02;
const RIGHT_CTRL: u32 = 0x04;
const LEFT_CTRL: u32 = 0x08;
const RIGHT_ALT: u32 = 0x10;
const LEFT_ALT: u32 = 0x20;
const TOGGLE_VALID: u8 = 0x80;
const CAPS_LOCK: u8 = 0x04;

struct Keyboard {
    queue: [KeyData; 32],
    head: usize,
    len: usize,
    extended: bool,
    shift: u32,
    toggles: u8,
}

static KBD: Global<Keyboard> = Global::new(Keyboard {
    queue: [KeyData {
        key: InputKey {
            scan_code: 0,
            unicode_char: 0,
        },
        state: KeyState {
            shift_state: 0,
            toggle_state: 0,
        },
    }; 32],
    head: 0,
    len: 0,
    extended: false,
    shift: 0,
    toggles: 0,
});

/// Set 1, unshifted and shifted, for the keys that type something.
const MAP: [(u8, u8); 0x3A] = {
    let mut m = [(0u8, 0u8); 0x3A];
    let rows: [(usize, &[u8], &[u8]); 4] = [
        (0x02, b"1234567890-=", b"!@#$%^&*()_+"),
        (0x10, b"qwertyuiop[]", b"QWERTYUIOP{}"),
        (0x1E, b"asdfghjkl;'`", b"ASDFGHJKL:\"~"),
        (0x2B, b"\\zxcvbnm,./", b"|ZXCVBNM<>?"),
    ];
    let mut r = 0;
    while r < rows.len() {
        let (at, lo, hi) = rows[r];
        let mut i = 0;
        while i < lo.len() {
            m[at + i] = (lo[i], hi[i]);
            i += 1;
        }
        r += 1;
    }
    m[0x0E] = (0x08, 0x08);
    m[0x0F] = (0x09, 0x09);
    m[0x1C] = (0x0D, 0x0D);
    m[0x39] = (b' ', b' ');
    m[0x37] = (b'*', b'*');
    m
};

pub fn init() {
    // Whatever is waiting from before is not a keystroke anyone pressed.
    for _ in 0..32 {
        if inb(STATUS) & 1 == 0 {
            break;
        }
        let _ = inb(DATA);
    }
    // The keyboard's interface on, in case nothing has turned it on.
    outb(STATUS, 0xAE);
}

fn push(k: &mut Keyboard, scan: u16, ch: u16) {
    if k.len == k.queue.len() {
        return;
    }
    let at = (k.head + k.len) % k.queue.len();
    k.queue[at] = KeyData {
        key: InputKey {
            scan_code: scan,
            unicode_char: ch,
        },
        state: KeyState {
            shift_state: SHIFT_VALID | k.shift,
            toggle_state: TOGGLE_VALID | k.toggles,
        },
    };
    k.len += 1;
}

/// Read what the controller has into the queue.
pub fn poll() {
    let k = KBD.get();
    for _ in 0..16 {
        let st = inb(STATUS);
        if st & 1 == 0 {
            break;
        }
        let code = inb(DATA);
        // The mouse's bytes come through the same port.
        if st & 0x20 != 0 {
            continue;
        }
        if code == 0xE0 {
            k.extended = true;
            continue;
        }
        let ext = core::mem::take(&mut k.extended);
        let up = code & 0x80 != 0;
        let key = code & 0x7F;
        let bit = match (ext, key) {
            (false, 0x2A) => LEFT_SHIFT,
            (false, 0x36) => RIGHT_SHIFT,
            (false, 0x1D) => LEFT_CTRL,
            (true, 0x1D) => RIGHT_CTRL,
            (false, 0x38) => LEFT_ALT,
            (true, 0x38) => RIGHT_ALT,
            _ => 0,
        };
        if bit != 0 {
            if up {
                k.shift &= !bit;
            } else {
                k.shift |= bit;
            }
            continue;
        }
        if up {
            continue;
        }
        if !ext && key == 0x3A {
            k.toggles ^= CAPS_LOCK;
            continue;
        }
        let scan = match (ext, key) {
            (_, 0x48) => SCAN_UP,
            (_, 0x50) => SCAN_DOWN,
            (_, 0x4B) => SCAN_LEFT,
            (_, 0x4D) => SCAN_RIGHT,
            (_, 0x47) => SCAN_HOME,
            (_, 0x4F) => SCAN_END,
            (_, 0x49) => SCAN_PAGE_UP,
            (_, 0x51) => SCAN_PAGE_DOWN,
            (_, 0x52) => SCAN_INSERT,
            (_, 0x53) => SCAN_DELETE,
            (false, 0x01) => SCAN_ESC,
            (false, 0x3B..=0x44) => SCAN_F1 + (key - 0x3B) as u16,
            (false, 0x57) => SCAN_F11,
            (false, 0x58) => SCAN_F12,
            _ => 0,
        };
        if scan != 0 {
            push(k, scan, 0);
            continue;
        }
        if (key as usize) < MAP.len() {
            let (lo, hi) = MAP[key as usize];
            if lo == 0 {
                continue;
            }
            let shifted = k.shift & (LEFT_SHIFT | RIGHT_SHIFT) != 0;
            let caps = k.toggles & CAPS_LOCK != 0 && lo.is_ascii_lowercase();
            let mut ch = if shifted != caps { hi } else { lo } as u16;
            if ext && key == 0x35 {
                ch = b'/' as u16;
            }
            push(k, 0, ch);
        }
    }
}

fn pop() -> Option<KeyData> {
    poll();
    let k = KBD.get();
    if k.len == 0 {
        return None;
    }
    let d = k.queue[k.head];
    k.head = (k.head + 1) % k.queue.len();
    k.len -= 1;
    Some(d)
}

fn waiting() -> bool {
    poll();
    KBD.get().len > 0
}

// --- the protocols -----------------------------------------------------------------------

pub static IN: Global<SimpleTextInput> = Global::new(SimpleTextInput {
    reset,
    read_key_stroke,
    wait_for_key: core::ptr::null_mut(),
});

pub static IN_EX: Global<SimpleTextInputEx> = Global::new(SimpleTextInputEx {
    reset: reset_ex,
    read_key_stroke_ex,
    wait_for_key_ex: core::ptr::null_mut(),
    set_state,
    register_key_notify,
    unregister_key_notify,
});

unsafe extern "efiapi" fn key_waiter(e: Event, _ctx: *mut c_void) {
    if waiting() {
        crate::events::signal(e);
    }
}

pub fn install_events() {
    IN.get().wait_for_key = crate::events::create(EVT_NOTIFY_WAIT, TPL_NOTIFY, Some(key_waiter), core::ptr::null_mut(), None);
    IN_EX.get().wait_for_key_ex =
        crate::events::create(EVT_NOTIFY_WAIT, TPL_NOTIFY, Some(key_waiter), core::ptr::null_mut(), None);
}

unsafe extern "efiapi" fn reset(_this: *mut SimpleTextInput, _ext: Bool) -> Status {
    let k = KBD.get();
    k.len = 0;
    SUCCESS
}

unsafe extern "efiapi" fn reset_ex(_this: *mut SimpleTextInputEx, _ext: Bool) -> Status {
    reset(core::ptr::null_mut(), 0)
}

unsafe extern "efiapi" fn read_key_stroke(_this: *mut SimpleTextInput, out: *mut InputKey) -> Status {
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    match pop() {
        Some(d) => {
            let mut key = d.key;
            // Control and a letter is the control character, on the old
            // protocol that has no other way to say so.
            let ctrl = d.state.shift_state & (LEFT_CTRL | RIGHT_CTRL) != 0;
            if ctrl && (b'a' as u16..=b'z' as u16).contains(&(key.unicode_char | 0x20)) {
                key.unicode_char = (key.unicode_char | 0x20) - b'a' as u16 + 1;
            }
            *out = key;
            SUCCESS
        }
        None => NOT_READY,
    }
}

unsafe extern "efiapi" fn read_key_stroke_ex(_this: *mut SimpleTextInputEx, out: *mut KeyData) -> Status {
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    match pop() {
        Some(d) => {
            *out = d;
            SUCCESS
        }
        None => NOT_READY,
    }
}

unsafe extern "efiapi" fn set_state(_this: *mut SimpleTextInputEx, state: *const u8) -> Status {
    if state.is_null() {
        return INVALID_PARAMETER;
    }
    KBD.get().toggles = *state & 0x07;
    SUCCESS
}

unsafe extern "efiapi" fn register_key_notify(
    _this: *mut SimpleTextInputEx,
    _key: *const KeyData,
    _f: *mut c_void,
    handle: *mut *mut c_void,
) -> Status {
    if handle.is_null() {
        return INVALID_PARAMETER;
    }
    // Hot keys are accepted and never fire: nothing a loader registers one
    // for is something this firmware has.
    *handle = KBD.ptr().cast();
    SUCCESS
}

unsafe extern "efiapi" fn unregister_key_notify(_this: *mut SimpleTextInputEx, _h: *mut c_void) -> Status {
    SUCCESS
}
