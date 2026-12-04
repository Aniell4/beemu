//! A real keyboard or mouse for the emulated one to be taken for.
//!
//! The devices in [`super::hid`] are plain ones of this machine's own
//! making: a real vendor's number, but descriptors no product of that vendor
//! has, and a mouse that can say where the pointer is as well as how far it
//! moved, which no mouse does. Anything that compares what a device says it
//! is with what that device is known to say finds the difference.
//!
//! A likeness is everything a particular real device says of itself — its
//! device descriptor, its whole configuration with every interface it has,
//! each interface's report descriptor, its strings — taken from one plugged
//! into the host. The emulated device answers with those, byte for byte, and
//! sends its input in that device's own report format, on the endpoint that
//! device sends it on. Interfaces the device has for other purposes (a
//! vendor's configuration channel, media keys) are all there and are simply
//! never heard from, as with the real thing left alone.

/// What a real device says of itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Likeness {
    /// The eighteen-byte device descriptor.
    pub device: Vec<u8>,
    /// The configuration descriptor and everything that follows it.
    pub configuration: Vec<u8>,
    /// Each interface's report descriptor, by interface number.
    pub reports: Vec<Vec<u8>>,
    /// The strings the descriptors name, by index.
    pub strings: Vec<(u8, String)>,
}

/// Where in a likeness the input interface is: the boot keyboard's, or the
/// boot mouse's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Input {
    pub interface: u8,
    /// The endpoint number its reports go in on, 1 to 15.
    pub endpoint: u8,
}

/// How a mouse lays out the report its movement goes in: where each field
/// is, in bits from the start of the report, and how wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MouseLayout {
    /// The report's number, which is then its first byte.
    pub id: Option<u8>,
    /// The whole report, in bytes, number included.
    pub bytes: usize,
    /// The first button's bit, and how many buttons.
    pub buttons: (usize, usize),
    pub x: (usize, usize),
    pub y: (usize, usize),
    pub wheel: Option<(usize, usize)>,
}

impl Likeness {
    /// The interface of this likeness that is a boot device of `protocol`
    /// (1 a keyboard, 2 a mouse), and the endpoint it reports on.
    pub fn input(&self, protocol: u8) -> Result<Input, String> {
        let mut at = 0;
        let mut found: Option<u8> = None;
        while at + 2 <= self.configuration.len() {
            let (len, kind) = (self.configuration[at] as usize, self.configuration[at + 1]);
            if len < 2 || at + len > self.configuration.len() {
                break;
            }
            let d = &self.configuration[at..at + len];
            match kind {
                // An interface: class HID, with the protocol wanted.
                4 if len >= 9 => found = (d[5] == 3 && d[7] == protocol).then_some(d[2]),
                // The first endpoint coming in, after that interface.
                5 if len >= 7 && d[2] & 0x80 != 0 => {
                    if let Some(interface) = found {
                        return Ok(Input { interface, endpoint: d[2] & 0x0F });
                    }
                }
                _ => {}
            }
            at += len;
        }
        Err(format!("no interface with boot protocol {protocol} and an endpoint in"))
    }

    /// The HID descriptor of `interface`, as it stands in the configuration.
    pub fn hid_descriptor(&self, interface: u8) -> Option<Vec<u8>> {
        let mut at = 0;
        let mut current = None;
        while at + 2 <= self.configuration.len() {
            let (len, kind) = (self.configuration[at] as usize, self.configuration[at + 1]);
            if len < 2 || at + len > self.configuration.len() {
                break;
            }
            match kind {
                4 if len >= 9 => current = Some(self.configuration[at + 2]),
                0x21 if current == Some(interface) => return Some(self.configuration[at..at + len].to_vec()),
                _ => {}
            }
            at += len;
        }
        None
    }

    /// A string descriptor, in the UTF-16 the bus uses; an empty one for an
    /// index the device has nothing at.
    pub fn string(&self, index: u8) -> Vec<u8> {
        if index == 0 {
            return vec![4, 3, 0x09, 0x04]; // English (US)
        }
        let Some((_, text)) = self.strings.iter().find(|s| s.0 == index) else {
            return vec![2, 3];
        };
        let mut d = vec![0, 3];
        for c in text.encode_utf16().take(126) {
            d.extend_from_slice(&c.to_le_bytes());
        }
        d[0] = d.len() as u8;
        d
    }

    /// Whether `interface`'s reports are the eight bytes every boot
    /// keyboard sends: modifiers, a spare byte, six keys, and no report
    /// number in front. The keyboard here knows no other shape.
    pub fn is_plain_keyboard(&self, interface: u8) -> bool {
        let Some(d) = self.reports.get(interface as usize) else {
            return false;
        };
        let mut bits = 0usize;
        let (mut size, mut count) = (0usize, 0usize);
        for (tag, value) in Items(d) {
            match tag {
                0x74 => size = value as usize,
                0x94 => count = value as usize,
                0x84 => return false, // a report number
                0x80 => bits += size * count,
                _ => {}
            }
        }
        bits == 64
    }

    /// How the mouse on `interface` lays out its movement report.
    pub fn mouse_layout(&self, interface: u8) -> Result<MouseLayout, String> {
        let d = self.reports.get(interface as usize).ok_or("no report descriptor for the mouse's interface")?;
        // Global state, local state, and how far into each numbered report
        // the fields have got.
        let (mut page, mut size, mut count, mut id) = (0u32, 0usize, 0usize, None::<u8>);
        let mut usages: Vec<u32> = Vec::new();
        let mut offsets: Vec<(Option<u8>, usize)> = Vec::new();
        // The application collections being inside of, by whether each is
        // the mouse.
        let mut inside: Vec<bool> = Vec::new();
        let (mut buttons, mut x, mut y, mut wheel, mut mouse_id) = (None, None, None, None, None);
        for (tag, value) in Items(d) {
            match tag {
                0x04 => page = value,
                0x74 => size = value as usize,
                0x94 => count = value as usize,
                0x84 => id = Some(value as u8),
                0x08 => usages.push(value),
                // A collection: the mouse's, if it is an application
                // collection named mouse, or is inside one.
                0xA0 => {
                    let mouse = inside.last().copied().unwrap_or(false)
                        || (value == 1 && page == 1 && usages.last() == Some(&2));
                    inside.push(mouse);
                    usages.clear();
                }
                0xC0 => {
                    inside.pop();
                    usages.clear();
                }
                0x80 => {
                    let slot = match offsets.iter_mut().find(|o| o.0 == id) {
                        Some(o) => o,
                        None => {
                            offsets.push((id, 0));
                            offsets.last_mut().unwrap()
                        }
                    };
                    let at = slot.1;
                    slot.1 += size * count;
                    let mine = inside.last().copied().unwrap_or(false) && (mouse_id.is_none() || mouse_id == Some(id));
                    // Data, not padding, and a variable for each usage.
                    if mine && value & 1 == 0 {
                        if page == 9 && buttons.is_none() {
                            buttons = Some((at, count));
                            mouse_id = Some(id);
                        } else if page == 1 {
                            for (i, u) in usages.iter().enumerate().take(count) {
                                let field = Some((at + i * size, size));
                                match u {
                                    0x30 => x = field,
                                    0x31 => y = field,
                                    0x38 => wheel = field,
                                    _ => continue,
                                }
                                mouse_id = Some(id);
                            }
                        }
                    }
                    usages.clear();
                }
                // Output and feature items take no room in an input report.
                0x90 | 0xB0 => usages.clear(),
                _ => {}
            }
        }
        let (Some(buttons), Some(x), Some(y), Some(id)) = (buttons, x, y, mouse_id) else {
            return Err("the mouse's report descriptor has no buttons, or no X and Y".into());
        };
        let bits = offsets.iter().find(|o| o.0 == id).map_or(0, |o| o.1);
        let lead = usize::from(id.is_some());
        let shift = |f: (usize, usize)| (f.0 + lead * 8, f.1);
        Ok(MouseLayout {
            id,
            bytes: lead + bits.div_ceil(8),
            buttons: shift(buttons),
            x: shift(x),
            y: shift(y),
            wheel: wheel.map(shift),
        })
    }
}

impl MouseLayout {
    /// A report: which buttons are held, and how far the mouse moved.
    pub fn report(&self, buttons: u8, dx: i32, dy: i32, wheel: i32) -> Vec<u8> {
        let mut r = vec![0u8; self.bytes];
        if let Some(id) = self.id {
            r[0] = id;
        }
        let held = u64::from(buttons) & ((1u64 << self.buttons.1.min(8)) - 1);
        put(&mut r, (self.buttons.0, self.buttons.1.min(8)), held as i64);
        self.set_motion(&mut r, dx, dy);
        if let Some(w) = self.wheel {
            put(&mut r, w, clamp(wheel, w.1));
        }
        r
    }

    /// The movement in a report.
    pub fn motion(&self, r: &[u8]) -> (i32, i32) {
        (get(r, self.x) as i32, get(r, self.y) as i32)
    }

    pub fn set_motion(&self, r: &mut [u8], dx: i32, dy: i32) {
        put(r, self.x, clamp(dx, self.x.1));
        put(r, self.y, clamp(dy, self.y.1));
    }

    /// The buttons in a report, and whether its wheel is still.
    pub fn buttons_and_still_wheel(&self, r: &[u8]) -> (u8, bool) {
        let held = get_unsigned(r, (self.buttons.0, self.buttons.1.min(8))) as u8;
        (held, self.wheel.is_none_or(|w| get(r, w) == 0))
    }
}

/// A value held to what a signed field of `bits` bits can carry, short of
/// its most negative: devices declare the range symmetric.
fn clamp(v: i32, bits: usize) -> i64 {
    let most = (1i64 << (bits.clamp(2, 32) - 1)) - 1;
    i64::from(v).clamp(-most, most)
}

fn put(r: &mut [u8], (at, bits): (usize, usize), v: i64) {
    for i in 0..bits {
        let (byte, bit) = ((at + i) / 8, (at + i) % 8);
        if byte < r.len() {
            r[byte] = (r[byte] & !(1 << bit)) | ((((v >> i) & 1) as u8) << bit);
        }
    }
}

fn get_unsigned(r: &[u8], (at, bits): (usize, usize)) -> u64 {
    (0..bits.min(64)).fold(0, |v, i| {
        let (byte, bit) = ((at + i) / 8, (at + i) % 8);
        v | u64::from(r.get(byte).copied().unwrap_or(0) >> bit & 1) << i
    })
}

fn get(r: &[u8], field: (usize, usize)) -> i64 {
    let bits = field.1.clamp(1, 63);
    let v = get_unsigned(r, field) as i64;
    if v >> (bits - 1) & 1 == 1 {
        v - (1 << bits)
    } else {
        v
    }
}

/// The items of a report descriptor: each one's tag (with its type, without
/// its size) and its value.
struct Items<'a>(&'a [u8]);

impl Iterator for Items<'_> {
    type Item = (u8, u32);

    fn next(&mut self) -> Option<(u8, u32)> {
        let (&head, rest) = self.0.split_first()?;
        // A long item: skipped whole.
        if head == 0xFE {
            let len = *rest.first()? as usize;
            self.0 = rest.get(2 + len..)?;
            return Some((0xFE, 0));
        }
        let len = [0, 1, 2, 4][(head & 3) as usize];
        let data = rest.get(..len)?;
        self.0 = &rest[len..];
        let value = data.iter().rev().fold(0u32, |v, b| v << 8 | u32::from(*b));
        Some((head & 0xFC, value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap()).collect()
    }

    /// A wireless receiver of the kind a gaming mouse comes with, as one
    /// says of itself: a keyboard interface, the mouse's, and the vendor's
    /// own channel.
    fn receiver() -> Likeness {
        Likeness {
            device: hex("12010002000000206d043fc5014401020001"),
            configuration: hex(concat!(
                "09025400030104a031",
                "090400000103010100092111010001223b00070581030c0001",
                "0904010001030102000921110100012294000705820320000109",
                "040200010300000009211101000122620007058303200001"
            )),
            reports: vec![
                hex("05010906a101050719e029e715002501750195088102810395050508190129059102950175039101950a7508150026a400050719002aa4008100c0"),
                hex(concat!(
                    "05010902a10185020901a10005091901291015002501951075018102050116018026ff7f751095020930093181061581257f7508950109388106050c0a380295018106c0c0",
                    "050c0901a101850375109502150126ff0219012aff028100c0",
                    "05010980a10185047502950115012503098209810983816075068103c0",
                    "06bcff0988a1018508190129ff150126ff00750895018100c0"
                )),
                hex("0600ff0901a101851075089506150026ff000901810009019100c0"),
            ],
            strings: vec![(1, "Logitech".into()), (2, "USB Receiver".into())],
        }
    }

    #[test]
    fn the_mouse_is_found_on_its_own_interface_and_endpoint() {
        let l = receiver();
        assert_eq!(l.input(2), Ok(Input { interface: 1, endpoint: 2 }));
        assert_eq!(l.input(1), Ok(Input { interface: 0, endpoint: 1 }));
        assert_eq!(l.hid_descriptor(1), Some(hex("092111010001229400")));
    }

    /// The mouse's report is the second of four on its interface: sixteen
    /// buttons, sixteen bits each way, a wheel and a sideways wheel, behind
    /// the report's number. A layout read off the wrong report, or without
    /// the number's byte counted, moves the pointer by the button bits.
    #[test]
    fn the_layout_is_the_receivers_own() {
        let m = receiver().mouse_layout(1).unwrap();
        assert_eq!(
            m,
            MouseLayout { id: Some(2), bytes: 9, buttons: (8, 16), x: (24, 16), y: (40, 16), wheel: Some((56, 8)) }
        );
        let r = m.report(0b101, -3, 300, 1);
        assert_eq!(r, vec![2, 0b101, 0, 0xFD, 0xFF, 0x2C, 0x01, 1, 0]);
        assert_eq!(m.motion(&r), (-3, 300));
        assert_eq!(m.buttons_and_still_wheel(&r), (0b101, false));
    }

    #[test]
    fn movement_is_held_to_what_the_field_carries() {
        let m = receiver().mouse_layout(1).unwrap();
        assert_eq!(m.motion(&m.report(0, 100_000, -100_000, 0)), (32767, -32767));
    }

    /// A keyboard's first interface as most have it — modifiers, a spare
    /// byte, six keys — is plain. The receiver's own keyboard interface
    /// carries ten keys, and its mouse interface numbers its reports:
    /// neither is the eight bytes the keyboard here sends.
    #[test]
    fn only_the_eight_byte_keyboard_is_a_plain_one() {
        let mut l = receiver();
        assert!(!l.is_plain_keyboard(0));
        assert!(!l.is_plain_keyboard(1));
        l.reports[0] = hex("05010906a101050719e029e71500250175019508810295017508810195057501050819012905910295017503910195067508150026ff00050719002a65008100c0");
        assert!(l.is_plain_keyboard(0));
    }

    #[test]
    fn strings_are_the_devices_own() {
        let l = receiver();
        assert_eq!(l.string(0), vec![4, 3, 9, 4]);
        assert_eq!(l.string(2)[..6], [26, 3, b'U', 0, b'S', 0]);
        assert_eq!(l.string(9), vec![2, 3]);
    }
}
