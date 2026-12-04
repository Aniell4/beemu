//! The USB devices on the controller: a keyboard and a mouse.
//!
//! (In report protocol, where an operating system's HID driver leaves it, the
//! mouse is an absolute pointer; see its report descriptor.)
//!
//! Both are *boot protocol* HID devices, which is the small fixed subset every
//! host understands before it has parsed anything. A BIOS uses it to run a
//! setup screen, and Windows' installer uses it to let you press a key, so a
//! keyboard that only works once a full HID stack is loaded is a keyboard that
//! does not work when it is most needed. The full report descriptors are here
//! too, because an operating system that has got as far as loading its own HID
//! driver will ask for them and stop trusting the device if they do not parse.
//!
//! # What a device has to answer
//!
//! Enumeration is a fixed conversation, and every step of it is a chance to be
//! refused. The host asks what the device is, what configurations it has, what
//! interfaces and endpoints those contain, and what its reports look like. Get
//! a length wrong and the host reads a truncated descriptor and gives up; get
//! the interface class wrong and the right driver never binds.

/// Standard request codes, from the setup packet's `bRequest`.
use super::likeness::{Input, Likeness, MouseLayout};

mod request {
    pub const GET_DESCRIPTOR: u8 = 6;
    pub const SET_ADDRESS: u8 = 5;
    pub const SET_CONFIGURATION: u8 = 9;
    pub const GET_CONFIGURATION: u8 = 8;
    pub const SET_INTERFACE: u8 = 11;
    pub const GET_STATUS: u8 = 0;
    pub const CLEAR_FEATURE: u8 = 1;
    pub const SET_FEATURE: u8 = 3;
    // Class requests, for HID.
    pub const GET_REPORT: u8 = 1;
    pub const SET_IDLE: u8 = 0x0A;
    pub const SET_PROTOCOL: u8 = 0x0B;
    pub const GET_PROTOCOL: u8 = 3;
    pub const SET_REPORT: u8 = 9;
}

/// Descriptor types, from the high byte of `wValue` on a GET_DESCRIPTOR.
mod descriptor {
    pub const DEVICE: u8 = 1;
    pub const CONFIGURATION: u8 = 2;
    pub const STRING: u8 = 3;
    pub const DEVICE_QUALIFIER: u8 = 6;
    pub const HID: u8 = 0x21;
    pub const HID_REPORT: u8 = 0x22;
}

/// The two protocols of a boot-interface device (SET_PROTOCOL's value).
const REPORT_PROTOCOL: u8 = 1;

/// The largest coordinate of the absolute pointer, on either axis.
pub const ABS_MAX: u16 = 0x7FFF;

/// The mouse's two reports, by the identifier each starts with: where the
/// pointer is, and how far the mouse moved. See its report descriptor.
const REPORT_POSITION: u8 = 1;
const REPORT_MOVEMENT: u8 = 2;

/// Which of the two devices this is. They differ only in their descriptors and
/// the shape of the reports they send.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Keyboard,
    Mouse,
}

/// The eight bytes of a control transfer's setup stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct Setup {
    pub request_type: u8,
    pub request: u8,
    pub value: u16,
    pub index: u16,
    pub length: u16,
}

impl Setup {
    pub fn from_bytes(b: [u8; 8]) -> Self {
        Self {
            request_type: b[0],
            request: b[1],
            value: u16::from_le_bytes([b[2], b[3]]),
            index: u16::from_le_bytes([b[4], b[5]]),
            length: u16::from_le_bytes([b[6], b[7]]),
        }
    }

    /// Whether the data stage flows device-to-host.
    pub fn is_in(&self) -> bool {
        self.request_type & 0x80 != 0
    }

    /// Standard, class, or vendor.
    fn kind(&self) -> u8 {
        (self.request_type >> 5) & 3
    }
}

/// A HID device: what it answers, and what it has to report.
pub struct HidDevice {
    kind: Kind,
    /// The address the host has assigned. Zero until it does.
    pub address: u8,
    pub configured: bool,
    /// Report protocol (1) until a host asks for boot protocol (0), as the HID
    /// specification has every device start (§7.2.6). The keyboard's reports
    /// are the same either way. The mouse's are not: in report protocol it is
    /// an absolute pointer, in boot protocol the relative mouse a BIOS
    /// expects.
    protocol: u8,
    /// Whether the mouse is reporting movement rather than position: the
    /// host's window has taken the pointer, and there is no host position to
    /// follow. A game reads movement and turns the view by it; given
    /// positions instead it sees a pointer pinned inside a rectangle, and the
    /// view stops turning at the screen's edge.
    relative: bool,
    /// Where an absolute pointer is, 0 to `ABS_MAX` on each axis.
    x: u16,
    y: u16,
    idle: u8,
    /// Reports waiting to go to the host, oldest first.
    pending: std::collections::VecDeque<Vec<u8>>,
    /// The last report sent, so a state that has not changed is not resent.
    last: Vec<u8>,
    /// Which mouse buttons are held.
    ///
    /// Kept because movement has to carry them: a drag is movement with a
    /// button down, and a report that moved the pointer while forgetting the
    /// button would end the drag halfway through it.
    buttons: u8,
    /// A real device this one answers as, when it has been given one: see
    /// [`super::likeness`].
    like: Option<Like>,
    /// Whether the host has ever said where it wants the pointer.
    placed: bool,
}

/// A likeness, and what was worked out from it once: where its input
/// interface is, and for a mouse how its report is laid out.
struct Like {
    as_said: Likeness,
    input: Input,
    mouse: Option<MouseLayout>,
}

impl HidDevice {
    pub fn new(kind: Kind) -> Self {
        Self {
            kind,
            address: 0,
            configured: false,
            protocol: REPORT_PROTOCOL,
            relative: false,
            x: ABS_MAX / 2,
            y: ABS_MAX / 2,
            idle: 0,
            pending: std::collections::VecDeque::new(),
            last: Vec::new(),
            buttons: 0,
            like: None,
            placed: false,
        }
    }

    /// Answer as the real device `likeness` describes from here on, and
    /// report input the way it does. Refused, with the reason, if the
    /// likeness has no boot keyboard or mouse in it to be, or reports in a
    /// shape this cannot fill in; the device is then as it was.
    pub fn be_like(&mut self, likeness: Likeness) -> Result<(), String> {
        let input = likeness.input(match self.kind {
            Kind::Keyboard => 1,
            Kind::Mouse => 2,
        })?;
        let mouse = match self.kind {
            Kind::Mouse => Some(likeness.mouse_layout(input.interface)?),
            Kind::Keyboard if !likeness.is_plain_keyboard(input.interface) => {
                return Err("its keyboard reports are not the plain eight bytes".into());
            }
            Kind::Keyboard => None,
        };
        if likeness.device.len() != 18 || likeness.configuration.len() < 9 {
            return Err("its descriptors are cut short".into());
        }
        self.like = Some(Like { as_said: likeness, input, mouse });
        self.last.clear();
        Ok(())
    }

    /// As it is when first plugged in: nothing the host set kept, the
    /// likeness kept.
    pub fn unplugged(&mut self) {
        let like = self.like.take();
        *self = Self::new(self.kind);
        self.like = like;
    }

    /// Which endpoint the input reports go in on, when the device is a
    /// likeness of one with several: the others are never heard from, as on
    /// the real device left alone.
    pub fn input_endpoint(&self) -> Option<u8> {
        self.like.as_ref().map(|l| l.input.endpoint)
    }

    /// Whether this mouse can only say how far it moved: a likeness of a
    /// real mouse, none of which can say where the pointer is. Whoever
    /// wants the pointer somewhere has then to steer it there.
    pub fn only_moves(&self) -> bool {
        self.kind == Kind::Mouse && self.like.is_some()
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// How big this device's input report is.
    pub fn report_len(&self) -> usize {
        match (self.kind, self.like.as_ref().and_then(|l| l.mouse)) {
            (Kind::Keyboard, _) => 8,
            (Kind::Mouse, Some(m)) if self.protocol == REPORT_PROTOCOL => m.bytes,
            (Kind::Mouse, None) if self.protocol == REPORT_PROTOCOL => 7,
            (Kind::Mouse, _) => 4,
        }
    }

    /// Whether the mouse reports where the pointer is rather than how far it
    /// moved.
    fn absolute(&self) -> bool {
        self.kind == Kind::Mouse && self.protocol == REPORT_PROTOCOL && !self.relative && self.like.is_none()
    }

    /// The layout of a likeness's movement report, while it is what is
    /// being sent: report protocol, not the boot mouse a firmware asks for.
    fn layout(&self) -> Option<MouseLayout> {
        self.like.as_ref().and_then(|l| l.mouse).filter(|_| self.protocol == REPORT_PROTOCOL)
    }

    /// Report movement (`true`) or position (`false`) from here on.
    ///
    /// The two are separate mice as far as the guest is concerned, so a
    /// button held across the change is let go on the one and pressed on the
    /// other: left alone, the first would hold it down for ever.
    pub fn set_relative(&mut self, on: bool) {
        if self.kind != Kind::Mouse || self.relative == on {
            return;
        }
        // A likeness is one mouse either way, with nothing to hand over.
        if self.like.is_some() {
            self.relative = on;
            return;
        }
        // A boot mouse has one shape of report and no second mouse to move
        // to; only what a later change of protocol finds is different.
        if self.protocol != REPORT_PROTOCOL {
            self.relative = on;
            return;
        }
        let held = self.buttons;
        if held != 0 {
            self.push_mouse_buttons(0);
        }
        self.relative = on;
        self.last.clear();
        if held != 0 {
            self.push_mouse_buttons(held);
        }
    }

    /// Queue a keyboard report: modifier bits and up to six held keys, as
    /// USB HID usage codes.
    pub fn push_keyboard(&mut self, modifiers: u8, keys: &[u8]) {
        let mut r = vec![0u8; 8];
        r[0] = modifiers;
        for (i, k) in keys.iter().take(6).enumerate() {
            r[2 + i] = *k;
        }
        let idle = r[1..].iter().all(|&b| b == 0);
        self.queue(r, idle);
    }

    /// Queue a mouse report: button bits, and movement since the last one.
    ///
    /// Movement is relative and is clamped rather than wrapped — a large jump
    /// that wrapped would send the pointer the other way, which is worse than
    /// a slow one.
    ///
    /// In report protocol the report says where the pointer is instead, and
    /// relative movement is not reported at all: the host's window sends
    /// both, and the position is the one that keeps the two pointers
    /// together. Unless the window has taken the pointer
    /// ([`Self::set_relative`]): then it is movement again, in sixteen bits.
    pub fn push_mouse(&mut self, buttons: u8, dx: i32, dy: i32, wheel: i32) {
        let wheel = wheel.clamp(-127, 127) as i8 as u8;
        if self.protocol != REPORT_PROTOCOL {
            let r = vec![
                buttons,
                dx.clamp(-127, 127) as i8 as u8,
                dy.clamp(-127, 127) as i8 as u8,
                wheel,
            ];
            let idle = r[1..].iter().all(|&b| b == 0);
            self.queue(r, idle);
        } else if let Some(m) = self.layout() {
            // A likeness: the real mouse's own report. Movement not yet
            // collected is added to, for the reason given below, and under
            // the same conditions.
            if wheel == 0 {
                if let Some(back) = self.pending.back_mut() {
                    let (had_x, had_y) = m.motion(back);
                    if back.len() == m.bytes
                        && m.buttons_and_still_wheel(back) == (buttons, true)
                        && (had_x, had_y) != (0, 0)
                    {
                        m.set_motion(back, had_x.saturating_add(dx), had_y.saturating_add(dy));
                        self.last.clone_from(back);
                        return;
                    }
                }
            }
            self.queue(m.report(buttons, dx, dy, i32::from(wheel as i8)), dx == 0 && dy == 0 && wheel == 0);
        } else if self.relative {
            let (dx, dy) = (dx.clamp(-32767, 32767) as i16, dy.clamp(-32767, 32767) as i16);
            // Movement the guest has not collected yet is added to, not
            // queued behind. A host mouse reports a thousand times a second
            // and the guest collects a hundred: queued one for one, the
            // pointer would arrive where the hand was half a second ago, and
            // past sixty-four waiting the oldest movement would be thrown
            // away — the view would turn less far than the hand did.
            //
            // Only into a report that is itself movement: a press stays a
            // report of its own, so the click lands where the pointer was
            // and not where it went next.
            if wheel == 0 {
                if let Some(back) = self.pending.back_mut() {
                    if back.len() == 7
                        && back[0] == REPORT_MOVEMENT
                        && back[1] == buttons
                        && back[2..6] != [0; 4]
                        && back[6] == 0
                    {
                        let sum = |at: usize, d: i16| {
                            i16::from_le_bytes([back[at], back[at + 1]]).saturating_add(d).max(-32767)
                        };
                        let (x, y) = (sum(2, dx), sum(4, dy));
                        back[2..4].copy_from_slice(&x.to_le_bytes());
                        back[4..6].copy_from_slice(&y.to_le_bytes());
                        self.last.clone_from(back);
                        return;
                    }
                }
            }
            let [xl, xh] = dx.to_le_bytes();
            let [yl, yh] = dy.to_le_bytes();
            self.queue(
                vec![REPORT_MOVEMENT, buttons, xl, xh, yl, yh, wheel],
                dx == 0 && dy == 0 && wheel == 0,
            );
        } else {
            let [xl, xh] = self.x.to_le_bytes();
            let [yl, yh] = self.y.to_le_bytes();
            // The same position again, with nothing pressed differently and
            // no wheel, is nothing.
            self.queue(vec![REPORT_POSITION, buttons, xl, xh, yl, yh, wheel], wheel == 0);
        }
    }

    /// Movement, carrying whatever buttons are held. Only a relative mouse
    /// reports it.
    pub fn push_mouse_move(&mut self, dx: i32, dy: i32) {
        // A mouse being steered to a place (see `wanted`) is moved by the
        // steering alone: the host's own movement is the same journey, and
        // sent as well would make it twice.
        if !self.absolute() && self.wanted().is_none() {
            self.push_mouse(self.buttons, dx, dy, 0);
        }
    }

    /// Where the pointer is, 0 to `ABS_MAX` across and down the screen.
    /// Only an absolute pointer reports it; a relative one has the movement.
    pub fn push_mouse_position(&mut self, x: u16, y: u16) {
        self.x = x.min(ABS_MAX);
        self.y = y.min(ABS_MAX);
        self.placed = true;
        if self.absolute() {
            self.push_mouse(self.buttons, 0, 0, 0);
        }
    }

    /// Where the host wants the pointer, 0 to `ABS_MAX` each way, when this
    /// mouse cannot be told so and has to be steered there: a likeness of
    /// a real mouse, in report protocol, with the window not holding the
    /// pointer, and a place having been asked for at all.
    ///
    /// This is the absolute pointer kept without the guest ever seeing
    /// one. Whoever can see where the guest's pointer is moves it towards
    /// this with [`Self::steer`] until it is there.
    pub fn wanted(&self) -> Option<(u16, u16)> {
        (self.only_moves() && self.protocol == REPORT_PROTOCOL && !self.relative && self.placed)
            .then_some((self.x, self.y))
    }

    /// Move the pointer by this much, towards where it is wanted.
    pub fn steer(&mut self, dx: i32, dy: i32) {
        if self.wanted().is_some() {
            self.push_mouse(self.buttons, dx, dy, 0);
        }
    }

    /// A change of buttons, with no movement.
    pub fn push_mouse_buttons(&mut self, buttons: u8) {
        self.buttons = buttons;
        self.push_mouse(buttons, 0, 0, 0);
    }

    /// The wheel, likewise.
    pub fn push_mouse_wheel(&mut self, wheel: i32) {
        self.push_mouse(self.buttons, 0, 0, wheel);
    }

    /// Queue a report. `idle` says it carries state and no event — no
    /// movement, no wheel — so that the same one twice is one too many.
    fn queue(&mut self, r: Vec<u8>, idle: bool) {
        // An unchanged state is not news. A mouse that reports "no movement,
        // no buttons" sixty times a second keeps the host's interrupt endpoint
        // busy saying nothing; the host is asking "tell me when something
        // happens", and this is the answer to that question.
        if idle && r == self.last {
            return;
        }
        // Bound the backlog. A guest that stops draining the endpoint must not
        // make this grow without limit, and stale movement is worth less than
        // recent movement anyway.
        //
        // Not so for keys. A keystroke dropped is a character lost, and a
        // release dropped is a key held down for ever. A guest that drains
        // the endpoint more slowly than keys arrive — a busy one, given a
        // pasted command — would lose the oldest of them at sixty-four. The
        // keyboard keeps a far deeper queue: late keys, not lost ones.
        let max_pending = match self.kind {
            Kind::Keyboard => 4096,
            Kind::Mouse => 64,
        };
        if self.pending.len() >= max_pending {
            self.pending.pop_front();
        }
        self.last.clone_from(&r);
        self.pending.push_back(r);
    }

    /// Whether there is anything to send.
    pub fn has_report(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Take the next report.
    pub fn take_report(&mut self) -> Option<Vec<u8>> {
        self.pending.pop_front()
    }

    /// Answer a control transfer. `None` means the request is not supported,
    /// which the caller turns into a stall.
    pub fn control(&mut self, setup: &Setup) -> Option<Vec<u8>> {
        match setup.kind() {
            // Standard.
            0 => self.standard(setup),
            // Class: HID.
            1 => self.class(setup),
            _ => None,
        }
    }

    fn standard(&mut self, setup: &Setup) -> Option<Vec<u8>> {
        match setup.request {
            request::GET_DESCRIPTOR => {
                let which = (setup.value >> 8) as u8;
                let index = setup.value as u8;
                let mut d = match &self.like {
                    Some(l) => like_descriptor(&l.as_said, which, index, setup.index as u8)?,
                    None => self.descriptor(which, index)?,
                };
                // The host asks for as much as it has room for and expects to
                // be given the shorter of that and the real thing. Handing
                // back more overruns a buffer it sized from a previous reply.
                d.truncate(setup.length as usize);
                Some(d)
            }
            request::SET_ADDRESS => {
                self.address = setup.value as u8;
                Some(Vec::new())
            }
            request::SET_CONFIGURATION => {
                self.configured = setup.value != 0;
                Some(Vec::new())
            }
            request::GET_CONFIGURATION => Some(vec![u8::from(self.configured)]),
            request::SET_INTERFACE => Some(Vec::new()),
            // Self-powered, not remote-wakeup.
            request::GET_STATUS => Some(vec![1, 0]),
            request::CLEAR_FEATURE | request::SET_FEATURE => Some(Vec::new()),
            _ => None,
        }
    }

    fn class(&mut self, setup: &Setup) -> Option<Vec<u8>> {
        // A likeness has interfaces besides the one input goes through, and
        // a host sets each of them up in turn. They take what they are
        // told and have nothing to report: what is kept here — the
        // protocol, the last report — is the input interface's alone.
        if let Some(l) = &self.like {
            if setup.index as u8 != l.input.interface {
                return match setup.request {
                    request::GET_REPORT => Some(vec![0; setup.length as usize]),
                    request::GET_PROTOCOL => Some(vec![REPORT_PROTOCOL]),
                    request::SET_IDLE | request::SET_PROTOCOL | request::SET_REPORT => Some(Vec::new()),
                    _ => None,
                };
            }
        }
        match setup.request {
            request::GET_REPORT => {
                // The host is asking for the current state rather than waiting
                // for a change. Answer with the last thing reported, or an
                // empty report if nothing has happened yet.
                let mut r = self.last.clone();
                // The mouse has two reports and the host names the one it
                // wants; the last thing sent may have been the other.
                let id = setup.value as u8;
                if let Some(m) = self.layout() {
                    // A likeness has the one report this sends; asked for
                    // any other, it has nothing in it.
                    r = if m.id.is_none_or(|own| own == id) {
                        m.report(self.buttons, 0, 0, 0)
                    } else {
                        vec![id]
                    };
                    r.resize((setup.length as usize).clamp(1, 64), 0);
                    return Some(r);
                }
                if self.kind == Kind::Mouse
                    && self.protocol == REPORT_PROTOCOL
                    && r.first() != Some(&id)
                {
                    r = vec![id, self.buttons];
                    if id == REPORT_POSITION {
                        r.extend_from_slice(&self.x.to_le_bytes());
                        r.extend_from_slice(&self.y.to_le_bytes());
                    }
                }
                r.resize(self.report_len(), 0);
                Some(r)
            }
            request::SET_IDLE => {
                self.idle = (setup.value >> 8) as u8;
                Some(Vec::new())
            }
            request::SET_PROTOCOL => {
                self.protocol = setup.value as u8;
                // The reports change shape; nothing of the old one compares.
                self.last.clear();
                Some(Vec::new())
            }
            request::GET_PROTOCOL => Some(vec![self.protocol]),
            request::SET_REPORT => Some(Vec::new()),
            _ => None,
        }
    }

    /// Build a descriptor.
    fn descriptor(&self, which: u8, index: u8) -> Option<Vec<u8>> {
        match which {
            descriptor::DEVICE => Some(self.device_descriptor()),
            descriptor::CONFIGURATION => Some(self.configuration_descriptor()),
            descriptor::STRING => Some(string_descriptor(index)),
            descriptor::HID => {
                // The HID descriptor on its own, which some hosts ask for
                // separately rather than taking it from the configuration.
                let c = self.configuration_descriptor();
                c.get(18..25).map(|s| s.to_vec())
            }
            descriptor::HID_REPORT => Some(self.report_descriptor()),
            // Answering this one at all claims high-speed capability with
            // other configurations, which this device does not have.
            descriptor::DEVICE_QUALIFIER => None,
            _ => None,
        }
    }

    fn device_descriptor(&self) -> Vec<u8> {
        let product: u16 = match self.kind {
            // A plain wired keyboard and a plain wired mouse, of the kind
            // found on any desk. Neither has a driver of its own on either
            // system: both are bound by the HID class, which is all these
            // models are.
            Kind::Keyboard => 0xC31C,
            Kind::Mouse => 0xC077,
        };
        vec![
            18, // bLength
            1,  // bDescriptorType: device
            // bcdUSB 1.10. Not an understatement: this is a full-speed device
            // with one interrupt endpoint, and that is all USB 1.1 ever was.
            // Claiming 2.00 invites the host to ask for a device qualifier —
            // the descriptor that says what the device would do at high speed
            // — which a full-speed-only device can only refuse. The refusal is
            // legitimate and hosts handle it, but it is a stall on the control
            // endpoint during enumeration for no gain whatever, and plenty of
            // real keyboards report 1.10 for exactly this reason.
            0x10,
            0x01,
            0, // bDeviceClass: told by the interface
            0, // bDeviceSubClass
            0, // bDeviceProtocol
            // bMaxPacketSize0. Eight, which is what a full-speed device of
            // this kind uses and what a host assumes before it has read this
            // descriptor. Claiming sixty-four is legal and was worse than
            // useless: a host sets the control endpoint up with its assumed
            // size, reads this, finds it disagrees, and starts the whole
            // enumeration again with the corrected value. Windows never got
            // past that — it enumerated, disagreed, tore the slot down and
            // began again, for ever, and the machine had no mouse.
            8,
            // idVendor: Logitech. This was 0x2727, a number no vendor holds,
            // chosen so as to claim nobody's product — and for that reason
            // it was a device no shop ever sold, listed in Device Manager
            // under a name that was the emulator's own.
            0x6D,
            0x04,
            product as u8, // idProduct
            (product >> 8) as u8,
            0x00, // bcdDevice 1.00
            0x01,
            1, // iManufacturer
            // iProduct: which name this one answers to. Both pointing at the
            // same string made the mouse introduce itself as the keyboard,
            // which is what the guest then called it.
            match self.kind {
                Kind::Keyboard => 2,
                Kind::Mouse => 3,
            },
            0, // iSerialNumber
            1, // bNumConfigurations
        ]
    }

    /// Configuration, interface, HID and endpoint descriptors, which the host
    /// fetches as one block.
    fn configuration_descriptor(&self) -> Vec<u8> {
        let report_len = self.report_descriptor().len() as u16;
        let protocol = match self.kind {
            Kind::Keyboard => 1,
            Kind::Mouse => 2,
        };
        let total: u16 = 9 + 9 + 9 + 7;
        let mut d = vec![
            9,             // bLength
            2,             // bDescriptorType: configuration
            total as u8,   // wTotalLength
            (total >> 8) as u8,
            1,    // bNumInterfaces
            1,    // bConfigurationValue
            0,    // iConfiguration
            0xA0, // bmAttributes: bus powered, remote wakeup
            50,   // bMaxPower: 100mA
            // Interface.
            9,        // bLength
            4,        // bDescriptorType: interface
            0,        // bInterfaceNumber
            0,        // bAlternateSetting
            1,        // bNumEndpoints
            3,        // bInterfaceClass: HID
            1,        // bInterfaceSubClass: boot
            protocol, // bInterfaceProtocol: keyboard or mouse
            0,        // iInterface
            // HID.
            9,    // bLength
            0x21, // bDescriptorType: HID
            0x11, // bcdHID 1.11
            0x01,
            0,    // bCountryCode
            1,    // bNumDescriptors
            0x22, // bDescriptorType: report
            report_len as u8,
            (report_len >> 8) as u8,
        ];
        // Endpoint: interrupt IN. The interval is in frames for full speed,
        // and ten milliseconds is what a boot device asks for.
        d.extend_from_slice(&[
            7,    // bLength
            5,    // bDescriptorType: endpoint
            0x81, // bEndpointAddress: IN 1
            0x03, // bmAttributes: interrupt
            // wMaxPacketSize: eight, which holds every report either device
            // sends in either protocol.
            8,
            0,
            10, // bInterval
        ]);
        d
    }

    /// The report descriptor: what the bytes of a report mean.
    ///
    /// The keyboard's is the boot-protocol layout verbatim, because that is
    /// what a host assumes before it has read this at all — a device whose
    /// reports disagree with the boot layout works under a full HID stack and
    /// not in a BIOS or an installer. The mouse's is not, and a host that
    /// wants the boot layout from it asks for boot protocol.
    fn report_descriptor(&self) -> Vec<u8> {
        match self.kind {
            Kind::Keyboard => vec![
                0x05, 0x01, // Usage Page (Generic Desktop)
                0x09, 0x06, // Usage (Keyboard)
                0xA1, 0x01, // Collection (Application)
                0x05, 0x07, //   Usage Page (Key Codes)
                0x19, 0xE0, //   Usage Minimum (224, Left Control)
                0x29, 0xE7, //   Usage Maximum (231, Right GUI)
                0x15, 0x00, //   Logical Minimum (0)
                0x25, 0x01, //   Logical Maximum (1)
                0x75, 0x01, //   Report Size (1)
                0x95, 0x08, //   Report Count (8)
                0x81, 0x02, //   Input (Data, Variable, Absolute) — modifiers
                0x95, 0x01, //   Report Count (1)
                0x75, 0x08, //   Report Size (8)
                0x81, 0x01, //   Input (Constant) — the reserved byte
                0x95, 0x05, //   Report Count (5)
                0x75, 0x01, //   Report Size (1)
                0x05, 0x08, //   Usage Page (LEDs)
                0x19, 0x01, //   Usage Minimum (Num Lock)
                0x29, 0x05, //   Usage Maximum (Kana)
                0x91, 0x02, //   Output (Data, Variable, Absolute) — LEDs
                0x95, 0x01, //   Report Count (1)
                0x75, 0x03, //   Report Size (3)
                0x91, 0x01, //   Output (Constant) — padding to a byte
                0x95, 0x06, //   Report Count (6)
                0x75, 0x08, //   Report Size (8)
                0x15, 0x00, //   Logical Minimum (0)
                0x25, 0x65, //   Logical Maximum (101)
                0x05, 0x07, //   Usage Page (Key Codes)
                0x19, 0x00, //   Usage Minimum (0)
                0x29, 0x65, //   Usage Maximum (101)
                0x81, 0x00, //   Input (Data, Array) — the six key slots
                0xC0, // End Collection
            ],
            // Two mice in one device, each with a report of its own: one
            // that says where the pointer is, and one that says how far it
            // moved. Only one of them speaks at a time. The first is for a
            // window on a desktop, the second for when that window has taken
            // the pointer — see `set_relative`. A guest sees two mice, which
            // is what several real ones with extra functions present.
            Kind::Mouse => vec![
                0x05, 0x01, // Usage Page (Generic Desktop)
                0x09, 0x02, // Usage (Mouse)
                0xA1, 0x01, // Collection (Application)
                0x85, REPORT_POSITION, // Report ID
                0x09, 0x01, //   Usage (Pointer)
                0xA1, 0x00, //   Collection (Physical)
                0x05, 0x09, //     Usage Page (Buttons)
                0x19, 0x01, //     Usage Minimum (1)
                0x29, 0x03, //     Usage Maximum (3)
                0x15, 0x00, //     Logical Minimum (0)
                0x25, 0x01, //     Logical Maximum (1)
                0x95, 0x03, //     Report Count (3)
                0x75, 0x01, //     Report Size (1)
                0x81, 0x02, //     Input (Data, Variable, Absolute) — buttons
                0x95, 0x01, //     Report Count (1)
                0x75, 0x05, //     Report Size (5)
                0x81, 0x01, //     Input (Constant) — padding
                // Where the pointer is, not how far it moved. A relative
                // mouse and the host's pointer drift apart — the guest
                // applies its own acceleration to every movement and clips at
                // its screen's edges — and a person looking at the window
                // sees two pointers that no longer agree. An absolute pointer
                // is told the host's position and puts its own there. Both
                // systems' HID drivers take one as a mouse; it is what a
                // touchscreen or a remote-console card presents.
                0x05, 0x01, //     Usage Page (Generic Desktop)
                0x09, 0x30, //     Usage (X)
                0x09, 0x31, //     Usage (Y)
                0x15, 0x00, //     Logical Minimum (0)
                0x26, 0xFF, 0x7F, // Logical Maximum (32767)
                0x35, 0x00, //     Physical Minimum (0)
                0x46, 0xFF, 0x7F, // Physical Maximum (32767)
                0x75, 0x10, //     Report Size (16)
                0x95, 0x02, //     Report Count (2)
                0x81, 0x02, //     Input (Data, Variable, Absolute)
                0x09, 0x38, //     Usage (Wheel)
                0x15, 0x81, //     Logical Minimum (-127)
                0x25, 0x7F, //     Logical Maximum (127)
                0x35, 0x00, //     Physical Minimum (0)
                0x45, 0x00, //     Physical Maximum (0)
                0x75, 0x08, //     Report Size (8)
                0x95, 0x01, //     Report Count (1)
                0x81, 0x06, //     Input (Data, Variable, Relative)
                0xC0, //   End Collection
                0xC0, // End Collection
                // The second mouse: movement. Sixteen bits an axis, because
                // movement that went uncollected is summed (see `push_mouse`)
                // and a quick turn of a high-resolution mouse does not fit
                // in eight.
                0x05, 0x01, // Usage Page (Generic Desktop)
                0x09, 0x02, // Usage (Mouse)
                0xA1, 0x01, // Collection (Application)
                0x85, REPORT_MOVEMENT, // Report ID
                0x09, 0x01, //   Usage (Pointer)
                0xA1, 0x00, //   Collection (Physical)
                0x05, 0x09, //     Usage Page (Buttons)
                0x19, 0x01, //     Usage Minimum (1)
                0x29, 0x03, //     Usage Maximum (3)
                0x15, 0x00, //     Logical Minimum (0)
                0x25, 0x01, //     Logical Maximum (1)
                0x95, 0x03, //     Report Count (3)
                0x75, 0x01, //     Report Size (1)
                0x81, 0x02, //     Input (Data, Variable, Absolute) — buttons
                0x95, 0x01, //     Report Count (1)
                0x75, 0x05, //     Report Size (5)
                0x81, 0x01, //     Input (Constant) — padding
                0x05, 0x01, //     Usage Page (Generic Desktop)
                0x09, 0x30, //     Usage (X)
                0x09, 0x31, //     Usage (Y)
                0x16, 0x01, 0x80, // Logical Minimum (-32767)
                0x26, 0xFF, 0x7F, // Logical Maximum (32767)
                0x75, 0x10, //     Report Size (16)
                0x95, 0x02, //     Report Count (2)
                0x81, 0x06, //     Input (Data, Variable, Relative)
                0x09, 0x38, //     Usage (Wheel)
                0x15, 0x81, //     Logical Minimum (-127)
                0x25, 0x7F, //     Logical Maximum (127)
                0x75, 0x08, //     Report Size (8)
                0x95, 0x01, //     Report Count (1)
                0x81, 0x06, //     Input (Data, Variable, Relative)
                0xC0, //   End Collection
                0xC0, // End Collection
            ],
        }
    }
}

/// A descriptor of a likeness: the real device's, as it gave it.
fn like_descriptor(l: &Likeness, which: u8, index: u8, interface: u8) -> Option<Vec<u8>> {
    match which {
        descriptor::DEVICE => Some(l.device.clone()),
        descriptor::CONFIGURATION => Some(l.configuration.clone()),
        descriptor::STRING => Some(l.string(index)),
        descriptor::HID => l.hid_descriptor(interface),
        descriptor::HID_REPORT => l.reports.get(interface as usize).cloned(),
        // The real devices here run at full speed only and refuse this one,
        // as the plain ones do.
        _ => None,
    }
}

/// String descriptors, in the UTF-16 the bus uses.
fn string_descriptor(index: u8) -> Vec<u8> {
    // Index zero is the list of languages this device has strings in, not a
    // string. Answering it with text is a common way to make a host give up
    // before it has asked for anything.
    if index == 0 {
        return vec![4, 3, 0x09, 0x04]; // English (US)
    }
    let text = match index {
        1 => "Logitech",
        2 => "USB Keyboard",
        3 => "USB Optical Mouse",
        _ => return vec![2, 3],
    };
    let mut d = vec![0, 3];
    for c in text.encode_utf16() {
        d.extend_from_slice(&c.to_le_bytes());
    }
    d[0] = d.len() as u8;
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get_descriptor(dev: &mut HidDevice, which: u8, index: u8, len: u16) -> Vec<u8> {
        dev.control(&Setup {
            request_type: 0x80,
            request: request::GET_DESCRIPTOR,
            value: (u16::from(which) << 8) | u16::from(index),
            index: 0,
            length: len,
        })
        .expect("the device answers")
    }

    /// The device descriptor's own length field has to match what it is, or
    /// the host reads the next descriptor from the wrong offset.
    #[test]
    fn the_device_descriptor_is_well_formed() {
        let mut kbd = HidDevice::new(Kind::Keyboard);
        let d = get_descriptor(&mut kbd, descriptor::DEVICE, 0, 64);
        assert_eq!(d.len(), 18);
        assert_eq!(d[0], 18, "bLength matches");
        assert_eq!(d[1], 1, "a device descriptor");
        // A full-speed-only device, which is what USB 1.1 was. Claiming 2.00
        // only invites a device-qualifier request it would have to stall.
        assert_eq!(u16::from_le_bytes([d[2], d[3]]), 0x0110, "USB 1.10");
        assert_eq!(d[17], 1, "one configuration");
    }

    /// The configuration block's total length must cover everything after it,
    /// because that is the number the host uses to fetch the rest.
    #[test]
    fn the_configuration_total_length_covers_the_whole_block() {
        for kind in [Kind::Keyboard, Kind::Mouse] {
            let mut dev = HidDevice::new(kind);
            let d = get_descriptor(&mut dev, descriptor::CONFIGURATION, 0, 255);
            let total = u16::from_le_bytes([d[2], d[3]]) as usize;
            assert_eq!(total, d.len(), "{kind:?}: wTotalLength is the block's length");
            assert_eq!(d[4], 1, "one interface");
            // Interface descriptor starts at 9.
            assert_eq!(d[9 + 5], 3, "class HID");
            assert_eq!(d[9 + 6], 1, "boot subclass");
            assert_eq!(d[9 + 4], 1, "one endpoint");
        }
    }

    /// A keyboard and a mouse are told apart by the interface protocol. Get it
    /// wrong and the host binds the wrong driver, or none.
    #[test]
    fn the_interface_protocol_says_which_device_this_is() {
        let mut kbd = HidDevice::new(Kind::Keyboard);
        let d = get_descriptor(&mut kbd, descriptor::CONFIGURATION, 0, 255);
        assert_eq!(d[9 + 7], 1, "keyboard");

        let mut mouse = HidDevice::new(Kind::Mouse);
        let d = get_descriptor(&mut mouse, descriptor::CONFIGURATION, 0, 255);
        assert_eq!(d[9 + 7], 2, "mouse");
    }

    /// The HID descriptor has to declare the report descriptor's real length,
    /// since that is what the host asks for next.
    #[test]
    fn the_hid_descriptor_declares_the_report_length() {
        for kind in [Kind::Keyboard, Kind::Mouse] {
            let mut dev = HidDevice::new(kind);
            let c = get_descriptor(&mut dev, descriptor::CONFIGURATION, 0, 255);
            let declared = u16::from_le_bytes([c[18 + 7], c[18 + 8]]) as usize;
            let report = get_descriptor(&mut dev, descriptor::HID_REPORT, 0, 512);
            assert_eq!(declared, report.len(), "{kind:?}");
        }
    }

    /// The host asks for at most what it has room for. Answering with more
    /// overruns a buffer it sized from an earlier reply.
    #[test]
    fn a_descriptor_is_truncated_to_what_was_asked_for() {
        let mut kbd = HidDevice::new(Kind::Keyboard);
        let d = get_descriptor(&mut kbd, descriptor::DEVICE, 0, 8);
        assert_eq!(d.len(), 8, "only what was asked for");
        assert_eq!(d[0], 18, "but still says how long it really is");
    }

    /// String index zero is the language list, not a string.
    #[test]
    fn string_zero_is_the_language_list() {
        let d = string_descriptor(0);
        assert_eq!(d, vec![4, 3, 0x09, 0x04]);
        let d = string_descriptor(2);
        assert_eq!(d[1], 3, "a string descriptor");
        assert_eq!(d[0] as usize, d.len(), "with its own length");
    }

    /// Setting an address is remembered; it is what the host addresses the
    /// device by from then on.
    #[test]
    fn set_address_and_configuration_are_remembered() {
        let mut kbd = HidDevice::new(Kind::Keyboard);
        assert_eq!(kbd.address, 0);
        kbd.control(&Setup {
            request_type: 0,
            request: request::SET_ADDRESS,
            value: 5,
            ..Default::default()
        });
        assert_eq!(kbd.address, 5);
        assert!(!kbd.configured);
        kbd.control(&Setup {
            request_type: 0,
            request: request::SET_CONFIGURATION,
            value: 1,
            ..Default::default()
        });
        assert!(kbd.configured);
    }

    /// A keyboard report is the boot layout: modifiers, a reserved byte, then
    /// six key slots.
    #[test]
    fn a_keyboard_report_is_the_boot_layout() {
        let mut kbd = HidDevice::new(Kind::Keyboard);
        kbd.push_keyboard(0x02, &[0x04, 0x05]); // left shift, 'a', 'b'
        let r = kbd.take_report().expect("a report");
        assert_eq!(r.len(), 8);
        assert_eq!(r[0], 0x02, "modifiers");
        assert_eq!(r[1], 0, "reserved");
        assert_eq!(r[2], 0x04);
        assert_eq!(r[3], 0x05);
    }

    /// More than six keys at once is what the boot layout can carry; the rest
    /// are dropped rather than written past the end of the report.
    #[test]
    fn a_keyboard_report_holds_six_keys() {
        let mut kbd = HidDevice::new(Kind::Keyboard);
        kbd.push_keyboard(0, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let r = kbd.take_report().unwrap();
        assert_eq!(r.len(), 8);
        assert_eq!(&r[2..8], &[1, 2, 3, 4, 5, 6]);
    }

    /// The mouse as a BIOS has it, having asked for boot protocol.
    fn boot_mouse() -> HidDevice {
        let mut m = HidDevice::new(Kind::Mouse);
        m.control(&Setup {
            request_type: 0x21,
            request: request::SET_PROTOCOL,
            value: 0,
            ..Default::default()
        })
        .expect("SET_PROTOCOL is answered");
        m
    }

    /// In report protocol, where every operating system leaves it, the mouse
    /// reports where the pointer is: which report, buttons, X and Y in
    /// sixteen bits each, wheel. Movement alone says nothing; the position
    /// does.
    #[test]
    fn the_mouse_is_an_absolute_pointer_in_report_protocol() {
        let mut m = HidDevice::new(Kind::Mouse);
        m.push_mouse_move(5, 5);
        assert!(!m.has_report(), "relative movement is not this pointer's");
        m.push_mouse_position(0x1234, ABS_MAX);
        assert_eq!(m.take_report().unwrap(), [1, 0, 0x34, 0x12, 0xFF, 0x7F, 0]);
        m.push_mouse_buttons(1);
        assert_eq!(m.take_report().unwrap(), [1, 1, 0x34, 0x12, 0xFF, 0x7F, 0], "a click is where the pointer is");
        m.push_mouse_position(0x1234, ABS_MAX);
        assert!(!m.has_report(), "the same place again is not news");
        // And the layout the report descriptor promises, byte for byte.
        let d = m.report_descriptor();
        assert!(d.windows(3).any(|w| w == [0x26, 0xFF, 0x7F]), "logical maximum 32767");
        assert_eq!(m.report_len(), 7);
    }

    /// With the pointer taken, the same mouse reports movement instead, in
    /// its second report, and the position says nothing.
    #[test]
    fn a_taken_pointer_reports_movement() {
        let mut m = HidDevice::new(Kind::Mouse);
        m.set_relative(true);
        m.push_mouse_position(100, 100);
        assert!(!m.has_report(), "there is no position to follow");
        m.push_mouse_move(300, -2);
        assert_eq!(m.take_report().unwrap(), [2, 0, 0x2C, 0x01, 0xFE, 0xFF, 0]);
        m.push_mouse_buttons(1);
        assert_eq!(m.take_report().unwrap(), [2, 1, 0, 0, 0, 0, 0]);
        m.push_mouse_buttons(1);
        assert!(!m.has_report(), "the same buttons again are not news");
        m.push_mouse_wheel(-1);
        assert_eq!(m.take_report().unwrap(), [2, 1, 0, 0, 0, 0, 0xFF]);
        m.set_relative(false);
        m.take_report();
        m.take_report();
        m.push_mouse_position(1, 2);
        assert_eq!(m.take_report().unwrap(), [1, 1, 1, 0, 2, 0, 0], "and back");
    }

    /// Movement the guest has not collected is summed, so none of it is late
    /// and none is lost — but never across a click or a turn of the wheel,
    /// which happened where the pointer then was.
    #[test]
    fn uncollected_movement_is_summed() {
        let mut m = HidDevice::new(Kind::Mouse);
        m.set_relative(true);
        for _ in 0..500 {
            m.push_mouse_move(3, -1);
        }
        assert_eq!(m.pending.len(), 1);
        m.push_mouse_buttons(1);
        m.push_mouse_move(1, 1);
        m.push_mouse_move(1, 1);
        m.push_mouse_wheel(1);
        m.push_mouse_move(1, 1);
        let all: Vec<_> = std::iter::from_fn(|| m.take_report()).collect();
        assert_eq!(
            all,
            [
                [2, 0, 0xDC, 0x05, 0x0C, 0xFE, 0], // 1500, -500
                [2, 1, 0, 0, 0, 0, 0],             // the press, where the pointer was
                [2, 1, 2, 0, 2, 0, 0],             // and the drag after it
                [2, 1, 0, 0, 0, 0, 1],             // the wheel, alone
                [2, 1, 1, 0, 1, 0, 0],
            ]
        );
    }

    /// The two reports are two mice to the guest. A button held while the
    /// one hands over to the other is released on the first, or it would
    /// stay down there for good.
    #[test]
    fn a_held_button_moves_with_the_pointer() {
        let mut m = HidDevice::new(Kind::Mouse);
        m.push_mouse_position(5, 6);
        m.push_mouse_buttons(1);
        m.take_report();
        m.take_report();
        m.set_relative(true);
        assert_eq!(m.take_report().unwrap(), [1, 0, 5, 0, 6, 0, 0], "let go where it was");
        assert_eq!(m.take_report().unwrap(), [2, 1, 0, 0, 0, 0, 0], "and held on the other");
    }

    /// Asked for boot protocol, it is the relative mouse a BIOS reads.
    #[test]
    fn a_boot_protocol_mouse_is_relative() {
        let mut m = boot_mouse();
        m.push_mouse_position(100, 100);
        assert!(!m.has_report(), "a position is not a boot mouse's");
        m.push_mouse_move(3, -2);
        assert_eq!(m.take_report().unwrap(), [0, 3, (-2i8) as u8, 0]);
        assert_eq!(m.report_len(), 4);
    }

    /// Mouse movement is relative and signed, and a jump too large for the
    /// report is clamped — wrapping would send the pointer the other way.
    #[test]
    fn mouse_movement_is_clamped_not_wrapped() {
        let mut m = boot_mouse();
        m.push_mouse(1, 500, -500, 0);
        let r = m.take_report().unwrap();
        assert_eq!(r.len(), 4);
        assert_eq!(r[0], 1, "left button");
        assert_eq!(r[1] as i8, 127, "clamped, still to the right");
        assert_eq!(r[2] as i8, -127, "clamped, still upward");
    }

    /// A device with nothing to say says nothing. An interrupt endpoint asks
    /// "tell me when something happens", and repeating an idle state is not an
    /// answer to it.
    #[test]
    fn an_unchanged_idle_state_is_not_reported_again() {
        let mut m = boot_mouse();
        m.push_mouse(0, 0, 0, 0);
        assert!(m.has_report(), "the first one establishes the state");
        m.take_report();

        m.push_mouse(0, 0, 0, 0);
        assert!(!m.has_report(), "and the same again is not news");

        m.push_mouse(0, 1, 0, 0);
        assert!(m.has_report(), "but movement is");
    }

    /// A guest that stops draining the endpoint must not make the backlog grow
    /// without bound.
    #[test]
    fn the_backlog_is_bounded() {
        let mut m = boot_mouse();
        for i in 0..500 {
            m.push_mouse(0, (i % 100) + 1, 0, 0);
        }
        assert!(m.pending.len() <= 64, "bounded, got {}", m.pending.len());
    }

    /// A slow guest gets every keystroke late rather than losing some: a
    /// pasted command's worth of presses and releases all stay queued.
    #[test]
    fn keystrokes_are_not_dropped_when_the_guest_is_slow() {
        let mut k = HidDevice::new(Kind::Keyboard);
        for i in 0..300u32 {
            k.push_keyboard(0, &[4 + (i % 26) as u8]);
            k.push_keyboard(0, &[]);
        }
        assert_eq!(k.pending.len(), 600, "every press and every release");
    }

    /// An unsupported request is refused rather than answered with something
    /// invented, so the host stalls the endpoint and moves on.
    #[test]
    fn an_unknown_request_is_refused() {
        let mut kbd = HidDevice::new(Kind::Keyboard);
        assert!(kbd
            .control(&Setup {
                request_type: 0x80,
                request: 0x77,
                ..Default::default()
            })
            .is_none());
        // And a vendor request, which this device has none of.
        assert!(kbd
            .control(&Setup {
                request_type: 0x40,
                request: 1,
                ..Default::default()
            })
            .is_none());
    }

    /// The report descriptors must at least be well-formed enough to parse:
    /// every collection opened is closed.
    #[test]
    fn the_report_descriptors_balance_their_collections() {
        for kind in [Kind::Keyboard, Kind::Mouse] {
            let d = HidDevice::new(kind).report_descriptor();
            let mut depth = 0i32;
            let mut i = 0;
            while i < d.len() {
                let size = match d[i] & 3 {
                    3 => 4,
                    n => n as usize,
                };
                match d[i] & 0xFC {
                    0xA0 => depth += 1, // Collection
                    0xC0 => depth -= 1, // End Collection
                    _ => {}
                }
                assert!(depth >= 0, "{kind:?}: closed a collection that was not open");
                i += 1 + size;
            }
            assert_eq!(depth, 0, "{kind:?}: every collection is closed");
        }
    }
}
