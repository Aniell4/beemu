//! An xHCI USB host controller, with a keyboard and a mouse on it.
//!
//! # Why this rather than a PS/2 pair
//!
//! A PS/2 keyboard and mouse would be a tenth of this code and Windows would
//! drive them. But a machine built in this decade does not have them, and this
//! machine is not supposed to read as a virtual one. USB is what real input
//! arrives on, both systems carry the drivers in the box, and the controller
//! is wanted later for anything else that plugs in.
//!
//! The 8042 stays fitted, as real firmware keeps it: there is a window early
//! in boot where no USB driver has loaded and something still has to accept a
//! keypress. That is what it is for, and landing there permanently would be a
//! failure rather than a fallback doing its job.
//!
//! # Shape of the thing
//!
//! Four register spaces, at offsets the capability registers themselves
//! advertise, which is how a driver finds them:
//!
//! * **Capability** — read-only, says how big everything else is.
//! * **Operational** — the run/stop and reset bits, and the pointers to the
//!   structures below. The per-port registers live at the end of it.
//! * **Runtime** — the interrupter: where the event ring is, and how far the
//!   driver has read.
//! * **Doorbells** — one per slot. Writing one says "there is work on a ring",
//!   and it is the only register access on the data path.
//!
//! Everything else is rings and contexts in guest memory. See [`trb`].

pub mod hid;
pub mod likeness;
pub mod trb;

use crate::pci::PciDevice;
use beemu_mem::{Bus, Mmio};
use hid::{HidDevice, Kind, Setup};
use trb::{completion, kind, ConsumerRing, EventRing, Trb};

/// PCI identity. The class is what matters: `0C0330` is a USB controller with
/// an xHCI programming interface, and it is how both Linux and Windows decide
/// to load the driver they already ship.
///
/// The vendor and device are the controller in the chipset the rest of the
/// machine claims to have (see `docs/MACHINE_PROFILE.md`). Nothing binds on
/// them, which is exactly why they were once left as an emulator's own
/// numbers — and those numbers were then the first line of Device Manager
/// saying what this machine is. Linux does key a few Intel quirks on the
/// vendor: it writes port-routing registers in config space during hand-off,
/// which land in registers this model does not have and are ignored, as
/// writes to reserved config space are.
const CLASS_XHCI: u32 = 0x0C03_3000;
const VENDOR: u32 = 0x8086;
const DEVICE: u32 = 0xA36D;

/// Where the register window sits, and how big it is.
pub const DEFAULT_BAR: u64 = 0xFEA0_0000;
pub const BAR_LEN: u64 = 0x4000;
/// The line the controller interrupts on, reported in config space because
/// there is no ACPI routing table to work it out from.
pub const DEFAULT_IRQ: u8 = 10;

/// How far into the window each space begins. A driver reads these from the
/// capability registers rather than assuming them, so what matters is that
/// those registers and these agree.
const CAP_LENGTH: u64 = 0x40;
const RUNTIME_OFFSET: u64 = 0x1000;
const DOORBELL_OFFSET: u64 = 0x2000;
/// Extended capabilities, reported by `HCCPARAMS1` in dwords.
const EXT_CAP_OFFSET: u64 = 0x500;

/// Port registers start this far into the operational space.
const PORT_REGS: u64 = 0x400;

/// How many devices can be addressed at once, and how many ports there are.
const MAX_SLOTS: u8 = 32;
const NUM_PORTS: usize = 2;
/// SuperSpeed ports, after the others, with nothing plugged into them.
///
/// The keyboard and mouse are full-speed devices and need none of these.
/// They are here because the controller is a USB 3 one and a USB 3
/// controller has USB 3 ports: with none declared, Linux registered the
/// controller's SuperSpeed root hub and then logged `hub doesn't have any
/// ports!` about it, on every boot — a line no real machine produces.
const SS_PORTS: usize = 2;
/// What an empty, powered SuperSpeed port reads as: power on, the link
/// listening for a partner (RxDetect).
const PORT_SS_EMPTY: u32 = PORT_POWER | (5 << 5);

/// Bits of `USBCMD`.
const CMD_RUN: u32 = 1 << 0;
const CMD_RESET: u32 = 1 << 1;
const CMD_INTE: u32 = 1 << 2;

/// Bits of `USBSTS`.
const STS_HALTED: u32 = 1 << 0;
const STS_EVENT_INTERRUPT: u32 = 1 << 3;
const STS_PORT_CHANGE: u32 = 1 << 4;
/// Deliberately never set, and kept to say so. It means "registers may not be
/// written yet", and nothing here takes time to come up — while it *was* held
/// set until software reset the controller, the kernel's hand-off quirk sat
/// waiting for it to clear before it would issue that reset, costing seven and
/// a half seconds of every boot. The test asserts it stays clear.
#[allow(dead_code)]
const STS_CONTROLLER_NOT_READY: u32 = 1 << 11;

/// Bits of `PORTSC`.
const PORT_CONNECTED: u32 = 1 << 0;
const PORT_ENABLED: u32 = 1 << 1;
const PORT_RESET: u32 = 1 << 4;
const PORT_POWER: u32 = 1 << 9;
const PORT_CONNECT_CHANGE: u32 = 1 << 17;
const PORT_RESET_CHANGE: u32 = 1 << 21;
/// The bits software clears by writing one to them. Treating these as ordinary
/// read/write bits means an acknowledgement sets them again, and the driver
/// services the same change for ever.
const PORT_CHANGE_BITS: u32 = PORT_CONNECT_CHANGE | PORT_RESET_CHANGE | PORT_LINK_CHANGE;
/// The link's state changed without software asking: a suspended device
/// woke, or a resume finished.
const PORT_LINK_CHANGE: u32 = 1 << 22;
/// Written with a link state to say the state is to be taken: without it
/// the field is ignored.
const PORT_LINK_WRITE: u32 = 1 << 16;
/// U3: the port is suspended, and the device on it with it.
const PORT_LINK_SUSPENDED: u32 = 3 << 5;
/// Resume: the device, or software, has asked for the link back.
const PORT_LINK_RESUME: u32 = 15 << 5;
/// Speed, in bits 13:10. Full speed is what a boot HID device runs at.
const PORT_SPEED_FULL: u32 = 1 << 10;
/// The link's state, in bits 8:5.
const PORT_LINK_STATE: u32 = 0xF << 5;
/// Polling: a device is on the wire and the port has not been reset yet.
const PORT_LINK_POLLING: u32 = 7 << 5;
/// U0: the link is up and the port is usable.
const PORT_LINK_ACTIVE: u32 = 0 << 5;

/// An endpoint context's state, in the low three bits of its first dword.
/// A driver reads this before queueing anything and will not touch an
/// endpoint that is not running.
const EP_STATE_RUNNING: u32 = 1;
/// Halted: a transfer failed, and nothing moves until software resets it.
const EP_STATE_HALTED: u32 = 2;
/// Stopped: software asked, or a reset left it here; a doorbell restarts it.
const EP_STATE_STOPPED: u32 = 3;

/// A port as it looks with a device sitting on it, which is how both of these
/// start: an integrated keyboard and mouse are not plugged in later.
///
/// Connected but not yet enabled, and with the link still polling — which is
/// what a device that has never been reset looks like, and is what makes a
/// driver reset it. Claiming the link was already up instead described a port
/// that was active and disabled at the same time: Windows read that, skipped
/// the reset because there was seemingly nothing to bring up, found the port
/// disabled when it went to use the device, and unloaded its whole USB stack.
const PORT_INITIAL: u32 = PORT_POWER
    | PORT_CONNECTED
    | PORT_CONNECT_CHANGE
    | PORT_SPEED_FULL
    | PORT_LINK_POLLING;

/// What the driver asked for and what it was told, kept under `BEEMU_USBDBG`.
///
/// Enumeration is a long conversation in which any one step failing looks
/// identical from outside — the device simply never appears. Reading the
/// exchange back is the only way to see which step it was.
pub static TRACE: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
const TRACE_HEAD: usize = 120;
const TRACE_TAIL: usize = 200;

fn trace(what: impl FnOnce() -> String) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("BEEMU_USBDBG").is_ok()) {
        return;
    }
    if let Ok(mut t) = TRACE.lock() {
        let line = what();
        // Something that happens every round while a report waits says it
        // once, or it is all the trace would hold.
        if t.last() == Some(&line) {
            return;
        }
        // The beginning and the end are both kept and the middle is what
        // goes. Enumeration is at the beginning; whatever went wrong after it
        // — a keyboard that enumerated and then never delivered a key — is at
        // the end, and a trace that stopped when it was full showed only the
        // half that had worked.
        if t.len() >= TRACE_HEAD + TRACE_TAIL {
            t.remove(TRACE_HEAD);
        }
        t.push(line);
    }
}

/// The exchange so far, as text.
pub fn trace_text() -> String {
    match TRACE.lock() {
        Ok(t) => t.join(" | "),
        Err(_) => String::new(),
    }
}

/// An endpoint the driver has configured.
#[derive(Clone)]
struct Endpoint {
    ring: ConsumerRing,
    /// What the device answered a setup packet with, held until the stage that
    /// carries it comes round.
    reply: Option<Vec<u8>>,
    /// Whether the device refused, so the following stages are answered with a
    /// stall rather than with data.
    stalled: bool,
    /// Whether the endpoint has halted and is waiting to be reset.
    ///
    /// A halted endpoint stops dead: the controller reports the failure and
    /// then processes nothing more on that ring until software resets it and
    /// says where to resume. Carrying on instead reports a second failure for
    /// a block the driver has already given up on, and it is left holding an
    /// event it cannot account for.
    halted: bool,
    /// How many bytes the transfer under way has moved so far.
    ///
    /// An Event Data block reports this, and it is the one place a driver
    /// using them can learn how much arrived: the events for the data blocks
    /// themselves carry what was *left over*, but a driver that asks to be
    /// told only on its own Event Data block never sees those. Reporting zero
    /// there says the transfer moved nothing. Windows reads a device
    /// descriptor, is told nothing came back, tears the endpoint down and
    /// enumerates the device again — for ever.
    moved: u32,
    /// Whether the transfer under way came up short, which the Event Data
    /// block that closes it has to report in place of success.
    short: bool,
}

/// A device the driver has given a slot to.
struct Slot {
    /// Which port it is on, which is what says *which* device it is.
    port: usize,
    /// Endpoints by device context index: 1 is control, 3 is the interrupt IN
    /// that carries reports.
    endpoints: Vec<Option<Endpoint>>,
}

pub struct Xhci {
    bdf: u32,
    config: [u32; 64],
    sizing: bool,

    usbcmd: u32,
    usbsts: u32,
    dnctrl: u32,
    crcr: u64,
    dcbaap: u64,
    config_reg: u32,
    portsc: [u32; NUM_PORTS],

    iman: u32,
    imod: u32,
    erstsz: u32,
    erstba: u64,
    erdp: u64,
    /// Events waiting for room on a full event ring, oldest first.
    held_events: std::collections::VecDeque<Trb>,
    /// The driver has written the dequeue pointer, and whether that leaves
    /// events unread is still to be looked at — with a bus, in `service`.
    erdp_written: bool,

    command: ConsumerRing,
    events: EventRing,
    /// Whether software has given the command ring an address yet.
    command_running: bool,

    slots: Vec<Option<Slot>>,
    /// One device per port.
    devices: Vec<HidDevice>,

    pic: Option<std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>>,
    irq: u8,
    /// Set while an interrupt is owed and not yet acknowledged, so a batch of
    /// events is one interrupt rather than one each.
    interrupt_pending: bool,
    /// The level the pin is being driven at; see `drive_line`.
    line: bool,
    /// Ports whose change has not been reported to the driver yet.
    ///
    /// A change in `PORTSC` is not enough on its own: the root hub driver
    /// learns about ports from events, and a port that changes in silence is
    /// one it never looks at. The event needs a bus to post, so what the
    /// register write can do is note that one is owed.
    port_changed: [bool; NUM_PORTS],
    /// Doorbells rung but not yet acted on.
    ///
    /// A doorbell write cannot do its own work: it answers a register access,
    /// and walking the rings it points at needs the bus. So the write records
    /// what was rung and the machine services it with a bus in hand — the same
    /// arrangement as the network card's transmit doorbell.
    pending: Vec<(u8, u32)>,
}

impl Xhci {
    pub fn new(bdf: u32) -> Self {
        let mut config = [0u32; 64];
        config[0] = VENDOR | (DEVICE << 16);
        config[1] = 0x0000_0006; // memory space, bus master
        config[2] = CLASS_XHCI;
        // Multi-function: the chipset has more at this device than the
        // controller, and enumeration looks past function 0 only when
        // function 0 says there is more to find.
        config[3] = 0x0080_0000;
        config[4] = DEFAULT_BAR as u32;
        config[11] = crate::pci::BOARD_SUBSYSTEM;
        config[15] = u32::from(DEFAULT_IRQ) | (1 << 8); // line, INTA

        Self {
            bdf,
            config,
            sizing: false,
            usbcmd: 0,
            // Halted, but ready. "Controller not ready" means registers may
            // not be written yet, and there is nothing here that takes time to
            // come up — while it was held set, the kernel's hand-off quirk sat
            // waiting for it to clear before it would even reset the
            // controller, which cost seven and a half seconds of every boot.
            usbsts: STS_HALTED,
            dnctrl: 0,
            crcr: 0,
            dcbaap: 0,
            config_reg: 0,
            portsc: [PORT_INITIAL; NUM_PORTS],
            iman: 0,
            imod: 0,
            erstsz: 0,
            erstba: 0,
            erdp: 0,
            held_events: std::collections::VecDeque::new(),
            erdp_written: false,
            command: ConsumerRing::new(0, true),
            events: EventRing::default(),
            command_running: false,
            slots: (0..=MAX_SLOTS as usize).map(|_| None).collect(),
            devices: vec![HidDevice::new(Kind::Keyboard), HidDevice::new(Kind::Mouse)],
            pic: None,
            irq: DEFAULT_IRQ,
            interrupt_pending: false,
            line: false,
            // Both ports have something on them from the start, so both owe
            // the driver an event the moment it is listening.
            port_changed: [true; NUM_PORTS],
            pending: Vec::new(),
        }
    }

    /// Answer as a particular generation's controller. See
    /// [`crate::pci::Identity`].
    pub fn with_identity(mut self, id: crate::pci::Identity) -> Self {
        id.apply(&mut self.config);
        self
    }

    pub fn with_irq(
        mut self,
        pic: std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>,
        irq: u8,
    ) -> Self {
        self.pic = Some(pic);
        self.irq = irq;
        self.config[15] = u32::from(irq) | (1 << 8);
        self
    }

    /// The keyboard, for the machine to push keystrokes into.
    pub fn keyboard(&mut self) -> &mut HidDevice {
        &mut self.devices[0]
    }

    /// The mouse.
    pub fn mouse(&mut self) -> &mut HidDevice {
        &mut self.devices[1]
    }

    /// Whether a driver has taken the controller out of reset and started it.
    pub fn running(&self) -> bool {
        self.usbcmd & CMD_RUN != 0 && self.usbsts & STS_HALTED == 0
    }

    /// Whether a driver has configured a device — the test of whether USB
    /// input is actually being carried, rather than merely being present.
    pub fn configured(&self) -> bool {
        self.devices.iter().any(|d| d.configured)
    }

    fn reset(&mut self) {
        self.usbcmd = 0;
        self.usbsts = STS_HALTED;
        self.crcr = 0;
        self.dcbaap = 0;
        self.config_reg = 0;
        self.command = ConsumerRing::new(0, true);
        self.command_running = false;
        self.events = EventRing::default();
        self.erstsz = 0;
        self.erstba = 0;
        self.erdp = 0;
        self.held_events.clear();
        self.erdp_written = false;
        self.iman = 0;
        self.interrupt_pending = false;
        self.pending.clear();
        for s in &mut self.slots {
            *s = None;
        }
        for p in &mut self.portsc {
            *p = PORT_INITIAL;
        }
        self.port_changed = [true; NUM_PORTS];
        for d in &mut self.devices {
            d.unplugged();
        }
        self.drive_line();
    }

    /// Post an event and, if the driver is listening, raise the line.
    ///
    /// Not over events the driver has yet to read. A full ring holds further
    /// events here until the driver has caught up, as the controller does.
    /// Written regardless, a producer that laps a slow guest overwrites
    /// completions it has not read, and a driver waiting on one of those
    /// waits for ever with the endpoint's transfer still outstanding.
    fn raise_event(&mut self, bus: &mut dyn Bus, event: Trb) {
        if !self.held_events.is_empty() || self.events.is_full(bus) {
            self.held_events.push_back(event);
            trace(|| format!("event{} held: the ring is full", event.kind()));
            // Make sure the driver is told to read what is there.
            self.signal_event();
            return;
        }
        self.post_event(bus, event);
    }

    /// Hand over events held for a full ring, as far as there is room.
    fn release_held_events(&mut self, bus: &mut dyn Bus) {
        while !self.events.is_full(bus) {
            let Some(event) = self.held_events.pop_front() else { break };
            self.post_event(bus, event);
        }
    }

    fn signal_event(&mut self) {
        self.usbsts |= STS_EVENT_INTERRUPT;
        self.iman |= 1; // interrupt pending
        if self.usbcmd & CMD_INTE != 0 && self.iman & 2 != 0 {
            self.interrupt_pending = true;
        }
        self.drive_line();
    }

    /// Hold the interrupt pin while an interrupt is owed and both enables
    /// are on, and release it when the driver acknowledges, as the
    /// controller's INTx pin does.
    ///
    /// It used to be a pulse. The line is a level-triggered PCI line shared
    /// with the passed-through graphics card, and a pulse that arrives while
    /// the card's interrupt is still in service (remote IRR set) is ignored
    /// by the I/O APIC, then over by the time the card's EOI comes. The
    /// controller went on believing it had interrupted and never did again:
    /// once Windows' NVIDIA driver started interrupting on that line, mouse
    /// and keyboard died for good a few dozen keystrokes into any typing.
    fn drive_line(&mut self) {
        let level =
            self.interrupt_pending && self.usbcmd & CMD_INTE != 0 && self.iman & 2 != 0;
        if level != self.line {
            self.line = level;
            if let Some(p) = &self.pic {
                p.borrow_mut().set_line(self.irq, level);
            }
        }
    }

    fn post_event(&mut self, bus: &mut dyn Bus, event: Trb) {
        let Some(_at) = self.events.push(bus, event) else {
            trace(|| format!("event{} DROPPED: no ring", event.kind()));
            return;
        };
        self.signal_event();
    }

    fn command_completion(&mut self, bus: &mut dyn Bus, at: u64, code: u8, slot: u8) {
        let mut ev = Trb {
            parameter: at,
            ..Default::default()
        };
        ev.set_kind(kind::COMMAND_COMPLETION);
        ev.set_completion(code);
        ev.set_slot_id(slot);
        self.raise_event(bus, ev);
    }

    #[allow(clippy::too_many_arguments)]
    fn transfer_event(
        &mut self,
        bus: &mut dyn Bus,
        at: u64,
        code: u8,
        slot: u8,
        dci: u8,
        left: u32,
    ) {
        let mut ev = Trb {
            parameter: at,
            ..Default::default()
        };
        ev.set_kind(kind::TRANSFER_EVENT);
        ev.set_completion(code);
        ev.set_slot_id(slot);
        ev.set_endpoint_id(dci);
        ev.set_transfer_length(left);
        self.raise_event(bus, ev);
    }

    /// The event an Event Data block asks for.
    ///
    /// Not the same shape as any other transfer event, in three ways, and a
    /// driver that uses these blocks depends on all of them. The parameter is
    /// the value the driver put in the block rather than an address on the
    /// ring; a flag says so, because nothing else distinguishes the two; and
    /// the length is how much the transfer moved, in twenty-four bits.
    ///
    /// The flag is the one that was missing. Without it Windows took its own
    /// cookie for the address of a block, found no such block on the ring,
    /// and treated the controller as broken: it stopped the endpoint, reset
    /// the whole controller, enumerated again, and after five rounds of that
    /// failed the root hub with code 43 — a machine with no USB at all.
    fn event_data_event(
        &mut self,
        bus: &mut dyn Bus,
        cookie: u64,
        code: u8,
        slot: u8,
        dci: u8,
        moved: u32,
    ) {
        let mut ev = Trb {
            parameter: cookie,
            status: moved & 0x00FF_FFFF,
            ..Default::default()
        };
        ev.set_kind(kind::TRANSFER_EVENT);
        ev.set_completion(code);
        ev.set_slot_id(slot);
        ev.set_endpoint_id(dci);
        ev.set_event_data();
        self.raise_event(bus, ev);
    }

    /// Write an endpoint's state into the context the driver reads.
    ///
    /// The state is the controller's to keep. A driver that stops an
    /// endpoint reads this back to see that it stopped, and one that finds it
    /// still Running after being told the command succeeded has a controller
    /// that says one thing and does another.
    fn publish_endpoint_state(&mut self, bus: &mut dyn Bus, id: u8, dci: usize, state: u32) {
        let out = self.device_context(bus, id);
        if out == 0 || !(1..32).contains(&dci) {
            return;
        }
        let ctx = out + dci as u64 * 32;
        let info = bus.read32(ctx);
        bus.write32(ctx, (info & !7) | state);
    }

    /// Write where an endpoint's ring has got to into the same context,
    /// which is where a driver that has stopped it looks to find out.
    fn publish_dequeue(&mut self, bus: &mut dyn Bus, id: u8, dci: usize) {
        let out = self.device_context(bus, id);
        let Some(ring) = self.endpoint(id, dci).map(|ep| ep.ring) else {
            return;
        };
        if out == 0 {
            return;
        }
        let ctx = out + dci as u64 * 32;
        let v = (ring.dequeue & !0xF) | u64::from(ring.cycle);
        bus.write32(ctx + 8, v as u32);
        bus.write32(ctx + 12, (v >> 32) as u32);
    }

    /// Work through the command ring. Called when doorbell zero is rung.
    fn run_commands(&mut self, bus: &mut dyn Bus) {
        if !self.command_running {
            return;
        }
        // Bounded: the ring is the guest's to write, so the number of commands
        // it can present in one go is not something to take on trust.
        for _ in 0..256 {
            let Some((cmd, at)) = self.command.pop(bus, 64) else {
                break;
            };
            trace(|| format!("cmd{} slot{}", cmd.kind(), cmd.slot_id()));
            match cmd.kind() {
                kind::ENABLE_SLOT => match self.slots.iter().skip(1).position(|s| s.is_none()) {
                    Some(i) => {
                        let id = (i + 1) as u8;
                        self.slots[id as usize] = Some(Slot {
                            port: 0,
                            endpoints: vec![None; 32],
                        });
                        self.command_completion(bus, at, completion::SUCCESS, id);
                    }
                    None => self.command_completion(bus, at, completion::NO_SLOTS_AVAILABLE, 0),
                },
                kind::DISABLE_SLOT => {
                    let id = cmd.slot_id();
                    if let Some(s) = self.slots.get_mut(id as usize) {
                        *s = None;
                    }
                    self.command_completion(bus, at, completion::SUCCESS, id);
                }
                kind::ADDRESS_DEVICE => {
                    let id = cmd.slot_id();
                    let code = self.address_device(
                        bus,
                        id,
                        cmd.parameter & !0xF,
                        cmd.block_set_address(),
                    );
                    self.command_completion(bus, at, code, id);
                }
                kind::CONFIGURE_ENDPOINT => {
                    let id = cmd.slot_id();
                    let code = self.configure_endpoints(bus, id, cmd.parameter & !0xF);
                    self.command_completion(bus, at, code, id);
                }
                kind::SET_TR_DEQUEUE => {
                    let id = cmd.slot_id();
                    let dci = cmd.endpoint_id() as usize;
                    if let Some(Some(slot)) = self.slots.get_mut(id as usize) {
                        if let Some(Some(ep)) = slot.endpoints.get_mut(dci) {
                            ep.ring =
                                ConsumerRing::new(cmd.parameter & !0xF, cmd.parameter & 1 != 0);
                        }
                    }
                    self.publish_dequeue(bus, id, dci);
                    self.command_completion(bus, at, completion::SUCCESS, id);
                }
                // Clearing a stall is the whole point of this command, and it
                // has to actually clear it. A device is expected to refuse
                // some requests — a full-speed device stalls the device
                // qualifier, and the driver asks anyway — so a stall that
                // survives its own recovery turns one legitimate refusal into
                // an endpoint that refuses everything from then on. That is
                // what stopped enumeration dead one request after the first
                // stall.
                kind::RESET_ENDPOINT => {
                    let id = cmd.slot_id();
                    let dci = cmd.endpoint_id() as usize;
                    if let Some(ep) = self.endpoint(id, dci) {
                        ep.stalled = false;
                        ep.halted = false;
                        ep.reply = None;
                    }
                    // Reset leaves it stopped, not running: it starts again
                    // at the next doorbell.
                    self.publish_endpoint_state(bus, id, dci, EP_STATE_STOPPED);
                    self.command_completion(bus, at, completion::SUCCESS, id);
                }
                // Nothing is ever in flight here — a transfer is finished in
                // the same call that started it — so stopping is only a
                // matter of saying so and of saying where the ring stands.
                kind::STOP_ENDPOINT => {
                    let id = cmd.slot_id();
                    let dci = cmd.endpoint_id() as usize;
                    if self.endpoint(id, dci).is_some_and(|ep| !ep.halted) {
                        self.publish_endpoint_state(bus, id, dci, EP_STATE_STOPPED);
                        self.publish_dequeue(bus, id, dci);
                    }
                    self.command_completion(bus, at, completion::SUCCESS, id);
                }
                // Nothing here keeps state these would change, but a driver
                // waits for the completion before going on, so they are
                // answered rather than left silent.
                kind::EVALUATE_CONTEXT
                | kind::RESET_DEVICE
                | kind::NO_OP_COMMAND => {
                    let id = cmd.slot_id();
                    self.command_completion(bus, at, completion::SUCCESS, id);
                }
                _ => self.command_completion(bus, at, completion::TRB_ERROR, cmd.slot_id()),
            }
        }
    }

    /// Give a slot an address: take the port out of the input context, and set
    /// its control endpoint's ring up.
    fn address_device(
        &mut self,
        bus: &mut dyn Bus,
        id: u8,
        input: u64,
        block_set_address: bool,
    ) -> u8 {
        let Some(Some(slot)) = self.slots.get_mut(id as usize) else {
            return completion::SLOT_NOT_ENABLED;
        };
        // An input context is a control block, then the slot context, then the
        // endpoints — thirty-two bytes each, as `HCCPARAMS1` reports.
        let slot_ctx = input + 32;
        let port = ((bus.read32(slot_ctx + 4) >> 16) & 0xFF) as usize;
        if port == 0 || port > NUM_PORTS {
            return completion::PARAMETER_ERROR;
        }
        slot.port = port - 1;

        // Endpoint zero's context follows the slot's; its dequeue pointer is
        // at offset eight, with the ring's initial cycle in the low bit.
        let ep0 = slot_ctx + 32;
        let dequeue = u64::from(bus.read32(ep0 + 8)) | (u64::from(bus.read32(ep0 + 12)) << 32);
        slot.endpoints[1] = Some(Endpoint {
            ring: ConsumerRing::new(dequeue & !0xF, dequeue & 1 != 0),
            reply: None,
            stalled: false,
            halted: false,
            moved: 0,
            short: false,
        });

        // Addressed, and with an address — or left in Default with none, if
        // the driver asked for the address to be withheld.
        //
        // The address is the part that was missing. A driver reads it back out
        // of the context this publishes to confirm the command took, and a
        // slot that still reports address zero is one it decides was never
        // addressed. Windows enumerated the same device for ever on that:
        // enable the slot, address it, read its descriptor, tear the slot
        // down, begin again — and the machine never had a mouse.
        let (state, address) = if block_set_address {
            (1, 0) // Default
        } else {
            (2, id) // Addressed, with the slot's own number for an address
        };
        self.publish_context(bus, id, input, state, address);
        completion::SUCCESS
    }

    /// Copy the input context into the device context the driver reads back,
    /// set the slot state, and mark the endpoints running.
    ///
    /// Both halves matter. Without the copy the driver's view of the device
    /// never changes from what it wrote and it concludes the command did
    /// nothing. Without the endpoint states it is worse than that: the driver
    /// reads an endpoint's state out of *this* context before it will queue
    /// anything on it, and a context copied through verbatim says Disabled,
    /// because setting it to Running is the controller's job and not
    /// something the driver would have written.
    ///
    /// Getting that wrong produced a device that enumerated as far as being
    /// addressed and then never received a single setup packet: the driver
    /// refused its own control transfer with `-ENOENT` before it reached the
    /// ring, retried three times, and unplugged it. From outside it looked
    /// exactly like a device that had failed to answer.
    fn publish_context(
        &mut self,
        bus: &mut dyn Bus,
        id: u8,
        input: u64,
        state: u32,
        address: u8,
    ) {
        let out = self.device_context(bus, id);
        if out == 0 {
            return;
        }
        for i in 0..64u64 {
            let v = bus.read32(input + 32 + i * 4);
            bus.write32(out + i * 4, v);
        }
        // The slot's state is the top five bits of this word and the device's
        // address is the bottom eight. Both are the controller's to write —
        // the driver's copy of them is whatever it wrote in, which is nothing.
        let s = bus.read32(out + 12);
        bus.write32(
            out + 12,
            (s & 0x00FF_FF00) | (state << 27) | u32::from(address),
        );

        // Every endpoint this controller has set up is Running, in the low
        // three bits of its context's first dword.
        let Some(Some(slot)) = self.slots.get(id as usize) else {
            return;
        };
        let running: Vec<u64> = (1..32)
            .filter(|&d| slot.endpoints.get(d).map(|e| e.is_some()).unwrap_or(false))
            .map(|d| d as u64)
            .collect();
        for dci in running {
            let ctx = out + dci * 32;
            let info = bus.read32(ctx);
            bus.write32(ctx, (info & !7) | EP_STATE_RUNNING);
        }
    }

    /// Where the driver's copy of a slot's device context lives.
    fn device_context(&self, bus: &dyn Bus, id: u8) -> u64 {
        if self.dcbaap == 0 {
            return 0;
        }
        let e = self.dcbaap + u64::from(id) * 8;
        u64::from(bus.read32(e)) | (u64::from(bus.read32(e + 4)) << 32)
    }

    /// Set up the endpoints the driver has added, and drop the ones it has
    /// taken away.
    fn configure_endpoints(&mut self, bus: &mut dyn Bus, id: u8, input: u64) -> u8 {
        let Some(Some(slot)) = self.slots.get_mut(id as usize) else {
            return completion::SLOT_NOT_ENABLED;
        };
        // The control block says which contexts are being added and dropped,
        // one bit per device context index.
        let drop = bus.read32(input);
        let add = bus.read32(input + 4);
        for dci in 1..32usize {
            if drop & (1 << dci) != 0 {
                slot.endpoints[dci] = None;
            }
            if add & (1 << dci) == 0 {
                continue;
            }
            let ctx = input + 32 + (dci as u64) * 32;
            let dequeue = u64::from(bus.read32(ctx + 8)) | (u64::from(bus.read32(ctx + 12)) << 32);
            slot.endpoints[dci] = Some(Endpoint {
                ring: ConsumerRing::new(dequeue & !0xF, dequeue & 1 != 0),
                reply: None,
                stalled: false,
                halted: false,
                moved: 0,
                short: false,
            });
        }
        // Configured. The address it was given when it was addressed stays
        // what it is; the slot's own number is what that was.
        self.publish_context(bus, id, input, 3, id);
        completion::SUCCESS
    }

    /// Work a slot's endpoint, after its doorbell has been rung.
    fn run_endpoint(&mut self, bus: &mut dyn Bus, id: u8, dci: usize) {
        let Some(Some(slot)) = self.slots.get(id as usize) else {
            return;
        };
        let port = slot.port;
        if slot.endpoints.get(dci).map(|e| e.is_none()).unwrap_or(true) {
            return;
        }
        // A doorbell is what restarts a stopped endpoint. A halted one stays
        // halted until it is reset, however often it is rung.
        if self.endpoint(id, dci).is_some_and(|ep| !ep.halted) {
            self.publish_endpoint_state(bus, id, dci, EP_STATE_RUNNING);
        }
        if dci == 1 {
            self.run_control(bus, id, port);
        } else {
            trace(|| format!("bell slot{id} dci{dci}"));
            self.run_interrupt(bus, id, dci, port);
        }
    }

    /// Borrow an endpoint, or give up. Every stage below needs this and the
    /// borrow cannot be held across the calls that answer events.
    fn endpoint(&mut self, id: u8, dci: usize) -> Option<&mut Endpoint> {
        match self.slots.get_mut(id as usize) {
            Some(Some(slot)) => slot.endpoints.get_mut(dci).and_then(|e| e.as_mut()),
            _ => None,
        }
    }

    /// A control transfer: a setup stage, an optional data stage, and a status
    /// stage.
    fn run_control(&mut self, bus: &mut dyn Bus, id: u8, port: usize) {
        for _ in 0..64 {
            // A halted endpoint waits to be reset, however many doorbells are
            // rung at it.
            if self.endpoint(id, 1).map(|e| e.halted).unwrap_or(true) {
                return;
            }
            let Some((t, at)) = self.endpoint(id, 1).and_then(|ep| ep.ring.pop(bus, 64)) else {
                return;
            };

            match t.kind() {
                kind::SETUP_STAGE => {
                    // The eight setup bytes are the parameter field itself
                    // rather than a pointer to them.
                    let setup = Setup::from_bytes(t.parameter.to_le_bytes());
                    let answer = self.devices[port].control(&setup);
                    trace(|| {
                        format!(
                            "setup type{:#04x} req{} val{:#06x} len{} -> {}",
                            setup.request_type,
                            setup.request,
                            setup.value,
                            setup.length,
                            answer.as_ref().map_or(-1, |a| a.len() as i32)
                        )
                    });
                    if let Some(ep) = self.endpoint(id, 1) {
                        ep.stalled = answer.is_none();
                        ep.reply = answer;
                        // A new transfer has moved nothing yet.
                        ep.moved = 0;
                        ep.short = false;
                    }
                    if t.interrupt_on_completion() {
                        self.transfer_event(bus, at, completion::SUCCESS, id, 1, 0);
                    }
                }
                kind::DATA_STAGE | kind::NORMAL => {
                    let want = t.transfer_length() as usize;
                    let Some(ep) = self.endpoint(id, 1) else { return };
                    if ep.stalled {
                        ep.halted = true;
                        // Errors are always reported, whatever the block asked
                        // for: the driver has to be told a transfer failed or
                        // it waits for it for ever. And then nothing more
                        // happens on this ring until it is reset.
                        self.publish_endpoint_state(bus, id, 1, EP_STATE_HALTED);
                        self.transfer_event(bus, at, completion::STALL, id, 1, want as u32);
                        return;
                    }
                    let data = ep.reply.take().unwrap_or_default();
                    let n = data.len().min(want);
                    if n > 0 {
                        bus.write_bytes(t.parameter, &data[..n]);
                    }
                    ep.moved += n as u32;
                    // What the device did not fill is reported as left over,
                    // which is how a host learns a descriptor was shorter than
                    // the room it offered.
                    let left = (want - n) as u32;
                    ep.short |= left > 0;
                    let code = if left > 0 {
                        completion::SHORT_PACKET
                    } else {
                        completion::SUCCESS
                    };
                    trace(|| format!("data want{want} gave{n}"));
                    // Only when software asked to hear about it: on
                    // completion, or on a short packet if it wanted those too.
                    if t.interrupt_on_completion() || (left > 0 && t.interrupt_on_short()) {
                        self.transfer_event(bus, at, code, id, 1, left);
                    }
                }
                kind::STATUS_STAGE => {
                    let Some(ep) = self.endpoint(id, 1) else { return };
                    let stalled = std::mem::replace(&mut ep.stalled, false);
                    trace(|| format!("status stalled={stalled} ioc={}", t.interrupt_on_completion()));
                    if stalled {
                        ep.halted = true;
                    }
                    ep.reply = None;
                    if stalled {
                        self.publish_endpoint_state(bus, id, 1, EP_STATE_HALTED);
                    }
                    let code = if stalled {
                        completion::STALL
                    } else {
                        completion::SUCCESS
                    };
                    // An error is always reported; a success only if asked
                    // for. The status stage is where a driver normally does
                    // ask, since it is what completes the transfer.
                    if stalled || t.interrupt_on_completion() {
                        self.transfer_event(bus, at, code, id, 1, 0);
                    }
                    if stalled {
                        return;
                    }
                }
                // A block that carries no data and exists to produce an
                // event. What comes back is the parameter the driver put in
                // it, not the address of the block — that is the whole point:
                // the driver chooses what it will be told.
                kind::EVENT_DATA => {
                    // Here the length field means the opposite of what it
                    // means everywhere else on this ring: how much the
                    // transfer *moved*, not how much of the room offered went
                    // unused. A driver that asks to be told only here has no
                    // other way to find out.
                    let moved = self.endpoint(id, 1).map_or(0, |ep| ep.moved);
                    // Counted from here on for whatever comes next: the block
                    // after the status stage moved nothing and must say so.
                    // A transfer that came up short says that here too,
                    // since this may be the only event the driver gets.
                    let mut code = completion::SUCCESS;
                    if let Some(ep) = self.endpoint(id, 1) {
                        ep.moved = 0;
                        if std::mem::replace(&mut ep.short, false) {
                            code = completion::SHORT_PACKET;
                        }
                    }
                    trace(|| {
                        format!(
                            "event data ioc={} moved={moved}",
                            t.interrupt_on_completion()
                        )
                    });
                    if t.interrupt_on_completion() {
                        self.event_data_event(bus, t.parameter, code, id, 1, moved);
                    }
                }
                kind::LINK => {}
                _ => self.transfer_event(bus, at, completion::TRB_ERROR, id, 1, 0),
            }
        }
    }

    /// An interrupt IN endpoint: hand over a report if there is one and the
    /// driver has offered somewhere to put it.
    fn run_interrupt(&mut self, bus: &mut dyn Bus, id: u8, dci: usize, port: usize) {
        for _ in 0..32 {
            // Where the ring stood before this entry was taken.
            //
            // A buffer taken when the device has nothing to say has to be
            // given back rather than kept: kept, it is a buffer the driver
            // still believes is queued, and the next report has nowhere to
            // go. Following an event block past it, on the other hand, is
            // necessary — the block after a report is what tells the driver
            // the report arrived, and gating the whole loop on there being
            // another report to deliver meant it was never reached. The
            // mouse moved, the bytes landed in the driver's buffer, and
            // nothing ever said so.
            let Some(mark) = self
                .endpoint(id, dci)
                .map(|ep| (ep.ring.dequeue, ep.ring.cycle))
            else {
                return;
            };
            let Some((t, at)) = self.endpoint(id, dci).and_then(|ep| ep.ring.pop(bus, 64)) else {
                trace(|| {
                    format!(
                        "int slot{id} dci{dci}: a report waits and nothing is queued at {:#x}",
                        mark.0
                    )
                });
                return;
            };

            // An event block moves no data; it reports what the driver put in
            // it, and how much the transfer before it moved.
            if t.kind() == kind::EVENT_DATA {
                let moved = self.endpoint(id, dci).map_or(0, |ep| ep.moved);
                let mut code = completion::SUCCESS;
                if let Some(ep) = self.endpoint(id, dci) {
                    ep.moved = 0;
                    if std::mem::replace(&mut ep.short, false) {
                        code = completion::SHORT_PACKET;
                    }
                }
                if t.interrupt_on_completion() {
                    self.event_data_event(bus, t.parameter, code, id, dci as u8, moved);
                }
                continue;
            }

            // A likeness of a real device has several endpoints and reports
            // on one: a buffer queued on any other waits, as it would for
            // the real device with nothing to say there.
            let here = self.devices[port].input_endpoint().is_none_or(|e| usize::from(e) * 2 + 1 == dci)
                && self.listening(port);
            let Some(report) = here.then(|| self.devices[port].take_report()).flatten() else {
                if let Some(ep) = self.endpoint(id, dci) {
                    ep.ring.dequeue = mark.0;
                    ep.ring.cycle = mark.1;
                }
                return;
            };
            let want = t.transfer_length() as usize;
            let n = report.len().min(want);
            if n > 0 {
                bus.write_bytes(t.parameter, &report[..n]);
            }
            trace(|| {
                format!(
                    "int slot{id} dci{dci} want{want} gave{n} ioc={}",
                    t.interrupt_on_completion()
                )
            });
            let left = (want - n) as u32;
            if let Some(ep) = self.endpoint(id, dci) {
                ep.moved += n as u32;
                ep.short |= left > 0;
            }
            // A report shorter than the buffer offered is a short packet, and
            // says so: the length alone does not, to a driver that checks the
            // code first.
            let code = if left > 0 {
                completion::SHORT_PACKET
            } else {
                completion::SUCCESS
            };
            if t.interrupt_on_completion() || (left > 0 && t.interrupt_on_short()) {
                self.transfer_event(bus, at, code, id, dci as u8, left);
            }
        }
    }

    /// Deliver anything the devices have to say.
    ///
    /// The machine calls this when input arrives. A report is not produced by
    /// the guest touching a register, so nothing else would prompt it — the
    /// driver's buffers are already queued and waiting to be filled.
    pub fn poll(&mut self, bus: &mut dyn Bus) {
        if !self.running() {
            return;
        }
        self.wake_ports();
        self.announce_ports(bus);
        for id in 1..self.slots.len() {
            let Some(slot) = &self.slots[id] else { continue };
            let port = slot.port;
            // Nothing is delivered through a link that is not up.
            if !self.devices[port].has_report() || !self.listening(port) {
                continue;
            }
            let dcis: Vec<usize> = (2..32)
                .filter(|&d| slot.endpoints.get(d).map(|e| e.is_some()).unwrap_or(false))
                .collect();
            for dci in dcis {
                self.run_interrupt(bus, id as u8, dci, port);
            }
        }
    }

    /// Tell the driver about any port that has changed and not been reported.
    ///
    /// This is what makes the devices appear at all. The hub driver does not
    /// scan the port registers on a timer; it waits to be told, and a
    /// connection announced only in `PORTSC` is a device nobody ever looks
    /// for.
    fn announce_ports(&mut self, bus: &mut dyn Bus) {
        for port in 0..NUM_PORTS {
            if !self.port_changed[port] {
                continue;
            }
            self.port_changed[port] = false;
            let mut ev = Trb {
                // The port number goes in the top byte, and is one-based.
                parameter: ((port as u64) + 1) << 24,
                ..Default::default()
            };
            ev.set_kind(kind::PORT_STATUS_CHANGE);
            ev.set_completion(completion::SUCCESS);
            self.raise_event(bus, ev);
        }
    }

    /// Ring a doorbell.
    ///
    /// Separate from the register write because the work it starts needs the
    /// bus, and answering a register access does not have one — the same
    /// reason the network card's transmit doorbell is handled this way.
    pub fn doorbell(&mut self, bus: &mut dyn Bus, slot: u8, target: u32) {
        if !self.running() {
            return;
        }
        if slot == 0 {
            self.run_commands(bus);
        } else {
            self.run_endpoint(bus, slot, target as usize & 0x1F);
        }
    }

    /// Whether there is anything for the machine to do.
    ///
    /// Three ways there can be: a doorbell rung, a port whose change the
    /// driver has not been told about, or a device with something to report.
    /// Only the first is prompted by the guest touching a register — the other
    /// two happen because the outside world did something, and nothing would
    /// otherwise bring the machine round to look.
    pub fn wants_service(&self) -> bool {
        if !self.pending.is_empty() || !self.held_events.is_empty() || self.erdp_written {
            return true;
        }
        if !self.running() {
            return false;
        }
        self.port_changed.iter().any(|&c| c) || self.devices.iter().any(|d| d.has_report())
    }

    /// One line of what the controller is holding, for the log: whether it
    /// runs and may interrupt, whether it is asserting, what is waiting, and
    /// where each device's endpoints have got to.
    pub fn summary(&self) -> String {
        let mut s = format!(
            "usbcmd={:#x} usbsts={:#x} iman={:#x} asserting={} held={} erdp={:#x} \
             doorbells={}",
            self.usbcmd,
            self.usbsts,
            self.iman,
            self.interrupt_pending,
            self.held_events.len(),
            self.erdp,
            self.pending.len(),
        );
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(slot) = slot else { continue };
            let device = &self.devices[slot.port.min(self.devices.len() - 1)];
            s += &format!(" | slot {} {:?} report-waiting={}", i + 1, device.kind(), device.has_report());
            for (dci, ep) in slot.endpoints.iter().enumerate() {
                if let Some(ep) = ep {
                    s += &format!(
                        " ep{dci} deq={:#x} cycle={} stalled={}",
                        ep.ring.dequeue, ep.ring.cycle, ep.stalled
                    );
                }
            }
        }
        s
    }

    /// Act on the doorbells rung since the last call, and deliver anything the
    /// devices have to say.
    pub fn service(&mut self, bus: &mut dyn Bus) {
        // Room the driver has made since: what was held goes first, so the
        // events stay in the order they happened.
        if !self.held_events.is_empty() {
            self.release_held_events(bus);
        }
        // The driver said it had read up to somewhere, and that acknowledged
        // the interrupt. If events landed after the last one it read — while
        // its handler was finishing — they are owed an interrupt of their
        // own, as the controller asserts one again for a ring left non-empty.
        // Without it they sat unread until something else interrupted: typed
        // text stopped mid-word in Windows, and the rest arrived all at once
        // the moment the mouse moved.
        if std::mem::take(&mut self.erdp_written) && self.events.has_unread(bus) {
            self.signal_event();
        }
        if !self.pending.is_empty() {
            for (slot, target) in std::mem::take(&mut self.pending) {
                self.doorbell(bus, slot, target);
            }
        }
        self.poll(bus);
    }

    /// The capability registers, which say where everything else is.
    fn cap_read(&self, offset: u64) -> u32 {
        match offset {
            // CAPLENGTH in the low byte, HCIVERSION in the high half.
            0x00 => (CAP_LENGTH as u32) | (0x0110 << 16),
            // HCSPARAMS1: slots, one interrupter, and the ports.
            0x04 => u32::from(MAX_SLOTS) | (1 << 8) | (((NUM_PORTS + SS_PORTS) as u32) << 24),
            0x08 => 0, // HCSPARAMS2: no scratchpad buffers wanted
            0x0C => 0, // HCSPARAMS3
            // HCCPARAMS1: 64-bit addressing, thirty-two byte contexts, and
            // where the extended capabilities are, in dwords.
            0x10 => 1 | (((EXT_CAP_OFFSET as u32) / 4) << 16),
            0x14 => DOORBELL_OFFSET as u32,
            0x18 => RUNTIME_OFFSET as u32,
            _ => 0,
        }
    }

    /// The extended capabilities.
    ///
    /// A driver walks these to learn which ports speak which version of USB.
    /// Without them it has ports it cannot classify, builds no root hub, and
    /// the devices never appear however well the rest of this works.
    fn ext_cap_read(&self, offset: u64) -> u32 {
        match offset - EXT_CAP_OFFSET {
            // Supported Protocol: capability 2, USB 2.00, and the next
            // capability four dwords on.
            0x00 => 2 | (4 << 8) | (0x02 << 24),
            0x04 => u32::from_le_bytes(*b"USB "),
            // The ports it covers: from port one, both of them.
            0x08 => 1 | ((NUM_PORTS as u32) << 8),
            // The same again for USB 3.00, the last capability: the ports
            // after those.
            0x10 => 2 | (0x03 << 24),
            0x14 => u32::from_le_bytes(*b"USB "),
            0x18 => (NUM_PORTS as u32 + 1) | ((SS_PORTS as u32) << 8),
            _ => 0,
        }
    }

    fn write_portsc(&mut self, port: usize, v: u32) {
        let cur = self.portsc[port];
        // Resetting a port is how a driver makes a connected device usable. It
        // completes at once here — there is no wire to settle — and leaves the
        // port enabled with the change flagged for the driver to acknowledge.
        if v & PORT_RESET != 0 {
            // The reset finishes here — there is no wire to settle — and what
            // it leaves behind is an enabled port with its link up, which is
            // the state a driver checks before it will use the device.
            self.portsc[port] = (cur & !PORT_RESET & !PORT_LINK_STATE)
                | PORT_ENABLED
                | PORT_LINK_ACTIVE
                | PORT_RESET_CHANGE;
            self.usbsts |= STS_PORT_CHANGE;
            // The driver waits to be told the reset finished before it will go
            // on to address the device.
            self.port_changed[port] = true;
            return;
        }
        let acknowledged = v & PORT_CHANGE_BITS;
        let mut next = (cur & !acknowledged) | (v & PORT_POWER);
        // A link state the driver asks for. A device that says it can wake
        // the host — and a real keyboard or mouse says so — is one Windows
        // suspends when it has been idle: it writes U3 here, and waits for
        // the port to read back suspended. This used to take no notice of
        // the write. The port read back active for ever, the driver's wait
        // for it ran on inside a deferred call, and Windows stopped with
        // DPC_WATCHDOG_VIOLATION, at logon as often as not. The plain
        // devices never met it: they do not offer to wake anything, so they
        // are never suspended.
        if v & PORT_LINK_WRITE != 0 && cur & PORT_ENABLED != 0 {
            let (was, wanted) = (cur & PORT_LINK_STATE, v & PORT_LINK_STATE);
            let now = match wanted {
                PORT_LINK_SUSPENDED => PORT_LINK_SUSPENDED,
                PORT_LINK_RESUME if was == PORT_LINK_SUSPENDED => PORT_LINK_RESUME,
                PORT_LINK_ACTIVE => PORT_LINK_ACTIVE,
                _ => was,
            };
            next = (next & !PORT_LINK_STATE) | now;
            // A resume that has finished is a change the driver is told of.
            if was == PORT_LINK_RESUME && now == PORT_LINK_ACTIVE {
                next |= PORT_LINK_CHANGE;
                self.usbsts |= STS_PORT_CHANGE;
                self.port_changed[port] = true;
            }
        }
        self.portsc[port] = next;
    }

    /// Whether the port a device is on is suspended.
    fn suspended(&self, port: usize) -> bool {
        self.portsc.get(port).is_some_and(|p| p & PORT_LINK_STATE == PORT_LINK_SUSPENDED)
    }

    /// Whether a device's reports may go through its port: not while the
    /// port is suspended, or on its way back from that.
    fn listening(&self, port: usize) -> bool {
        self.portsc
            .get(port)
            .is_some_and(|p| !matches!(p & PORT_LINK_STATE, PORT_LINK_SUSPENDED | PORT_LINK_RESUME))
    }

    /// A suspended device with something to say wakes its port: the link
    /// goes to resume and the driver is told, as a key pressed on a sleeping
    /// keyboard does it. The driver brings the link up and collects the
    /// report then; delivered to a suspended port it would be lost on a
    /// driver that has stopped listening.
    fn wake_ports(&mut self) {
        for port in 0..NUM_PORTS.min(self.devices.len()) {
            if self.suspended(port) && self.devices[port].has_report() {
                self.portsc[port] = (self.portsc[port] & !PORT_LINK_STATE) | PORT_LINK_RESUME | PORT_LINK_CHANGE;
                self.usbsts |= STS_PORT_CHANGE;
                self.port_changed[port] = true;
            }
        }
    }
}

impl Mmio for Xhci {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        let v: u32 = if offset < CAP_LENGTH {
            self.cap_read(offset)
        } else if (EXT_CAP_OFFSET..EXT_CAP_OFFSET + 0x20).contains(&offset) {
            self.ext_cap_read(offset)
        } else if offset >= DOORBELL_OFFSET {
            0
        } else if offset >= RUNTIME_OFFSET {
            match offset - RUNTIME_OFFSET {
                0x20 => self.iman,
                0x24 => self.imod,
                0x28 => self.erstsz,
                0x30 => self.erstba as u32,
                0x34 => (self.erstba >> 32) as u32,
                0x38 => self.erdp as u32,
                0x3C => (self.erdp >> 32) as u32,
                _ => 0,
            }
        } else {
            let op = offset - CAP_LENGTH;
            if (PORT_REGS..PORT_REGS + (NUM_PORTS as u64) * 0x10).contains(&op) {
                let port = ((op - PORT_REGS) / 0x10) as usize;
                if (op - PORT_REGS).is_multiple_of(0x10) {
                    self.portsc[port]
                } else {
                    0
                }
            } else if (PORT_REGS + (NUM_PORTS as u64) * 0x10
                ..PORT_REGS + ((NUM_PORTS + SS_PORTS) as u64) * 0x10)
                .contains(&op)
            {
                // A SuperSpeed port. Nothing is ever plugged into one, so it
                // has no state to keep: writes to it fall through to nothing
                // and it always reads as empty.
                if (op - PORT_REGS).is_multiple_of(0x10) {
                    PORT_SS_EMPTY
                } else {
                    0
                }
            } else {
                match op {
                    0x00 => self.usbcmd,
                    0x04 => self.usbsts,
                    0x08 => 1, // PAGESIZE: 4 KiB, as bit zero
                    0x14 => self.dnctrl,
                    // Only the running bit reads back; a driver does not
                    // expect to be told where its own ring is.
                    0x18 => u32::from(self.command_running) << 3,
                    0x30 => self.dcbaap as u32,
                    0x34 => (self.dcbaap >> 32) as u32,
                    0x38 => self.config_reg,
                    _ => 0,
                }
            }
        };
        u64::from(v)
    }

    fn mmio_write(&mut self, offset: u64, _len: u8, val: u64) {
        self.write_register(offset, val as u32);
        // An acknowledgement, or a change to either enable, moves the pin.
        self.drive_line();
    }
}

impl Xhci {
    fn write_register(&mut self, offset: u64, v: u32) {
        if offset >= DOORBELL_OFFSET {
            // Noted rather than acted on; see `pending`. A ring that has piled
            // up more than this is one the machine has not serviced in a very
            // long time, and the entries are all "look at the ring" anyway.
            const MAX_PENDING: usize = 256;
            if self.pending.len() < MAX_PENDING {
                let slot = ((offset - DOORBELL_OFFSET) / 4) as u8;
                self.pending.push((slot, v));
            }
            return;
        }
        if offset < CAP_LENGTH || (EXT_CAP_OFFSET..EXT_CAP_OFFSET + 0x10).contains(&offset) {
            return; // read-only
        }
        if offset >= RUNTIME_OFFSET {
            match offset - RUNTIME_OFFSET {
                0x20 => {
                    // Interrupt Pending is cleared by writing one to it; the
                    // enable beside it is an ordinary bit.
                    if v & 1 != 0 {
                        self.iman &= !1;
                        self.interrupt_pending = false;
                    }
                    self.iman = (self.iman & !2) | (v & 2);
                }
                0x24 => self.imod = v,
                0x28 => {
                    self.erstsz = v;
                    self.events.segments = v;
                }
                0x30 => {
                    self.erstba = (self.erstba & !0xFFFF_FFFF) | u64::from(v);
                    self.events.table = self.erstba & !0x3F;
                    self.events.reset();
                }
                0x34 => {
                    self.erstba = (self.erstba & 0xFFFF_FFFF) | (u64::from(v) << 32);
                    self.events.table = self.erstba & !0x3F;
                    self.events.reset();
                }
                0x38 => {
                    // Writing the dequeue pointer is the driver saying it has
                    // read up to here, which is an acknowledgement as much as
                    // writing the pending bit is — and it is the one Linux
                    // uses. Treating only the other one as an acknowledgement
                    // left the line latched after the very first interrupt and
                    // never raised again: enumeration got as far as one
                    // exchange and then every completion went unnoticed, until
                    // the driver decided the controller was dead.
                    if v & 8 != 0 {
                        self.usbsts &= !STS_EVENT_INTERRUPT;
                    }
                    self.iman &= !1;
                    self.interrupt_pending = false;
                    self.erdp = (self.erdp & !0xFFFF_FFFF) | u64::from(v);
                    self.events.dequeue = self.erdp & !0xF;
                    self.erdp_written = true;
                }
                0x3C => self.erdp = (self.erdp & 0xFFFF_FFFF) | (u64::from(v) << 32),
                _ => {}
            }
            return;
        }

        let op = offset - CAP_LENGTH;
        if (PORT_REGS..PORT_REGS + (NUM_PORTS as u64) * 0x10).contains(&op) {
            let port = ((op - PORT_REGS) / 0x10) as usize;
            if (op - PORT_REGS).is_multiple_of(0x10) {
                self.write_portsc(port, v);
            }
            return;
        }

        match op {
            0x00 => {
                if v & CMD_RESET != 0 {
                    self.reset();
                    return;
                }
                self.usbcmd = v;
                if v & CMD_RUN != 0 {
                    self.usbsts &= !STS_HALTED;
                } else {
                    self.usbsts |= STS_HALTED;
                }
            }
            0x04 => {
                // The bits software owns here are cleared by writing one.
                if v & STS_EVENT_INTERRUPT != 0 {
                    self.usbsts &= !STS_EVENT_INTERRUPT;
                    self.interrupt_pending = false;
                }
                if v & STS_PORT_CHANGE != 0 {
                    self.usbsts &= !STS_PORT_CHANGE;
                }
            }
            0x14 => self.dnctrl = v,
            0x18 => {
                self.crcr = (self.crcr & !0xFFFF_FFFF) | u64::from(v);
                self.command = ConsumerRing::new(self.crcr & !0x3F, v & 1 != 0);
                self.command_running = true;
            }
            0x1C => {
                self.crcr = (self.crcr & 0xFFFF_FFFF) | (u64::from(v) << 32);
                self.command.dequeue = self.crcr & !0x3F;
            }
            0x30 => self.dcbaap = (self.dcbaap & !0xFFFF_FFFF) | u64::from(v),
            0x34 => self.dcbaap = (self.dcbaap & 0xFFFF_FFFF) | (u64::from(v) << 32),
            0x38 => self.config_reg = v,
            _ => {}
        }
    }
}

impl PciDevice for Xhci {
    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset / 4) as usize;
        if i == 4 && self.sizing {
            return !(BAR_LEN as u32 - 1);
        }
        self.config.get(i).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let i = (offset / 4) as usize;
        match i {
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0xFFFF),
            4 => self.sizing = val == 0xFFFF_FFFF,
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "xhci"
    }
}

/// The controller as PCI enumeration sees it, sharing the one model with the
/// bus and the machine.
pub struct XhciPci(pub std::rc::Rc<std::cell::RefCell<Xhci>>);

impl PciDevice for XhciPci {
    fn config_read(&self, offset: u8) -> u32 {
        self.0.borrow().config_read(offset)
    }
    fn config_write(&mut self, offset: u8, val: u32) {
        self.0.borrow_mut().config_write(offset, val);
    }
    fn bdf(&self) -> u32 {
        self.0.borrow().bdf()
    }
    fn name(&self) -> &str {
        "xhci"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::PhysBus;
    use trb::TRB_SIZE;

    fn controller() -> Xhci {
        Xhci::new(4 << 11)
    }

    /// A driver finds the other register spaces by reading the capability
    /// block. If these disagree with where things really are, it writes the
    /// operational registers into the middle of nothing.
    #[test]
    fn the_capability_registers_locate_everything_else() {
        let c = controller();
        assert_eq!(c.mmio_read(0, 4) & 0xFF, CAP_LENGTH, "operational registers");
        assert_eq!(c.mmio_read(0x14, 4), DOORBELL_OFFSET, "doorbells");
        assert_eq!(c.mmio_read(0x18, 4), RUNTIME_OFFSET, "runtime");
        let hcs1 = c.mmio_read(0x04, 4);
        assert_eq!(hcs1 & 0xFF, u64::from(MAX_SLOTS), "slots");
        assert_eq!(hcs1 >> 24, (NUM_PORTS + SS_PORTS) as u64, "ports");
        assert_eq!(
            (c.mmio_read(0x10, 4) >> 16) * 4,
            EXT_CAP_OFFSET,
            "extended capabilities"
        );
    }

    /// Without a Supported Protocol capability a driver has ports it cannot
    /// classify and builds no root hub, so the devices never appear.
    #[test]
    fn the_supported_protocol_capability_covers_the_ports() {
        let c = controller();
        let d0 = c.mmio_read(EXT_CAP_OFFSET, 4);
        assert_eq!(d0 & 0xFF, 2, "a Supported Protocol capability");
        assert_eq!(d0 >> 24, 2, "USB 2");
        let ports = c.mmio_read(EXT_CAP_OFFSET + 8, 4);
        assert_eq!(ports & 0xFF, 1, "starting at port one");
        assert_eq!((ports >> 8) & 0xFF, NUM_PORTS as u64, "covering both");
    }

    /// The controller comes up halted but *ready*.
    ///
    /// "Not ready" means registers may not be written yet, and there is
    /// nothing here that takes time to come up. While that bit was held set
    /// until software reset the controller, the kernel's hand-off quirk sat
    /// waiting for it to clear before it would even issue the reset — seven
    /// and a half seconds of every boot, spent on a wait that could never end.
    /// A USB 3 controller has USB 3 ports, declared after the others, and
    /// with nothing in them they read as empty whatever is written.
    #[test]
    fn the_superspeed_ports_exist_and_are_empty() {
        let mut c = controller();
        let d0 = c.mmio_read(EXT_CAP_OFFSET, 4);
        assert_eq!((d0 >> 8) & 0xFF, 4, "the first capability points at a second");
        let d1 = c.mmio_read(EXT_CAP_OFFSET + 0x10, 4);
        assert_eq!(d1 & 0xFF, 2, "another Supported Protocol capability");
        assert_eq!(d1 >> 24, 3, "USB 3");
        assert_eq!((d1 >> 8) & 0xFF, 0, "and the last");
        let ports = c.mmio_read(EXT_CAP_OFFSET + 0x18, 4);
        assert_eq!(ports & 0xFF, NUM_PORTS as u64 + 1, "starting after the USB 2 ports");
        assert_eq!((ports >> 8) & 0xFF, SS_PORTS as u64);

        let at = CAP_LENGTH + PORT_REGS + (NUM_PORTS as u64) * 0x10;
        let sc = c.mmio_read(at, 4) as u32;
        assert_eq!(sc & PORT_CONNECTED, 0, "nothing plugged in");
        assert_eq!(sc & PORT_POWER, PORT_POWER, "but powered");
        c.mmio_write(at, 4, u64::from(PORT_RESET));
        assert_eq!(c.mmio_read(at, 4) as u32, sc, "and a reset finds nothing to reset");
    }

    #[test]
    fn it_starts_halted_but_ready() {
        let mut c = controller();
        let sts = c.mmio_read(CAP_LENGTH + 4, 4) as u32;
        assert_eq!(sts & STS_HALTED, STS_HALTED, "halted");
        assert_eq!(sts & STS_CONTROLLER_NOT_READY, 0, "but ready");
        assert!(!c.running(), "and not started");

        c.mmio_write(CAP_LENGTH, 4, u64::from(CMD_RESET));
        assert_eq!(
            c.mmio_read(CAP_LENGTH + 4, 4) as u32 & STS_CONTROLLER_NOT_READY,
            0,
            "still ready after a reset"
        );

        c.mmio_write(CAP_LENGTH, 4, u64::from(CMD_RUN));
        assert!(c.running());
    }

    /// Both ports report something on them from the start, which is what an
    /// integrated keyboard and mouse are.
    #[test]
    fn the_ports_have_devices_on_them() {
        let c = controller();
        for p in 0..NUM_PORTS {
            let sc = c.mmio_read(CAP_LENGTH + PORT_REGS + (p as u64) * 0x10, 4) as u32;
            assert_eq!(sc & PORT_CONNECTED, PORT_CONNECTED, "port {p} connected");
            assert_eq!(sc & PORT_CONNECT_CHANGE, PORT_CONNECT_CHANGE, "and says so");
        }
    }

    /// Change bits are acknowledged by writing one to them. As ordinary bits
    /// the acknowledgement would set them again and the driver would service
    /// the same change for ever.
    #[test]
    fn port_change_bits_are_cleared_by_writing_one() {
        let mut c = controller();
        let at = CAP_LENGTH + PORT_REGS;
        assert_ne!(c.mmio_read(at, 4) as u32 & PORT_CONNECT_CHANGE, 0);
        c.mmio_write(at, 4, u64::from(PORT_CONNECT_CHANGE));
        assert_eq!(c.mmio_read(at, 4) as u32 & PORT_CONNECT_CHANGE, 0, "gone");
    }

    /// Resetting a port leaves it enabled, which is what makes the device on
    /// it usable.
    #[test]
    fn resetting_a_port_enables_it() {
        let mut c = controller();
        let at = CAP_LENGTH + PORT_REGS;
        c.mmio_write(at, 4, u64::from(PORT_RESET));
        let sc = c.mmio_read(at, 4) as u32;
        assert_eq!(sc & PORT_ENABLED, PORT_ENABLED, "enabled");
        assert_eq!(sc & PORT_RESET, 0, "the reset has finished");
        assert_ne!(sc & PORT_RESET_CHANGE, 0, "with the change flagged");
    }

    /// A port the driver suspends reads back suspended, a key pressed on the
    /// sleeping keyboard starts a resume and flags the change, and the
    /// driver bringing the link up finishes it. A port that never read back
    /// suspended is what stopped Windows with a watchdog violation.
    #[test]
    fn a_suspended_port_is_woken_by_its_device() {
        let mut c = controller();
        let at = CAP_LENGTH + PORT_REGS;
        c.mmio_write(at, 4, u64::from(PORT_RESET));
        c.mmio_write(at, 4, u64::from(PORT_RESET_CHANGE | PORT_CONNECT_CHANGE));
        let link = |c: &Xhci| c.mmio_read(at, 4) as u32 & PORT_LINK_STATE;
        assert_eq!(link(&c), PORT_LINK_ACTIVE);

        // Without the strobe the field is not a request.
        c.mmio_write(at, 4, u64::from(PORT_POWER | PORT_LINK_SUSPENDED));
        assert_eq!(link(&c), PORT_LINK_ACTIVE, "not asked for");
        c.mmio_write(at, 4, u64::from(PORT_POWER | PORT_LINK_WRITE | PORT_LINK_SUSPENDED));
        assert_eq!(link(&c), PORT_LINK_SUSPENDED);

        c.keyboard().push_keyboard(0, &[4]);
        c.wake_ports();
        assert_eq!(link(&c), PORT_LINK_RESUME, "the device asked for the link back");
        assert_ne!(c.mmio_read(at, 4) as u32 & PORT_LINK_CHANGE, 0, "and the driver is told");
        assert!(c.keyboard().has_report(), "the key is kept for when the link is up");

        c.mmio_write(at, 4, u64::from(PORT_POWER | PORT_LINK_CHANGE));
        c.mmio_write(at, 4, u64::from(PORT_POWER | PORT_LINK_WRITE | PORT_LINK_ACTIVE));
        assert_eq!(link(&c), PORT_LINK_ACTIVE);
        assert_ne!(c.mmio_read(at, 4) as u32 & PORT_LINK_CHANGE, 0, "the resume finishing is a change too");
    }

    /// A running controller with a command ring at 0xB000 and an event ring at
    /// 0x9000, as a driver would leave it.
    fn started(bus: &mut PhysBus) -> Xhci {
        let mut c = controller();
        c.mmio_write(CAP_LENGTH, 4, u64::from(CMD_RESET));
        bus.write32(0x8000, 0x9000); // one event ring segment
        bus.write32(0x8004, 0);
        bus.write32(0x8008, 64);
        c.mmio_write(RUNTIME_OFFSET + 0x28, 4, 1);
        c.mmio_write(RUNTIME_OFFSET + 0x30, 4, 0x8000);
        c.mmio_write(RUNTIME_OFFSET + 0x34, 4, 0);
        c.mmio_write(CAP_LENGTH + 0x30, 4, 0xA000); // device context array
        c.mmio_write(CAP_LENGTH + 0x34, 4, 0);
        c.mmio_write(CAP_LENGTH + 0x18, 4, 0xB000 | 1); // command ring, cycle 1
        c.mmio_write(CAP_LENGTH + 0x1C, 4, 0);
        c.mmio_write(CAP_LENGTH, 4, u64::from(CMD_RUN));
        c
    }

    fn put_command(bus: &mut PhysBus, at: u64, k: u8, slot: u8, param: u64) {
        let mut t = Trb {
            parameter: param,
            ..Default::default()
        };
        t.set_kind(k);
        t.set_slot_id(slot);
        t.set_cycle(true);
        t.write(bus, at);
    }

    /// Bring a slot up on `port` with a control ring at 0xD000, which is the
    /// state every transfer test starts from.
    fn addressed(bus: &mut PhysBus, c: &mut Xhci, port: u32) {
        put_command(bus, 0xB000, kind::ENABLE_SLOT, 0, 0);
        c.doorbell(bus, 0, 0);
        bus.write32(0xC000 + 32 + 4, port << 16);
        bus.write32(0xC000 + 64 + 8, 0xD000 | 1);
        bus.write32(0xA000 + 8, 0xE000);
        put_command(bus, 0xB010, kind::ADDRESS_DEVICE, 1, 0xC000);
        c.doorbell(bus, 0, 0);
    }

    /// Enabling a slot answers with an identifier, which is what the driver
    /// addresses the device by from then on.
    #[test]
    fn enabling_a_slot_returns_one() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        put_command(&mut bus, 0xB000, kind::ENABLE_SLOT, 0, 0);
        c.doorbell(&mut bus, 0, 0);

        let ev = Trb::read(&bus, 0x9000);
        assert_eq!(ev.kind(), kind::COMMAND_COMPLETION);
        assert_eq!(ev.status >> 24, u32::from(completion::SUCCESS));
        assert_eq!(ev.slot_id(), 1, "the first slot");
        assert_eq!(ev.parameter, 0xB000, "pointing at the command it answers");
    }

    /// Addressing a device gives it an address, and publishes it where the
    /// driver looks for it.
    ///
    /// The driver reads this back to confirm the command took effect. A slot
    /// still reporting address zero is one it decides was never addressed, so
    /// it tears the slot down and starts again — for ever, in Windows' case,
    /// with the device enumerating and disappearing and never becoming usable.
    #[test]
    fn addressing_a_device_publishes_its_address() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        addressed(&mut bus, &mut c, 1);

        // The device context the driver reads: state in the top five bits of
        // the slot context's fourth word, address in the bottom eight.
        let slot_ctx = bus.read32(0xE000 + 12);
        assert_eq!(slot_ctx >> 27, 2, "Addressed");
        assert_eq!(slot_ctx & 0xFF, 1, "and with the address it was given");
    }

    /// A driver may ask for the slot to be set up *without* addressing the
    /// device, so it can read the descriptor at address zero first. Both
    /// halves of that have to be honoured, or the second command looks like a
    /// repeat of the first.
    #[test]
    fn blocking_the_address_leaves_the_device_unaddressed() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        put_command(&mut bus, 0xB000, kind::ENABLE_SLOT, 0, 0);
        c.doorbell(&mut bus, 0, 0);
        bus.write32(0xC000 + 32 + 4, 1 << 16);
        bus.write32(0xC000 + 64 + 8, 0xD000 | 1);
        bus.write32(0xA000 + 8, 0xE000);

        let mut t = Trb {
            parameter: 0xC000,
            ..Default::default()
        };
        t.set_kind(kind::ADDRESS_DEVICE);
        t.set_slot_id(1);
        t.control |= 1 << 9; // block the set-address
        t.set_cycle(true);
        t.write(&mut bus, 0xB010);
        c.doorbell(&mut bus, 0, 0);

        let slot_ctx = bus.read32(0xE000 + 12);
        assert_eq!(slot_ctx >> 27, 1, "Default, not Addressed");
        assert_eq!(slot_ctx & 0xFF, 0, "and with no address yet");
    }

    /// Slots run out, and the driver is told so rather than given one that
    /// does not exist.
    #[test]
    fn running_out_of_slots_is_reported() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        for i in 0..u64::from(MAX_SLOTS) + 1 {
            put_command(&mut bus, 0xB000 + i * TRB_SIZE, kind::ENABLE_SLOT, 0, 0);
        }
        c.doorbell(&mut bus, 0, 0);
        let last = Trb::read(&bus, 0x9000 + u64::from(MAX_SLOTS) * TRB_SIZE);
        assert_eq!(last.status >> 24, u32::from(completion::NO_SLOTS_AVAILABLE));
    }

    /// Addressing takes the port out of the input context, which is what says
    /// which of the two devices the slot is for.
    #[test]
    fn addressing_a_device_binds_it_to_its_port() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        addressed(&mut bus, &mut c, 2);

        let ev = Trb::read(&bus, 0x9010);
        assert_eq!(ev.status >> 24, u32::from(completion::SUCCESS));
        assert_eq!(c.slots[1].as_ref().unwrap().port, 1, "port two is the mouse");
        assert!(c.slots[1].as_ref().unwrap().endpoints[1].is_some(), "EP0 ready");
        // The driver reads the device context back to see the slot addressed.
        assert_eq!(bus.read32(0xE000 + 12) >> 27, 2, "slot state: addressed");
    }

    /// The enumeration conversation: address the device, then read its device
    /// descriptor over the control endpoint.
    #[test]
    fn a_control_transfer_returns_a_descriptor() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        addressed(&mut bus, &mut c, 1);

        // GET_DESCRIPTOR(device, 18), as setup, data and status stages.
        let mut s = Trb {
            parameter: u64::from_le_bytes([0x80, 6, 0, 1, 0, 0, 18, 0]),
            ..Default::default()
        };
        s.set_kind(kind::SETUP_STAGE);
        s.set_cycle(true);
        s.control |= 1 << 6; // immediate data
        s.write(&mut bus, 0xD000);

        let mut d = Trb {
            parameter: 0xF000,
            ..Default::default()
        };
        d.set_kind(kind::DATA_STAGE);
        d.set_transfer_length(18);
        d.set_cycle(true);
        d.write(&mut bus, 0xD010);

        let mut st = Trb::default();
        st.set_kind(kind::STATUS_STAGE);
        st.set_cycle(true);
        st.write(&mut bus, 0xD020);

        c.doorbell(&mut bus, 1, 1);

        let mut got = [0u8; 18];
        bus.read_bytes(0xF000, &mut got);
        assert_eq!(got[0], 18, "bLength");
        assert_eq!(got[1], 1, "a device descriptor");
        assert_eq!(u16::from_le_bytes([got[2], got[3]]), 0x0110, "USB 1.10");
    }

    /// A keystroke reaches the driver's buffer — and waits until there is one.
    /// A driver that acknowledges having read only part of the ring is
    /// interrupted again for the rest; one that has read it all is not.
    #[test]
    fn events_left_unread_at_an_acknowledgement_interrupt_again() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        c.mmio_write(CAP_LENGTH, 4, u64::from(CMD_RUN | CMD_INTE));
        c.mmio_write(RUNTIME_OFFSET + 0x20, 4, 2); // interrupter enabled
        addressed(&mut bus, &mut c, 1); // two completions, at 0x9000 and 0x9010
        assert!(c.interrupt_pending);

        // Its handler read the first; the second landed as it finished.
        c.mmio_write(RUNTIME_OFFSET + 0x38, 4, 0x9010 | 8);
        assert!(!c.interrupt_pending, "acknowledged");
        assert!(c.wants_service());
        c.service(&mut bus);
        assert!(c.interrupt_pending, "the second is owed an interrupt");
        assert!(c.iman & 1 != 0);

        // Everything, wherever that is by now: servicing announces the ports.
        c.service(&mut bus);
        let end = 0x9000 + u64::from(c.events.index) * 16;
        c.mmio_write(RUNTIME_OFFSET + 0x38, 4, end | 8);
        c.service(&mut bus);
        assert!(!c.interrupt_pending, "all read: nothing owed");
        assert!(!c.wants_service());
    }

    /// The pin is a level: up from the event until the driver acknowledges,
    /// and only then down. A pulse was lost whenever the shared line's other
    /// interrupt was still in service, and the controller never interrupted
    /// again.
    #[test]
    fn the_interrupt_is_held_until_it_is_acknowledged() {
        use std::{cell::RefCell, rc::Rc};
        let pic = Rc::new(RefCell::new(crate::pic::Pic::new()));
        let levels = Rc::new(RefCell::new(Vec::new()));
        let seen = levels.clone();
        pic.borrow_mut().set_line_sink(Box::new(move |irq, level| {
            if irq == 10 {
                seen.borrow_mut().push(level);
            }
        }));
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus).with_irq(pic, 10);
        c.mmio_write(CAP_LENGTH, 4, u64::from(CMD_RUN | CMD_INTE));
        c.mmio_write(RUNTIME_OFFSET + 0x20, 4, 2);
        addressed(&mut bus, &mut c, 1);
        assert_eq!(*levels.borrow(), [true], "raised once, and held");

        // Acknowledged: released. Nothing left unread, nothing owed.
        let end = 0x9000 + u64::from(c.events.index) * 16;
        c.mmio_write(RUNTIME_OFFSET + 0x20, 4, 3);
        c.mmio_write(RUNTIME_OFFSET + 0x38, 4, end | 8);
        assert_eq!(*levels.borrow(), [true, false]);

        // The driver turning the interrupter off takes the pin down too.
        c.signal_event();
        c.mmio_write(RUNTIME_OFFSET + 0x20, 4, 0);
        assert_eq!(*levels.borrow(), [true, false, true, false]);
    }

    /// A report taken with nowhere to put it is a keystroke lost for good.
    #[test]
    fn a_keystroke_reaches_a_queued_buffer() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        addressed(&mut bus, &mut c, 1);

        // Configure the interrupt endpoint at device context index three.
        bus.write32(0xC000 + 4, 1 << 3);
        bus.write32(0xC000 + 32 + 3 * 32 + 8, 0x11000 | 1);
        put_command(&mut bus, 0xB020, kind::CONFIGURE_ENDPOINT, 1, 0xC000);
        c.doorbell(&mut bus, 0, 0);

        // A key is pressed before the driver has offered anywhere to put it.
        c.keyboard().push_keyboard(0x02, &[0x04]);
        c.poll(&mut bus);

        let mut n = Trb {
            parameter: 0x12000,
            ..Default::default()
        };
        n.set_kind(kind::NORMAL);
        n.set_transfer_length(8);
        n.set_cycle(true);
        n.write(&mut bus, 0x11000);
        c.doorbell(&mut bus, 1, 3);

        let mut got = [0u8; 8];
        bus.read_bytes(0x12000, &mut got);
        assert_eq!(got[0], 0x02, "the modifier survived the wait");
        assert_eq!(got[2], 0x04, "and the key");
    }

    /// An event block after a report says the report arrived, and says how
    /// big it was.
    ///
    /// Both halves of that were wrong. The block was never reached, because
    /// the endpoint only ran while the device still had something to say —
    /// so the bytes landed in the driver's buffer and nothing told it. And
    /// the length it carries is what the transfer *moved*, the opposite of
    /// the leftover count every other block on the ring reports; zero there
    /// says a report of no bytes arrived.
    #[test]
    fn an_event_block_after_a_report_carries_its_length() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        addressed(&mut bus, &mut c, 1);

        bus.write32(0xC000 + 4, 1 << 3);
        bus.write32(0xC000 + 32 + 3 * 32 + 8, 0x11000 | 1);
        put_command(&mut bus, 0xB020, kind::CONFIGURE_ENDPOINT, 1, 0xC000);
        c.doorbell(&mut bus, 0, 0);

        // A buffer, then the block the driver wants to be told on.
        let mut n = Trb {
            parameter: 0x12000,
            ..Default::default()
        };
        n.set_kind(kind::NORMAL);
        n.set_transfer_length(8);
        n.set_cycle(true);
        n.write(&mut bus, 0x11000);
        let mut e = Trb {
            parameter: 0xDEAD_BEEF,
            ..Default::default()
        };
        e.set_kind(kind::EVENT_DATA);
        e.set_cycle(true);
        e.control |= 1 << 5; // interrupt on completion
        e.write(&mut bus, 0x11010);

        let from = c.events.index;
        c.keyboard().push_keyboard(0x02, &[0x04]);
        c.poll(&mut bus);

        let mut got = [0u8; 8];
        bus.read_bytes(0x12000, &mut got);
        assert_eq!(got[2], 0x04, "the key reached the buffer");

        // Polling also announces the ports, so the event wanted is somewhere
        // among what was produced rather than first.
        let ev = (from..c.events.index)
            .map(|i| Trb::read(&bus, 0x9000 + u64::from(i) * TRB_SIZE))
            .find(|t| t.parameter == 0xDEAD_BEEF)
            .expect("the driver's own tag came back on an event");
        assert_eq!(ev.status >> 24, u32::from(completion::SUCCESS));
        assert_eq!(ev.status & 0xFF_FFFF, 8, "eight bytes moved, not zero");
        assert!(
            ev.is_event_data(),
            "and flagged, or the driver takes its own cookie for a ring address"
        );
    }

    /// A transfer that succeeded is reported only when software asked to hear
    /// about it, and an error always is.
    ///
    /// Reporting every block puts events on the ring the driver has no record
    /// of expecting. It says so — "Success on ctrl data TRB without IOC set?"
    /// — and then loses track of the completions it *was* waiting for, which
    /// ends with it deciding the controller is dead.
    #[test]
    fn a_success_is_reported_only_when_asked_for() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        addressed(&mut bus, &mut c, 1);
        let events_before = c.events.index;

        // A whole control transfer with the interrupt bit set on nothing.
        let mut s = Trb {
            parameter: u64::from_le_bytes([0x80, 6, 0, 1, 0, 0, 18, 0]),
            ..Default::default()
        };
        s.set_kind(kind::SETUP_STAGE);
        s.set_cycle(true);
        s.control |= 1 << 6;
        s.write(&mut bus, 0xD000);
        let mut d = Trb {
            parameter: 0xF000,
            ..Default::default()
        };
        d.set_kind(kind::DATA_STAGE);
        d.set_transfer_length(18);
        d.set_cycle(true);
        d.write(&mut bus, 0xD010);
        let mut st = Trb::default();
        st.set_kind(kind::STATUS_STAGE);
        st.set_cycle(true);
        st.write(&mut bus, 0xD020);

        c.doorbell(&mut bus, 1, 1);
        assert_eq!(c.events.index, events_before, "nothing was reported");
        // The data still moved; it is the reporting that was not asked for.
        let mut got = [0u8; 18];
        bus.read_bytes(0xF000, &mut got);
        assert_eq!(got[0], 18, "and the transfer happened anyway");
    }

    /// A device that refuses a request is answered with a stall, not with
    /// data invented on its behalf.
    #[test]
    fn a_refused_request_stalls() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        addressed(&mut bus, &mut c, 1);

        // A vendor request this device does not have.
        let mut s = Trb {
            parameter: u64::from_le_bytes([0x40, 0x99, 0, 0, 0, 0, 4, 0]),
            ..Default::default()
        };
        s.set_kind(kind::SETUP_STAGE);
        s.set_cycle(true);
        s.control |= 1 << 6;
        s.write(&mut bus, 0xD000);
        let mut st = Trb::default();
        st.set_kind(kind::STATUS_STAGE);
        st.set_cycle(true);
        st.write(&mut bus, 0xD010);

        c.doorbell(&mut bus, 1, 1);
        let ev = Trb::read(&bus, 0x9020);
        assert_eq!(ev.kind(), kind::TRANSFER_EVENT);
        assert_eq!(ev.status >> 24, u32::from(completion::STALL));
    }

    /// A doorbell rung before the controller runs does nothing. The rings are
    /// not set up yet, so following them reads whatever is in memory.
    #[test]
    fn a_doorbell_before_the_controller_runs_is_ignored() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        c.doorbell(&mut bus, 0, 0);
        assert_eq!(Trb::read(&bus, 0x9000), Trb::default(), "nothing posted");
    }

    /// Resetting the controller puts the devices back to unconfigured. A
    /// driver that reloads expects to enumerate from the start, not to find a
    /// device that thinks it is still set up from last time.
    #[test]
    fn a_reset_returns_the_devices_to_unconfigured() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = started(&mut bus);
        addressed(&mut bus, &mut c, 1);
        c.devices[0].configured = true;
        assert!(c.configured());

        c.mmio_write(CAP_LENGTH, 4, u64::from(CMD_RESET));
        assert!(!c.configured(), "back to unconfigured");
        assert!(c.slots[1].is_none(), "and the slot is gone");
    }
}
