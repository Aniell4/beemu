//! PCI configuration space (mechanism 1).
//!
//! Ports 0xCF8 (config address) and 0xCFC-0xCFF (config data). The address
//! register at 0xCF8 encodes bus/device/function/register in a 32-bit word:
//!
//! ```text
//!  31     24 23     16 15    11 10      8 7        2 1 0
//!  | enable |  reserved |  bus  | device | function | reg | 0
//! ```
//!
//! A 32-bit write to 0xCF8 sets the target. A subsequent read/write to
//! 0xCFC accesses the 32-bit config dword at the selected register offset.
//! Byte accesses to 0xCFC-0xCFF access individual bytes within the dword.
//!
//! Devices implement [`PciDevice`] and register with the [`PciHostBridge`]
//! which dispatches config space accesses by bus:device.function.

use beemu_mem::{Mmio, Pio};
use crate::Device;
use std::cell::RefCell;
use std::rc::Rc;

/// Where the memory-mapped configuration space is, and how much of it: a
/// megabyte for each of 256 buses, four kilobytes for each function.
///
/// Every PCI Express machine has it, at an address its chipset's `PCIEXBAR`
/// register names and its MCFG table publishes, and it is the only way to
/// reach the part of a PCI Express function's configuration space above the
/// first 256 bytes. Without it Linux logged "fail to add MMCONFIG
/// information" on every boot, and a machine whose root ports are PCI Express
/// ports had no extended configuration space at all.
pub const ECAM_BASE: u64 = 0xE000_0000;
pub const ECAM_LEN: u64 = 0x1000_0000;

/// The configuration space, reached by address rather than through the
/// port pair. Every access lands on the same functions the ports reach.
pub struct Ecam(pub Rc<RefCell<PciHostBridge>>);

impl Ecam {
    /// Bus, device, function, and the byte within the function's 4 KiB.
    fn decode(offset: u64) -> (u8, u8, u8, u16) {
        (
            (offset >> 20) as u8,
            ((offset >> 15) & 0x1F) as u8,
            ((offset >> 12) & 0x07) as u8,
            (offset & 0xFFF) as u16,
        )
    }

    /// One dword. The first 256 bytes are the function's own; above them is
    /// the extended space, where a function that exists and offers no
    /// extended capabilities reads zero — a capability list that ends where
    /// it starts — and a function that does not exist reads all ones, as it
    /// does everywhere else.
    fn dword(&self, offset: u64) -> u32 {
        let (bus, dev, fun, reg) = Self::decode(offset & !3);
        let hb = self.0.borrow();
        if reg < 0x100 {
            hb.read(bus, dev, fun, reg as u8)
        } else if hb.exists(bus, dev, fun) {
            0
        } else {
            0xFFFF_FFFF
        }
    }
}

impl Mmio for Ecam {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        let mut v = 0u64;
        for i in 0..u64::from(len.min(8)) {
            let at = offset + i;
            let byte = (self.dword(at) >> ((at & 3) * 8)) as u8;
            v |= u64::from(byte) << (i * 8);
        }
        v
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        // Dword by dword, merging a narrower write into what is there, as the
        // port pair does.
        let mut done = 0u64;
        while done < u64::from(len.min(8)) {
            let at = offset + done;
            let (bus, dev, fun, reg) = Self::decode(at & !3);
            let lane = at & 3;
            let n = (4 - lane).min(u64::from(len) - done);
            if reg < 0x100 {
                let mut hb = self.0.borrow_mut();
                let mut dword = hb.read(bus, dev, fun, reg as u8);
                for i in 0..n {
                    let shift = (lane + i) * 8;
                    let byte = ((val >> ((done + i) * 8)) & 0xFF) as u32;
                    dword = (dword & !(0xFF << shift)) | (byte << shift);
                }
                hb.write(bus, dev, fun, reg as u8, dword);
            }
            done += n;
        }
    }
}

/// A PCI device. Config space read/write is dispatched by the host bridge.
/// Each device is identified by its bus, device, function triple.
pub trait PciDevice {
    /// Read a 32-bit config dword at the given register offset (0-255, dword-aligned).
    fn config_read(&self, offset: u8) -> u32;
    /// Write a 32-bit config dword at the given register offset.
    fn config_write(&mut self, offset: u8, val: u32);
    /// The bus:device.function identifier (packed as (bus << 16) | (device << 11) | (function << 8)).
    fn bdf(&self) -> u32;
    /// Human-readable name for diagnostics.
    fn name(&self) -> &str {
        "pci device"
    }
    /// A device behind this one, for a function that is a bridge: the device
    /// at `device.function` on bus `bus`, if that bus is the one this bridge
    /// leads to. Everything that is not a bridge has nothing behind it.
    fn behind(&self, _bus: u8, _device: u8, _function: u8) -> Option<&dyn PciDevice> {
        None
    }
    fn behind_mut(
        &mut self,
        _bus: u8,
        _device: u8,
        _function: u8,
    ) -> Option<&mut (dyn PciDevice + 'static)> {
        None
    }
}

/// PCI configuration address register state.
struct ConfigAddress {
    /// The raw 32-bit value written to 0xCF8. Bit 31 = enable.
    raw: u32,
}

impl ConfigAddress {
    fn new() -> Self {
        Self { raw: 0 }
    }

    fn enabled(&self) -> bool {
        self.raw & 0x80000000 != 0
    }

    /// Bus number (bits 23:16).
    fn bus(&self) -> u8 {
        ((self.raw >> 16) & 0xFF) as u8
    }

    /// Device number (bits 15:11).
    fn device(&self) -> u8 {
        ((self.raw >> 11) & 0x1F) as u8
    }

    /// Function number (bits 10:8).
    fn function(&self) -> u8 {
        ((self.raw >> 8) & 0x07) as u8
    }

    /// Register offset (bits 7:2, always dword-aligned).
    fn reg(&self) -> u8 {
        ((self.raw >> 2) & 0x3F) as u8 * 4
    }
}

/// PCI host bridge: dispatches config space accesses to registered devices.
/// Registered at I/O ports 0xCF8 (address) and 0xCFC-0xCFF (data).
/// The offset of the reset control register within the region, and the bits
/// in it that matter.
///
/// It overlaps the config address register, which is the arrangement on real
/// chipsets: the address register is only ever written as a whole dword at
/// 0xCF8, and a *byte* at 0xCF9 is the reset control. Decoding by width is
/// what lets one region be both.
const RESET_CONTROL: u16 = 1;
/// Reset the processor — the bit that actually does it, on its rising edge.
///
/// Bit three beside it chooses a full reset over a warm one. Nothing here
/// reads it: the machine is rebuilt from nothing either way, which is the
/// stronger of the two and correct for both.
const RST_CPU: u8 = 1 << 2;

pub struct PciHostBridge {
    config_addr: ConfigAddress,
    devices: Vec<Box<dyn PciDevice>>,
    /// What was last written to the reset control register, so the rising
    /// edge of the reset bit can be told from software merely reading it back
    /// and writing it again.
    reset_control: u8,
    /// Whether the guest has asked the machine to restart.
    reset_requested: bool,
}

impl PciHostBridge {
    pub fn new() -> Self {
        Self {
            config_addr: ConfigAddress::new(),
            devices: Vec::new(),
            reset_control: 0,
            reset_requested: false,
        }
    }

    /// Whether the guest has asked the machine to restart, clearing the ask.
    ///
    /// An operating system that cannot restart the machine cannot finish
    /// installing itself: Windows' installer writes the image, asks for a
    /// restart, and — told nothing happened — halts with a blank screen and
    /// stops making any exit at all.
    pub fn take_reset(&mut self) -> bool {
        std::mem::take(&mut self.reset_requested)
    }

    /// Register a PCI device. Called during machine setup.
    pub fn register(&mut self, dev: Box<dyn PciDevice>) {
        self.devices.push(dev);
    }

    /// Find a device by bus:device.function.
    fn find(&self, bus: u8, device: u8, function: u8) -> Option<&dyn PciDevice> {
        // Anything not on the root bus is behind a bridge, and which bridge
        // is the bridges' to say: the bus number a bridge leads to is a
        // register software writes, not a fact fixed when the machine was
        // built.
        if bus != 0 {
            return self
                .devices
                .iter()
                .find_map(|d| d.behind(bus, device, function));
        }
        let bdf = (device as u32) << 11 | (function as u32) << 8;
        self.devices
            .iter()
            .find(|d| d.bdf() == bdf)
            .map(|d| d.as_ref())
    }

    fn find_mut(&mut self, bus: u8, device: u8, function: u8) -> Option<&mut (dyn PciDevice + 'static)> {
        if bus != 0 {
            return self
                .devices
                .iter_mut()
                .find_map(|d| d.behind_mut(bus, device, function));
        }
        let bdf = (device as u32) << 11 | (function as u32) << 8;
        self.devices
            .iter_mut()
            .find(|d| d.bdf() == bdf)
            .map(|d| d.as_mut())
    }

    /// Read a 32-bit config dword from the currently selected device.
    fn config_dword_read(&self) -> u32 {
        if !self.config_addr.enabled() {
            return 0xFFFFFFFF;
        }
        self.read(
            self.config_addr.bus(),
            self.config_addr.device(),
            self.config_addr.function(),
            self.config_addr.reg(),
        )
    }

    /// Write a 32-bit config dword to the currently selected device.
    fn config_dword_write(&mut self, val: u32) {
        if !self.config_addr.enabled() {
            return;
        }
        let (bus, dev, fun, reg) = (
            self.config_addr.bus(),
            self.config_addr.device(),
            self.config_addr.function(),
            self.config_addr.reg(),
        );
        self.write(bus, dev, fun, reg, val);
    }

    /// Whether a function is there to answer.
    pub fn exists(&self, bus: u8, dev: u8, fun: u8) -> bool {
        self.find(bus, dev, fun).is_some()
    }

    /// One dword of a function's configuration space, by address — however
    /// software reached it, through the port pair or through ECAM.
    pub fn read(&self, bus: u8, dev: u8, fun: u8, reg: u8) -> u32 {
        match self.find(bus, dev, fun) {
            Some(d) => {
                let v = d.config_read(reg);
                // `BEEMU_PCIDBG`: what software asked each function and what
                // it was told. A driver that gives up before touching its
                // device's registers gave up over something it read here,
                // and there is no other record of what.
                if beemu_mem::debug_flag!("BEEMU_PCIDBG") {
                    eprintln!("beemu: pci {bus:02x}:{dev:02x}.{fun} read  {reg:#04x} = {v:#010x}");
                }
                v
            }
            None => 0xFFFFFFFF, // No device at this BDF → reads as all-1s
        }
    }

    /// The same, written.
    pub fn write(&mut self, bus: u8, dev: u8, fun: u8, reg: u8, val: u32) {
        if let Some(d) = self.find_mut(bus, dev, fun) {
            if beemu_mem::debug_flag!("BEEMU_PCIDBG") {
                eprintln!("beemu: pci {bus:02x}:{dev:02x}.{fun} write {reg:#04x} = {val:#010x}");
            }
            d.config_write(reg, val);
        }
    }
}

impl Default for PciHostBridge {
    fn default() -> Self {
        Self::new()
    }
}

/// Offset of the config-address register within the host bridge's port
/// region (the region is based at 0xCF8, so this is port 0xCF8).
pub const CONFIG_ADDRESS: u16 = 0;
/// Offset of the config-data register (port 0xCFC).
pub const CONFIG_DATA: u16 = 4;

impl Pio for PciHostBridge {
    // The PIO bus addresses devices by offset within their region, so these
    // match 0-7 (a single 0xCF8-0xCFF region) rather than absolute ports.
    // Matching absolute ports here meant nothing ever matched and config
    // space read back as zero — which Linux reports as
    // "PCI: Fatal: No config space access function found".
    fn pio_read(&mut self, port: u16, len: u8) -> u64 {
        match port {
            RESET_CONTROL if len == 1 => u64::from(self.reset_control),
            CONFIG_ADDRESS..=3 => {
                // Config address register (32-bit read).
                // For byte/word reads, return the appropriate slice.
                let raw = self.config_addr.raw;
                match len {
                    1 => (raw & 0xFF) as u64,
                    2 => (raw & 0xFFFF) as u64,
                    4 => raw as u64,
                    _ => 0,
                }
            }
            CONFIG_DATA..=7 => {
                // Config data register. The offset within the data register
                // selects which byte(s) of the dword to read.
                let dword = self.config_dword_read();
                let byte_offset = (port - CONFIG_DATA) as u32;
                match len {
                    1 => ((dword >> (byte_offset * 8)) & 0xFF) as u64,
                    2 => ((dword >> (byte_offset * 8)) & 0xFFFF) as u64,
                    4 if byte_offset == 0 => dword as u64,
                    _ => {
                        // Unaligned or partial — compose from bytes.
                        let mut v: u64 = 0;
                        for i in 0..(len as u32) {
                            let b = ((dword >> ((byte_offset + i) * 8)) & 0xFF) as u64;
                            v |= b << (i * 8);
                        }
                        v
                    }
                }
            }
            _ => 0xFFFFFFFF,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        match port {
            // A byte written here is the reset control register, not part of
            // the address register: the two share an address and are told
            // apart by width, as they are on the chipset this imitates.
            RESET_CONTROL if _len == 1 => {
                let v = val as u8;
                // On the rising edge of the reset bit, and not while it is
                // merely still set — software reads this register and writes
                // it back for its other bits, and a machine that restarted
                // every time would never get anywhere.
                if v & RST_CPU != 0 && self.reset_control & RST_CPU == 0 {
                    self.reset_requested = true;
                }
                self.reset_control = v;
            }
            CONFIG_ADDRESS..=3 => {
                // Config address register: always a 32-bit write in practice.
                self.config_addr.raw = val as u32;
            }
            CONFIG_DATA..=7 => {
                // Config data register.
                let byte_offset = (port - CONFIG_DATA) as u32;
                if byte_offset == 0 && _len == 4 {
                    self.config_dword_write(val as u32);
                } else {
                    // Partial writes: read-modify-write the dword.
                    let mut dword = self.config_dword_read();
                    for i in 0..(_len as u32) {
        let byte = ((val >> (i * 8)) & 0xFF) as u32;
                        let shift = (byte_offset + i) * 8;
                        dword = (dword & !(0xFF << shift)) | (byte << shift);
                    }
                    self.config_dword_write(dword);
                }
            }
            _ => {}
        }
    }
}

impl Device for PciHostBridge {
    fn name(&self) -> &str {
        "PCI host bridge"
    }
    fn reset(&mut self) {
        self.config_addr.raw = 0;
    }
}

/// The subsystem identity every device soldered to the board carries: the
/// board maker's vendor number in the low half and its number for this
/// family of boards in the high. A chipset function reporting zero here is a
/// function on no board at all, which is not something a real one can be.
pub const BOARD_SUBSYSTEM: u32 = 0x8694_1043;

/// Which part a chipset function is, where that is not the default.
///
/// The functions default to one chipset's numbers, but the chipset has to be
/// the one that goes with the processor, and under hardware virtualisation
/// the processor is whatever the host has. A tenth-generation processor on a
/// board whose every function says "300 series" is a machine that cannot be
/// built — the socket is different. So the machine can tell each function
/// which generation it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub device: u16,
    pub revision: u8,
    /// Subsystem vendor in the low half, subsystem device in the high.
    pub subsystem: u32,
}

impl Identity {
    /// Write this identity into a config space held as dwords, leaving the
    /// vendor and the class code as the device set them.
    pub fn apply(&self, config: &mut [u32; 64]) {
        config[0] = (config[0] & 0xFFFF) | (u32::from(self.device) << 16);
        config[2] = (config[2] & !0xFF) | u32::from(self.revision);
        config[11] = self.subsystem;
    }

    /// The same, into a config space held as bytes.
    fn apply_bytes(&self, cs: &mut [u8; 256]) {
        cs[2..4].copy_from_slice(&self.device.to_le_bytes());
        cs[0x08] = self.revision;
        cs[0x2C..0x30].copy_from_slice(&self.subsystem.to_le_bytes());
    }
}

/// Where the chipset's functions sit, which is fixed by the chipset and the
/// same on every board built round it. Operating systems do not care, but
/// anything comparing the machine against a real one of its kind finds the
/// USB controller at 00:14.0 and the audio at 00:1F.3 or knows it is not one.
pub const SLOT_XHCI: u32 = 0x14 << 11;
pub const SLOT_SATA: u32 = 0x17 << 11;
pub const SLOT_LPC: u32 = 0x1F << 11;
pub const SLOT_AUDIO: u32 = (0x1F << 11) | (3 << 8);

/// Where the two slots a card can go are: the processor's own graphics port,
/// and the first of the chipset's general-purpose ones.
pub const SLOT_GRAPHICS_PORT: u32 = 0x01 << 11;
pub const SLOT_ROOT_PORT: u32 = 0x1C << 11;

/// What a bridge forwards to the bus behind it: the address ranges its
/// card occupies. `None` is a window closed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Windows {
    /// I/O ports, first and last, in units the bridge can express (4 KiB).
    pub io: Option<(u16, u16)>,
    /// Memory, first and last byte, in megabytes.
    pub memory: Option<(u32, u32)>,
    /// Prefetchable memory, likewise.
    pub prefetchable: Option<(u32, u32)>,
    /// Whether the legacy VGA ranges go this way, which is what makes the
    /// card behind this bridge the machine's display.
    pub vga: bool,
}

/// A PCI Express root port: a bridge from the root bus to one slot, with
/// one card in it.
///
/// Nothing on a real board that came on a card sits on the root bus. The
/// root bus holds the chipset; a card is in a slot, and a slot is the far
/// side of a bridge. The network card and the display used to answer at
/// 00:03.0 and 00:02.0, beside the chipset's own functions — an arrangement
/// that works, since nothing an operating system does needs the bridge, and
/// that no machine with slots has.
///
/// The bridge does no forwarding of its own here. The card's registers are
/// reached wherever the card says they are; what the bridge contributes is
/// the structure a guest sees when it walks the bus, and windows that agree
/// with where the card is.
pub struct RootPort {
    bdf: u32,
    config: [u32; 64],
    card: Option<Box<dyn PciDevice>>,
}

/// Offsets of the capabilities in a root port's config space.
const PORT_CAP_EXPRESS: usize = 0x40;
const PORT_CAP_SUBSYSTEM: usize = 0x80;

impl RootPort {
    /// A port at `bdf` whose slot is bus `secondary`, as firmware numbers
    /// buses before an operating system gets to them. `number` is the port's
    /// own number, which its link capabilities report.
    pub fn new(bdf: u32, device: u16, secondary: u8, number: u8) -> Self {
        let mut config = [0u32; 64];
        config[0] = 0x8086 | (u32::from(device) << 16);
        // I/O, memory and bus mastering on; a capability list.
        config[1] = 0x0010_0007;
        config[2] = 0x0604_0000; // PCI-to-PCI bridge
        config[3] = 0x0001_0000; // header type 1
        // Primary bus 0, the slot's bus, and nothing beyond it.
        config[6] = (u32::from(secondary) << 8) | (u32::from(secondary) << 16);
        config[13] = PORT_CAP_EXPRESS as u32;

        // PCI Express: version 2, a root port, with a slot.
        let e = PORT_CAP_EXPRESS / 4;
        config[e] = 0x10 | ((PORT_CAP_SUBSYSTEM as u32) << 8) | (0x0142 << 16);
        config[e + 1] = 0x8000; // role-based error reporting
        // Link: 8 GT/s, one lane, and this port's number.
        config[e + 3] = 0x13 | (u32::from(number) << 24);
        // Link status: trained, at 2.5 GT/s, one lane, data link up.
        config[e + 4] = 0x2011 << 16;
        // Slot status: a card is present.
        config[e + 6] = 0x0040 << 16;

        // The board's subsystem identity. A bridge has no room for it in
        // its header, so it has a capability for the purpose.
        let s = PORT_CAP_SUBSYSTEM / 4;
        config[s] = 0x0D;
        config[s + 1] = BOARD_SUBSYSTEM;

        let mut port = Self {
            bdf,
            config,
            card: None,
        };
        port.set_windows(Windows::default());
        port
    }

    /// Answer as a particular generation's port.
    pub fn with_identity(mut self, id: Identity) -> Self {
        self.config[0] = (self.config[0] & 0xFFFF) | (u32::from(id.device) << 16);
        self.config[2] = (self.config[2] & !0xFF) | u32::from(id.revision);
        self.config[PORT_CAP_SUBSYSTEM / 4 + 1] = id.subsystem;
        self
    }

    /// Put a card in the slot, and open the windows it needs.
    pub fn with_card(mut self, card: Box<dyn PciDevice>, windows: Windows) -> Self {
        self.card = Some(card);
        self.set_windows(windows);
        self
    }

    /// Write the forwarding windows. A closed window is one whose base is
    /// above its limit, which is the only way the registers can say "none".
    fn set_windows(&mut self, w: Windows) {
        let (io_base, io_limit) = match w.io {
            Some((first, last)) => ((first >> 8) as u32 & 0xF0, (last >> 8) as u32 & 0xF0),
            None => (0xF0, 0x00),
        };
        self.config[7] = io_base | (io_limit << 8);
        let megabytes = |range: Option<(u32, u32)>| match range {
            Some((first, last)) => ((first >> 16) & 0xFFF0) | (((last >> 16) & 0xFFF0) << 16),
            None => 0x0000_FFF0,
        };
        self.config[8] = megabytes(w.memory);
        self.config[9] = megabytes(w.prefetchable);
        let control = if w.vga { 1 << 3 } else { 0 };
        self.config[15] = (self.config[15] & 0xFFFF) | (control << 16);
    }

    /// The bus number software has given the slot.
    fn secondary(&self) -> u8 {
        (self.config[6] >> 8) as u8
    }

    /// Whether `device.function` is the card: a slot holds one device.
    fn is_card(&self, bus: u8, device: u8, function: u8) -> bool {
        bus != 0 && bus == self.secondary() && device == 0 && function == 0
    }
}

impl PciDevice for RootPort {
    fn config_read(&self, offset: u8) -> u32 {
        self.config.get((offset / 4) as usize).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let i = (offset / 4) as usize;
        let e = PORT_CAP_EXPRESS / 4;
        match i {
            // Command; the status half is not software's.
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0x0547),
            // Bus numbers. Software may renumber the buses, and where the
            // card is found follows what is written here.
            6 => self.config[6] = val,
            // The windows: software's to move, as long as it keeps the
            // read-only low bits that say how wide the addresses are.
            7 => self.config[7] = (self.config[7] & 0xFFFF_0000) | (val & 0xF0F0),
            8 | 9 => self.config[i] = val & 0xFFF0_FFF0,
            // Interrupt line, and the bridge control word above it.
            15 => self.config[15] = (self.config[15] & 0x0000_FF00) | (val & 0x00FF_00FF),
            // The control halves of the Express registers, which software
            // sets and reads back; the status halves stay as they are.
            _ if i == e + 2 || i == e + 4 || i == e + 6 || i == e + 7 => {
                self.config[i] = (self.config[i] & 0xFFFF_0000) | (val & 0xFFFF);
            }
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "PCI Express root port"
    }

    fn behind(&self, bus: u8, device: u8, function: u8) -> Option<&dyn PciDevice> {
        if !self.is_card(bus, device, function) {
            return None;
        }
        self.card.as_deref()
    }

    fn behind_mut(
        &mut self,
        bus: u8,
        device: u8,
        function: u8,
    ) -> Option<&mut (dyn PciDevice + 'static)> {
        if !self.is_card(bus, device, function) {
            return None;
        }
        self.card.as_deref_mut()
    }
}

/// The LPC bridge (00:1F.0): the chipset function the legacy devices hang
/// off — the interrupt controllers, the timers, the keyboard controller, the
/// clock.
///
/// It has no registers this machine needs. What it does is exist: those
/// devices are described to the guest as children of an ISA bridge, and they
/// used to be described as children of the IDE controller, because that was
/// the function that happened to be at the address the tables named. A PC
/// with no ISA bridge on its bus and a keyboard controller under its disk
/// controller is not a layout any real machine has.
///
/// It is also what makes device 1F multi-function, which is how the audio
/// controller at function 3 comes to be found at all: enumeration looks past
/// function 0 only when function 0 says there is more.
pub struct LpcBridge {
    config_space: [u8; 256],
}

impl LpcBridge {
    pub fn new() -> Self {
        let mut cs = [0u8; 256];
        cs[0..2].copy_from_slice(&0x8086u16.to_le_bytes());
        cs[2..4].copy_from_slice(&0xA306u16.to_le_bytes()); // Q370
        cs[0x04] = 0x07; // I/O, memory, bus master
        cs[0x08] = 0x10; // revision
        cs[0x0A] = 0x01; // sub-class: ISA bridge
        cs[0x0B] = 0x06; // base class: bridge
        cs[0x0E] = 0x80; // header type 0, multi-function
        cs[0x2C..0x30].copy_from_slice(&BOARD_SUBSYSTEM.to_le_bytes());
        Self { config_space: cs }
    }

    pub fn with_identity(mut self, id: Identity) -> Self {
        id.apply_bytes(&mut self.config_space);
        self
    }
}

impl Default for LpcBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl PciDevice for LpcBridge {
    fn config_read(&self, offset: u8) -> u32 {
        let o = offset as usize;
        match self.config_space.get(o..o + 4) {
            Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            None => 0xFFFF_FFFF,
        }
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        // Only the command register is software's. Everything else a driver
        // writes here is chipset configuration with nothing behind it.
        if offset == 0x04 {
            self.config_space[0x04] = (val & 0x07) as u8;
        }
    }

    fn bdf(&self) -> u32 {
        SLOT_LPC
    }

    fn name(&self) -> &str {
        "LPC bridge"
    }
}

/// Intel host bridge (00:00.0): Coffee Lake DRAM controller.
/// Vendor 8086, Device 3EC2, Revision 0x00, Class 06/00/00 (bridge/host).
pub struct IntelHostBridge {
    bdf: u32,
    /// Config space (256 bytes, only the first 64 are standard header).
    config_space: [u8; 256],
}

impl IntelHostBridge {
    /// Create an Intel host bridge at bus 0, device 0, function 0.
    /// Vendor 8086, Device 3EC6 (Coffee Lake DRAM controller), class 0600
    /// (bridge/host), revision 0x00.
    pub fn new() -> Self {
        let mut cs = [0u8; 256];
        // Offset 0x00: Vendor ID (8086) + Device ID (3EC6)
        cs[0..2].copy_from_slice(&0x8086u16.to_le_bytes());
        // 3EC2 is the six-core desktop part's host bridge, which is what an
        // i7-8700 presents. (3EC6, which this used to be, is the workstation
        // Xeon's.)
        cs[2..4].copy_from_slice(&0x3EC2u16.to_le_bytes());
        cs[0x2C..0x30].copy_from_slice(&BOARD_SUBSYSTEM.to_le_bytes());
        // Offset 0x04: Command (0) + Status (0)
        // Offset 0x06: Status = 0
        // Offset 0x08: Revision ID (0) + Class code (24-bit: base:sub:interface)
        // Byte 0x08 = revision, 0x09 = class interface, 0x0A = class sub, 0x0B = class base
        cs[0x08] = 0x00; // Revision
        cs[0x09] = 0x00; // Class interface (prog if)
        cs[0x0A] = 0x00; // Class sub-class (host bridge)
        cs[0x0B] = 0x06; // Class base (bridge)
        // Offset 0x0C: Cache line size (0), latency timer (0), header type (0 = multi-function)
        cs[0x0E] = 0x00; // Header type (0 = general device)
        // Offset 0x0C: self-test (0)
        // PCIEXBAR: where the memory-mapped configuration space is, with
        // the length field at 256 buses and the enable bit set, as firmware
        // leaves it. Software that finds the window from the chipset rather
        // than from the MCFG table reads it here.
        cs[0x60..0x64].copy_from_slice(&((ECAM_BASE as u32) | 1).to_le_bytes());

        Self {
            bdf: 0x0000, // bus=0, device=0, function=0
            config_space: cs,
        }
    }

    pub fn with_identity(mut self, id: Identity) -> Self {
        id.apply_bytes(&mut self.config_space);
        self
    }

    fn bdf_from(bus: u8, device: u8, function: u8) -> u32 {
        (bus as u32) << 16 | (device as u32) << 11 | (function as u32) << 8
    }

    /// Create at a specific BDF (rare; normally 00:00.0).
    pub fn at(bus: u8, device: u8, function: u8) -> Self {
        let mut dev = Self::new();
        dev.bdf = Self::bdf_from(bus, device, function);
        dev
    }
}

impl Default for IntelHostBridge {
    fn default() -> Self {
        Self::new()
    }
}

/// PIIX-compatible IDE controller (00:01.1), the PCI face of the drive that
/// answers at the legacy ports.
///
/// The controller itself lives at the fixed ISA ports (0x1F0/0x3F6), but Linux
/// only probes those once a PCI function claims the IDE class — without an
/// entry here the disk exists for BIOS calls and is invisible to the kernel,
/// so a distribution that boots from it cannot find its own media.
/// Programming interface 0x80 marks both channels as legacy-mode ISA and
/// bus-master capable, which is what real PIIX parts report.
pub struct PiixIdeController {
    bdf: u32,
    config_space: [u8; 256],
}

/// IDE timing register for the primary channel (0x40-0x41). The secondary
/// channel's sits at 0x42-0x43, and slave timing (SIDETIM) at 0x44.
pub const PIIX_IDETIM: u8 = 0x40;
/// Bit 15 of an IDETIM word: "this channel is wired up". Drivers read it
/// before touching the legacy ports and skip the channel entirely when it is
/// clear, so the power-on value of zero means a channel stays invisible until
/// firmware enables it.
pub const PIIX_IDETIM_CHANNEL_ENABLE: u32 = 0x8000_8000;

impl PiixIdeController {
    pub fn new() -> Self {
        let mut cs = [0u8; 256];
        cs[0..2].copy_from_slice(&0x8086u16.to_le_bytes()); // Intel
        cs[2..4].copy_from_slice(&0x7010u16.to_le_bytes()); // PIIX3 IDE
        // Command: I/O space enabled + bus master.
        cs[0x04] = 0x05;
        cs[0x08] = 0x00; // Revision
        cs[0x09] = 0x80; // Prog IF: legacy-mode channels, bus master capable
        cs[0x0A] = 0x01; // Sub-class: IDE
        cs[0x0B] = 0x01; // Base class: mass storage
        cs[0x0E] = 0x00; // Header type 0
        // In legacy mode the channel BARs read as zero and the fixed ISA
        // ports are used instead; only the bus-master BAR is meaningful.
        cs[0x20..0x24].copy_from_slice(&0x0000_C001u32.to_le_bytes());
        cs[0x3C] = 14; // Interrupt line: IRQ 14 (primary channel)
        // No PCI interrupt pin, which is what the part reports in
        // compatibility mode and is not the same as having no interrupt: the
        // channels drive ISA lines 14 and 15 directly, and a driver finds them
        // there rather than by asking how the pin is routed.
        //
        // Declaring a pin instead invites an ACPI-driven guest to route it,
        // and the route it builds is a PCI one — level triggered, held until
        // the device is serviced. This controller pulses its line as an ISA
        // device does, so the guest took a handful of interrupts and then
        // waited for a level that was never held: `ata2: lost interrupt`, and
        // a machine that could see the disc but not read it.
        cs[0x3D] = 0x00;
        Self {
            // 00:01.0 — function 0 of its own device. Enumeration only probes
            // functions 1-7 when function 0 answers and marks itself
            // multi-function, so a lone .1 function is never discovered.
            bdf: 1 << 11,
            config_space: cs,
        }
    }
}

impl Default for PiixIdeController {
    fn default() -> Self {
        Self::new()
    }
}

impl PciDevice for PiixIdeController {
    fn config_read(&self, offset: u8) -> u32 {
        let o = offset as usize;
        if o + 4 <= self.config_space.len() {
            u32::from_le_bytes([
                self.config_space[o],
                self.config_space[o + 1],
                self.config_space[o + 2],
                self.config_space[o + 3],
            ])
        } else {
            0xFFFFFFFF
        }
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        // Identity and class are read-only; the command register and the
        // bus-master BAR are the only fields software may change.
        let o = offset as usize;
        match o {
            0x04 => self.config_space[0x04] = (val & 0x07) as u8,
            0x20 => self.config_space[0x20..0x24]
                .copy_from_slice(&((val & 0xFFF0) | 1).to_le_bytes()),
            // IDETIM0/IDETIM1 (channel enable plus PIO timing) and SIDETIM.
            // The timing fields do not change how fast we answer, but the
            // enable bits are read back by drivers, so they must persist.
            0x40 | 0x44 => self.config_space[o..o + 4].copy_from_slice(&val.to_le_bytes()),
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "PIIX IDE controller"
    }
}

impl PciDevice for IntelHostBridge {
    fn config_read(&self, offset: u8) -> u32 {
        let o = offset as usize;
        if o + 4 <= self.config_space.len() {
            u32::from_le_bytes([
                self.config_space[o],
                self.config_space[o + 1],
                self.config_space[o + 2],
                self.config_space[o + 3],
            ])
        } else {
            0xFFFFFFFF
        }
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let o = offset as usize;
        // Who the device is cannot be written. It could be, once, and a
        // guest that wrote to the identity registers — which is a thing
        // software does to see whether they are real — read its own value
        // back out of a bridge that had become whatever it was told to be.
        // Nor where the configuration space is: the window does not move.
        if matches!(o, 0x00 | 0x08 | 0x0C | 0x2C | 0x60 | 0x64) {
            return;
        }
        if o + 4 <= self.config_space.len() {
            let bytes = val.to_le_bytes();
            self.config_space[o..o + 4].copy_from_slice(&bytes);
        }
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "Intel host bridge (00:00.0)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::Pio;

    #[test]
    fn config_address_decode() {
        let ca = ConfigAddress {
            raw: 0x8000_0000u32,
        };
        assert!(ca.enabled());
        assert_eq!(ca.bus(), 0);
        assert_eq!(ca.device(), 0);
        assert_eq!(ca.function(), 0);
        assert_eq!(ca.reg(), 0);
    }

    #[test]
    fn config_address_decode_bus1_dev3_fn2_reg10() {
        // Enable + bus=1, device=3, function=2, reg=0x10
        // The register field in the address is bits 7:2, so the raw value
        // contains the byte offset (0x10) in bits 7:2, i.e. 0x10 directly.
        let raw = 0x80000000 | (1 << 16) | (3 << 11) | (2 << 8) | 0x10;
        let ca = ConfigAddress { raw };
        assert!(ca.enabled());
        assert_eq!(ca.bus(), 1);
        assert_eq!(ca.device(), 3);
        assert_eq!(ca.function(), 2);
        assert_eq!(ca.reg(), 0x10);
    }

    /// The window reaches the same functions the ports do, a function's
    /// extended space ends its capability list at once, and an absent
    /// function reads all ones throughout.
    #[test]
    fn the_configuration_window_reaches_every_function() {
        let hb = Rc::new(RefCell::new(a_slot_with_a_card()));
        let mut ecam = Ecam(hb.clone());
        let at = |bus: u64, dev: u64, reg: u64| (bus << 20) | (dev << 15) | reg;
        assert_eq!(ecam.mmio_read(at(0, 0, 0), 4) as u32, 0x3EC2_8086, "the host bridge");
        assert_eq!(ecam.mmio_read(at(0, 0, 2), 2) as u16, 0x3EC2, "and narrower");
        assert_eq!(ecam.mmio_read(at(2, 0, 0), 4) >> 16, 0xA306, "the card behind the port");
        assert_eq!(ecam.mmio_read(at(0, 0x1C, 0x100), 4), 0, "no extended capabilities");
        assert_eq!(ecam.mmio_read(at(0, 5, 0x100), 4), 0xFFFF_FFFF, "nothing there");
        assert_eq!(ecam.mmio_read(at(0, 0, 0x60), 4) as u32, ECAM_BASE as u32 | 1, "PCIEXBAR");

        // A byte written lands in the one byte, through either path.
        ecam.mmio_write(at(0, 0x1C, 0x3C), 1, 0x0B);
        assert_eq!(read_config(&mut hb.borrow_mut(), 0, 0x1C, 0x3C) & 0xFF, 0x0B);
        ecam.mmio_write(at(0, 0, 0x60), 4, 0xC000_0001);
        assert_eq!(ecam.mmio_read(at(0, 0, 0x60), 4) as u32, ECAM_BASE as u32 | 1, "it stays put");
    }

    /// A card behind a port, as the machine fits one.
    fn a_slot_with_a_card() -> PciHostBridge {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));
        hb.register(Box::new(RootPort::new(SLOT_ROOT_PORT, 0xA338, 2, 5).with_card(
            // Any device will do for a card; this one has an identity to read.
            Box::new(LpcBridge::new()),
            Windows {
                io: Some((0xC000, 0xCFFF)),
                memory: Some((0xFEB0_0000, 0xFEBF_FFFF)),
                prefetchable: None,
                vga: true,
            },
        )));
        hb
    }

    fn read_config(hb: &mut PciHostBridge, bus: u32, device: u32, offset: u32) -> u32 {
        hb.pio_write(CONFIG_ADDRESS, 4, u64::from(0x8000_0000 | (bus << 16) | (device << 11) | offset));
        hb.pio_read(CONFIG_DATA, 4) as u32
    }

    /// The card is on the bus the port leads to and nowhere else — and that
    /// bus is whichever one software last said it was. An operating system
    /// is free to renumber, and a card that stayed at its old number would
    /// vanish the moment it did.
    #[test]
    fn a_card_is_found_on_whatever_bus_its_port_leads_to() {
        let mut hb = a_slot_with_a_card();
        assert_eq!(read_config(&mut hb, 2, 0, 0) >> 16, 0xA306, "the card, on bus 2");
        assert_eq!(read_config(&mut hb, 1, 0, 0), 0xFFFF_FFFF, "and not on bus 1");
        assert_eq!(read_config(&mut hb, 2, 1, 0), 0xFFFF_FFFF, "a slot holds one device");
        assert_eq!(read_config(&mut hb, 0, 0x1C, 0) >> 16, 0xA338, "the port, on the root bus");

        // Renumber: primary 0, secondary 7, subordinate 7.
        hb.pio_write(CONFIG_ADDRESS, 4, u64::from(0x8000_0000u32 | (0x1C << 11) | 0x18));
        hb.pio_write(CONFIG_DATA, 4, 0x0007_0700);
        assert_eq!(read_config(&mut hb, 7, 0, 0) >> 16, 0xA306, "the card moved with it");
        assert_eq!(read_config(&mut hb, 2, 0, 0), 0xFFFF_FFFF);
    }

    /// What the port says about itself: a bridge, with Express and subsystem
    /// capabilities, forwarding the ranges its card occupies.
    #[test]
    fn a_port_describes_itself_and_what_it_forwards() {
        let mut hb = a_slot_with_a_card();
        let port = |hb: &mut PciHostBridge, off| read_config(hb, 0, 0x1C, off);
        assert_eq!(port(&mut hb, 0x08) >> 8, 0x06_0400, "a PCI-to-PCI bridge");
        assert_eq!((port(&mut hb, 0x0C) >> 16) & 0x7F, 1, "with a bridge's header");
        assert_eq!((port(&mut hb, 0x18) >> 8) & 0xFF, 2, "leading to bus 2");

        let io = port(&mut hb, 0x1C);
        assert_eq!((io & 0xF0, (io >> 8) & 0xF0), (0xC0, 0xC0), "ports C000 to CFFF");
        assert_eq!(port(&mut hb, 0x20), 0xFEB0_FEB0, "one megabyte of memory");
        let pref = port(&mut hb, 0x24);
        assert!(pref & 0xFFFF > pref >> 16, "and the prefetchable window closed");
        assert_ne!(port(&mut hb, 0x3C) & (1 << 19), 0, "VGA goes this way");

        let express = port(&mut hb, 0x40);
        assert_eq!(express & 0xFF, 0x10, "PCI Express");
        assert_eq!((express >> 20) & 0xF, 4, "a root port");
        let subsystem = (express >> 8) & 0xFF;
        assert_eq!(port(&mut hb, subsystem) & 0xFF, 0x0D, "then the subsystem capability");
        assert_eq!(port(&mut hb, subsystem + 4), BOARD_SUBSYSTEM);
    }

    #[test]
    fn host_bridge_registers_host_device() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));

        // Select bus=0, device=0, function=0, reg=0x00 (vendor/device ID)
        let addr = 0x8000_0000u32;
        hb.pio_write(CONFIG_ADDRESS, 4, addr as u64);

        let val = hb.pio_read(CONFIG_DATA, 4);
        let vendor = val as u16;
        let device = (val >> 16) as u16;
        assert_eq!(vendor, 0x8086, "vendor should be Intel");
        assert_eq!(device, 0x3EC2, "device should be Coffee Lake DRAM ctrl");
    }

    #[test]
    fn host_bridge_reads_class_code() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));

        // Read at offset 0x08: revision + class code
        let addr = 0x80000000u32 | 0x08;
        hb.pio_write(CONFIG_ADDRESS, 4, addr as u64);
        let val = hb.pio_read(CONFIG_DATA, 4);
        let rev = (val & 0xFF) as u8;
        let class = (val >> 8) & 0xFFFFFF;
        assert_eq!(rev, 0x00);
        assert_eq!(class, 0x060000, "class should be bridge/host");
    }

    #[test]
    fn unmapped_bdf_returns_all_ones() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));

        // Select device 5 (not present)
        let addr = 0x8000_A000u32;
        hb.pio_write(CONFIG_ADDRESS, 4, addr as u64);
        let val = hb.pio_read(CONFIG_DATA, 4);
        assert_eq!(val, 0xFFFFFFFF, "unmapped BDF should return all-1s");
    }

    #[test]
    fn disabled_config_returns_all_ones() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));

        // Write address without enable bit
        hb.pio_write(CONFIG_ADDRESS, 4, 0x00000000);
        let val = hb.pio_read(CONFIG_DATA, 4);
        assert_eq!(val, 0xFFFFFFFF);
    }

    #[test]
    fn byte_access_to_config_data() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));

        // Read vendor ID byte at offset 0xCFC (low byte = 0x86)
        let addr = 0x80000000u32;
        hb.pio_write(CONFIG_ADDRESS, 4, addr as u64);
        let lo = hb.pio_read(CONFIG_DATA, 1);
        let hi = hb.pio_read(CONFIG_DATA + 1, 1);
        assert_eq!(lo, 0x86);
        assert_eq!(hi, 0x80);
    }

    #[test]
    fn config_write_and_readback() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));

        // Write 0x12345678 to BAR0 (offset 0x10)
        let addr = 0x80000000u32 | 0x10;
        hb.pio_write(CONFIG_ADDRESS, 4, addr as u64);
        hb.pio_write(CONFIG_DATA, 4, 0x12345678);

        // Read it back
        let val = hb.pio_read(CONFIG_DATA, 4);
        assert_eq!(val, 0x12345678);
    }

    #[test]
    fn multiple_devices() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));
        // Register a second device at 00:01.00
        hb.register(Box::new(IntelHostBridge::at(0, 1, 0)));

        // Read device 0
        let addr0 = 0x8000_0000u32;
        hb.pio_write(CONFIG_ADDRESS, 4, addr0 as u64);
        let v0 = hb.pio_read(CONFIG_DATA, 4);
        assert_eq!(v0 as u16, 0x8086);

        // Read device 1
        let addr1 = 0x8000_0800u32;
        hb.pio_write(CONFIG_ADDRESS, 4, addr1 as u64);
        let v1 = hb.pio_read(CONFIG_DATA, 4);
        assert_eq!(v1 as u16, 0x8086);
    }
}

#[cfg(test)]
mod bus_tests {
    use super::*;
    use beemu_mem::{PioBus, PioBusImpl};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Reproduce Linux's `pci_check_type1()` through the real port bus: write
    /// 0x01 to 0xCFB, save 0xCF8, write the enable bit, and read it back. If
    /// the read-back differs the kernel concludes the machine has no PCI at
    /// all ("No config space access function found") and never enumerates a
    /// single device.
    #[test]
    fn linux_conf1_probe_sequence_round_trips() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(IntelHostBridge::new()));
        let hb = Rc::new(RefCell::new(hb));
        let mut bus = PioBusImpl::new();
        bus.register(0xCF8, 8, hb);

        bus.pio_write8(0xCFB, 0x01);
        let saved = bus.pio_read32(0xCF8);
        bus.pio_write32(0xCF8, 0x8000_0000);
        assert_eq!(
            bus.pio_read32(0xCF8),
            0x8000_0000,
            "CONFIG_ADDRESS must read back what was written"
        );
        bus.pio_write32(0xCF8, saved);

        // And a real config read: vendor/device of 00:00.0.
        bus.pio_write32(0xCF8, 0x8000_0000);
        let id = bus.pio_read32(0xCFC);
        assert_eq!(id & 0xFFFF, 0x8086, "vendor ID must be readable through the bus");
    }

    /// The PIIX IDE driver decides whether a channel exists by reading bit 7
    /// of config byte 0x41 (primary) and 0x43 (secondary) — the top bit of
    /// each IDETIM word. A channel that reads back zero is skipped before any
    /// port is touched, which looks exactly like a machine with no disk.
    #[test]
    fn piix_idetim_channel_enable_bits_are_byte_readable() {
        let mut hb = PciHostBridge::new();
        hb.register(Box::new(PiixIdeController::new()));
        let hb = Rc::new(RefCell::new(hb));
        let mut bus = PioBusImpl::new();
        bus.register(0xCF8, 8, hb);

        // 00:01.0, register 0x40. Byte 0x41 is data-port offset 1.
        let addr = 0x8000_0000u32 | (1 << 11) | PIIX_IDETIM as u32;
        bus.pio_write32(0xCF8, addr);
        assert_eq!(bus.pio_read8(0xCFD) & 0x80, 0, "channels power up disabled");

        bus.pio_write32(0xCF8, addr);
        bus.pio_write32(0xCFC, PIIX_IDETIM_CHANNEL_ENABLE);

        bus.pio_write32(0xCF8, addr);
        assert_eq!(bus.pio_read8(0xCFD) & 0x80, 0x80, "primary channel enabled");
        bus.pio_write32(0xCF8, addr);
        assert_eq!(bus.pio_read8(0xCFF) & 0x80, 0x80, "secondary channel enabled");
    }
}
