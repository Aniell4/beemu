//! A VESA-capable display adapter: a linear framebuffer and the registers
//! that choose its shape.
//!
//! # Why this device and not a paravirtual one
//!
//! The machine is eventually going to run Windows, and it is not supposed to
//! admit that it is a virtual machine. That rules out virtio-gpu twice over:
//! Windows has no driver for it in the box, and a paravirtual device is a
//! signed confession. Emulating a real GPU is not on the table either —
//! nobody's shader pipeline is worth reimplementing to put a desktop on the
//! screen.
//!
//! What is left is the thing every operating system written since the
//! mid-nineties can already drive: a VESA linear framebuffer. Linux takes it
//! through `vesafb` or `simpledrm`, X.org through fbdev or modesetting, and
//! Windows through the Basic Display Adapter it ships with, using whatever
//! mode the firmware left set. No driver has to be written, shipped, or
//! signed for any of them.
//!
//! # The two interfaces, and why they are different
//!
//! There are two ways to talk to this device, and keeping them apart is the
//! point of the design:
//!
//! * **DISPI**, the register protocol in this file, is *private*. It is how
//!   beemu's own firmware sets a mode. A guest never has to know it exists.
//! * **VBE**, the `INT 10h AH=4Fh` service the firmware builds on top of it,
//!   is *public*. That is what Linux's bootloader and Windows' loader call,
//!   and it is a standard they already implement.
//!
//! So the guest sees a plain VESA adapter, while the firmware gets a register
//! interface convenient enough to implement one. The protocol is Bochs' and
//! is what the free video BIOSes have driven for twenty years, which also
//! means Linux's in-tree `bochs-drm` binds to this device unchanged if a real
//! kernel modesetting driver is ever wanted.
//!
//! # The framebuffer is memory
//!
//! Video memory is *memory*, mapped into the guest like RAM, and not a trapped
//! region. A display controller scans out of it and the guest draws into it;
//! neither of those is a register access. Trapping it would put an exit on
//! every pixel — a full-screen 32-bit blit at 1080p would be two million
//! round trips out of the guest — which is the same reasoning that keeps the
//! network card's descriptor rings in guest RAM.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use beemu_devices::pci::PciDevice;
use beemu_mem::Pio;

/// The adapter's own registers: a block of I/O ports the card claims through
/// its second address register, as a PCI card's vendor registers are. An
/// index register at the base and a data register two ports on; software
/// writes a register number to the first and reads or writes its value
/// through the second.
///
/// The only software that knows this layout is the video BIOS in the
/// firmware, which is how it is on a real card: the operating system asks in
/// VESA's terms and never learns what is behind them.
///
/// These used to be ports 0x1CE and 0x1CF, the Bochs display interface, with
/// its identity word in register zero. That is a fixed, published address:
/// two port accesses told any guest that looked exactly what kind of display
/// this is, whatever the card's PCI identity said.
pub const REGISTER_BASE: u16 = 0xC400;
pub const REGISTER_PORTS: u16 = 16;
/// Offsets of the two registers within the block.
const PORT_INDEX: u16 = 0;
const PORT_DATA: u16 = 2;

/// Where the Bochs interface lives, for a guest that has been promised one.
/// See [`Display::with_bochs_interface`].
pub const BOCHS_INDEX_PORT: u16 = 0x01CE;

/// The registers reachable through those ports.
const DISPI_ID: u16 = 0;
const DISPI_XRES: u16 = 1;
const DISPI_YRES: u16 = 2;
const DISPI_BPP: u16 = 3;
const DISPI_ENABLE: u16 = 4;
const DISPI_BANK: u16 = 5;
const DISPI_VIRT_WIDTH: u16 = 6;
const DISPI_VIRT_HEIGHT: u16 = 7;
const DISPI_X_OFFSET: u16 = 8;
const DISPI_Y_OFFSET: u16 = 9;
const DISPI_VIDEO_MEMORY_64K: u16 = 10;

/// The Bochs interface revision. A Bochs display driver reads this first and
/// refuses to go on if it is not one it knows, so it doubles as "is there an
/// adapter here" — which is why it is answered only when the adapter has been
/// told to be one.
const DISPI_ID5: u16 = 0xB0C5;

/// Bits of the enable register.
pub const DISPI_ENABLED: u16 = 0x01;
/// Report the *largest* mode supported rather than the current one, so
/// software can ask what the adapter can do before asking it to do anything.
const DISPI_GETCAPS: u16 = 0x02;
/// Drive the framebuffer as one flat span rather than through the sixty-four
/// kilobyte window the original VGA had. Everything modern wants this.
pub const DISPI_LFB_ENABLED: u16 = 0x40;
/// Leave video memory alone when the mode changes. A bootloader that has
/// already drawn something uses this to keep it.
const DISPI_NOCLEARMEM: u16 = 0x80;

/// The largest mode the adapter admits to. Chosen to cover the panels people
/// actually have while keeping the framebuffer to a size worth mapping.
pub const MAX_XRES: u16 = 1920;
pub const MAX_YRES: u16 = 1200;
pub const MAX_BPP: u16 = 32;

/// How much video memory the adapter has. 1920x1200 at four bytes a pixel is
/// 9 MiB, so sixteen leaves room for a second buffer to draw into.
pub const VRAM_BYTES: u64 = 16 * 1024 * 1024;

/// Where the framebuffer sits in guest physical memory: below the network
/// card's window and clear of the local APIC and the structures KVM keeps for
/// itself, aligned to its own size as a PCI window must be.
pub const LFB_BASE: u64 = 0xFD00_0000;

/// PCI identity. The class is what matters and is not a free choice: an
/// operating system decides what a display adapter is by its class code, and
/// `0x030000` — a VGA-compatible controller — is what makes this the machine's
/// primary display for both Linux and Windows.
const CLASS_VGA: u32 = 0x0300_0000;

/// Video memory, reachable through the bus.
///
/// This exists for the software backends. Under hardware virtualisation the
/// same allocation is handed to the kernel as a memory slot and the guest
/// writes it directly, with nothing in the way — which is the only way a
/// framebuffer can work there, since a trap per store would mean millions of
/// round trips out of the guest for one frame. An interpreter has no round
/// trip to pay: dispatching here is an ordinary call, so the same bytes can
/// be reached this way without costing anything.
pub struct Vram {
    ptr: *mut u8,
    len: usize,
}

impl Vram {
    /// # Safety
    /// `ptr` must be readable and writable for `len` bytes and must outlive
    /// this. It is shared with the thread that draws the window, which reads
    /// it while the guest writes it — as a display controller reads video
    /// memory that software is drawing into. Neither side is torn by the
    /// other in any way that matters: the worst case is a frame showing part
    /// of an update, which is what an unsynchronised real display does too.
    pub unsafe fn new(ptr: *mut u8, len: usize) -> Self {
        Self { ptr, len }
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl beemu_mem::Mmio for Vram {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        let mut v = 0u64;
        for i in 0..u64::from(len) {
            let at = offset + i;
            if at >= self.len as u64 {
                break;
            }
            // SAFETY: within the mapping, whose lifetime the constructor's
            // caller has promised.
            let b = unsafe { self.ptr.add(at as usize).read_volatile() };
            v |= u64::from(b) << (8 * i);
        }
        v
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        for i in 0..u64::from(len) {
            let at = offset + i;
            if at >= self.len as u64 {
                break;
            }
            // SAFETY: as above, and this is the only writer besides the guest
            // itself.
            unsafe {
                self.ptr
                    .add(at as usize)
                    .write_volatile((val >> (8 * i)) as u8)
            };
        }
    }
}

/// The mode the window thread needs in order to scan out, published where it
/// can read it without taking a lock or asking this thread anything.
///
/// The device model belongs to the thread that runs the machine. The window
/// runs beside it and reads guest memory directly, exactly as a display
/// controller reads video memory while software writes it — so what crosses
/// between them is this handful of integers and nothing else.
#[derive(Default)]
pub struct ModeShare {
    /// Width, height and depth packed together, so a frame is never drawn
    /// with one field from before a mode change and another from after.
    shape: AtomicU64,
    /// Bytes per line, which is not always width times depth: software can
    /// ask for a wider virtual surface and pan around it.
    stride: AtomicU32,
    /// Where in guest memory the visible pixels start, which moves when
    /// software pans or flips.
    origin: AtomicU64,
}

/// What the window should be drawing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mode {
    pub width: u32,
    pub height: u32,
    pub bpp: u16,
    pub stride: u32,
    /// Guest physical address of the top-left pixel.
    pub origin: u64,
}

impl ModeShare {
    /// The mode as it stands, or `None` when the adapter is not in a graphics
    /// mode and the window should be drawing text instead.
    pub fn get(&self) -> Option<Mode> {
        let shape = self.shape.load(Ordering::Acquire);
        let bpp = (shape >> 48) as u16;
        if bpp == 0 {
            return None;
        }
        Some(Mode {
            width: (shape & 0xFFFF) as u32,
            height: ((shape >> 16) & 0xFFFF) as u32,
            bpp,
            stride: self.stride.load(Ordering::Relaxed),
            origin: self.origin.load(Ordering::Relaxed),
        })
    }

    fn set(&self, m: Option<Mode>) {
        let Some(m) = m else {
            self.shape.store(0, Ordering::Release);
            return;
        };
        self.stride.store(m.stride, Ordering::Relaxed);
        self.origin.store(m.origin, Ordering::Relaxed);
        // Written last: it is the field that says the rest is valid, so
        // everything it describes has to be in place before it appears.
        self.shape.store(
            u64::from(m.width & 0xFFFF)
                | (u64::from(m.height & 0xFFFF) << 16)
                | (u64::from(m.bpp) << 48),
            Ordering::Release,
        );
    }
}

pub struct Display {
    bdf: u32,
    config: [u32; 64],
    /// Which register the data port refers to.
    index: u16,
    xres: u16,
    yres: u16,
    bpp: u16,
    enable: u16,
    bank: u16,
    virt_width: u16,
    virt_height: u16,
    x_offset: u16,
    y_offset: u16,
    /// True while software is sizing a BAR: it writes all ones and reads back
    /// the address mask rather than an address.
    sizing: bool,
    /// The same, for the register block's address register.
    sizing_io: bool,
    /// Whether the adapter also answers as a Bochs display.
    bochs: bool,
    mode: Arc<ModeShare>,
}

impl Display {
    pub fn new(bdf: u32, vendor: u16, device: u16) -> Self {
        let mut config = [0u32; 64];
        config[0] = u32::from(vendor) | (u32::from(device) << 16);
        // Memory space decoding, and the bus-master bit an OS expects to be
        // able to set.
        config[1] = 0x0000_0007;
        config[2] = CLASS_VGA;
        // BAR0 is the framebuffer: memory, 32-bit, prefetchable — prefetchable
        // because writes to it may be combined and reordered freely, which is
        // what lets a guest map it write-combining and get a usable frame rate
        // instead of one uncached write per pixel.
        config[4] = (LFB_BASE as u32) | 0x08;
        // BAR1 is the register block, in I/O space. Declaring it is what
        // keeps an operating system from handing the same ports to another
        // card.
        config[5] = u32::from(REGISTER_BASE) | 0x01;
        Self {
            bdf,
            config,
            index: 0,
            xres: 640,
            yres: 480,
            bpp: 32,
            enable: 0,
            bank: 0,
            virt_width: 640,
            virt_height: 480,
            x_offset: 0,
            y_offset: 0,
            sizing: false,
            sizing_io: false,
            bochs: false,
            mode: Arc::new(ModeShare::default()),
        }
    }

    /// Answer as a Bochs display as well: the identity word in register
    /// zero, for a driver that checks it. The machine pairs this with the
    /// legacy ports ([`BochsPorts`]) when it has been asked to present the
    /// Bochs PCI identity, so that Linux's `bochs-drm` finds what it expects.
    pub fn with_bochs_interface(mut self) -> Self {
        self.bochs = true;
        self
    }

    /// The handle the window thread scans out through.
    pub fn mode_share(&self) -> Arc<ModeShare> {
        Arc::clone(&self.mode)
    }

    /// Whether a graphics mode is currently set.
    pub fn graphics_active(&self) -> bool {
        self.enable & DISPI_ENABLED != 0
    }

    /// Bytes per line for the mode as configured.
    fn stride(&self) -> u32 {
        u32::from(self.virt_width) * u32::from(self.bpp.div_ceil(8))
    }

    /// Guest address of the first visible pixel, which panning moves.
    fn origin(&self) -> u64 {
        LFB_BASE
            + u64::from(self.y_offset) * u64::from(self.stride())
            + u64::from(self.x_offset) * u64::from(self.bpp.div_ceil(8))
    }

    /// Push the current shape to the window.
    fn publish(&self) {
        if self.enable & DISPI_ENABLED == 0 {
            self.mode.set(None);
            return;
        }
        self.mode.set(Some(Mode {
            width: u32::from(self.xres),
            height: u32::from(self.yres),
            bpp: self.bpp,
            stride: self.stride(),
            origin: self.origin(),
        }));
    }

    /// Whether the mode just asked for is one this adapter will accept.
    fn mode_is_supported(&self) -> bool {
        self.xres > 0
            && self.yres > 0
            && self.xres <= MAX_XRES
            && self.yres <= MAX_YRES
            && matches!(self.bpp, 8 | 15 | 16 | 24 | 32)
            && u64::from(self.xres) * u64::from(self.yres) * u64::from(self.bpp.div_ceil(8))
                <= VRAM_BYTES
    }

    fn read_register(&self) -> u16 {
        // While the capability bit is set the geometry registers answer with
        // the largest mode rather than the current one. Software asks this
        // way before it commits to anything.
        let caps = self.enable & DISPI_GETCAPS != 0;
        match self.index {
            DISPI_ID if self.bochs => DISPI_ID5,
            DISPI_XRES => {
                if caps {
                    MAX_XRES
                } else {
                    self.xres
                }
            }
            DISPI_YRES => {
                if caps {
                    MAX_YRES
                } else {
                    self.yres
                }
            }
            DISPI_BPP => {
                if caps {
                    MAX_BPP
                } else {
                    self.bpp
                }
            }
            DISPI_ENABLE => self.enable,
            DISPI_BANK => self.bank,
            DISPI_VIRT_WIDTH => self.virt_width,
            DISPI_VIRT_HEIGHT => self.virt_height,
            DISPI_X_OFFSET => self.x_offset,
            DISPI_Y_OFFSET => self.y_offset,
            DISPI_VIDEO_MEMORY_64K => (VRAM_BYTES / (64 * 1024)) as u16,
            _ => 0,
        }
    }

    fn write_register(&mut self, v: u16) {
        match self.index {
            DISPI_XRES => self.xres = v,
            DISPI_YRES => self.yres = v,
            DISPI_BPP => self.bpp = v,
            DISPI_BANK => self.bank = v,
            DISPI_VIRT_WIDTH => self.virt_width = v,
            DISPI_VIRT_HEIGHT => self.virt_height = v,
            DISPI_X_OFFSET => {
                self.x_offset = v;
                self.publish();
            }
            DISPI_Y_OFFSET => {
                self.y_offset = v;
                self.publish();
            }
            DISPI_ENABLE => {
                let becoming_enabled = v & DISPI_ENABLED != 0 && self.enable & DISPI_ENABLED == 0;
                self.enable = v;
                if v & DISPI_ENABLED != 0 {
                    if !self.mode_is_supported() {
                        // Refuse by staying off rather than by scanning out of
                        // memory that is not there.
                        self.enable &= !DISPI_ENABLED;
                        self.publish();
                        return;
                    }
                    // Committing to a mode fixes the virtual surface to it
                    // unless software has deliberately asked for a wider one
                    // to pan around.
                    if becoming_enabled || self.virt_width < self.xres {
                        self.virt_width = self.xres;
                        self.virt_height = self.yres;
                        self.x_offset = 0;
                        self.y_offset = 0;
                    }
                }
                self.publish();
            }
            _ => {}
        }
    }

    /// Whether the mode change asked for wants video memory left alone.
    pub fn keeps_memory(&self) -> bool {
        self.enable & DISPI_NOCLEARMEM != 0
    }

    /// Whether the framebuffer is being driven flat rather than through the
    /// legacy sixty-four kilobyte window.
    pub fn linear(&self) -> bool {
        self.enable & DISPI_LFB_ENABLED != 0
    }
}

impl Pio for Display {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            PORT_INDEX => u64::from(self.index),
            PORT_DATA => u64::from(self.read_register()),
            // The rest of the block is the card's and holds nothing.
            _ => 0xFFFF,
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        match port {
            PORT_INDEX => self.index = val as u16,
            PORT_DATA => self.write_register(val as u16),
            _ => {}
        }
    }
}

/// The same registers at the Bochs ports, 0x1CE and 0x1CF.
///
/// Fitted only when the machine has been asked for the Bochs identity. The
/// two ports are sixteen bits wide and one byte apart, which is that
/// interface's own oddity and the reason this is registered as registers
/// rather than as a span of bytes.
pub struct BochsPorts(pub std::rc::Rc<std::cell::RefCell<Display>>);

impl Pio for BochsPorts {
    fn pio_read(&mut self, port: u16, len: u8) -> u64 {
        match port {
            0 => self.0.borrow_mut().pio_read(PORT_INDEX, len),
            1 => self.0.borrow_mut().pio_read(PORT_DATA, len),
            _ => 0xFFFF,
        }
    }

    fn pio_write(&mut self, port: u16, len: u8, val: u64) {
        match port {
            0 => self.0.borrow_mut().pio_write(PORT_INDEX, len, val),
            1 => self.0.borrow_mut().pio_write(PORT_DATA, len, val),
            _ => {}
        }
    }
}

impl PciDevice for Display {
    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset / 4) as usize;
        if i == 4 && self.sizing {
            // Sizing reads back the address mask: the low bits that software
            // may not choose, which say how large the window is.
            return !(VRAM_BYTES as u32 - 1) | 0x08;
        }
        if i == 5 && self.sizing_io {
            return !(u32::from(REGISTER_PORTS) - 1) | 0x01;
        }
        self.config.get(i).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let i = (offset / 4) as usize;
        match i {
            // The command register is software's to set.
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0xFFFF),
            4 => {
                // The window does not move. Where the framebuffer lives is
                // decided when the machine is built, because it is backed by a
                // memory slot that was mapped there and this model cannot pick
                // it up and put it somewhere else. Sizing is answered, and an
                // address is acknowledged by reporting the one it already has
                // — which is what a device with a fixed window does.
                self.sizing = val == 0xFFFF_FFFF;
            }
            // The register block does not move either, and for a reason of
            // its own: the video BIOS was built knowing where it is, as a
            // real card's is once it has run.
            5 => self.sizing_io = val == 0xFFFF_FFFF,
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "vga"
    }
}

/// The display as the PCI bus sees it.
///
/// The bus wants an owned device and the machine needs the same adapter
/// through the port pair as well, so what is registered is a handle onto the
/// one model rather than a second copy of it.
pub struct DisplayPci(pub std::rc::Rc<std::cell::RefCell<Display>>);

impl PciDevice for DisplayPci {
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
        "vga"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter() -> Display {
        Display::new(2 << 11, 0x100C, 0x3208)
    }

    fn set(d: &mut Display, index: u16, value: u16) {
        d.pio_write(PORT_INDEX, 2, u64::from(index));
        d.pio_write(PORT_DATA, 2, u64::from(value));
    }

    fn get(d: &mut Display, index: u16) -> u16 {
        d.pio_write(PORT_INDEX, 2, u64::from(index));
        d.pio_read(PORT_DATA, 2) as u16
    }

    /// The Bochs identity word is the one thing in the register block that
    /// names what the adapter is. It is given to a guest that was promised a
    /// Bochs display and to nobody else.
    #[test]
    fn it_admits_to_being_a_bochs_display_only_when_told_to_be_one() {
        let mut d = adapter();
        assert_eq!(get(&mut d, DISPI_ID), 0);

        let d = std::rc::Rc::new(std::cell::RefCell::new(adapter().with_bochs_interface()));
        let mut ports = BochsPorts(d.clone());
        ports.pio_write(0, 2, u64::from(DISPI_ID));
        assert_eq!(ports.pio_read(1, 2) as u16, DISPI_ID5, "at the ports its driver uses");
    }

    /// The register block is declared, so that nothing else is given its
    /// ports, and sizes as the sixteen ports it is.
    #[test]
    fn the_register_block_is_an_io_bar() {
        let mut d = adapter();
        assert_eq!(d.config_read(20), u32::from(REGISTER_BASE) | 1, "I/O space");
        d.config_write(20, 0xFFFF_FFFF);
        assert_eq!(d.config_read(20), 0xFFFF_FFF1);
        d.config_write(20, u32::from(REGISTER_BASE));
        assert_eq!(d.config_read(20) & !3, u32::from(REGISTER_BASE));
    }

    /// An operating system decides what a device *is* from its class code.
    /// Anything but a VGA-compatible controller and this is not the machine's
    /// display, whatever else it reports.
    #[test]
    fn it_is_a_vga_compatible_display_controller() {
        let d = adapter();
        assert_eq!(d.config_read(8), CLASS_VGA, "class 03, subclass 00");
        assert_eq!(d.config_read(16) & !0xF, LFB_BASE as u32, "the framebuffer");
        assert_eq!(d.config_read(16) & 0x08, 0x08, "prefetchable");
    }

    /// Sizing the window reports how large it is, and does not move it.
    #[test]
    fn sizing_the_bar_reports_the_length_and_leaves_it_where_it_is() {
        let mut d = adapter();
        d.config_write(16, 0xFFFF_FFFF);
        assert_eq!(
            d.config_read(16) & !0xF,
            !(VRAM_BYTES as u32 - 1),
            "the mask says sixteen megabytes"
        );
        d.config_write(16, LFB_BASE as u32);
        assert_eq!(d.config_read(16) & !0xF, LFB_BASE as u32);
    }

    /// Setting a mode publishes what the window has to draw, and nothing is
    /// published until the mode is actually enabled.
    #[test]
    fn enabling_a_mode_publishes_it() {
        let mut d = adapter();
        let share = d.mode_share();
        assert_eq!(share.get(), None, "nothing to scan out yet");

        set(&mut d, DISPI_XRES, 1024);
        set(&mut d, DISPI_YRES, 768);
        set(&mut d, DISPI_BPP, 32);
        assert_eq!(share.get(), None, "geometry alone changes nothing");

        set(&mut d, DISPI_ENABLE, DISPI_ENABLED | DISPI_LFB_ENABLED);
        let m = share.get().expect("a mode is set");
        assert_eq!((m.width, m.height, m.bpp), (1024, 768, 32));
        assert_eq!(m.stride, 1024 * 4, "packed, four bytes a pixel");
        assert_eq!(m.origin, LFB_BASE);

        set(&mut d, DISPI_ENABLE, 0);
        assert_eq!(share.get(), None, "and turning it off goes back to text");
    }

    /// Panning moves the visible origin without disturbing the mode. This is
    /// how software double-buffers without a copy.
    #[test]
    fn panning_moves_the_origin_only() {
        let mut d = adapter();
        let share = d.mode_share();
        set(&mut d, DISPI_XRES, 800);
        set(&mut d, DISPI_YRES, 600);
        set(&mut d, DISPI_BPP, 32);
        set(&mut d, DISPI_ENABLE, DISPI_ENABLED | DISPI_LFB_ENABLED);

        set(&mut d, DISPI_Y_OFFSET, 600);
        let m = share.get().unwrap();
        assert_eq!(m.origin, LFB_BASE + 600 * 800 * 4, "the second buffer");
        assert_eq!((m.width, m.height), (800, 600), "the mode is unchanged");
    }

    /// Asking what the adapter can do must not report what it is doing.
    #[test]
    fn the_capability_bit_reports_the_largest_mode() {
        let mut d = adapter();
        set(&mut d, DISPI_XRES, 640);
        set(&mut d, DISPI_YRES, 480);
        set(&mut d, DISPI_ENABLE, DISPI_GETCAPS);
        assert_eq!(get(&mut d, DISPI_XRES), MAX_XRES);
        assert_eq!(get(&mut d, DISPI_YRES), MAX_YRES);
        assert_eq!(get(&mut d, DISPI_BPP), MAX_BPP);

        set(&mut d, DISPI_ENABLE, 0);
        assert_eq!(get(&mut d, DISPI_XRES), 640, "and the real value after");
    }

    /// A mode that will not fit is refused rather than scanned out of memory
    /// the adapter does not have.
    #[test]
    fn an_impossible_mode_is_refused() {
        let mut d = adapter();
        let share = d.mode_share();
        set(&mut d, DISPI_XRES, 4096);
        set(&mut d, DISPI_YRES, 4096);
        set(&mut d, DISPI_BPP, 32);
        set(&mut d, DISPI_ENABLE, DISPI_ENABLED | DISPI_LFB_ENABLED);
        assert_eq!(share.get(), None, "not enabled");
        assert_eq!(get(&mut d, DISPI_ENABLE) & DISPI_ENABLED, 0, "and it says so");
    }

    /// The adapter reports its memory in the units the interface uses, which
    /// is what software divides to work out which modes will fit.
    #[test]
    fn it_reports_its_video_memory() {
        let mut d = adapter();
        assert_eq!(u64::from(get(&mut d, DISPI_VIDEO_MEMORY_64K)) * 64 * 1024, VRAM_BYTES);
    }
}
