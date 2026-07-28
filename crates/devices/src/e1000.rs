//! An Intel 82574L gigabit controller.
//!
//! A real card, not a paravirtual one. A virtio device is a signed confession
//! that the machine is a VM, and this machine is not supposed to make one.
//! The 82574L in particular because its driver is in the box on Linux *and*
//! on Windows 10 and 11, which is where this is eventually going — the older
//! 82540EM everyone reaches for first was dropped from Windows years ago.
//!
//! # How a frame moves
//!
//! Both directions run through rings of descriptors that live in *guest*
//! memory, not here. Each descriptor names a buffer, also in guest memory.
//! The driver and the card each own part of the ring, delimited by a head and
//! a tail:
//!
//! * To send, the driver fills descriptors and writes the tail register. That
//!   write is the only thing that traps: everything the card then reads —
//!   the descriptors, the buffers — it reads straight out of guest RAM, which
//!   under hardware virtualisation costs nothing at all.
//! * To receive, the driver leaves empty buffers in the ring and advances the
//!   tail. The card fills them from the front and raises an interrupt.
//!
//! That is why this design is fast, and it is the same reason the framebuffer
//! is memory: the expensive thing in a virtual machine is leaving the guest,
//! so the data path is arranged never to.

use crate::pci::PciDevice;
use crate::tap::Tap;
use beemu_mem::{Bus, Mmio};

/// PCI identity: Intel, 82574L, an Ethernet controller.
const VENDOR_INTEL: u32 = 0x8086;
const DEVICE_82574L: u32 = 0x10D3;
const CLASS_ETHERNET: u32 = 0x0200_0000; // class 02, subclass 00, prog-if 00

/// The register window. The real card asks for 128 KB.
pub const BAR_LEN: u64 = 128 * 1024;

// The registers the driver actually touches, by byte offset into the window.
const REG_CTRL: u64 = 0x0000; // device control
const REG_STATUS: u64 = 0x0008; // device status
const REG_EERD: u64 = 0x0014; // EEPROM read
const REG_ICR: u64 = 0x00C0; // interrupt cause, read to clear
const REG_ICS: u64 = 0x00C8; // interrupt cause set
const REG_IMS: u64 = 0x00D0; // interrupt mask set
const REG_IMC: u64 = 0x00D8; // interrupt mask clear
const REG_RCTL: u64 = 0x0100; // receive control
const REG_TCTL: u64 = 0x0400; // transmit control
const REG_RDBAL: u64 = 0x2800; // receive ring, low half of its address
const REG_RDBAH: u64 = 0x2804;
const REG_RDLEN: u64 = 0x2808; // its length in bytes
const REG_RDH: u64 = 0x2810; // head: where the card will write next
const REG_RDT: u64 = 0x2818; // tail: the last buffer the driver has offered
const REG_TDBAL: u64 = 0x3800; // transmit ring, likewise
const REG_TDBAH: u64 = 0x3804;
const REG_TDLEN: u64 = 0x3808;
const REG_TDH: u64 = 0x3810;
const REG_TDT: u64 = 0x3818;
const REG_RAL0: u64 = 0x5400; // the MAC address, low four bytes
const REG_RAH0: u64 = 0x5404; // and high two, with a validity bit

/// Interrupt causes. Only the ones a driver waits on are ever raised.
const ICR_TXDW: u32 = 1 << 0; // a transmit descriptor was written back
const ICR_LSC: u32 = 1 << 2; // the link changed state
const ICR_RXT0: u32 = 1 << 7; // a frame arrived

const CTRL_RST: u32 = 1 << 26;
const RCTL_EN: u32 = 1 << 1;
const TCTL_EN: u32 = 1 << 1;

/// Status bits the driver reads back: full duplex, link up, 1000 Mb/s.
const STATUS_FD: u32 = 1 << 0;
const STATUS_LU: u32 = 1 << 1;
const STATUS_SPEED_1000: u32 = 0b10 << 6;

/// A transmit descriptor's command byte.
const TXD_CMD_EOP: u8 = 1 << 0; // this is the last piece of a frame
const TXD_CMD_RS: u8 = 1 << 3; // report status when it is done
/// And the status byte written back into it.
const TXD_STA_DD: u8 = 1 << 0; // descriptor done

/// A receive descriptor's status byte.
const RXD_STAT_DD: u8 = 1 << 0; // the card has written this one
const RXD_STAT_EOP: u8 = 1 << 1; // and it is the end of the frame

/// The largest frame that will be moved in one piece.
const FRAME_MAX: usize = 16 * 1024;

pub struct E1000 {
    bdf: u32,
    /// Config space, as dwords. Only the fields software may change are
    /// writable; the identity is not.
    config: [u32; 64],
    /// Where the register window is mapped, once the BIOS has assigned it.
    pub bar_addr: u64,

    ctrl: u32,
    icr: u32,
    ims: u32,
    rctl: u32,
    tctl: u32,
    eerd: u32,

    rdba: u64,
    rdlen: u32,
    rdh: u32,
    rdt: u32,
    tdba: u64,
    tdlen: u32,
    tdh: u32,
    tdt: u32,

    /// The address this card answers to.
    mac: [u8; 6],
    /// The host end of the wire. Without one the card still exists and the
    /// driver still binds — it simply never sees a frame, which is a better
    /// failure than not appearing at all.
    tap: Option<Tap>,

    /// Interrupt line, raised through the machine's controller.
    irq: u8,
    pic: Option<std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>>,

    /// Frames sent and received, for diagnostics.
    pub tx_frames: u64,
    pub rx_frames: u64,
}

impl E1000 {
    pub fn new(bdf: u32, mac: [u8; 6], tap: Option<Tap>) -> Self {
        let mut config = [0u32; 64];
        config[0] = VENDOR_INTEL | (DEVICE_82574L << 16);
        // Status: has a capability list. Command: left to the BIOS to set.
        config[1] = 0x0010_0000;
        config[2] = CLASS_ETHERNET | 0x00; // revision 0
        config[3] = 0x0000_0000;
        // BAR0: 32-bit memory, not prefetchable. The size is discovered by
        // writing all ones and reading back, which `config_write` answers.
        config[4] = 0;
        // Subsystem: Intel again, so the pair is coherent.
        config[11] = VENDOR_INTEL | (0x0000 << 16);
        config[15] = 0x0000_0100; // interrupt pin A

        Self {
            bdf,
            config,
            bar_addr: 0,
            ctrl: 0,
            icr: 0,
            ims: 0,
            rctl: 0,
            tctl: 0,
            eerd: 0,
            rdba: 0,
            rdlen: 0,
            rdh: 0,
            rdt: 0,
            tdba: 0,
            tdlen: 0,
            tdh: 0,
            tdt: 0,
            mac,
            tap,
            irq: 11,
            pic: None,
            tx_frames: 0,
            rx_frames: 0,
        }
    }

    pub fn with_irq(
        mut self,
        pic: std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>,
        irq: u8,
    ) -> Self {
        self.pic = Some(pic);
        self.irq = irq;
        self
    }

    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    pub fn has_link(&self) -> bool {
        self.tap.is_some()
    }

    /// Raise `cause`, and the interrupt line with it if the driver is
    /// listening for that cause.
    fn raise(&mut self, cause: u32) {
        self.icr |= cause;
        if self.icr & self.ims != 0 {
            if let Some(p) = &self.pic {
                p.borrow_mut().raise(self.irq);
            }
        }
    }

    /// Everything the driver may have queued for transmission.
    ///
    /// Called when the tail register moves, which is the driver saying "there
    /// is work". Descriptors and buffers are read from guest memory directly.
    fn transmit(&mut self, bus: &mut dyn Bus) {
        if self.tctl & TCTL_EN == 0 || self.tdlen == 0 {
            return;
        }
        let count = self.tdlen / 16; // sixteen bytes per descriptor
        if count == 0 {
            return;
        }

        // A frame may be split across several descriptors; it ends at the one
        // marked end-of-packet.
        let mut frame: Vec<u8> = Vec::with_capacity(1518);
        let mut guard = 0u32;
        while self.tdh != self.tdt && guard < count * 2 {
            guard += 1;
            let at = self.tdba + (self.tdh as u64) * 16;
            let addr = read64(bus, at);
            let len = bus.read16(at + 8) as usize;
            let cmd = bus.read8(at + 11);

            if len > 0 && frame.len() + len <= FRAME_MAX {
                let start = frame.len();
                frame.resize(start + len, 0);
                bus.read_bytes(addr, &mut frame[start..]);
            }

            if cmd & TXD_CMD_EOP != 0 {
                if let Some(tap) = &self.tap {
                    let _ = tap.send(&frame);
                }
                self.tx_frames += 1;
                frame.clear();
            }

            // Report completion where asked: status byte at offset 12.
            if cmd & TXD_CMD_RS != 0 {
                bus.write8(at + 12, TXD_STA_DD);
            }
            self.tdh = (self.tdh + 1) % count;
        }
        self.raise(ICR_TXDW);
    }

    /// Offer one frame to the driver. Returns false if there is nowhere to
    /// put it, in which case it is dropped — which is what a real card does
    /// when the ring is full, and why the driver keeps it stocked.
    pub fn receive(&mut self, bus: &mut dyn Bus, frame: &[u8]) -> bool {
        if self.rctl & RCTL_EN == 0 || self.rdlen == 0 {
            return false;
        }
        let count = self.rdlen / 16;
        if count == 0 {
            return false;
        }
        // The tail is one past the last buffer the driver has offered, so the
        // ring holds nothing to fill exactly when the head has caught it.
        if self.rdh == self.rdt {
            return false;
        }
        let next = (self.rdh + 1) % count;

        let at = self.rdba + (self.rdh as u64) * 16;
        let addr = read64(bus, at);
        bus.write_bytes(addr, frame);
        bus.write16(at + 8, frame.len() as u16); // length
        bus.write8(at + 12, RXD_STAT_DD | RXD_STAT_EOP); // status
        self.rdh = next;
        self.rx_frames += 1;
        self.raise(ICR_RXT0);
        true
    }

    /// Take a frame from the wire, if one is waiting.
    pub fn poll_link(&mut self, bus: &mut dyn Bus) {
        let mut buf = [0u8; FRAME_MAX];
        for _ in 0..32 {
            let Some(tap) = &self.tap else { return };
            match tap.recv(&mut buf) {
                Ok(Some(n)) if n > 0 => {
                    if !self.receive(bus, &buf[..n]) {
                        return; // no room; the rest waits on the interface
                    }
                }
                _ => return,
            }
        }
    }

    /// The EEPROM the driver reads the MAC out of before it trusts RAL/RAH.
    ///
    /// Word 0 to 2 hold the address, in little-endian pairs. Everything else
    /// reads as zero, which is what an unprogrammed word looks like.
    fn eeprom_word(&self, addr: u32) -> u16 {
        match addr {
            0 => u16::from_le_bytes([self.mac[0], self.mac[1]]),
            1 => u16::from_le_bytes([self.mac[2], self.mac[3]]),
            2 => u16::from_le_bytes([self.mac[4], self.mac[5]]),
            _ => 0,
        }
    }

    fn reset(&mut self) {
        self.icr = 0;
        self.ims = 0;
        self.rctl = 0;
        self.tctl = 0;
        self.rdh = 0;
        self.rdt = 0;
        self.tdh = 0;
        self.tdt = 0;
    }
}

/// A descriptor's buffer address: two dwords, low first.
fn read64(bus: &dyn Bus, at: u64) -> u64 {
    bus.read32(at) as u64 | ((bus.read32(at + 4) as u64) << 32)
}

impl PciDevice for E1000 {
    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset >> 2) as usize;
        if i == 4 {
            // BAR0, with the low bits describing what kind of window it is.
            return self.bar_addr as u32;
        }
        self.config.get(i).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let i = (offset >> 2) as usize;
        match i {
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0xFFFF),
            4 => {
                // Sizing: all ones asks how large the window is, and the
                // answer is the size mask with the low bits describing it.
                if val == 0xFFFF_FFFF {
                    self.bar_addr = !(BAR_LEN - 1) & 0xFFFF_FFF0;
                } else {
                    self.bar_addr = (val & !(BAR_LEN as u32 - 1)) as u64;
                }
            }
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "Intel 82574L"
    }
}

/// The register window. Reads and writes here are the only part of the data
/// path that leaves the guest.
impl Mmio for E1000 {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        (match offset {
            REG_CTRL => self.ctrl,
            // The link is up exactly when there is something on the other end.
            REG_STATUS => {
                let mut s = STATUS_FD | STATUS_SPEED_1000;
                if self.tap.is_some() {
                    s |= STATUS_LU;
                }
                s
            }
            REG_EERD => self.eerd,
            REG_ICR => self.icr, // the clearing happens in the write path
            REG_IMS => self.ims,
            REG_RCTL => self.rctl,
            REG_TCTL => self.tctl,
            REG_RDLEN => self.rdlen,
            REG_RDH => self.rdh,
            REG_RDT => self.rdt,
            REG_TDLEN => self.tdlen,
            REG_TDH => self.tdh,
            REG_TDT => self.tdt,
            REG_RAL0 => u32::from_le_bytes([self.mac[0], self.mac[1], self.mac[2], self.mac[3]]),
            // The high half carries a bit saying the address is valid.
            REG_RAH0 => u32::from(u16::from_le_bytes([self.mac[4], self.mac[5]])) | (1 << 31),
            _ => 0,
        }) as u64
    }

    fn mmio_write(&mut self, offset: u64, _len: u8, val: u64) {
        let v = val as u32;
        match offset {
            REG_CTRL => {
                self.ctrl = v & !CTRL_RST;
                if v & CTRL_RST != 0 {
                    self.reset();
                }
            }
            REG_EERD => {
                // Bit 0 asks for a read; the answer appears in the top half
                // with bit 1 set to say it is ready.
                if v & 1 != 0 {
                    let word = self.eeprom_word((v >> 2) & 0x3FFF);
                    self.eerd = (v & 0xFFFF) | 0x02 | ((word as u32) << 16);
                } else {
                    self.eerd = v;
                }
            }
            REG_ICS => self.raise(v),
            REG_IMS => {
                self.ims |= v;
                // Unmasking a cause that is already pending delivers it.
                if self.icr & self.ims != 0 {
                    if let Some(p) = &self.pic {
                        p.borrow_mut().raise(self.irq);
                    }
                }
            }
            REG_IMC => self.ims &= !v,
            REG_ICR => self.icr &= !v,
            REG_RCTL => {
                self.rctl = v;
                // Enabling reception means the link is worth announcing.
                if v & RCTL_EN != 0 {
                    self.raise(ICR_LSC);
                }
            }
            REG_TCTL => self.tctl = v,
            REG_RDBAL => self.rdba = (self.rdba & 0xFFFF_FFFF_0000_0000) | v as u64,
            REG_RDBAH => self.rdba = (self.rdba & 0xFFFF_FFFF) | ((v as u64) << 32),
            REG_RDLEN => self.rdlen = v,
            REG_RDH => self.rdh = v,
            REG_RDT => self.rdt = v,
            REG_TDBAL => self.tdba = (self.tdba & 0xFFFF_FFFF_0000_0000) | v as u64,
            REG_TDBAH => self.tdba = (self.tdba & 0xFFFF_FFFF) | ((v as u64) << 32),
            REG_TDLEN => self.tdlen = v,
            REG_TDH => self.tdh = v,
            REG_TDT => self.tdt = v, // the send itself needs the bus; see `kick`
            REG_RAL0 => {
                let b = v.to_le_bytes();
                self.mac[..4].copy_from_slice(&b);
            }
            REG_RAH0 => {
                let b = (v as u16).to_le_bytes();
                self.mac[4..].copy_from_slice(&b);
            }
            _ => {}
        }
    }
}

impl E1000 {
    /// Do the work a tail-register write asked for.
    ///
    /// The MMIO path has no bus to read descriptors through — it answers a
    /// register access and nothing more — so the machine calls this after one,
    /// which is where transmission and reception actually happen.
    pub fn kick(&mut self, bus: &mut dyn Bus) {
        self.transmit(bus);
        self.poll_link(bus);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::PhysBus;

    fn card() -> E1000 {
        E1000::new(0, [0x52, 0x54, 0x00, 0x12, 0x34, 0x56], None)
    }

    /// The identity a driver matches on. Getting this wrong means no driver
    /// binds and the interface never appears.
    #[test]
    fn it_identifies_as_an_intel_82574l() {
        let c = card();
        assert_eq!(c.config_read(0) & 0xFFFF, VENDOR_INTEL);
        assert_eq!(c.config_read(0) >> 16, DEVICE_82574L);
        assert_eq!(c.config_read(8) >> 8, 0x0200_00, "an Ethernet controller");
    }

    /// The window is sized by writing all ones and reading back a mask.
    #[test]
    fn the_register_window_reports_its_size() {
        let mut c = card();
        c.config_write(0x10, 0xFFFF_FFFF);
        let mask = c.config_read(0x10);
        assert_eq!((!mask).wrapping_add(1) as u64, BAR_LEN);
    }

    /// The driver reads the address out of the EEPROM before it trusts any
    /// register, so the two must agree.
    #[test]
    fn the_eeprom_holds_the_same_address_as_the_registers() {
        let mut c = card();
        for (word, expect) in [(0u32, [0x52, 0x54]), (1, [0x00, 0x12]), (2, [0x34, 0x56])] {
            c.mmio_write(REG_EERD, 4, ((word << 2) | 1) as u64);
            let r = c.mmio_read(REG_EERD, 4) as u32;
            assert_eq!(r & 0x02, 0x02, "the read completed");
            assert_eq!((r >> 16) as u16, u16::from_le_bytes(expect));
        }
        let ral = c.mmio_read(REG_RAL0, 4) as u32;
        assert_eq!(ral.to_le_bytes(), [0x52, 0x54, 0x00, 0x12]);
        assert_eq!(c.mmio_read(REG_RAH0, 4) as u32 >> 31, 1, "address is valid");
    }

    /// A frame the driver queues is gathered out of guest memory and handed
    /// on. With no interface attached there is nowhere to hand it, but the
    /// descriptor must still be completed or the driver waits for ever.
    #[test]
    fn a_queued_frame_is_collected_and_completed() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = card();
        c.mmio_write(REG_TCTL, 4, TCTL_EN as u64);
        c.mmio_write(REG_TDBAL, 4, 0x1000);
        c.mmio_write(REG_TDLEN, 4, 16 * 8);

        // One descriptor: a buffer at 0x8000, fourteen bytes, end of packet,
        // report when done.
        bus.write32(0x1000, 0x8000);
        bus.write32(0x1004, 0);
        bus.write16(0x1008, 14);
        bus.write8(0x100B, TXD_CMD_EOP | TXD_CMD_RS);
        bus.write_bytes(0x8000, &[0xAA; 14]);

        c.mmio_write(REG_TDT, 4, 1);
        c.kick(&mut bus);

        assert_eq!(c.tx_frames, 1, "the frame was taken");
        assert_eq!(c.mmio_read(REG_TDH, 4), 1, "the head followed the tail");
        assert_eq!(bus.read8(0x100C) & TXD_STA_DD, TXD_STA_DD, "reported done");
    }

    /// An arriving frame is written into a buffer the driver left, and the
    /// driver is told about it.
    #[test]
    fn an_arriving_frame_lands_in_the_drivers_buffer() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = card();
        c.mmio_write(REG_RCTL, 4, RCTL_EN as u64);
        c.mmio_write(REG_RDBAL, 4, 0x2000);
        c.mmio_write(REG_RDLEN, 4, 16 * 8);
        c.mmio_write(REG_RDT, 4, 4); // four buffers offered
        bus.write32(0x2000, 0x9000); // the first one is at 0x9000
        bus.write32(0x2004, 0);
        c.mmio_write(REG_IMS, 4, ICR_RXT0 as u64);

        let frame = [0x11u8; 60];
        assert!(c.receive(&mut bus, &frame), "there was room for it");

        let mut got = [0u8; 60];
        bus.read_bytes(0x9000, &mut got);
        assert_eq!(got, frame, "the bytes arrived");
        assert_eq!(bus.read16(0x2008), 60, "with their length");
        assert_eq!(bus.read8(0x200C) & RXD_STAT_DD, RXD_STAT_DD, "marked done");
        assert_eq!(c.mmio_read(REG_ICR, 4) as u32 & ICR_RXT0, ICR_RXT0);
    }

    /// A full ring drops rather than overwriting a buffer the driver has not
    /// read yet — which is what the hardware does, and why the driver keeps
    /// the ring stocked.
    #[test]
    fn a_full_ring_drops_instead_of_overwriting() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = card();
        c.mmio_write(REG_RCTL, 4, RCTL_EN as u64);
        c.mmio_write(REG_RDBAL, 4, 0x2000);
        c.mmio_write(REG_RDLEN, 4, 16 * 2); // room for two
        c.mmio_write(REG_RDT, 4, 1); // but only one offered
        bus.write32(0x2000, 0x9000);

        assert!(c.receive(&mut bus, &[0u8; 60]), "the offered buffer is used");
        assert!(!c.receive(&mut bus, &[0u8; 60]), "and then there is no room");
    }

    /// The link is up when there is a wire, and down when there is not — a
    /// driver that sees a link with nothing behind it waits for traffic that
    /// can never arrive.
    #[test]
    fn the_link_follows_whether_an_interface_is_attached() {
        let c = card();
        assert_eq!(c.mmio_read(REG_STATUS, 4) as u32 & STATUS_LU, 0);
        assert!(!c.has_link());
    }
}
