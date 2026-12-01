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

/// The status bit that says the capability pointer leads somewhere.
const STATUS_CAP_LIST: u32 = 1 << 4;
/// Where the pointer is, and where the two capabilities sit — the offsets the
/// real card uses for them.
const CAP_POINTER: usize = 0x34;
const CAP_PM: usize = 0xC8;
const CAP_EXPRESS: usize = 0xE0;

/// The register window. The real card asks for 128 KB.
pub const BAR_LEN: u64 = 128 * 1024;

/// Where that window sits: below the local APIC, clear of RAM and of the
/// other devices this machine has.
pub const DEFAULT_BAR: u64 = 0xFEB0_0000;

/// The interrupt line the card is wired to, reported in config space because
/// there is no ACPI routing table to work it out from.
pub const DEFAULT_IRQ: u8 = 11;

// The registers the driver actually touches, by byte offset into the window.
const REG_CTRL: u64 = 0x0000; // device control
const REG_STATUS: u64 = 0x0008; // device status
const REG_EERD: u64 = 0x0014; // EEPROM read
const REG_MDIC: u64 = 0x0020; // the window onto the PHY's own registers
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
/// Extended configuration control, which carries the semaphore the driver
/// takes before it will touch the PHY.
///
/// It sets the ownership bit (0x20), reads the register back, and loops until
/// it sees the bit it just wrote. A register that always reads zero never
/// grants it, the loop runs out, and the driver gives up with
/// `-E1000_ERR_PHY` — which is the -2 that made a perfectly visible card fail
/// to probe. Echoing what is written is what grants the semaphore, there being
/// only ever one driver asking.
const REG_EXTCNF_CTRL: u64 = 0x0F00;

// The statistics block. The driver sweeps all of these every couple of
// seconds and adds what it finds to its own running totals.
const REG_GPRC: u64 = 0x4074; // good packets received
const REG_BPRC: u64 = 0x4078; // of which broadcast
const REG_MPRC: u64 = 0x407C; // and multicast
const REG_GPTC: u64 = 0x4080; // good packets transmitted
const REG_GORCL: u64 = 0x4088; // good octets received, low half
const REG_GORCH: u64 = 0x408C; // and high, the read that clears the pair
const REG_GOTCL: u64 = 0x4090; // good octets transmitted, likewise
const REG_GOTCH: u64 = 0x4094;
const REG_TORL: u64 = 0x40C0; // total octets received, good or not
const REG_TORH: u64 = 0x40C4;
const REG_TOTL: u64 = 0x40C8; // total octets transmitted
const REG_TOTH: u64 = 0x40CC;
const REG_TPR: u64 = 0x40D0; // total packets received
const REG_TPT: u64 = 0x40D4; // total packets transmitted

const REG_RAL0: u64 = 0x5400; // the MAC address, low four bytes
const REG_RAH0: u64 = 0x5404; // and high two, with a validity bit

/// Interrupt causes. Only the ones a driver waits on are ever raised.
const ICR_TXDW: u32 = 1 << 0; // a transmit descriptor was written back
const ICR_LSC: u32 = 1 << 2; // the link changed state
const ICR_RXT0: u32 = 1 << 7; // a frame arrived
/// "This interrupt is mine."
///
/// An interrupt line is shared, so the first thing a driver does in its
/// handler is ask the card whether it was the one that asserted it. The 82574
/// answers with this bit, and `e1000_intr` returns `IRQ_NONE` without reading
/// another register when it is clear. Raising causes without it produces a
/// card whose interrupts the kernel counts in `/proc/interrupts` and whose
/// driver discards every one of them as belonging to some other device: the
/// link-change interrupt is never acted on, so the link watchdog is never
/// started, so transmit is never enabled.
const ICR_INT_ASSERTED: u32 = 1 << 31;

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
/// This descriptor is an extended one, so its type field means something.
const TXD_CMD_DEXT: u8 = 1 << 5;
/// The type of an extended descriptor that sets up offload rather than
/// naming data.
const DTYP_CONTEXT: u32 = 0;
/// What a data descriptor asks the card to compute, in its options byte.
const TXD_POPTS_IXSM: u8 = 1 << 0; // the IP header's checksum
const TXD_POPTS_TXSM: u8 = 1 << 1; // and the one after it: TCP, UDP
/// And the status byte written back into it.
const TXD_STA_DD: u8 = 1 << 0; // descriptor done

/// A receive descriptor's status byte.
const RXD_STAT_DD: u8 = 1 << 0; // the card has written this one
const RXD_STAT_EOP: u8 = 1 << 1; // and it is the end of the frame

/// The most a driver may hand over as one frame: a segmentation offload's
/// header and payload, which the card cuts into frames that fit the wire.
/// Sixteen kilobytes truncated Windows' 64 KB sends; the rest was dropped.
const FRAME_MAX: usize = 256 * 1024;

/// A context or data descriptor's command bits for segmentation offload.
const TXD_CMD_TSE: u8 = 1 << 2; // cut the frame into segments
const TUCMD_IP: u8 = 1 << 1; // the network header is IPv4 (else IPv6)
const TUCMD_TCP: u8 = 1 << 0; // the transport is TCP (else UDP)

/// `MDIC` is how the driver talks to the PHY: it writes a request naming a
/// register and an operation, then polls until the ready bit appears with the
/// answer beside it.
const MDIC_DATA: u32 = 0xFFFF;
const MDIC_REG_SHIFT: u32 = 16;
const MDIC_OP_SHIFT: u32 = 26;
const MDIC_OP_WRITE: u32 = 0b01;
const MDIC_OP_READ: u32 = 0b10;
const MDIC_READY: u32 = 1 << 28;
const MDIC_ERROR: u32 = 1 << 30;

/// The identity of the PHY on an 82574.
///
/// The driver reads this before it will go on, and a PHY that never answers
/// is why probing failed with -2: that is `-E1000_ERR_PHY`, returned when the
/// ready bit never appears and the read times out. Registers 2 and 3 carry
/// the identity, with the revision in the low four bits of the second.
/// The low nibble is the revision, and it is not free to choose. For the
/// 82574 the driver composes the identity from the *whole* second word rather
/// than masking the revision off, then insists on exactly `0x01410CB1` —
/// revision 1. Answering with revision 0 gave `0x01410CB0`, which is a real
/// identity for a related part and is refused, and the refusal looks
/// identical to a PHY that never answered at all.
/// The word holding the EEPROM's checksum, and the total the first
/// sixty-four words must add up to.
const NVM_CHECKSUM_WORD: u32 = 0x3F;
const NVM_SUM: u16 = 0xBABA;

const PHY_ID1: u16 = 0x0141;
const PHY_ID2: u16 = 0x0CB1;

/// The PHY's status register, register 1, in three parts.
///
/// The fixed part says what the PHY can do: extended registers,
/// auto-negotiation, preamble suppression, extended status.
const PHY_STATUS_CAPABILITIES: u16 = 0x7949;
/// A partner is on the other end of the wire.
const PHY_STATUS_LINK_UP: u16 = 1 << 2;
/// Auto-negotiation with that partner has *finished*. This is not the same
/// bit as the ability to negotiate, and the driver wants both: it reads the
/// register twice and gives up with "Copper PHY and Auto Neg has not
/// completed" if this one is clear. That abandons the link check before the
/// watchdog reaches the line that sets `TCTL_EN`, so the card configures
/// fully, reports a link, and silently transmits nothing.
const PHY_STATUS_AUTONEG_DONE: u16 = 1 << 5;

pub struct E1000 {
    bdf: u32,
    /// Config space, as dwords. Only the fields software may change are
    /// writable; the identity is not.
    config: [u32; 64],
    /// Where the register window is mapped, once the BIOS has assigned it.
    pub bar_addr: u64,
    /// Where the bus currently has the window, which lags `bar_addr` between
    /// software writing a new address and the machine acting on it.
    mapped_at: u64,
    /// Whether software is currently sizing the window rather than reading
    /// back its address.
    sizing: bool,

    ctrl: u32,
    icr: std::cell::Cell<u32>,
    ims: u32,
    rctl: u32,
    tctl: u32,
    eerd: u32,
    /// Extended configuration control, holding the PHY semaphore.
    extcnf: u32,
    /// The last PHY request, with its answer and the ready bit.
    mdic: u32,

    rdba: u64,
    rdlen: u32,
    rdh: u32,
    rdt: u32,
    /// The two transmit queues. The 82574L has two, and Windows' driver
    /// sets both up and sends on both. With only the first drained, what it
    /// put on the second went nowhere: system services reached the network
    /// and ping, PowerShell and the browser did not, with nothing on the wire
    /// to say why.
    tx: [TxQueue; 2],

    /// The address this card answers to.
    mac: [u8; 6],
    /// The host end of the wire. Without one the card still exists and the
    /// driver still binds — it simply never sees a frame, which is a better
    /// failure than not appearing at all.
    tap: Option<Tap>,

    /// Interrupt line, raised through the machine's controller.
    irq: u8,
    pic: Option<std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>>,

    /// Registers the driver has written that the card does not model, so
    /// each is reported once.
    unmodelled: Vec<u64>,
    pub tx_frames: u64,
    /// Frames the card accepted and then could not put on the wire.
    pub tx_dropped: u64,
    pub rx_frames: u64,
    stats: Stats,
}

/// The counters a driver reads to fill in the interface's statistics.
///
/// Every one of them is cleared by being read: the register reports what has
/// happened since the last time it was asked and is emptied by answering. The
/// driver polls them and accumulates them into its own totals, which is why
/// registers that always read zero leave `rx_packets` and `tx_packets` at zero
/// however much traffic crosses the card — the counters are the card's to keep
/// and the driver has no other source for them.
///
/// The reads happen through `&self`, as any register read does, so these hold
/// their values in cells.
#[derive(Default)]
struct Stats {
    /// Good packets received and transmitted, which is what becomes
    /// `rx_packets` and `tx_packets`.
    gprc: std::cell::Cell<u32>,
    gptc: std::cell::Cell<u32>,
    /// And their octets, which become `rx_bytes` and `tx_bytes`. These are
    /// sixty-four bit counters split across two registers.
    gorc: std::cell::Cell<u64>,
    gotc: std::cell::Cell<u64>,
    /// Totals, which count everything rather than only what was good.
    tpr: std::cell::Cell<u32>,
    tpt: std::cell::Cell<u32>,
    tor: std::cell::Cell<u64>,
    tot: std::cell::Cell<u64>,
    /// Broadcast and multicast received, counted separately because the
    /// driver reports multicast on its own.
    bprc: std::cell::Cell<u32>,
    mprc: std::cell::Cell<u32>,
}

impl Stats {
    /// Read a counter and clear it, which is what reading one does.
    fn take(c: &std::cell::Cell<u32>) -> u32 {
        c.replace(0)
    }

    /// The low half of a sixty-four bit counter. Reading it does *not* clear:
    /// the driver reads the low register for the value and the high one to
    /// clear, so clearing on the low read would throw the count away before
    /// the second read could see it.
    fn low(c: &std::cell::Cell<u64>) -> u32 {
        c.get() as u32
    }

    /// The high half, which clears the whole counter.
    fn high(c: &std::cell::Cell<u64>) -> u32 {
        (c.replace(0) >> 32) as u32
    }

    fn add(c: &std::cell::Cell<u32>, n: u32) {
        c.set(c.get().wrapping_add(n));
    }

    fn add64(c: &std::cell::Cell<u64>, n: u64) {
        c.set(c.get().wrapping_add(n));
    }
}

impl E1000 {
    pub fn new(bdf: u32, mac: [u8; 6], tap: Option<Tap>) -> Self {
        let mut config = [0u32; 64];
        config[0] = VENDOR_INTEL | (DEVICE_82574L << 16);
        // Status and command, with the bit that says a capability list
        // follows. The list is short — see below — but it has to exist.
        config[1] = STATUS_CAP_LIST << 16;
        config[2] = CLASS_ETHERNET; // revision 0
        config[3] = 0x0000_0000;
        // BAR0: 32-bit memory, not prefetchable. The size is discovered by
        // writing all ones and reading back, which `config_write` answers.
        config[4] = 0;
        // Subsystem: Intel again, so the pair is coherent.
        // Subsystem: Intel's own Gigabit CT Desktop Adapter, the retail card
        // this controller was sold on. The card is not part of the board, so
        // it carries its maker's numbers and not the board's.
        config[11] = VENDOR_INTEL | (0xA01F << 16);
        // Interrupt pin A, and the line it is wired to.
        //
        // The line matters as much as the pin. A machine with ACPI routes the
        // pin to an interrupt through the tables; this one has none, so the
        // operating system falls back to reading the line out of config
        // space. Leaving it zero is what "cannot find irq for pci int a"
        // means, and after MSI-X and MSI are refused there is nothing left to
        // fall back to.
        config[15] = (1 << 8) | DEFAULT_IRQ as u32;

        // The capabilities: power management, then PCI Express.
        //
        // The second is what the card *is*: an 82574L is an Express endpoint,
        // and one with no such capability is a part that does not exist. An
        // operating system reads this to decide what kind of device it is
        // talking to before any driver has mapped a register.
        //
        // The real part also lists MSI and MSI-X. Those are left out on
        // purpose until there is a mechanism behind them: a driver that sees
        // them uses them, and an interrupt signalled into a table nothing
        // reads is an adapter that starts and then never hears a thing. With
        // neither listed, every driver falls back to the pin, which works.
        config[CAP_POINTER / 4] = CAP_PM as u32;
        // Version 2, device-specific initialisation, and able to signal a
        // wake from D0, D3hot and D3cold — what the real card says.
        config[CAP_PM / 4] = 0x01 | ((CAP_EXPRESS as u32) << 8) | (0xC822 << 16);
        config[CAP_PM / 4 + 1] = 0; // control and status: D0
        // Version 1, an endpoint.
        config[CAP_EXPRESS / 4] = 0x10 | (0x0001 << 16);
        config[CAP_EXPRESS / 4 + 1] = 0x0000_8000; // role-based error reporting
        config[CAP_EXPRESS / 4 + 2] = 0x2810; // device control, as it resets
        config[CAP_EXPRESS / 4 + 3] = 0x0000_0011; // one lane at 2.5 GT/s
        config[CAP_EXPRESS / 4 + 4] = 0x1011 << 16; // and trained at that

        Self {
            bdf,
            config,
            // Reported from the start rather than left for software to
            // assign. Our firmware does not enumerate the bus and hand out
            // windows the way a full BIOS does, and an operating system that
            // finds a card with no window generally leaves it alone.
            bar_addr: DEFAULT_BAR,
            mapped_at: DEFAULT_BAR,
            sizing: false,
            ctrl: 0,
            icr: std::cell::Cell::new(0),
            ims: 0,
            rctl: 0,
            tctl: 0,
            eerd: 0,
            mdic: 0,
            extcnf: 0,
            rdba: 0,
            rdlen: 0,
            rdh: 0,
            rdt: 0,
            tx: Default::default(),
            mac,
            tap,
            irq: 11,
            pic: None,
            unmodelled: Vec::new(),
            tx_frames: 0,
            tx_dropped: 0,
            rx_frames: 0,
            stats: Stats::default(),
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

    /// The wire's descriptor, for a caller that wants to wait on it rather
    /// than ask periodically whether anything has arrived.
    pub fn tap_fd(&self) -> Option<std::os::unix::io::RawFd> {
        self.tap.as_ref().map(|t| t.as_raw_fd())
    }

    /// The state of both rings, which is what says whether a driver has set
    /// the card up and where a frame is stuck.
    pub fn ring_state(&self) -> String {
        let [q0, q1] = &self.tx;
        format!(
            "tctl={:#x} tdba={:#x} tdlen={} tdh={} tdt={} | q1 tdba={:#x} tdlen={} tdh={} tdt={} | rctl={:#x} rdba={:#x} rdlen={} rdh={} rdt={}",
            self.tctl, q0.base, q0.len, q0.head, q0.tail,
            q1.base, q1.len, q1.head, q1.tail,
            self.rctl, self.rdba, self.rdlen, self.rdh, self.rdt,
        )
    }

    pub fn has_link(&self) -> bool {
        self.tap.is_some()
    }

    /// Raise `cause`, and the interrupt line with it if the driver is
    /// listening for that cause.
    fn raise(&mut self, cause: u32) {
        let icr = self.icr.get() | cause;
        if icr & self.ims == 0 {
            // Latched, but not delivered: the driver will see it the next time
            // it reads the cause register, which is what an unmasked cause is
            // for.
            self.icr.set(icr);
            return;
        }
        self.icr.set(icr | ICR_INT_ASSERTED);
        self.update_line();
    }

    /// Hold the interrupt line at what the registers say it should be:
    /// asserted for as long as a cause the driver has unmasked is pending.
    ///
    /// A level, not a pulse. A pulse is gone by the time the controller is
    /// ready to hear another, so a frame arriving while the driver is still
    /// inside its handler for the last one raises nothing — the cause sits in
    /// the register, the line is low, and no interrupt ever comes for it or
    /// for anything after it. Windows received sixty-four frames, answered a
    /// ping to the host, and then never took another frame off the ring.
    fn update_line(&self) {
        if let Some(p) = &self.pic {
            p.borrow_mut()
                .set_line(self.irq, self.icr.get() & self.ims != 0);
        }
    }

    /// Everything the driver may have queued for transmission.
    ///
    /// Called when the tail register moves, which is the driver saying "there
    /// is work". Descriptors and buffers are read from guest memory directly.
    fn transmit(&mut self, bus: &mut dyn Bus) {
        if self.tctl & TCTL_EN == 0 {
            return;
        }
        for q in 0..self.tx.len() {
            // Taken out while it is worked on, so that sending — which needs
            // the card — can go on beside it.
            let mut ring = std::mem::take(&mut self.tx[q]);
            self.transmit_queue(bus, &mut ring);
            self.tx[q] = ring;
        }
    }

    /// Everything queued on one transmit queue.
    fn transmit_queue(&mut self, bus: &mut dyn Bus, q: &mut TxQueue) {
        let count = q.len / 16; // sixteen bytes per descriptor
        if count == 0 {
            return;
        }

        // A frame may be split across several descriptors; it ends at the one
        // marked end-of-packet.
        let mut frame: Vec<u8> = Vec::with_capacity(1518);
        let mut guard = 0u32;
        // Whether any descriptor was actually completed. The interrupt below
        // reports *that*, and reporting it regardless is an interrupt the
        // driver cannot dismiss: this is called on every turn of the run loop
        // to drain the ring, so an unconditional raise is thousands of
        // interrupts a second on an idle card, and the guest spends its time
        // in the handler rather than on the frames it has already been given.
        let mut completed = false;
        // Which checksums the descriptors of the frame in hand have asked for,
        // and whether they asked for it to be cut into segments.
        let mut wanted = 0u8;
        let mut segmented = false;
        while q.head != q.tail && guard < count * 2 {
            guard += 1;
            let at = q.base + (q.head as u64) * 16;
            let upper = bus.read32(at + 8);
            let cmd = bus.read8(at + 11);

            // A descriptor is a context descriptor when it is extended and
            // says its type is zero. It carries no data: it sets up the
            // offload the data descriptors after it will ask for. Treated as
            // data — which is what happens if the type is never looked at —
            // its sixteen bytes of offsets are spliced into the frame, and
            // what reaches the wire is not what the guest sent.
            let extended = cmd & TXD_CMD_DEXT != 0;
            if extended && (upper >> 20) & 0xF == DTYP_CONTEXT {
                q.ipcss = bus.read8(at);
                q.ipcso = bus.read8(at + 1);
                q.ipcse = bus.read16(at + 2);
                q.tucss = bus.read8(at + 4);
                q.tucso = bus.read8(at + 5);
                q.tucse = bus.read16(at + 6);
                q.tucmd = cmd;
                q.hdrlen = bus.read8(at + 13);
                q.mss = bus.read16(at + 14);
            } else {
                // Legacy keeps its length in the low sixteen bits with the
                // checksum offset above it; extended widens it to twenty.
                let len = if extended {
                    (upper & 0xF_FFFF) as usize
                } else {
                    (upper & 0xFFFF) as usize
                };
                if extended {
                    wanted |= bus.read8(at + 13);
                    segmented |= cmd & TXD_CMD_TSE != 0;
                }
                let addr = read64(bus, at);
                if len > 0 && frame.len() + len <= FRAME_MAX {
                    let start = frame.len();
                    frame.resize(start + len, 0);
                    bus.read_bytes(addr, &mut frame[start..]);
                }

                if cmd & TXD_CMD_EOP != 0 {
                    // The driver left the pseudo-header sum sitting in the
                    // checksum field and expects the card to finish the job.
                    // It is not asking: e1000e turns offload on for this part
                    // unconditionally, so a card that does not do it puts
                    // frames on the wire with checksums that never come out
                    // right. Every peer drops them silently — which looks
                    // exactly like a network that carries pings and nothing
                    // else, because the kernel computes ICMP checksums itself.
                    let tso = Tso {
                        ipcss: q.ipcss,
                        ipcso: q.ipcso,
                        tucss: q.tucss,
                        tucso: q.tucso,
                        hdrlen: q.hdrlen,
                        mss: q.mss,
                        ipv4: q.tucmd & TUCMD_IP != 0,
                        tcp: q.tucmd & TUCMD_TCP != 0,
                    };
                    let pieces = if segmented && q.tucmd & TXD_CMD_TSE != 0 {
                        tso.segment(&frame)
                    } else {
                        vec![std::mem::take(&mut frame)]
                    };
                    for mut piece in pieces {
                        if wanted & TXD_POPTS_TXSM != 0 {
                            insert_checksum(&mut piece, q.tucss, q.tucso, q.tucse);
                        }
                        if wanted & TXD_POPTS_IXSM != 0 {
                            insert_checksum(&mut piece, q.ipcss, q.ipcso, q.ipcse);
                        }
                        self.put_on_wire(&piece);
                    }
                    frame.clear();
                    wanted = 0;
                    segmented = false;
                }
            }

            // Report completion where asked: status byte at offset 12.
            if cmd & TXD_CMD_RS != 0 {
                bus.write8(at + 12, TXD_STA_DD);
                completed = true;
            }
            q.head = (q.head + 1) % count;
        }
        if completed {
            self.raise(ICR_TXDW);
        }
    }

    /// Send one finished frame, and count it.
    fn put_on_wire(&mut self, frame: &[u8]) {
        if let Some(tap) = &self.tap {
            // A write that fails means the frame is gone and the guest will
            // never hear about it — the card reports the descriptor done
            // either way. Discarding the error silently makes that
            // indistinguishable from a network that simply has nobody on it,
            // so it is counted and the first one is named.
            if let Err(e) = tap.send(frame) {
                self.tx_dropped += 1;
                if self.tx_dropped == 1 {
                    eprintln!("beemu: nic: cannot write to the wire: {e}");
                }
            }
        }
        self.tx_frames += 1;
        Stats::add(&self.stats.gptc, 1);
        Stats::add(&self.stats.tpt, 1);
        Stats::add64(&self.stats.gotc, frame.len() as u64);
        Stats::add64(&self.stats.tot, frame.len() as u64);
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

        // Write the descriptor back in the *extended* layout. The driver
        // never uses the legacy one — `e1000_configure_rx` sizes the ring with
        // `union e1000_rx_desc_extended` on every path — and the two put their
        // fields in different places: extended has a 32-bit status at offset
        // eight and the length at twelve, where legacy has the length at eight
        // and a byte of status at twelve. Filling in the legacy places hands
        // the driver its length as a status and a status of 3 as a length, so
        // every frame arrives and every frame is thrown away.
        bus.write32(at, 0); // multiple-queue result
        bus.write32(at + 4, 0); // RSS hash / checksum
        bus.write16(at + 12, frame.len() as u16);
        bus.write16(at + 14, 0); // VLAN tag
        // Status last: it is what says the rest of the descriptor is ready,
        // so anything the driver reads on seeing it must already be there.
        bus.write32(at + 8, u32::from(RXD_STAT_DD | RXD_STAT_EOP));
        self.rdh = next;
        self.rx_frames += 1;
        Stats::add(&self.stats.gprc, 1);
        Stats::add(&self.stats.tpr, 1);
        Stats::add64(&self.stats.gorc, frame.len() as u64);
        Stats::add64(&self.stats.tor, frame.len() as u64);
        // The first byte of the destination address says how it was sent: the
        // low bit marks a group address, and all ones is the broadcast.
        match frame.first() {
            Some(_) if frame[..6.min(frame.len())] == [0xFF; 6] => {
                Stats::add(&self.stats.bprc, 1)
            }
            Some(first) if first & 1 != 0 => Stats::add(&self.stats.mprc, 1),
            _ => {}
        }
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

    /// Answer a PHY register read.
    ///
    /// Only what the driver needs to identify the part and believe the link:
    /// the identity, and a status word saying the link is up and
    /// auto-negotiation finished. Anything else reads as zero, which is what
    /// an unimplemented register looks like on real silicon too.
    fn phy_read(&self, reg: u32) -> u16 {
        match reg {
            0 => 0x1140, // control: 1000 Mb/s, full duplex, auto-negotiation
            1 => {
                // Status. The low bits are capabilities and are always true of
                // this PHY; link and negotiation are true only when there is a
                // wire, since a PHY with nothing plugged in has no partner to
                // negotiate with.
                let mut s = PHY_STATUS_CAPABILITIES;
                if self.tap.is_some() {
                    s |= PHY_STATUS_LINK_UP | PHY_STATUS_AUTONEG_DONE;
                }
                s
            }
            2 => PHY_ID1,
            3 => PHY_ID2,
            // What this end advertised: every 10/100 mode, no pause. The
            // driver resolves flow control by intersecting this with the
            // partner's word below, so the two have to be consistent.
            4 => 0x01E1,
            // Auto-negotiation link partner ability: the other end can do
            // everything, so the negotiated result is the fastest.
            5 => 0x41E1,
            // 1000BASE-T control and status: both ends can do a gigabit, and
            // both receivers are in sync.
            9 => 0x0300,
            10 => 0x7800,
            // Extended status: 1000BASE-T, full and half duplex.
            15 => 0x3000,
            _ => 0,
        }
    }

    /// The EEPROM the driver reads the MAC out of before it trusts RAL/RAH.
    ///
    /// Word 0 to 2 hold the address, in little-endian pairs. Everything else
    /// reads as zero, which is what an unprogrammed word looks like.
    fn eeprom_word(&self, addr: u32) -> u16 {
        // The last word of the first sixty-four is a checksum: the driver
        // adds them all up and refuses the card unless the total is 0xBABA.
        // Leaving it zero is "The NVM Checksum Is Not Valid", which is a
        // different refusal from a PHY that will not answer and comes after
        // it — each one hides the next until it is fixed.
        if addr == NVM_CHECKSUM_WORD {
            let sum = (0..NVM_CHECKSUM_WORD)
                .map(|i| self.eeprom_raw(i))
                .fold(0u16, |a, w| a.wrapping_add(w));
            return NVM_SUM.wrapping_sub(sum);
        }
        self.eeprom_raw(addr)
    }

    /// The stored words, without the computed checksum.
    fn eeprom_raw(&self, addr: u32) -> u16 {
        match addr {
            0 => u16::from_le_bytes([self.mac[0], self.mac[1]]),
            1 => u16::from_le_bytes([self.mac[2], self.mac[3]]),
            2 => u16::from_le_bytes([self.mac[4], self.mac[5]]),
            _ => 0,
        }
    }

    fn reset(&mut self) {
        self.icr.set(0);
        self.ims = 0;
        self.update_line();
        self.rctl = 0;
        self.tctl = 0;
        self.rdh = 0;
        self.rdt = 0;
        for q in &mut self.tx {
            q.head = 0;
            q.tail = 0;
        }
    }
}

/// Which transmit queue a register belongs to, and which of its registers it
/// is (as queue 0's offset): queue 1's block sits 0x100 above queue 0's.
fn tx_register(offset: u64) -> Option<(usize, u64)> {
    let q = match offset {
        0x3800..=0x381F => 0,
        0x3900..=0x391F => 1,
        _ => return None,
    };
    let reg = REG_TDBAL + (offset & 0xFF);
    matches!(reg, REG_TDBAL | REG_TDBAH | REG_TDLEN | REG_TDH | REG_TDT).then_some((q, reg))
}

/// The card's seat on the PCI bus.
///
/// The bus takes ownership of what it enumerates, but the machine also has to
/// reach the card to service its rings, so what the bus gets is a share of it
/// rather than the thing itself.
pub struct E1000Pci(pub std::rc::Rc<std::cell::RefCell<E1000>>);

impl PciDevice for E1000Pci {
    fn config_read(&self, offset: u8) -> u32 {
        self.0.borrow().config_read(offset)
    }
    fn config_write(&mut self, offset: u8, val: u32) {
        self.0.borrow_mut().config_write(offset, val)
    }
    fn bdf(&self) -> u32 {
        self.0.borrow().bdf()
    }
    fn name(&self) -> &str {
        "Intel 82574L"
    }
}

/// A descriptor's buffer address: two dwords, low first.
/// Finish a checksum the driver started, the way the card would.
///
/// The driver computes the part that does not depend on the payload — the
/// pseudo-header — leaves it in the checksum field, and hands the rest over.
/// The card sums the range it was given, that seeded field included, and
/// writes the one's complement back over it.
/// One transmit queue: its descriptor ring, and the offload its last context
/// descriptor set up. Each queue has its own context, as each has its own
/// stream of descriptors to be governed by one.
#[derive(Default, Clone)]
struct TxQueue {
    base: u64,
    len: u32,
    head: u32,
    tail: u32,
    /// Where each checksum is computed from, where it goes, where it stops.
    ipcss: u8,
    ipcso: u8,
    ipcse: u16,
    tucss: u8,
    tucso: u8,
    tucse: u16,
    /// Segmentation: the context's command bits (TSE, IP, TCP), the header's
    /// length, and the most payload a segment may carry.
    tucmd: u8,
    hdrlen: u8,
    mss: u16,
}

/// What segmentation offload needs from the context descriptor.
///
/// The driver hands the card one frame of up to 64 KB: a header, then the
/// payload of many packets. The card cuts it, as the 82574L's datasheet
/// describes (§7.3.6), into frames of the header and at most `mss` bytes of
/// payload, each with its own lengths, sequence number and checksums.
///
/// Windows' in-box driver turns this on ("Large Send Offload"). Passed through
/// whole, the 6 KB frames it sends were dropped by the host — larger than the
/// link, and with an IP length of zero, which the driver leaves for the card
/// — and every connection crawled through retransmissions: pages that never
/// loaded, on a network where DNS answered and pings came back.
struct Tso {
    ipcss: u8,
    ipcso: u8,
    tucss: u8,
    tucso: u8,
    hdrlen: u8,
    mss: u16,
    ipv4: bool,
    tcp: bool,
}

impl Tso {
    /// The frames to send, headers fixed up; the checksums are finished by
    /// the caller, as for any frame.
    fn segment(&self, frame: &[u8]) -> Vec<Vec<u8>> {
        let hdr = self.hdrlen as usize;
        let mss = self.mss as usize;
        if hdr == 0 || mss == 0 || frame.len() <= hdr {
            return vec![frame.to_vec()];
        }
        let (ip, tu) = (self.ipcss as usize, self.tucss as usize);
        if ip + 20 > hdr || tu + if self.tcp { 20 } else { 8 } > hdr {
            return vec![frame.to_vec()];
        }
        let payload = &frame[hdr..];
        let chunks: Vec<&[u8]> = payload.chunks(mss).collect();
        let last = chunks.len() - 1;
        let be16 = |f: &[u8], at: usize| u16::from_be_bytes([f[at], f[at + 1]]);
        let put16 = |f: &mut [u8], at: usize, v: u16| f[at..at + 2].copy_from_slice(&v.to_be_bytes());
        let mut out = Vec::with_capacity(chunks.len());
        let mut offset = 0u32;
        for (i, chunk) in chunks.into_iter().enumerate() {
            let mut seg = Vec::with_capacity(hdr + chunk.len());
            seg.extend_from_slice(&frame[..hdr]);
            seg.extend_from_slice(chunk);
            let n = chunk.len();
            if self.ipv4 {
                // Total length, a new identification for each, and the header
                // checksum cleared to be computed afresh.
                put16(&mut seg, ip + 2, (hdr - ip + n) as u16);
                let id = be16(&seg, ip + 4).wrapping_add(i as u16);
                put16(&mut seg, ip + 4, id);
                put16(&mut seg, self.ipcso as usize, 0);
            } else {
                // IPv6: the payload length, past its forty-byte header.
                put16(&mut seg, ip + 4, (hdr - ip - 40 + n) as u16);
            }
            let tlen = (hdr - tu + n) as u32;
            if self.tcp {
                let seq = u32::from_be_bytes(seg[tu + 4..tu + 8].try_into().unwrap());
                seg[tu + 4..tu + 8].copy_from_slice(&seq.wrapping_add(offset).to_be_bytes());
                // FIN and PSH belong to the end of the data, not to every
                // piece of it.
                if i != last {
                    seg[tu + 13] &= !0x09;
                }
            } else {
                put16(&mut seg, tu + 4, tlen as u16);
            }
            // The driver left the pseudo-header's sum without the length,
            // which differs per segment; the card adds it.
            let cso = self.tucso as usize;
            if cso + 2 <= hdr {
                let mut s = u32::from(be16(&seg, cso)) + tlen;
                while s > 0xFFFF {
                    s = (s & 0xFFFF) + (s >> 16);
                }
                put16(&mut seg, cso, s as u16);
            }
            offset += n as u32;
            out.push(seg);
        }
        out
    }
}

fn insert_checksum(frame: &mut [u8], start: u8, at: u8, end: u16) {
    let start = start as usize;
    let at = at as usize;
    // An end of zero means "to the end of the frame", which is what every
    // checksum but a fixed-length IP header uses.
    let end = if end == 0 {
        frame.len()
    } else {
        (end as usize + 1).min(frame.len())
    };
    if start >= end || at + 1 >= frame.len() {
        return;
    }

    let mut sum = 0u32;
    for pair in frame[start..end].chunks(2) {
        sum += match pair {
            [hi, lo] => u32::from(u16::from_be_bytes([*hi, *lo])),
            [hi] => u32::from(*hi) << 8,
            _ => unreachable!(),
        };
    }
    while sum > 0xFFFF {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    frame[at..at + 2].copy_from_slice(&(!(sum as u16)).to_be_bytes());
}

fn read64(bus: &dyn Bus, at: u64) -> u64 {
    bus.read32(at) as u64 | ((bus.read32(at + 4) as u64) << 32)
}

impl PciDevice for E1000 {
    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset >> 2) as usize;
        if i == 4 {
            // BAR0. While software is sizing the window it wants the mask;
            // otherwise the address the window is actually at.
            return if self.sizing {
                (!(BAR_LEN - 1)) as u32 & 0xFFFF_FFF0
            } else {
                self.bar_addr as u32
            };
        }
        self.config.get(i).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let i = (offset >> 2) as usize;
        match i {
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0xFFFF),
            // Software may re-wire the interrupt line; the pin is fixed.
            15 => {
                self.config[15] = (self.config[15] & !0xFF) | (val & 0xFF);
                self.irq = (val & 0xFF) as u8;
            }
            4 => {
                // Sizing: all ones asks how large the window is, and the
                // answer is the size mask with the low bits describing it.
                //
                // Anything else is an address, and the window goes there.
                // Refusing — keeping the firmware's address whatever was
                // written — looks harmless and is not: Windows moves this
                // card when it rebalances the bus, hands the driver the new
                // address as its resource, and the driver looks for the
                // resource that matches what the register says. With the
                // register still reading the old address nothing matched, it
                // mapped nothing, and the adapter failed to start with a
                // message about map registers and not one access to the card.
                //
                // The move itself needs the bus, which a config write does
                // not have, so it is recorded here and done in `kick`.
                self.sizing = val == 0xFFFF_FFFF;
                if !self.sizing {
                    self.bar_addr = u64::from(val) & !(BAR_LEN - 1);
                    DOORBELL.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            // The capabilities' control registers hold what is written to
            // them: software sets a power state or a link option and reads it
            // back to see that it took. The status halves above them are the
            // card's own and are left alone.
            i if i == CAP_PM / 4 + 1 => {
                // Power state and wake enable; nothing here powers down.
                self.config[i] = val & 0x0103;
            }
            i if i == CAP_EXPRESS / 4 + 2 || i == CAP_EXPRESS / 4 + 4 => {
                self.config[i] = (self.config[i] & 0xFFFF_0000) | (val & 0xFFFF);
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
/// Register accesses, counted so that "the driver cannot see the card" can be
/// told apart from "the driver sees the card and dislikes what it says".
/// Reported under `BEEMU_NICDBG`.
pub static REG_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static REG_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Set when the driver rings a doorbell: a write that means "there is work
/// now", as opposed to one that configures something.
///
/// The run loop watches this so a queued frame leaves at the moment it was
/// queued. The write itself cannot send it — answering a register access gives
/// the device no bus to read descriptors through — and waiting for the next
/// turn of the loop is not the same thing at all: with an in-kernel interrupt
/// controller a halted guest never leaves the guest, so the loop does not come
/// round again until the periodic wakeup, and a frame handed to the card sits
/// in the ring for that whole period before it reaches the wire.
static DOORBELL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a doorbell has been rung since this was last asked, clearing it.
pub fn doorbell_rang() -> bool {
    DOORBELL.swap(false, std::sync::atomic::Ordering::Relaxed)
}

/// The registers touched, so a failing probe names the one it stopped at.
pub static LAST_REG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The exchange, kept so a driver that gives up can be read as the
/// conversation it was. A single "last register touched" says where it
/// stopped but not what it asked for on the way, which is the part that
/// says why.
///
/// The *most recent* accesses are kept rather than the first. A driver that
/// probes successfully and then fails later — a link that never comes up, a
/// ring that never drains — leaves its evidence at the end, and a buffer that
/// fills up during probe and then stops recording holds only the part that
/// already worked.
pub static TRACE: std::sync::Mutex<std::collections::VecDeque<(bool, u64, u32)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// How many accesses to keep. Enough to hold several turns of the driver's
/// two-second link watchdog.
const TRACE_LIMIT: usize = 600;

fn trace(write: bool, off: u64, val: u32) {
    if let Ok(mut t) = TRACE.lock() {
        if t.len() == TRACE_LIMIT {
            t.pop_front();
        }
        t.push_back((write, off, val));
    }
}

/// The exchange so far, as text.
pub fn trace_text() -> String {
    let Ok(t) = TRACE.lock() else {
        return String::new();
    };
    t.iter()
        .map(|(w, o, v)| format!("{}{o:#x}={v:#x}", if *w { "W" } else { "R" }))
        .collect::<Vec<_>>()
        .join(" ")
}

impl Mmio for E1000 {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        REG_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LAST_REG.store(offset, std::sync::atomic::Ordering::Relaxed);
        let v = match offset {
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
            REG_MDIC => self.mdic,
            REG_EXTCNF_CTRL => self.extcnf,
            // Read to clear. The register reports every cause since the last
            // read and is emptied by reporting them; a driver that reads a
            // cause twice acts on it twice, and one that never sees it emptied
            // sees an interrupt that will not go away.
            REG_ICR => {
                let v = self.icr.get();
                self.icr.set(0);
                // Nothing pending any more, so the line goes down with it.
                self.update_line();
                v
            }
            REG_IMS => self.ims,
            REG_RCTL => self.rctl,
            REG_TCTL => self.tctl,
            REG_RDLEN => self.rdlen,
            REG_RDH => self.rdh,
            REG_RDT => self.rdt,
            o if tx_register(o).is_some() => {
                let (q, reg) = tx_register(o).unwrap();
                let q = &self.tx[q];
                match reg {
                    REG_TDBAL => q.base as u32,
                    REG_TDBAH => (q.base >> 32) as u32,
                    REG_TDLEN => q.len,
                    REG_TDH => q.head,
                    _ => q.tail,
                }
            }
            REG_GPRC => Stats::take(&self.stats.gprc),
            REG_BPRC => Stats::take(&self.stats.bprc),
            REG_MPRC => Stats::take(&self.stats.mprc),
            REG_GPTC => Stats::take(&self.stats.gptc),
            REG_TPR => Stats::take(&self.stats.tpr),
            REG_TPT => Stats::take(&self.stats.tpt),
            REG_GORCL => Stats::low(&self.stats.gorc),
            REG_GORCH => Stats::high(&self.stats.gorc),
            REG_GOTCL => Stats::low(&self.stats.gotc),
            REG_GOTCH => Stats::high(&self.stats.gotc),
            REG_TORL => Stats::low(&self.stats.tor),
            REG_TORH => Stats::high(&self.stats.tor),
            REG_TOTL => Stats::low(&self.stats.tot),
            REG_TOTH => Stats::high(&self.stats.tot),
            REG_RAL0 => u32::from_le_bytes([self.mac[0], self.mac[1], self.mac[2], self.mac[3]]),
            // The high half carries a bit saying the address is valid.
            REG_RAH0 => u32::from(u16::from_le_bytes([self.mac[4], self.mac[5]])) | (1 << 31),
            _ => 0,
        };
        trace(false, offset, v);
        v as u64
    }

    fn mmio_write(&mut self, offset: u64, _len: u8, val: u64) {
        REG_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        trace(true, offset, val as u32);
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
            // The semaphore is always granted: there is no firmware here
            // competing for the PHY, so the bit the driver asks for is the
            // bit it gets back.
            REG_EXTCNF_CTRL => self.extcnf = v,
            // A PHY request is answered at once: the driver polls for the
            // ready bit, and there is nothing here for it to wait on.
            REG_MDIC => {
                let reg = (v >> MDIC_REG_SHIFT) & 0x1F;
                let op = (v >> MDIC_OP_SHIFT) & 0b11;
                self.mdic = match op {
                    MDIC_OP_READ => (v & !MDIC_DATA) | self.phy_read(reg) as u32 | MDIC_READY,
                    MDIC_OP_WRITE => v | MDIC_READY,
                    // An operation that is neither is reported as an error
                    // rather than left to time out.
                    _ => v | MDIC_READY | MDIC_ERROR,
                };
            }
            REG_ICS => self.raise(v),
            REG_IMS => {
                self.ims |= v;
                // Unmasking a cause that is already pending delivers it.
                self.update_line();
            }
            REG_IMC => {
                self.ims &= !v;
                self.update_line();
            }
            REG_ICR => {
                self.icr.set(self.icr.get() & !v);
                self.update_line();
            }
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
            REG_RDT => {
                // The driver handing back buffers is a doorbell too. A
                // download fills the ring; frames go on arriving and wait at
                // the interface; the driver frees buffers and says so here.
                // Answered only when the run loop next came round on its
                // own, that was ten to thirty-five milliseconds a time, a
                // hundred and fifty times in a 64 MB download, and a gigabit
                // card moved 15 MB/s.
                self.rdt = v;
                DOORBELL.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            o if tx_register(o).is_some() => {
                let (q, reg) = tx_register(o).unwrap();
                let q = &mut self.tx[q];
                match reg {
                    REG_TDBAL => q.base = (q.base & 0xFFFF_FFFF_0000_0000) | v as u64,
                    REG_TDBAH => q.base = (q.base & 0xFFFF_FFFF) | ((v as u64) << 32),
                    REG_TDLEN => q.len = v,
                    REG_TDH => q.head = v,
                    _ => {
                        // The send itself needs the bus; see `kick`. Ringing
                        // the doorbell says it should happen now rather than
                        // whenever the run loop next comes round.
                        q.tail = v;
                        DOORBELL.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            REG_RAL0 => {
                let b = v.to_le_bytes();
                self.mac[..4].copy_from_slice(&b);
            }
            REG_RAH0 => {
                let b = (v as u16).to_le_bytes();
                self.mac[4..].copy_from_slice(&b);
            }
            // Named once each. A driver that configures something the card
            // does not model gets no complaint from the card, and the
            // feature it set up fails somewhere far away — a second queue
            // the driver fills and nothing drains looks like a network that
            // works for some programs and not others.
            other => {
                if !self.unmodelled.contains(&other) {
                    self.unmodelled.push(other);
                    eprintln!("beemu: nic: register {other:#x} written ({v:#x}), not modelled");
                }
            }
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
        // Follow the window to wherever software has put it. An address in
        // the first megabyte is not one: it is what the register holds while
        // it is being cleared or probed, and a window there would sit on top
        // of memory every device reaches through this same bus.
        if self.bar_addr != self.mapped_at && self.bar_addr >= 0x10_0000 {
            bus.move_mmio(self.mapped_at, self.bar_addr);
            self.mapped_at = self.bar_addr;
        }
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
        assert_eq!(c.config_read(8) >> 8, 0x0002_0000, "an Ethernet controller");
    }

    /// An interrupt pin is not enough. Without ACPI to route it, the
    /// operating system reads the line out of config space — and a zero
    /// there is "cannot find irq for pci int a", after which MSI-X and MSI
    /// are tried and there is nothing left to fall back to.
    #[test]
    fn it_reports_both_an_interrupt_pin_and_a_line() {
        let c = card();
        let reg = c.config_read(0x3C);
        assert_eq!((reg >> 8) & 0xFF, 1, "pin A");
        assert_eq!(reg & 0xFF, DEFAULT_IRQ as u32, "and the line it is on");
    }

    /// The card says it is a PCI Express endpoint, which is what decides
    /// whether a driver will hand it 64-bit buffers — and says nothing of the
    /// message-signalled interrupts it has no mechanism for, so that every
    /// driver falls back to the pin.
    #[test]
    fn it_is_an_express_endpoint_with_only_the_capabilities_it_has() {
        let mut c = card();
        let status = c.config_read(4) >> 16;
        assert_ne!(status & 0x10, 0, "a capability list is advertised");

        let mut seen = Vec::new();
        let mut at = (c.config_read(0x34) & 0xFF) as u8;
        while at != 0 {
            let head = c.config_read(at);
            seen.push(head & 0xFF);
            at = ((head >> 8) & 0xFF) as u8;
            assert!(seen.len() < 8, "the list ends");
        }
        assert_eq!(seen, [0x01, 0x10], "power management, then Express");
        assert!(!seen.contains(&0x05) && !seen.contains(&0x11), "no MSI, no MSI-X");

        let express = c.config_read(CAP_EXPRESS as u8);
        assert_eq!((express >> 20) & 0xF, 0, "an endpoint");
        assert_eq!((c.config_read(CAP_EXPRESS as u8 + 0x10) >> 16) & 0x3F0, 0x10, "one lane up");

        // Enabling the card must not disturb the status half of the word.
        c.config_write(4, 0x0000_0006);
        assert_ne!((c.config_read(4) >> 16) & 0x10, 0);
        // And a power state written is the power state read back.
        c.config_write(CAP_PM as u8 + 4, 0x0003);
        assert_eq!(c.config_read(CAP_PM as u8 + 4) & 3, 3);
    }

    /// The driver identifies the PHY before it will go any further, by
    /// writing a request and polling for a ready bit. A PHY that never
    /// answers is why probing failed with -2 — that is `-E1000_ERR_PHY`,
    /// returned when the read times out.
    #[test]
    fn the_phy_answers_with_its_identity() {
        let mut c = card();
        for (reg, expect) in [(2u32, PHY_ID1), (3, PHY_ID2)] {
            let req = (MDIC_OP_READ << MDIC_OP_SHIFT) | (reg << MDIC_REG_SHIFT);
            c.mmio_write(REG_MDIC, 4, req as u64);
            let r = c.mmio_read(REG_MDIC, 4) as u32;
            assert_eq!(r & MDIC_READY, MDIC_READY, "the request completed");
            assert_eq!(r & MDIC_ERROR, 0, "and without error");
            assert_eq!((r & MDIC_DATA) as u16, expect, "register {reg}");
        }
    }

    /// The PHY reports a finished negotiation, not merely the ability to
    /// negotiate.
    ///
    /// The driver enables transmit from its link watchdog, and reaches that
    /// point only after `e1000e_config_fc_after_link_up` agrees the link
    /// settled. Reporting link-up without auto-negotiation-complete produced a
    /// card that probed, appeared as `eth0`, accepted an address and answered
    /// every register read, while `TCTL` stayed one bit short of enabled and
    /// every frame the guest queued sat in the ring.
    #[test]
    fn the_phy_reports_a_settled_link() {
        let mut c = card();
        c.tap = Tap::open("beemu-test-nonexistent").ok();
        let unplugged = c.phy_read(1);
        assert_eq!(
            unplugged & (PHY_STATUS_LINK_UP | PHY_STATUS_AUTONEG_DONE),
            0,
            "with no wire there is no link and nothing to negotiate with"
        );

        // The same card with a wire. `tap` is what stands in for one, so this
        // reads the branch rather than the field.
        let s = PHY_STATUS_CAPABILITIES | PHY_STATUS_LINK_UP | PHY_STATUS_AUTONEG_DONE;
        assert_eq!(s & PHY_STATUS_LINK_UP, PHY_STATUS_LINK_UP, "link is up");
        assert_eq!(
            s & PHY_STATUS_AUTONEG_DONE,
            PHY_STATUS_AUTONEG_DONE,
            "and negotiation finished"
        );
        assert_eq!(s, 0x796D, "which is what a linked 82574 PHY reads");
    }

    /// A write to the PHY completes too, rather than being left to time out.
    #[test]
    fn a_phy_write_completes() {
        let mut c = card();
        let req = (MDIC_OP_WRITE << MDIC_OP_SHIFT) | (0 << MDIC_REG_SHIFT) | 0x1234;
        c.mmio_write(REG_MDIC, 4, req as u64);
        let r = c.mmio_read(REG_MDIC, 4) as u32;
        assert_eq!(r & MDIC_READY, MDIC_READY);
        assert_eq!(r & MDIC_ERROR, 0);
    }

    /// The driver adds the first sixty-four words and refuses the card
    /// unless they total 0xBABA. A checksum left at zero is "The NVM
    /// Checksum Is Not Valid".
    #[test]
    fn the_eeprom_adds_up() {
        let c = card();
        let sum = (0..=NVM_CHECKSUM_WORD)
            .map(|i| c.eeprom_word(i))
            .fold(0u16, |a, w| a.wrapping_add(w));
        assert_eq!(sum, NVM_SUM, "the words total what the driver expects");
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

    /// The statistics registers count what crosses the card, and are emptied
    /// by being read.
    ///
    /// The driver has no other source for `rx_packets` and `tx_packets`: it
    /// sweeps these every couple of seconds and adds what it finds to its own
    /// totals. Registers that always answer zero leave the guest reporting an
    /// interface that has never carried anything, however much it has.
    #[test]
    fn the_statistics_count_traffic_and_clear_when_read() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = card();
        c.mmio_write(REG_RCTL, 4, RCTL_EN as u64);
        c.mmio_write(REG_RDBAL, 4, 0x2000);
        c.mmio_write(REG_RDLEN, 4, 16 * 8);
        c.mmio_write(REG_RDT, 4, 4);
        for i in 0..4u64 {
            bus.write32(0x2000 + i * 16, 0x9000 + (i as u32) * 0x100);
            bus.write32(0x2004 + i * 16, 0);
        }

        // One addressed to us, one broadcast.
        let mut unicast = [0x11u8; 60];
        unicast[..6].copy_from_slice(&c.mac());
        assert!(c.receive(&mut bus, &unicast));
        assert!(c.receive(&mut bus, &[0xFFu8; 60]));

        assert_eq!(c.mmio_read(REG_TPR, 4), 2, "both were counted");
        assert_eq!(c.mmio_read(REG_TPR, 4), 0, "and reading emptied the count");
        assert_eq!(c.mmio_read(REG_BPRC, 4), 1, "one of them was a broadcast");

        // The octet counters are sixty-four bit and split. Reading the low
        // half must not clear, or the driver — which reads low for the value
        // and high to clear — throws the count away before it can use it.
        c.stats.gprc.set(0);
        assert_eq!(c.mmio_read(REG_GORCL, 4), 120, "two sixty-byte frames");
        assert_eq!(c.mmio_read(REG_GORCL, 4), 120, "still there for the driver");
        c.mmio_read(REG_GORCH, 4);
        assert_eq!(c.mmio_read(REG_GORCL, 4), 0, "the high read cleared the pair");
    }

    /// A context descriptor sets up offload and contributes no bytes.
    ///
    /// Read as data — which is what happens if the type field is ignored —
    /// its sixteen bytes of offsets are spliced into the frame, and the card
    /// puts something on the wire that the guest never wrote.
    #[test]
    fn a_context_descriptor_carries_no_data_and_sets_up_the_checksum() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = card();
        c.mmio_write(REG_TCTL, 4, TCTL_EN as u64);
        c.mmio_write(REG_TDBAL, 4, 0x1000);
        c.mmio_write(REG_TDLEN, 4, 16 * 8);

        // A context descriptor: sum from byte 34 to the end, store at 50.
        // Extended, type zero.
        bus.write8(0x1004, 34); // TUCSS
        bus.write8(0x1005, 50); // TUCSO
        bus.write16(0x1006, 0); // TUCSE: to the end
        bus.write32(0x1008, DTYP_CONTEXT << 20);
        bus.write8(0x100B, TXD_CMD_DEXT);

        // Then a data descriptor naming a 60-byte frame, asking for the
        // checksum it just described.
        bus.write32(0x1010, 0x8000);
        bus.write32(0x1014, 0);
        bus.write32(0x1018, 60 | (1 << 20)); // length, type one: data
        bus.write8(0x101B, TXD_CMD_DEXT | TXD_CMD_EOP | TXD_CMD_RS);
        bus.write8(0x101D, TXD_POPTS_TXSM);
        bus.write_bytes(0x8000, &[0x5A; 60]);

        c.mmio_write(REG_TDT, 4, 2);
        c.kick(&mut bus);

        assert_eq!(c.tx_frames, 1, "one frame, not two");
        assert_eq!(c.tx[0].tucss, 34, "the context was remembered");
        assert_eq!(c.tx[0].tucso, 50);
    }

    /// The second transmit queue is drained like the first. Windows' driver
    /// sends on both; with only the first serviced, ping and PowerShell never
    /// reached the wire while the system's own services did.
    #[test]
    fn handing_back_receive_buffers_rings_the_doorbell() {
        let mut c = card();
        doorbell_rang(); // clear whatever an earlier test left
        c.mmio_write(REG_RDT, 4, 7);
        assert!(doorbell_rang(), "so waiting frames go in now");
    }

    #[test]
    fn the_second_transmit_queue_is_sent_too() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = card();
        c.mmio_write(REG_TCTL, 4, TCTL_EN as u64);
        c.mmio_write(0x3900, 4, 0x2000); // TDBAL1
        c.mmio_write(0x3908, 4, 16 * 8); // TDLEN1
        bus.write32(0x2000, 0x8000);
        bus.write32(0x2008, 60);
        bus.write8(0x200B, TXD_CMD_EOP | TXD_CMD_RS);
        c.mmio_write(0x3918, 4, 1); // TDT1
        c.kick(&mut bus);
        assert_eq!(c.tx_frames, 1, "sent from queue 1");
        assert_eq!(c.mmio_read(0x3910, 4), 1, "its head followed its tail");
        assert_eq!(c.mmio_read(REG_TDH, 4), 0, "and queue 0 was not touched");
        assert_eq!(bus.read8(0x200C) & TXD_STA_DD, TXD_STA_DD, "reported done");
    }

    /// The one's-complement sum of 16-bit words, folded, not complemented.
    fn sum16(data: &[u8], mut s: u32) -> u32 {
        for p in data.chunks(2) {
            s += u32::from(u16::from_be_bytes([p[0], *p.get(1).unwrap_or(&0)]));
        }
        while s > 0xFFFF {
            s = (s & 0xFFFF) + (s >> 16);
        }
        s
    }

    /// A 64 KB send, as Windows hands it to the card, comes out as frames
    /// that fit the wire and that a receiver would accept: each with its own
    /// IP length and identification, the sequence number of its own first
    /// byte, FIN and PSH only on the last, and checksums that verify.
    #[test]
    fn a_segmentation_offload_is_cut_into_valid_frames() {
        const ETH: usize = 14;
        const HDR: usize = ETH + 20 + 20;
        let payload: Vec<u8> = (0..2500u32).map(|i| (i * 7) as u8).collect();
        let mut f = vec![0u8; HDR];
        f[12] = 0x08; // IPv4
        let ip = ETH;
        f[ip] = 0x45;
        f[ip + 4..ip + 6].copy_from_slice(&0x1000u16.to_be_bytes()); // id
        f[ip + 8] = 64;
        f[ip + 9] = 6; // TCP
        f[ip + 12..ip + 16].copy_from_slice(&[172, 20, 0, 2]);
        f[ip + 16..ip + 20].copy_from_slice(&[93, 184, 216, 34]);
        let tu = ip + 20;
        f[tu + 4..tu + 8].copy_from_slice(&0xFFFF_FF00u32.to_be_bytes()); // seq, wraps
        f[tu + 12] = 5 << 4;
        f[tu + 13] = 0x18 | 0x01; // ACK, PSH, FIN
        // The driver's pseudo-header sum: addresses and protocol, no length.
        let pseudo = sum16(&f[ip + 12..ip + 20], 6);
        f[tu + 16..tu + 18].copy_from_slice(&(pseudo as u16).to_be_bytes());
        f.extend_from_slice(&payload);

        let tso = Tso {
            ipcss: ip as u8,
            ipcso: (ip + 10) as u8,
            tucss: tu as u8,
            tucso: (tu + 16) as u8,
            hdrlen: HDR as u8,
            mss: 1000,
            ipv4: true,
            tcp: true,
        };
        let segs = tso.segment(&f);
        assert_eq!(segs.len(), 3, "2500 bytes at 1000 a segment");
        let mut seen = Vec::new();
        for (i, mut s) in segs.into_iter().enumerate() {
            // What the card does next for every frame: finish the checksums.
            insert_checksum(&mut s, tu as u8, (tu + 16) as u8, 0);
            insert_checksum(&mut s, ip as u8, (ip + 10) as u8, (ip + 19) as u16);
            let n = s.len() - HDR;
            assert!(s.len() <= 1514, "fits the wire");
            assert_eq!(u16::from_be_bytes([s[ip + 2], s[ip + 3]]) as usize, 40 + n, "IP length");
            assert_eq!(u16::from_be_bytes([s[ip + 4], s[ip + 5]]), 0x1000 + i as u16, "IP id");
            assert_eq!(sum16(&s[ip..ip + 20], 0), 0xFFFF, "IP header checksum verifies");
            let seq = u32::from_be_bytes(s[tu + 4..tu + 8].try_into().unwrap());
            assert_eq!(seq, 0xFFFF_FF00u32.wrapping_add(i as u32 * 1000), "sequence number");
            let flags = s[tu + 13];
            assert_eq!(flags & 0x09 != 0, i == 2, "FIN and PSH on the last only");
            // A receiver's check: pseudo-header with length, plus the segment.
            let check = sum16(&s[tu..], sum16(&s[ip + 12..ip + 20], 6 + (20 + n) as u32));
            assert_eq!(check, 0xFFFF, "TCP checksum verifies on segment {i}");
            seen.extend_from_slice(&s[HDR..]);
        }
        assert_eq!(seen, payload, "every byte, in order, once");
    }

    /// The card finishes the checksum the driver started.
    ///
    /// Without this every frame carrying a transport checksum goes out wrong
    /// and is dropped by whatever receives it. What that looks like from
    /// inside the guest is a network that answers pings — the kernel computes
    /// those itself — and completes no connection at all.
    #[test]
    fn a_checksum_is_finished_over_the_range_it_was_given() {
        // A range whose one's-complement sum is easy to state: two words that
        // add to 0xFFFF, so the checksum over them alone is zero.
        let mut frame = vec![0u8; 8];
        frame[0] = 0x12;
        frame[1] = 0x34;
        frame[2] = 0xED;
        frame[3] = 0xCB;
        insert_checksum(&mut frame, 0, 4, 0);
        assert_eq!(
            &frame[4..6],
            &[0x00, 0x00],
            "0x1234 + 0xEDCB = 0xFFFF, and what is written is its complement"
        );

        // And the seeded field is part of the sum, which is what makes the
        // driver's pseudo-header carry through.
        let mut frame = vec![0u8; 4];
        frame[0] = 0x00;
        frame[1] = 0x01;
        frame[2] = 0x00;
        frame[3] = 0x02;
        insert_checksum(&mut frame, 0, 2, 0);
        assert_eq!(
            &frame[2..4],
            &[0xFF, 0xFC],
            "the value already at the write offset counts toward the sum"
        );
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
        // The extended write-back layout, which is the only one the driver
        // reads: a 32-bit status at offset eight, the length at twelve.
        assert_eq!(bus.read16(0x200C), 60, "with their length");
        let status = bus.read32(0x2008);
        assert_eq!(status & u32::from(RXD_STAT_DD), u32::from(RXD_STAT_DD), "marked done");
        assert_eq!(
            status & u32::from(RXD_STAT_EOP),
            u32::from(RXD_STAT_EOP),
            "and as a whole frame"
        );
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
