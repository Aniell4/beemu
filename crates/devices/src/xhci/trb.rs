//! Transfer Request Blocks, and the rings made of them.
//!
//! Everything xHCI does is a queue of sixteen-byte descriptors in *guest*
//! memory. Software writes them and rings a doorbell; the controller reads
//! them, does the work, and writes results back as more of the same. Nothing
//! but the doorbell is a register access, which is the same arrangement the
//! network card's descriptor rings use and for the same reason: the data path
//! must not leave the guest.
//!
//! # The cycle bit
//!
//! A ring has no head and tail register. Producer and consumer instead agree
//! on a *cycle bit*, one bit of each descriptor's control field. Both start
//! expecting 1. The producer writes entries with the current cycle; the
//! consumer walks forward while the bit matches what it expects, and stops at
//! the first entry where it does not — that entry is one the producer has not
//! filled in yet. When either wraps past the end of a segment it inverts what
//! it expects, so the same memory means "new" and "stale" alternately on each
//! pass and no entry has to be cleared.
//!
//! That is what makes the ring lock-free between two agents that never talk to
//! each other. It is also unforgiving: a consumer that forgets to toggle on
//! wrap reads its own last lap as fresh work, forever.

use beemu_mem::Bus;

/// A Transfer Request Block: two dwords of parameter, one of status, one of
/// control. Every ring is an array of these.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trb {
    pub parameter: u64,
    pub status: u32,
    pub control: u32,
}

/// How many bytes one occupies in guest memory.
pub const TRB_SIZE: u64 = 16;

impl Trb {
    pub fn read(bus: &dyn Bus, at: u64) -> Self {
        // The mirror of `write`: the control field, with the cycle bit, is
        // read *first*. Software fills an entry in while the controller is
        // running, parameter first and cycle bit last, so a reader that takes
        // the parameter first can get last lap's parameter alongside this
        // lap's cycle bit, and act on a block that was never written.
        //
        // Windows' driver hands a transfer ring fresh segments as it goes,
        // retargeting the Link at a segment's end each lap. A torn read of
        // that Link sent the mouse's endpoint into a segment already freed and
        // reused for code; the mouse froze for good while the keyboard kept
        // working. Nested under Windows' hypervisor a vCPU can be preempted
        // between the two writes, which made the window wide enough to hit
        // within the hour.
        let control = bus.read32(at + 12);
        // x86 keeps loads in order; this keeps the compiler from undoing it.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        Self {
            parameter: u64::from(bus.read32(at)) | (u64::from(bus.read32(at + 4)) << 32),
            status: bus.read32(at + 8),
            control,
        }
    }

    pub fn write(&self, bus: &mut dyn Bus, at: u64) {
        bus.write32(at, self.parameter as u32);
        bus.write32(at + 4, (self.parameter >> 32) as u32);
        bus.write32(at + 8, self.status);
        // The cycle bit lives in the control field, and it is what tells the
        // other side the rest of the entry is there. So it is written last:
        // anything the reader acts on when it sees the bit must already be in
        // memory before the bit is.
        bus.write32(at + 12, self.control);
    }

    /// The cycle bit: whether this entry belongs to the current lap.
    pub fn cycle(&self) -> bool {
        self.control & 1 != 0
    }

    pub fn set_cycle(&mut self, on: bool) {
        self.control = (self.control & !1) | u32::from(on);
    }

    /// What kind of block this is, from bits 15:10 of the control field.
    pub fn kind(&self) -> u8 {
        ((self.control >> 10) & 0x3F) as u8
    }

    pub fn set_kind(&mut self, kind: u8) {
        self.control = (self.control & !(0x3F << 10)) | (u32::from(kind) << 10);
    }

    /// Chain: this block and the next are one transfer.
    pub fn chained(&self) -> bool {
        self.control & (1 << 4) != 0
    }

    /// Toggle Cycle, on a Link: invert the expected cycle on following it.
    pub fn toggles_cycle(&self) -> bool {
        self.control & (1 << 1) != 0
    }

    /// The slot this block concerns, from the top byte of control.
    pub fn slot_id(&self) -> u8 {
        (self.control >> 24) as u8
    }

    pub fn set_slot_id(&mut self, slot: u8) {
        self.control = (self.control & 0x00FF_FFFF) | (u32::from(slot) << 24);
    }

    /// The endpoint a command or event concerns, bits 20:16.
    pub fn endpoint_id(&self) -> u8 {
        ((self.control >> 16) & 0x1F) as u8
    }

    /// Block Set Address Request: set up the slot but do not give the device
    /// an address yet.
    ///
    /// A host uses this to read the device descriptor while the device is
    /// still at address zero, then addresses it for real with a second
    /// command. The two have to be told apart, because what the driver checks
    /// afterwards is the address in the context this controller publishes.
    pub fn block_set_address(&self) -> bool {
        self.control & (1 << 9) != 0
    }

    pub fn set_endpoint_id(&mut self, ep: u8) {
        self.control = (self.control & !(0x1F << 16)) | (u32::from(ep & 0x1F) << 16);
    }

    /// Transfer length, the low 17 bits of status.
    pub fn transfer_length(&self) -> u32 {
        self.status & 0x1_FFFF
    }

    /// The completion code an event carries, the top byte of status.
    pub fn set_completion(&mut self, code: u8) {
        self.status = (self.status & 0x00FF_FFFF) | (u32::from(code) << 24);
    }

    /// Event Data, on a transfer event: the parameter is the value software
    /// put in an Event Data block, not the address of a block on the ring.
    pub fn set_event_data(&mut self) {
        self.control |= 1 << 2;
    }

    pub fn is_event_data(&self) -> bool {
        self.control & (1 << 2) != 0
    }

    pub fn set_transfer_length(&mut self, len: u32) {
        self.status = (self.status & !0x1_FFFF) | (len & 0x1_FFFF);
    }

    /// Interrupt On Completion: report this one when it finishes.
    ///
    /// A successful transfer is reported only when software asked for it.
    /// Reporting every block instead puts events on the ring that the driver
    /// has no record of having asked for — it says as much ("Success on ctrl
    /// data TRB without IOC set?") and then loses track of the completions it
    /// *was* waiting for.
    pub fn interrupt_on_completion(&self) -> bool {
        self.control & (1 << 5) != 0
    }

    /// Interrupt On Short Packet: report even without the bit above when the
    /// device returned less than was asked for, which is how a host learns a
    /// descriptor was shorter than the room it offered.
    pub fn interrupt_on_short(&self) -> bool {
        self.control & (1 << 2) != 0
    }

    /// Immediate Data: the parameter field *is* the payload rather than a
    /// pointer to it. Control transfers use this for the eight setup bytes.
    pub fn immediate_data(&self) -> bool {
        self.control & (1 << 6) != 0
    }
}

/// TRB types. Only the ones this controller produces or consumes.
pub mod kind {
    // Transfer ring.
    pub const NORMAL: u8 = 1;
    pub const SETUP_STAGE: u8 = 2;
    pub const DATA_STAGE: u8 = 3;
    pub const STATUS_STAGE: u8 = 4;
    pub const LINK: u8 = 6;
    /// A block that produces an event and moves no data.
    ///
    /// A driver puts one at the end of a transfer and asks for the interrupt
    /// there rather than on the last stage, so that the event it gets back
    /// carries a value of its own choosing instead of an address on the ring.
    /// Windows does this for every control transfer, which means a controller
    /// that does not implement it completes nothing: the transfer finishes,
    /// the driver is never told, and it eventually tears the device down and
    /// starts again.
    pub const EVENT_DATA: u8 = 7;

    // Command ring.
    pub const ENABLE_SLOT: u8 = 9;
    pub const DISABLE_SLOT: u8 = 10;
    pub const ADDRESS_DEVICE: u8 = 11;
    pub const CONFIGURE_ENDPOINT: u8 = 12;
    pub const EVALUATE_CONTEXT: u8 = 13;
    pub const RESET_ENDPOINT: u8 = 14;
    pub const STOP_ENDPOINT: u8 = 15;
    pub const SET_TR_DEQUEUE: u8 = 16;
    pub const RESET_DEVICE: u8 = 17;
    pub const NO_OP_COMMAND: u8 = 23;

    // Event ring.
    pub const TRANSFER_EVENT: u8 = 32;
    pub const COMMAND_COMPLETION: u8 = 33;
    pub const PORT_STATUS_CHANGE: u8 = 34;
}

/// Completion codes, as they appear in an event's status field.
pub mod completion {
    pub const SUCCESS: u8 = 1;
    pub const TRB_ERROR: u8 = 5;
    pub const STALL: u8 = 6;
    pub const NO_SLOTS_AVAILABLE: u8 = 9;
    pub const SLOT_NOT_ENABLED: u8 = 11;
    pub const SHORT_PACKET: u8 = 13;
    pub const PARAMETER_ERROR: u8 = 17;
}

/// A ring the controller *consumes*: the command ring, and each endpoint's
/// transfer ring.
///
/// Holds only where it is and which lap it is on. The entries live in guest
/// memory and are read as it walks.
#[derive(Clone, Copy, Debug)]
pub struct ConsumerRing {
    /// Where the next entry is.
    pub dequeue: u64,
    /// The cycle value an entry must have to be work rather than leftovers.
    pub cycle: bool,
}

impl ConsumerRing {
    pub fn new(dequeue: u64, cycle: bool) -> Self {
        Self { dequeue, cycle }
    }

    /// Take the next entry, if software has produced one.
    ///
    /// Follows Link blocks, which are how a ring is made of more than one
    /// stretch of memory and how it joins back to its start. `limit` bounds
    /// how many links will be followed in one call: a ring whose links form a
    /// loop with nothing in it would otherwise be walked forever, and that
    /// ring is written by the guest.
    pub fn pop(&mut self, bus: &dyn Bus, limit: u32) -> Option<(Trb, u64)> {
        for _ in 0..limit {
            let at = self.dequeue;
            let trb = Trb::read(bus, at);
            if trb.cycle() != self.cycle {
                return None; // not ours yet
            }
            if trb.kind() == kind::LINK {
                self.dequeue = trb.parameter & !0xF;
                super::trace(|| format!("link {at:#x} -> {:#x}", self.dequeue));
                if trb.toggles_cycle() {
                    self.cycle = !self.cycle;
                }
                continue;
            }
            self.dequeue = at + TRB_SIZE;
            return Some((trb, at));
        }
        None
    }
}

/// The ring the controller *produces* into: the event ring.
///
/// Its memory is described by a segment table rather than one span, so a
/// producer that runs off the end of a segment moves to the next and inverts
/// its cycle only when it wraps past the last one.
#[derive(Clone, Copy, Debug, Default)]
pub struct EventRing {
    /// Where the segment table is, and how many entries it has.
    pub table: u64,
    pub segments: u32,
    /// Which segment is being written, and how far into it.
    pub segment: u32,
    pub index: u32,
    /// The cycle being written.
    pub cycle: bool,
    /// Where software says it has read up to.
    pub dequeue: u64,
}

impl EventRing {
    /// Start writing at the first segment, on cycle 1, as after a reset.
    pub fn reset(&mut self) {
        self.segment = 0;
        self.index = 0;
        self.cycle = true;
    }

    /// The address and length of segment `n`, from the table in guest memory.
    fn segment_at(&self, bus: &dyn Bus, n: u32) -> (u64, u32) {
        let e = self.table + u64::from(n) * 16;
        let base = u64::from(bus.read32(e)) | (u64::from(bus.read32(e + 4)) << 32);
        let size = bus.read32(e + 8) & 0xFFFF;
        (base & !0x3F, size)
    }

    /// Whether the ring has no room: the slot after the one that would be
    /// written is where software has read up to. One slot always stays
    /// empty, so that a full ring and an empty one are told apart.
    pub fn is_full(&self, bus: &dyn Bus) -> bool {
        // An empty segment table is a ring not set up. Address zero is not:
        // behind a translating IOMMU it is an I/O address like any other,
        // and Windows puts rings there. Taken for "no ring", it lost the
        // interrupt owed for events that landed after an acknowledgement — a
        // key's release never arrived and the key repeated for ever.
        if self.segments == 0 {
            return false;
        }
        let (base, size) = self.segment_at(bus, self.segment);
        if size == 0 {
            return false;
        }
        let next = if self.index + 1 < size {
            base + u64::from(self.index + 1) * TRB_SIZE
        } else {
            let after = if self.segment + 1 < self.segments { self.segment + 1 } else { 0 };
            self.segment_at(bus, after).0
        };
        next == self.dequeue
    }

    /// Whether there are events software has not read: it has not caught up
    /// with where the next one would be written.
    pub fn has_unread(&self, bus: &dyn Bus) -> bool {
        // See `is_full` for why address zero counts.
        if self.segments == 0 {
            return false;
        }
        let (base, _) = self.segment_at(bus, self.segment);
        base + u64::from(self.index) * TRB_SIZE != self.dequeue
    }

    /// Post an event, and say where it landed.
    ///
    /// Returns `None` when the ring has no table yet, which is what it looks
    /// like before software has set one up.
    pub fn push(&mut self, bus: &mut dyn Bus, mut event: Trb) -> Option<u64> {
        if self.segments == 0 {
            return None;
        }
        let (base, size) = self.segment_at(bus, self.segment);
        if size == 0 {
            return None;
        }
        let at = base + u64::from(self.index) * TRB_SIZE;
        event.set_cycle(self.cycle);
        event.write(bus, at);

        self.index += 1;
        if self.index >= size {
            self.index = 0;
            self.segment += 1;
            if self.segment >= self.segments {
                self.segment = 0;
                // A full lap of every segment: the meaning of the bit flips so
                // this lap's entries are told apart from the last one's.
                self.cycle = !self.cycle;
            }
        }
        Some(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::PhysBus;

    fn ring_with(bus: &mut PhysBus, at: u64, entries: &[(u8, bool)]) {
        for (i, (kind, cycle)) in entries.iter().enumerate() {
            let mut t = Trb::default();
            t.set_kind(*kind);
            t.set_cycle(*cycle);
            t.write(bus, at + i as u64 * TRB_SIZE);
        }
    }

    /// Memory that records the order it was read in.
    struct Watched {
        ram: PhysBus,
        reads: std::cell::RefCell<Vec<u64>>,
    }

    impl Bus for Watched {
        fn read8(&self, a: u64) -> u8 {
            self.reads.borrow_mut().push(a);
            self.ram.read8(a)
        }
        fn read16(&self, a: u64) -> u16 {
            self.reads.borrow_mut().push(a);
            self.ram.read16(a)
        }
        fn read32(&self, a: u64) -> u32 {
            self.reads.borrow_mut().push(a);
            self.ram.read32(a)
        }
        fn write8(&mut self, a: u64, v: u8) {
            self.ram.write8(a, v)
        }
        fn write16(&mut self, a: u64, v: u16) {
            self.ram.write16(a, v)
        }
        fn write32(&mut self, a: u64, v: u32) {
            self.ram.write32(a, v)
        }
        fn read_bytes(&self, a: u64, dst: &mut [u8]) {
            self.reads.borrow_mut().push(a);
            self.ram.read_bytes(a, dst)
        }
        fn write_bytes(&mut self, a: u64, src: &[u8]) {
            self.ram.write_bytes(a, src)
        }
    }

    /// The cycle bit is read before anything it vouches for. Read the other
    /// way round, a block software was halfway through writing passes as
    /// complete with last lap's address in it — what froze the mouse.
    #[test]
    fn the_cycle_bit_is_read_before_the_rest_of_the_block() {
        let bus = Watched { ram: PhysBus::new(1 << 16), reads: Default::default() };
        Trb::read(&bus, 0x1000);
        let reads = bus.reads.borrow();
        assert_eq!(reads.first(), Some(&0x100C), "read order {reads:x?}");
        assert_eq!(reads.len(), 4, "each field read once: {reads:x?}");
    }

    /// A consumer stops at the first entry software has not produced, rather
    /// than reading whatever happens to be in memory.
    #[test]
    fn a_consumer_stops_where_production_stopped() {
        let mut bus = PhysBus::new(1 << 20);
        ring_with(&mut bus, 0x1000, &[(kind::NORMAL, true), (kind::NORMAL, false)]);

        let mut ring = ConsumerRing::new(0x1000, true);
        let (trb, at) = ring.pop(&bus, 8).expect("the first is ours");
        assert_eq!(trb.kind(), kind::NORMAL);
        assert_eq!(at, 0x1000);
        assert!(ring.pop(&bus, 8).is_none(), "the second is not ours yet");
    }

    /// A Link is followed rather than executed, and the one that closes the
    /// ring inverts the cycle — the same memory then reads as fresh on the
    /// next lap.
    #[test]
    fn a_link_is_followed_and_the_closing_one_toggles_the_cycle() {
        let mut bus = PhysBus::new(1 << 20);
        // One entry, then a Link back to the start that toggles.
        ring_with(&mut bus, 0x2000, &[(kind::NORMAL, true)]);
        let mut link = Trb {
            parameter: 0x2000,
            ..Default::default()
        };
        link.set_kind(kind::LINK);
        link.set_cycle(true);
        link.control |= 1 << 1; // toggle cycle
        link.write(&mut bus, 0x2000 + TRB_SIZE);

        let mut ring = ConsumerRing::new(0x2000, true);
        assert!(ring.pop(&bus, 8).is_some(), "the entry");
        // Following the link wraps to the start and flips what counts as ours,
        // so the entry just consumed is correctly seen as stale.
        assert!(ring.pop(&bus, 8).is_none(), "its own last lap is not new work");
        assert_eq!(ring.dequeue, 0x2000);
        assert!(!ring.cycle);
    }

    /// A ring of links with nothing in it must not be walked forever. The
    /// guest writes these, so it is not a hypothetical.
    #[test]
    fn a_loop_of_links_terminates() {
        let mut bus = PhysBus::new(1 << 20);
        let mut link = Trb {
            parameter: 0x3000,
            ..Default::default()
        };
        link.set_kind(kind::LINK);
        link.set_cycle(true);
        link.write(&mut bus, 0x3000);

        let mut ring = ConsumerRing::new(0x3000, true);
        assert!(ring.pop(&bus, 16).is_none(), "gives up rather than hangs");
    }

    /// The producer fills a segment, moves to the next, and inverts its cycle
    /// only after the last one.
    #[test]
    fn a_full_event_ring_says_so_until_software_reads() {
        let mut bus = PhysBus::new(1 << 20);
        // One segment of four entries, read up to its start.
        bus.write32(0x7000, 0x8000);
        bus.write32(0x7008, 4);
        let mut ring = EventRing {
            table: 0x7000,
            segments: 1,
            cycle: true,
            dequeue: 0x8000,
            ..Default::default()
        };
        let ev = Trb::default();
        for _ in 0..3 {
            assert!(!ring.is_full(&bus));
            ring.push(&mut bus, ev);
        }
        assert!(ring.is_full(&bus), "three of four: the last stays empty");
        assert!(ring.has_unread(&bus));
        ring.dequeue = 0x8010; // software has read one
        assert!(!ring.is_full(&bus), "room again");
        assert!(ring.has_unread(&bus), "two still unread");
        ring.dequeue = 0x8030; // and the rest
        assert!(!ring.has_unread(&bus), "caught up");
    }

    #[test]
    fn the_event_ring_wraps_segments_then_flips_the_cycle() {
        let mut bus = PhysBus::new(1 << 20);
        // Two segments of two entries each.
        for (i, base) in [0x8000u64, 0x9000].iter().enumerate() {
            let e = 0x7000 + i as u64 * 16;
            bus.write32(e, *base as u32);
            bus.write32(e + 4, 0);
            bus.write32(e + 8, 2);
        }
        let mut ring = EventRing {
            table: 0x7000,
            segments: 2,
            cycle: true,
            ..Default::default()
        };

        let ev = Trb::default();
        assert_eq!(ring.push(&mut bus, ev), Some(0x8000));
        assert_eq!(ring.push(&mut bus, ev), Some(0x8010));
        assert_eq!(ring.push(&mut bus, ev), Some(0x9000), "on to the next segment");
        assert!(ring.cycle, "still the same lap");
        assert_eq!(ring.push(&mut bus, ev), Some(0x9010));
        assert_eq!(ring.push(&mut bus, ev), Some(0x8000), "back to the start");
        assert!(!ring.cycle, "and the lap has changed");
    }

    /// An event carries its cycle so software can tell it from the last lap's.
    #[test]
    fn a_posted_event_carries_the_producers_cycle() {
        let mut bus = PhysBus::new(1 << 20);
        bus.write32(0x7000, 0x8000);
        bus.write32(0x7004, 0);
        bus.write32(0x7008, 1);
        let mut ring = EventRing {
            table: 0x7000,
            segments: 1,
            cycle: true,
            ..Default::default()
        };

        let mut ev = Trb::default();
        ev.set_kind(kind::COMMAND_COMPLETION);
        ev.set_cycle(false); // whatever the caller left here is overwritten
        ring.push(&mut bus, ev);
        assert!(Trb::read(&bus, 0x8000).cycle(), "written with the ring's cycle");

        ring.push(&mut bus, ev);
        assert!(!Trb::read(&bus, 0x8000).cycle(), "the next lap inverts it");
    }

    /// The fields the controller reads out of a block, at the bit positions
    /// the specification puts them.
    #[test]
    fn the_control_fields_are_where_they_belong() {
        let mut t = Trb::default();
        t.set_kind(kind::ADDRESS_DEVICE);
        t.set_slot_id(7);
        t.set_endpoint_id(3);
        assert_eq!(t.kind(), kind::ADDRESS_DEVICE);
        assert_eq!(t.slot_id(), 7);
        assert_eq!(t.endpoint_id(), 3);
        // Setting one must not disturb the others.
        t.set_cycle(true);
        assert_eq!(t.kind(), kind::ADDRESS_DEVICE);
        assert_eq!(t.slot_id(), 7);
        assert!(t.cycle());
    }
}
