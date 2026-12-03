//! The chipset's I/O APIC, for a machine whose local APICs are in the
//! kernel and whose I/O APIC is not (a KVM split irqchip).
//!
//! The kernel's own I/O APIC is a version 0x11 part with no EOI register,
//! and it reads every redirection entry in the compatibility format. A
//! chipset's is version 0x20, and with interrupt remapping on, the operating
//! system writes its entries in the remappable format: an index into the
//! remapping table, not a destination. Windows' hypervisor would not enable
//! remapping on the kernel's part, and without remapping there is no DMA
//! protection and no VBS.
//!
//! A pin turns into a message, which is what the part does on the system
//! bus. The message is only recorded here: delivering it may mean looking
//! the index up in the remapping table, in guest memory, and that needs the
//! bus the machine holds, not the register access that asked. See
//! [`IoApic::take_messages`].

use beemu_mem::Mmio;

/// Where the part answers, and how much.
pub const BASE: u64 = 0xFEC0_0000;
pub const LEN: u64 = 0x1000;
pub const PINS: usize = 24;

const IOREGSEL: u64 = 0x00;
const IOWIN: u64 = 0x10;
/// Writing a vector here acknowledges it, as a broadcast EOI does.
const EOI: u64 = 0x40;

const REG_ID: u32 = 0x00;
const REG_VERSION: u32 = 0x01;
const REG_ARB: u32 = 0x02;
const REG_TABLE: u32 = 0x10;

/// Version 0x20, the one with the EOI register; entries 0 to 23.
const VERSION: u32 = 0x20 | ((PINS as u32 - 1) << 16);

// Redirection entry fields.
const VECTOR: u64 = 0xFF;
const DELIVERY_MODE: u64 = 0x7 << 8;
const DEST_LOGICAL: u64 = 1 << 11;
const DELIVERY_STATUS: u64 = 1 << 12;
const REMOTE_IRR: u64 = 1 << 14;
const LEVEL: u64 = 1 << 15;
const MASKED: u64 = 1 << 16;
/// Remappable format: the entry names a remapping table index.
const REMAPPABLE: u64 = 1 << 48;
/// What software may write; the delivery status and remote IRR are the
/// part's.
const WRITABLE: u64 = !(DELIVERY_STATUS | REMOTE_IRR);

/// Lowest-priority delivery: the redirection hint is set in the message.
const LOWEST_PRIORITY: u64 = 1 << 8;

/// An interrupt message, as the part puts it on the bus: the address and
/// data of a write to the interrupt window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Message {
    pub pin: u8,
    pub address: u64,
    pub data: u32,
}

pub struct IoApic {
    select: u32,
    id: u32,
    table: [u64; PINS],
    /// Who is driving each pin, a bit per source: a shared line is asserted
    /// while any of them holds it.
    held: [u8; PINS],
    /// Level-triggered pins delivered and not yet acknowledged.
    remote_irr: u32,
    /// Edges that arrived on a masked pin, delivered when it is unmasked.
    pending_edge: u32,
    outbox: Vec<Message>,
    /// A redirection entry changed, so the routes that tell the kernel which
    /// vectors to report the EOI of are stale.
    routes_stale: bool,
    /// Sources that only report an assertion, not its end — a passed-through
    /// card's line, which the host masks when it fires. An EOI on their pin
    /// lets go of them and reports it, so the host can unmask the line; if
    /// the card still wants service it fires again.
    resample: [u8; PINS],
    resampled: Vec<(usize, u8)>,
}

impl Default for IoApic {
    fn default() -> Self {
        Self::new()
    }
}

impl IoApic {
    pub fn new() -> Self {
        Self {
            select: 0,
            id: 0,
            // Every pin comes out of reset masked.
            table: [MASKED; PINS],
            held: [0; PINS],
            remote_irr: 0,
            pending_edge: 0,
            outbox: Vec::new(),
            routes_stale: true,
            resample: [0; PINS],
            resampled: Vec::new(),
        }
    }

    /// Treat `source` on `pin` as a line that is resampled on EOI (see
    /// `resample`).
    pub fn resample_on_eoi(&mut self, pin: usize, source: u8) {
        if pin < PINS {
            self.resample[pin] |= 1 << source;
        }
    }

    /// The (pin, source) pairs let go of by an EOI since the last call.
    pub fn take_resampled(&mut self) -> Vec<(usize, u8)> {
        std::mem::take(&mut self.resampled)
    }

    /// Drive `pin` for `source`. Sources on one pin are or-ed, as a shared
    /// line is: it drops only when the last of them lets go.
    pub fn set_line(&mut self, pin: usize, source: u8, level: bool) {
        if pin >= PINS {
            return;
        }
        let was = self.held[pin] != 0;
        if level {
            self.held[pin] |= 1 << source;
        } else {
            self.held[pin] &= !(1 << source);
        }
        let now = self.held[pin] != 0;
        let entry = self.table[pin];
        if entry & LEVEL != 0 {
            if now {
                self.try_level(pin);
            }
        } else if now && !was {
            if entry & MASKED != 0 {
                self.pending_edge |= 1 << pin;
            } else {
                self.deliver(pin);
            }
        }
    }

    /// Deliver a level-triggered pin if it is asserted, unmasked, and not
    /// still waiting for its last delivery to be acknowledged.
    fn try_level(&mut self, pin: usize) {
        let entry = self.table[pin];
        if self.held[pin] != 0 && entry & MASKED == 0 && self.remote_irr & (1 << pin) == 0 {
            self.remote_irr |= 1 << pin;
            self.deliver(pin);
        }
    }

    fn deliver(&mut self, pin: usize) {
        let (address, data) = self.message(pin);
        self.outbox.push(Message { pin: pin as u8, address, data });
    }

    /// The message an entry sends.
    ///
    /// Compatibility format: the destination, its mode and the vector, as
    /// the processor's interrupt window reads them. Remappable format: an
    /// index into the remapping table and the format bit, which only the
    /// remapping unit can turn into a destination.
    pub fn message(&self, pin: usize) -> (u64, u32) {
        let entry = self.table[pin];
        let vector = (entry & VECTOR) as u32;
        let level = entry & LEVEL != 0;
        let trigger = if level { (1 << 15) | (1 << 14) } else { 0 };
        if entry & REMAPPABLE != 0 {
            let index = ((entry >> 49) & 0x7FFF) | (((entry >> 11) & 1) << 15);
            let address =
                0xFEE0_0000 | ((index & 0x7FFF) << 5) | (1 << 4) | (((index >> 15) & 1) << 2);
            return (address, vector | trigger);
        }
        let dest = (entry >> 56) & 0xFF;
        let logical = u64::from(entry & DEST_LOGICAL != 0);
        let hint = u64::from(entry & DELIVERY_MODE == LOWEST_PRIORITY);
        let address = 0xFEE0_0000 | (dest << 12) | (hint << 3) | (logical << 2);
        let mode = ((entry & DELIVERY_MODE) >> 8) as u32;
        (address, vector | (mode << 8) | trigger)
    }

    /// The messages raised since the last call, to be delivered by whoever
    /// holds the bus.
    pub fn take_messages(&mut self) -> Vec<Message> {
        std::mem::take(&mut self.outbox)
    }

    /// Whether the routes standing for the pins need building again, and
    /// clear the mark.
    pub fn take_routes_stale(&mut self) -> bool {
        std::mem::take(&mut self.routes_stale)
    }

    /// The message of every unmasked pin, for the routes the kernel reads
    /// to learn which vectors' EOIs to report.
    pub fn routes(&self) -> Vec<Message> {
        (0..PINS)
            .filter(|&p| self.table[p] & MASKED == 0)
            .map(|p| {
                let (address, data) = self.message(p);
                Message { pin: p as u8, address, data }
            })
            .collect()
    }

    /// The pin's whole entry, with the part's own status bits.
    pub fn entry(&self, pin: usize) -> u64 {
        let remote = if self.remote_irr & (1 << pin) != 0 { REMOTE_IRR } else { 0 };
        self.table[pin] | remote
    }

    /// Which sources hold each asserted pin, for the log.
    pub fn held(&self) -> [u8; PINS] {
        self.held
    }

    /// An EOI for `vector`: every level-triggered pin waiting on it may go
    /// again, and does at once if it is still asserted.
    pub fn eoi(&mut self, vector: u8) {
        if beemu_mem::debug_flag!("BEEMU_IRQDBG") {
            eprintln!("beemu: ioapic eoi {vector:#x} remote_irr={:#x}", self.remote_irr);
        }
        for pin in 0..PINS {
            let entry = self.table[pin];
            if self.remote_irr & (1 << pin) != 0 && (entry & VECTOR) as u8 == vector {
                self.remote_irr &= !(1 << pin);
                for source in 0..8 {
                    let bit = 1 << source;
                    if self.resample[pin] & self.held[pin] & bit != 0 {
                        self.held[pin] &= !bit;
                        self.resampled.push((pin, source));
                    }
                }
                self.try_level(pin);
            }
        }
    }

    fn read_register(&self) -> u32 {
        match self.select {
            REG_ID => self.id << 24,
            REG_VERSION => VERSION,
            REG_ARB => self.id << 24,
            r if (REG_TABLE..REG_TABLE + 2 * PINS as u32).contains(&r) => {
                let pin = ((r - REG_TABLE) / 2) as usize;
                let entry = self.entry(pin);
                if (r - REG_TABLE) & 1 == 1 {
                    (entry >> 32) as u32
                } else {
                    entry as u32
                }
            }
            _ => 0,
        }
    }

    fn write_register(&mut self, value: u32) {
        match self.select {
            REG_ID => self.id = (value >> 24) & 0xF,
            r if (REG_TABLE..REG_TABLE + 2 * PINS as u32).contains(&r) => {
                let pin = ((r - REG_TABLE) / 2) as usize;
                let old = self.table[pin];
                let new = if (r - REG_TABLE) & 1 == 1 {
                    (old & 0xFFFF_FFFF) | (u64::from(value) << 32)
                } else {
                    (old & !0xFFFF_FFFF) | u64::from(value)
                };
                self.table[pin] = new & WRITABLE;
                self.routes_stale = true;
                // Switching a pin to edge-triggered forgets an unacknowledged
                // delivery: there is nothing left to acknowledge.
                if new & LEVEL == 0 {
                    self.remote_irr &= !(1 << pin);
                }
                if old & MASKED != 0 && new & MASKED == 0 {
                    if new & LEVEL != 0 {
                        self.try_level(pin);
                    } else if self.pending_edge & (1 << pin) != 0 {
                        self.pending_edge &= !(1 << pin);
                        self.deliver(pin);
                    }
                }
            }
            _ => {}
        }
    }
}

impl Mmio for IoApic {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        match offset {
            IOREGSEL => u64::from(self.select),
            IOWIN => u64::from(self.read_register()),
            _ => 0,
        }
    }

    fn mmio_write(&mut self, offset: u64, _len: u8, value: u64) {
        match offset {
            IOREGSEL => self.select = value as u32 & 0xFF,
            IOWIN => self.write_register(value as u32),
            EOI => self.eoi(value as u8),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(io: &mut IoApic, pin: u32, entry: u64) {
        io.mmio_write(IOREGSEL, 4, u64::from(REG_TABLE + 2 * pin + 1));
        io.mmio_write(IOWIN, 4, entry >> 32);
        io.mmio_write(IOREGSEL, 4, u64::from(REG_TABLE + 2 * pin));
        io.mmio_write(IOWIN, 4, entry & 0xFFFF_FFFF);
    }

    #[test]
    fn it_is_a_version_0x20_part_with_24_entries() {
        let mut io = IoApic::new();
        io.mmio_write(IOREGSEL, 4, u64::from(REG_VERSION));
        assert_eq!(io.mmio_read(IOWIN, 4), 0x0017_0020);
    }

    /// A level pin is delivered once, held off until acknowledged, and
    /// delivered again on the EOI if it is still asserted.
    #[test]
    fn a_level_pin_waits_for_its_eoi() {
        let mut io = IoApic::new();
        program(&mut io, 10, 0x51 | LEVEL | (2u64 << 56));
        io.set_line(10, 0, true);
        let m = io.take_messages();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].address, 0xFEE0_2000, "physical destination 2");
        assert_eq!(m[0].data, 0x51 | (1 << 15) | (1 << 14), "level, asserted");
        assert_ne!(io.entry(10) & REMOTE_IRR, 0);

        io.set_line(10, 0, true);
        assert!(io.take_messages().is_empty(), "not again before the EOI");
        io.mmio_write(EOI, 4, 0x51);
        assert_eq!(io.take_messages().len(), 1, "still asserted: again");
        io.set_line(10, 0, false);
        io.eoi(0x51);
        assert!(io.take_messages().is_empty(), "released: nothing more");
        assert_eq!(io.entry(10) & REMOTE_IRR, 0);
    }

    /// Two sources on one line: it stays asserted until both let go.
    #[test]
    fn a_shared_line_is_held_by_either_source() {
        let mut io = IoApic::new();
        program(&mut io, 10, 0x60 | LEVEL);
        io.set_line(10, 0, true);
        io.set_line(10, 1, true);
        io.set_line(10, 0, false);
        io.take_messages();
        io.eoi(0x60);
        assert_eq!(io.take_messages().len(), 1, "the second source still holds it");
    }

    /// A passed-through card's line is let go of on the EOI and reported,
    /// while a device that holds its own level keeps the line up.
    #[test]
    fn a_resampled_source_is_released_by_the_eoi() {
        let mut io = IoApic::new();
        program(&mut io, 10, 0x61 | LEVEL);
        io.resample_on_eoi(10, 1);
        io.set_line(10, 1, true);
        assert_eq!(io.take_messages().len(), 1);
        io.eoi(0x61);
        assert_eq!(io.take_resampled(), vec![(10, 1)]);
        assert!(io.take_messages().is_empty(), "released: no redelivery");

        io.set_line(10, 0, true);
        io.set_line(10, 1, true);
        io.take_messages();
        io.eoi(0x61);
        assert_eq!(io.take_resampled(), vec![(10, 1)]);
        assert_eq!(io.take_messages().len(), 1, "the device still holds it");
    }

    #[test]
    fn an_edge_on_a_masked_pin_arrives_when_unmasked() {
        let mut io = IoApic::new();
        program(&mut io, 2, 0x30 | MASKED);
        io.set_line(2, 0, true);
        io.set_line(2, 0, false);
        assert!(io.take_messages().is_empty());
        program(&mut io, 2, 0x30);
        assert_eq!(io.take_messages().len(), 1);
    }

    /// A remappable entry sends its index and the format bit, with the
    /// index's top bit in the address's bit 2.
    #[test]
    fn a_remappable_entry_sends_its_index() {
        let mut io = IoApic::new();
        let index: u64 = 0x8005;
        let entry = 0x70 | LEVEL | REMAPPABLE | ((index & 0x7FFF) << 49) | ((index >> 15) << 11);
        program(&mut io, 3, entry);
        let (address, data) = io.message(3);
        assert_eq!(address, 0xFEE0_0000 | (5 << 5) | (1 << 4) | (1 << 2));
        assert_eq!(data & 0xFF, 0x70);
    }

    #[test]
    fn writes_leave_the_status_bits_alone_and_mark_the_routes() {
        let mut io = IoApic::new();
        io.take_routes_stale();
        program(&mut io, 5, 0x40 | REMOTE_IRR | DELIVERY_STATUS);
        assert_eq!(io.entry(5) & (REMOTE_IRR | DELIVERY_STATUS), 0);
        assert!(io.take_routes_stale());
        assert_eq!(io.routes().len(), 1, "only the unmasked pin has a route");
    }
}
