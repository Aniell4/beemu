//! I/O APIC.
//!
//! MMIO at 0xFEC00000 (4KB register space). The IOAPIC routes hardware
//! interrupts from devices to LAPICs. It has a redirection table with 24
//! entries (one per IRQ), each configuring the vector, delivery mode,
//! destination, and polarity.
//!
//! Access is via an indirect register scheme: write the register index to
//! IOREGSEL (offset 0x00), then read/write IOWIN (offset 0x10).
//!
//! Phase 3e implements the registers Linux needs: IOREGSEL, IOWIN, and the
//! redirection table entries (RT entries). Device IRQs are raised via
//! `irq(irq_number)` which looks up the RT entry and delivers the vector
//! to the LAPIC.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_mem::Mmio;
use crate::Device;

use crate::Lapic;

/// IOAPIC register offsets.
const IOREGSEL: u64 = 0x00;
const IOWIN: u64 = 0x10;

/// IOAPIC register indices (written to IOREGSEL).
const REG_ID: u8 = 0x00;
const REG_VERSION: u8 = 0x01;
const REG_ARB: u8 = 0x02;
/// Redirection table entries: registers 0x10-0x3F (2 registers per entry, 24 entries).
const RT_BASE: u8 = 0x10;

/// I/O APIC.
pub struct IoApic {
    /// Current register select (IOREGSEL value).
    reg_sel: u8,
    /// APIC ID (bits 24:27).
    id: u32,
    /// Redirection table: 24 entries, each 64-bit (low + high 32-bit registers).
    rt: [u64; 24],
    /// Shared LAPIC for delivering interrupts.
    lapic: Rc<RefCell<Lapic>>,
}

impl IoApic {
    /// MMIO base address.
    pub const BASE: u64 = 0xFEC00000;

    pub fn new(lapic: Rc<RefCell<Lapic>>) -> Self {
        Self {
            reg_sel: 0,
            id: 0,
            rt: [0; 24],
            lapic,
        }
    }

    /// Raise a hardware IRQ. Looks up the redirection table entry and
    /// delivers the vector to the LAPIC if the entry is unmasked.
    pub fn irq(&self, irq: u8) {
        if irq as usize >= 24 {
            return;
        }
        let entry = self.rt[irq as usize];
        // Bit 16 = mask. If masked, drop the interrupt.
        if entry & (1 << 16) != 0 {
            return;
        }
        let vector = (entry & 0xFF) as u8;
        // Deliver to LAPIC (simplified: always self-delivery on single-CPU).
        self.lapic.borrow_mut().pending_vector = Some(vector);
    }

    /// Read the currently selected register.
    fn read_reg(&self) -> u32 {
        match self.reg_sel {
            REG_ID => self.id << 24,
            REG_VERSION => 0x00170011, // version 0x11, max RT entry = 23 (0x17)
            REG_ARB => self.id << 24,
            r if (RT_BASE..RT_BASE + 48).contains(&r) => {
                // Redirection table entry. Each entry is 2 registers (low, high).
                let idx = ((r - RT_BASE) / 2) as usize;
                let is_high = (r - RT_BASE) & 1 != 0;
                if is_high {
                    (self.rt[idx] >> 32) as u32
                } else {
                    self.rt[idx] as u32
                }
            }
            _ => 0,
        }
    }

    /// Write the currently selected register.
    fn write_reg(&mut self, val: u32) {
        match self.reg_sel {
            REG_ID => self.id = (val >> 24) & 0x0F,
            r if (RT_BASE..RT_BASE + 48).contains(&r) => {
                let idx = ((r - RT_BASE) / 2) as usize;
                let is_high = (r - RT_BASE) & 1 != 0;
                if is_high {
                    self.rt[idx] = (self.rt[idx] & 0xFFFFFFFF) | ((val as u64) << 32);
                } else {
                    self.rt[idx] = (self.rt[idx] & !0xFFFFFFFF) | (val as u64);
                }
            }
            _ => {}
        }
    }
}

impl Mmio for IoApic {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        match offset {
            IOREGSEL => self.reg_sel as u64,
            IOWIN => self.read_reg() as u64,
            _ => 0,
        }
    }

    fn mmio_write(&mut self, offset: u64, _len: u8, val: u64) {
        match offset {
            IOREGSEL => self.reg_sel = val as u8,
            IOWIN => self.write_reg(val as u32),
            _ => {}
        }
    }
}

impl Device for IoApic {
    fn name(&self) -> &str {
        "I/O APIC"
    }
    fn reset(&mut self) {
        self.reg_sel = 0;
        self.id = 0;
        self.rt.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::Mmio;

    fn make_ioapic() -> (IoApic, Rc<RefCell<Lapic>>) {
        let lapic = Rc::new(RefCell::new(Lapic::new()));
        let ioapic = IoApic::new(lapic.clone());
        (ioapic, lapic)
    }

    #[test]
    fn version_register() {
        let (mut ioapic, _) = make_ioapic();
        ioapic.reg_sel = REG_VERSION;
        let v = ioapic.read_reg();
        assert_eq!(v & 0xFF, 0x11); // version
        assert_eq!((v >> 16) & 0xFF, 0x17); // max RT entry = 23
    }

    #[test]
    fn rt_entry_write_read() {
        let (mut ioapic, _) = make_ioapic();
        // Write RT entry 0 low: vector=0x20, delivery=fixed, dest=physical
        ioapic.mmio_write(IOREGSEL, 4, RT_BASE as u64);
        ioapic.mmio_write(IOWIN, 4, 0x20); // vector 0x20
        // Write RT entry 0 high: destination = LAPIC 0
        ioapic.mmio_write(IOREGSEL, 4, (RT_BASE + 1) as u64);
        ioapic.mmio_write(IOWIN, 4, 0);

        // Read back
        ioapic.mmio_write(IOREGSEL, 4, RT_BASE as u64);
        assert_eq!(ioapic.mmio_read(IOWIN, 4), 0x20);
    }

    #[test]
    fn irq_delivers_vector() {
        let (mut ioapic, lapic) = make_ioapic();
        // Program RT entry 2: vector 0x40, unmasked
        ioapic.mmio_write(IOREGSEL, 4, (RT_BASE + 4) as u64); // entry 2 low
        ioapic.mmio_write(IOWIN, 4, 0x40); // vector 0x40, not masked

        // Raise IRQ 2
        ioapic.irq(2);
        assert_eq!(lapic.borrow().pending_vector, Some(0x40));
    }

    #[test]
    fn masked_irq_dropped() {
        let (mut ioapic, lapic) = make_ioapic();
        // Program RT entry 0: vector 0x30, masked (bit 16)
        ioapic.mmio_write(IOREGSEL, 4, RT_BASE as u64);
        ioapic.mmio_write(IOWIN, 4, 0x30 | (1 << 16)); // masked

        ioapic.irq(0);
        assert_eq!(lapic.borrow().pending_vector, None);
    }

    #[test]
    fn id_read_write() {
        let (mut ioapic, _) = make_ioapic();
        ioapic.mmio_write(IOREGSEL, 4, REG_ID as u64);
        ioapic.mmio_write(IOWIN, 4, 0x02000000); // ID = 2
        ioapic.mmio_write(IOREGSEL, 4, REG_ID as u64);
        assert_eq!(ioapic.mmio_read(IOWIN, 4) >> 24, 2);
    }
}
