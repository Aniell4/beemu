//! The chipset's DMA remapping unit.
//!
//! A VT-d unit is what lets an operating system's DMA guard say which physical
//! pages a device may reach. Without one the guest sees every card as able to
//! write anywhere, and a modern Windows says so in its own device-security
//! report before any application is started.
//!
//! What is modelled is the unit's register file, the requester-to-context
//! lookup, and the second-level page tables devices are translated through.
//! A device model hands its accesses to [`DmaBus`], which walks the guest's
//! tables with the device's own requester identifier: a card can only reach
//! what its context entry maps, exactly as on the chipset. Requests from a
//! card with no context entry fault and reach nothing.
//!
//! Interrupt remapping is not offered (see [`Iommu::ecap`] for what happened
//! when it was): the I/O APIC is KVM's, in the kernel, and cannot look its
//! entries up in a remapping table. Translation is done
//! afresh per access, so there is no cache to invalidate, but the invalidation
//! queue is still read: its wait descriptors are how software learns the
//! queue ahead of them is done, and they must be carried out (see
//! [`Iommu::service`]).
//!
//! A passed-through card is deliberately left out of the DMAR's device
//! scopes: its DMA is resolved by the host's own IOMMU into host memory
//! before beemu ever sees it, so translating it again against a guest table
//! would send it to the wrong place.

use beemu_mem::{Bus, Mmio};
use std::cell::RefCell;
use std::rc::Rc;

/// Where the unit's registers are. Clear of the LAPIC, the HPET, the TPM's
/// control area and the x2APIC window, and inside the chipset's fixed MMIO
/// range.
pub const BASE: u64 = 0xFED9_0000;
pub const LEN: u64 = 0x1000;

/// Requester identifiers of the devices that do DMA. A requester is
/// `bus << 8 | devfn`, the same number PCI configuration calls the device.
pub const RID_DISPLAY: u16 = 0x0010; // 00:02.0
pub const RID_XHCI: u16 = 0x00A0; // 00:14.0
pub const RID_AHCI: u16 = 0x00B8; // 00:17.0
pub const RID_HDA: u16 = 0x00FB; // 00:1F.3
pub const RID_E1000: u16 = 0x0200; // 02:00.0, behind 00:1C.0
pub const RID_NVME: u16 = 0x0300; // 03:00.0, behind 00:1D.0

// Register offsets, from the VT-d specification's register file.
const VER: u64 = 0x00;
const CAP: u64 = 0x08;
const ECAP: u64 = 0x10;
const GCMD: u64 = 0x18;
const GSTS: u64 = 0x1C;
const RTADDR: u64 = 0x20;
const CCMD: u64 = 0x28;
const FSTS: u64 = 0x34;
const FECTL: u64 = 0x38;
const FEDATA: u64 = 0x3C;
const FEADDR: u64 = 0x40;
const FEUADDR: u64 = 0x48;
const PMEN: u64 = 0x64;
const PLMBASE: u64 = 0x68;
const PLMLIMIT: u64 = 0x6C;
const PHMBASE: u64 = 0x70;
const PHMBASE_HI: u64 = PHMBASE + 4;
const PHMLIMIT: u64 = 0x78;
const PHMLIMIT_HI: u64 = PHMLIMIT + 4;
/// PMEN: enable protected memory (written), and its status (read).
const PMEN_EPM: u32 = 1 << 31;
const PMEN_PRS: u32 = 1 << 0;
/// Protected regions are programmed in megabytes.
const PMR_GRANULE: u64 = 0xF_FFFF;
const IQH: u64 = 0x80;
const IQT: u64 = 0x88;
const IQA: u64 = 0x90;
const ICS: u64 = 0x9C;
const IRTA: u64 = 0xB8;
const PQA: u64 = 0xC0;
// The IOTLB and fault-recording registers sit where the board's unit has
// them, clear of 0x100-0x21F: that block is the unit's memory-type
// registers, which Windows' hypervisor programs whether or not they are
// implemented (on the board they read zero, as here). At 0x100 and 0x200
// its writes landed on the IOTLB and fault registers.
const IVA: u64 = 0x500;
const IOTLB: u64 = 0x508;
/// The one fault-recording register, 128 bits: the faulting page, then the
/// source, reason and type, with the Fault bit at the top.
const FAULT_RECORDS: u64 = 0x400;
const FAULT_RECORD_PAGE_HI: u64 = FAULT_RECORDS + 4;
const FAULT_RECORD_HI: u64 = FAULT_RECORDS + 8;
const FAULT_RECORD_TOP: u64 = FAULT_RECORDS + 12;

// The high halves of the 64-bit registers. A match pattern cannot be an
// arithmetic expression, and the machine may deliver either half.
const CAP_HI: u64 = CAP + 4;
const ECAP_HI: u64 = ECAP + 4;
const CCMD_HI: u64 = CCMD + 4;
const FEADDR_HI: u64 = FEADDR + 4;
const RTADDR_HI: u64 = RTADDR + 4;
const IQA_HI: u64 = IQA + 4;
const IRTA_HI: u64 = IRTA + 4;
const PQA_HI: u64 = PQA + 4;
const IVA_HI: u64 = IVA + 4;
const IOTLB_HI: u64 = IOTLB + 4;

// Global command bits.
const GCMD_TE: u32 = 1 << 31; // translation enable
const GCMD_SRTP: u32 = 1 << 30; // set root table pointer
const GCMD_QIE: u32 = 1 << 26; // invalidation queue enable
const GCMD_IRE: u32 = 1 << 25; // interrupt remapping enable
const GCMD_SIRTP: u32 = 1 << 24; // set interrupt remap table pointer
const GCMD_CFI: u32 = 1 << 23; // compatibility format interrupt

// Global status bits.
const GSTS_TES: u32 = 1 << 31;
// Interrupt remapping's status sits in the same bit as its command (25).
// It was at 27, which is the write-buffer flush status: Windows 11 sets
// IRE, polls for bit 25 a hundred thousand times and then stops with
// HAL_INITIALIZATION_FAILED (0x5C, 0x500, 0x2000000, ...) before its other
// processors are started — a black screen under the boot logo.
const GSTS_IRTES: u32 = 1 << 25;
const GSTS_QIES: u32 = 1 << 26;
// The "set pointer" and compatibility-format commands complete into status
// bits of their own. An operating system writes the command and polls for
// one of these before it goes on.
const GSTS_SRS: u32 = 1 << 30;
const GSTS_SIRTPS: u32 = 1 << 24;
const GSTS_CFIS: u32 = 1 << 23;

// Fault status. PPF says a fault record holds a fault and follows the
// record's Fault bit; PFO says one arrived while it was full. The
// queue-error bits (IQE, ICE, ITE) are cleared by writing one, as PFO is.
//
// A fault used to be reported as PFO with its details written into
// FEADDR, the address the fault *interrupt* is sent to: the hypervisor that
// had just programmed that address read back an overflow and a different
// address.
const FSTS_PFO: u32 = 1 << 0;
const FSTS_PPF: u32 = 1 << 1;
const FSTS_W1C: u32 = FSTS_PFO | (1 << 4) | (1 << 5) | (1 << 6);
// Fault event control: the interrupt mask, and the pending bit the unit
// sets when a fault is recorded.
const FECTL_IM: u32 = 1 << 31;
const FECTL_IP: u32 = 1 << 30;

/// Fault reasons, in the architecture's encoding.
pub const FAULT_ROOT: u32 = 0x1; // the root entry is not present
pub const FAULT_CONTEXT: u32 = 0x2; // the context entry is not present
pub const FAULT_WRITE: u32 = 0x5; // a write to a page without write permission
pub const FAULT_PRESENT: u32 = 0x6; // a read through a page that is not present
const FAULT_IRT_INDEX: u32 = 0x21; // a remapped interrupt's index is past the table
const FAULT_IRTE_ABSENT: u32 = 0x22; // its table entry is not present
const FAULT_COMPAT_BLOCKED: u32 = 0x25; // a compatibility-format interrupt, not allowed

// The invalidation queue. Head and tail are byte offsets of 128-bit
// descriptors (bits 18:4); the queue is 2^QS pages long.
const IQ_OFFSET: u64 = 0x7_FFF0;
const IQ_DESCRIPTOR: u64 = 16;
const IQA_QS: u64 = 0x7;
const IQA_BASE: u64 = 0x000F_FFFF_FFFF_F000;
// The invalidation wait descriptor: type 5, with "write the status data to
// the status address" (SW) and "raise the completion" (IF) flags.
const INV_WAIT: u64 = 5;
const INV_IEC: u64 = 4;
const INV_WAIT_IF: u64 = 1 << 4;
const INV_WAIT_SW: u64 = 1 << 5;
// Invalidation completion status: a wait descriptor with IF completed.
const ICS_IWC: u32 = 1 << 0;

const ADDR: u64 = 0x000F_FFFF_FFFF_F000;
const PRESENT: u64 = 1;
const WRITABLE: u64 = 1 << 1;
const LARGE: u64 = 1 << 7;

/// The unit's state.
pub struct Iommu {
    /// For `BEEMU_DMATRACE`: the pages already reported, so each is
    /// reported once.
    traced: std::collections::HashSet<(u16, u64, Option<u64>)>,
    gcmd: u32,
    fsts: u32,
    fectl: u32,
    /// The fault-recording register, low and high halves.
    fault_record: (u64, u64),
    root: u64,
    irta: u64,
    iqa: u64,
    iqh: u64,
    iqt: u64,
    /// The tail was written past the head, and the descriptors between them
    /// are waiting for a bus to be read through.
    queued: bool,
    ics: u32,
    pqa: u64,
    pmen: u64,
    /// The protected low and high memory regions, as base and limit.
    plm: (u32, u32),
    phm: (u64, u64),
    feedata: u32,
    feaddr: u64,
    feuaddr: u32,
    /// An invalidation was written and has completed. Nothing is cached, so
    /// the completion is immediate and the status stays set.
    inval_pending: bool,
    /// Completion bits of the pointer-setting commands, set when written and
    /// kept until the next reset, as the unit does.
    srs: bool,
    sirtps: bool,
    cfis: bool,
    /// The interrupt remapping table in force: IRTA as it was when software
    /// last set the table pointer.
    irt: u64,
    /// Whether the unit offers interrupt remapping. Only a machine whose I/O
    /// APIC is beemu's can honour it; see `crate::ioapic`.
    remapping: bool,
    /// Something a remapped interrupt depends on changed — the table, the
    /// enables, or an invalidation of the interrupt entry cache — and the
    /// routes built from it must be built again.
    irq_routes_stale: bool,
}

impl Default for Iommu {
    fn default() -> Self {
        Self::new()
    }
}

impl Iommu {
    pub fn new() -> Self {
        Self {
            gcmd: 0,
            fsts: 0,
            // The fault event starts masked, as the unit comes out of reset.
            fectl: FECTL_IM,
            fault_record: (0, 0),
            root: 0,
            irta: 0,
            iqa: 0,
            iqh: 0,
            iqt: 0,
            queued: false,
            ics: 0,
            pqa: 0,
            pmen: 0,
            plm: (0, 0),
            phm: (0, 0),
            feedata: 0,
            feaddr: 0,
            feuaddr: 0,
            inval_pending: false,
            traced: std::collections::HashSet::new(),
            srs: false,
            sirtps: false,
            cfis: false,
            irt: 0,
            remapping: false,
            irq_routes_stale: false,
        }
    }

    fn enabled(&self) -> bool {
        self.gcmd & GCMD_TE != 0
    }

    /// Offer interrupt remapping. Only for a machine whose I/O APIC is
    /// beemu's and which delivers every interrupt message through
    /// [`Iommu::remap`].
    pub fn offer_interrupt_remapping(&mut self) {
        self.remapping = true;
    }

    /// Whether interrupt remapping is offered.
    pub fn remaps_interrupts(&self) -> bool {
        self.remapping
    }

    /// Whether the routes built from remapped messages need building again,
    /// and clear the mark.
    pub fn take_irq_routes_stale(&mut self) -> bool {
        std::mem::take(&mut self.irq_routes_stale)
    }

    /// Turn an interrupt message, as a device or the I/O APIC writes it, into
    /// the one the processors receive. `None` means the unit blocked it, and
    /// the reason is in the fault record.
    ///
    /// Remapping off, the message goes through as it is. On, a remappable
    /// message names an entry in the table (its index in the address, plus
    /// the data's sub-handle when the address says so), and the entry holds
    /// the destination, vector, delivery and trigger mode; a compatibility
    /// message goes through only if software allowed them (GCMD.CFI).
    ///
    /// The destination comes back as KVM's x2APIC form takes it: low eight
    /// bits where an xAPIC message has them, the rest in the address's upper
    /// half. With extended interrupt mode off only the eight bits exist.
    ///
    /// Source validation is not done: every message here comes from the
    /// device it says, so the check could only ever pass.
    pub fn remap(&mut self, bus: &dyn Bus, address: u64, data: u32, source: u16) -> Option<(u64, u32)> {
        const FORMAT_REMAPPABLE: u64 = 1 << 4;
        const SUB_HANDLE_VALID: u64 = 1 << 3;
        const EIME: u64 = 1 << 11;
        if !self.remapping || self.gcmd & GCMD_IRE == 0 {
            return Some((address, data));
        }
        if address & FORMAT_REMAPPABLE == 0 {
            if self.cfis {
                return Some((address, data));
            }
            self.record(source, FAULT_COMPAT_BLOCKED, 0, true);
            return None;
        }
        let mut index = ((address >> 5) & 0x7FFF) | (((address >> 2) & 1) << 15);
        if address & SUB_HANDLE_VALID != 0 {
            index += u64::from(data & 0xFFFF);
        }
        let entries = 1u64 << ((self.irt & 0xF) + 1);
        if index >= entries {
            self.record(source, FAULT_IRT_INDEX, index << 48, true);
            return None;
        }
        let at = (self.irt & ADDR) + index * 16;
        let entry = self.read_table(bus, at);
        if entry & 1 == 0 {
            self.record(source, FAULT_IRTE_ABSENT, index << 48, true);
            return None;
        }
        let dest_mode = (entry >> 2) & 1;
        let hint = (entry >> 3) & 1;
        let level = (entry >> 4) & 1;
        let delivery = ((entry >> 5) & 0x7) as u32;
        let vector = ((entry >> 16) & 0xFF) as u32;
        let dest = if self.irt & EIME != 0 {
            entry >> 32
        } else {
            (entry >> 40) & 0xFF
        };
        let address = 0xFEE0_0000
            | ((dest & 0xFF) << 12)
            | (hint << 3)
            | (dest_mode << 2)
            | ((dest & 0xFFFF_FF00) << 32);
        let trigger = if level != 0 { (1 << 15) | (1 << 14) } else { 0 };
        Some((address, vector | (delivery << 8) | trigger))
    }

    /// Descriptors were queued and have not been carried out yet.
    pub fn wants_service(&self) -> bool {
        self.queued
    }

    /// Carry out the invalidation queue from the head to the tail.
    ///
    /// Only wait descriptors have anything to do — nothing is cached, so
    /// every other invalidation is complete as soon as it is queued. But a
    /// wait descriptor with SW set is the operating system's only signal that
    /// the queue has been processed: it writes a status word into memory and
    /// spins on that word. Windows 11's kernel does this before it starts its
    /// other processors, and with the queue merely drained (head moved to
    /// tail, nothing written) it sat at the logo forever on one processor,
    /// making no device accesses at all.
    pub fn service(&mut self, bus: &mut dyn Bus) {
        if !std::mem::take(&mut self.queued) {
            return;
        }
        let base = self.iqa & IQA_BASE;
        let len = 0x1000u64 << (self.iqa & IQA_QS);
        let mut head = self.iqh & IQ_OFFSET;
        let tail = self.iqt & IQ_OFFSET;
        // At most one pass round the queue, whatever the registers say.
        for _ in 0..len / IQ_DESCRIPTOR {
            if head == tail || base == 0 {
                break;
            }
            let lo = self.read_table(bus, base + head);
            let hi = self.read_table(bus, base + head + 8);
            if lo & 0xF == INV_WAIT && (lo >> 9) & 0x7 == 0 {
                if lo & INV_WAIT_SW != 0 {
                    bus.write32(hi & !0x3, (lo >> 32) as u32);
                }
                if lo & INV_WAIT_IF != 0 {
                    self.ics |= ICS_IWC;
                }
            }
            // An interrupt entry cache invalidation: software changed the
            // remapping table and says so. Nothing here caches entries, but
            // the routes the kernel holds were built from them.
            if lo & 0xF == INV_IEC {
                self.irq_routes_stale = true;
            }
            head = (head + IQ_DESCRIPTOR) % len;
        }
        self.iqh = head;
    }

    fn fault(&mut self, requester: u16, reason: u32, iova: u64, write: bool) -> Option<u64> {
        self.record(requester, reason, iova, write);
        None
    }

    /// A miss on the way *to* a context. DMA can be in flight while the
    /// operating system programs the unit, so the access is let through
    /// unchanged rather than dropped; the fault is still recorded, as the
    /// hardware would record it.
    fn untranslated(&mut self, requester: u16, reason: u32, iova: u64, write: bool) -> Option<u64> {
        self.record(requester, reason, iova, write);
        Some(iova)
    }

    /// Fill the fault-recording register, or note the overflow if it still
    /// holds a fault software has not cleared. A recorded fault raises the
    /// fault event's pending bit; the interrupt itself is not sent, so
    /// software sees faults by reading the status, as it does with the
    /// event masked.
    fn record(&mut self, requester: u16, reason: u32, iova: u64, write: bool) {
        const FAULT: u64 = 1 << 63;
        const READ: u64 = 1 << 62;
        if self.fault_record.1 & FAULT != 0 {
            self.fsts |= FSTS_PFO;
        } else {
            let kind = if write { 0 } else { READ };
            self.fault_record = (
                iova & ADDR,
                FAULT | kind | (u64::from(reason) << 32) | u64::from(requester),
            );
            self.fectl |= FECTL_IP;
        }
        if beemu_mem::debug_flag!("BEEMU_IOMMUDBG") {
            eprintln!("beemu: iommu fault {reason} rid={requester:#06x} at {iova:#x}");
        }
    }

    /// Whether an untranslated access falls in an enabled protected region.
    /// A region whose limit is below its base is empty.
    fn protected(&self, addr: u64) -> bool {
        if self.pmen as u32 & PMEN_EPM == 0 {
            return false;
        }
        let low = (u64::from(self.plm.0), u64::from(self.plm.1) | PMR_GRANULE);
        let high = (self.phm.0, self.phm.1 | PMR_GRANULE);
        [low, high].iter().any(|&(base, limit)| base <= limit && (base..=limit).contains(&addr))
    }

    fn read_table(&self, bus: &dyn Bus, at: u64) -> u64 {
        u64::from(bus.read32(at)) | (u64::from(bus.read32(at + 4)) << 32)
    }

    /// Translate a device's address. `None` means the access faulted; the
    /// caller drops a write or reads zeroes, as an aborted DMA does.
    pub fn translate(
        &mut self,
        bus: &dyn Bus,
        requester: u16,
        iova: u64,
        write: bool,
    ) -> Option<u64> {
        let to = self.resolve(bus, requester, iova, write);
        // `BEEMU_DMATRACE`: each page a device reaches for, once, and where
        // it was sent. A device reading the wrong page reads plausible
        // nothing, and no register anywhere says so.
        // The sound card's in full, for being few; the rest only where the
        // address was changed or refused, or the disk's alone would fill it.
        if beemu_mem::debug_flag!("BEEMU_DMATRACE")
            && (requester == RID_HDA || to != Some(iova))
            && self.traced.len() < 4096
        {
            let page = (requester, iova >> 12, to.map(|p| p >> 12));
            if self.traced.insert(page) {
                eprintln!(
                    "beemu: dma rid={requester:#06x} {iova:#x} -> {} (unit {}, {})",
                    to.map_or("fault".into(), |p| format!("{p:#x}")),
                    if self.enabled() { "on" } else { "off" },
                    if write { "write" } else { "read" },
                );
            }
        }
        to
    }

    fn resolve(&mut self, bus: &dyn Bus, requester: u16, iova: u64, write: bool) -> Option<u64> {
        if !self.enabled() {
            // Untranslated DMA is still kept out of the protected regions:
            // that is what lets a hypervisor shield its own memory before it
            // has built any page tables. The access is blocked without a
            // fault record, as the unit blocks it.
            if self.protected(iova) {
                return None;
            }
            return Some(iova);
        }
        let bus_no = (requester >> 8) as u64;
        let devfn = (requester & 0xFF) as u64;

        let root = self.read_table(bus, self.root + bus_no * 16);
        if root & PRESENT == 0 {
            return self.untranslated(requester, FAULT_ROOT, iova, write);
        }
        let context_base = root & ADDR;
        let context_lo = self.read_table(bus, context_base + devfn * 16);
        if context_lo & PRESENT == 0 {
            return self.untranslated(requester, FAULT_CONTEXT, iova, write);
        }
        // Translation type 2 is pass-through: the device sees physical
        // addresses directly.
        if (context_lo >> 2) & 3 == 2 {
            return Some(iova);
        }
        // The address width is in the high half. One is three levels, two
        // four, three five.
        let context_hi = self.read_table(bus, context_base + devfn * 16 + 8);
        let aw = context_hi & 0x7;
        let levels: u32 = 2 + aw.clamp(1, 3) as u32;
        self.walk(bus, requester, context_lo & ADDR, levels, iova, write)
    }

    fn walk(
        &mut self,
        bus: &dyn Bus,
        requester: u16,
        mut table: u64,
        levels: u32,
        iova: u64,
        write: bool,
    ) -> Option<u64> {
        let mut level = levels;
        while level > 0 {
            let shift = 12 + (level - 1) * 9;
            let index = (iova >> shift) & 0x1FF;
            let entry = self.read_table(bus, table + index * 8);
            if entry & PRESENT == 0 {
                let reason = if write { FAULT_WRITE } else { FAULT_PRESENT };
                return self.fault(requester, reason, iova, write);
            }
            if write && entry & WRITABLE == 0 {
                return self.fault(requester, FAULT_WRITE, iova, write);
            }
            if level == 1 || entry & LARGE != 0 {
                let mask = (1u64 << shift) - 1;
                return Some((entry & ADDR & !mask) | (iova & mask));
            }
            table = entry & ADDR;
            level -= 1;
        }
        None
    }

    fn cap(&self) -> u64 {
        // What this board's own unit reports (cap d2008c40660462 on the
        // B560 host), less nothing: 256 domains, protected low and high
        // memory, four-level tables only, a 39-bit guest address, zero-length
        // reads, 2 MiB and 1 GiB pages, page-selective invalidation up to
        // 2^18 pages, and read and write draining. Only the fault-recording
        // offset is this model's own; its place is the unit's to choose.
        //
        // The first model offered far less, and Windows' hypervisor read CAP
        // and ECAP once and never touched the unit again: "I/O remapping:
        // hardware present, enabled false", so no DMA protection and no VBS.
        //
        // Caching mode stays clear: chipsets do not set it, and nothing here
        // caches. Large pages are walked (`walk` stops at any LARGE entry);
        // invalidations of any size are complete at once, for the same
        // reason; draining has nothing in flight to wait for.
        const ND_256: u64 = 2;
        const PLMR: u64 = 1 << 5;
        const PHMR: u64 = 1 << 6;
        const SAGAW_48: u64 = 1 << 10;
        const MGAW_39: u64 = 38 << 16;
        const ZLR: u64 = 1 << 22;
        const SLLPS_2M_1G: u64 = 3 << 34;
        const PSI: u64 = 1 << 39;
        const MAMV_18: u64 = 18 << 48;
        const DWD_DRD: u64 = 3 << 54;
        ND_256
            | PLMR
            | PHMR
            | SAGAW_48
            | MGAW_39
            | ZLR
            | ((FAULT_RECORDS / 16) << 24)
            | SLLPS_2M_1G
            | PSI
            | MAMV_18
            | DWD_DRD
    }

    fn ecap(&self) -> u64 {
        // As the board's unit (ecap f050da): queued invalidation,
        // pass-through, snoop control, the IOTLB registers' offset (IRO, in
        // 16-byte units — zero once sent a register-based IOTLB flush to the
        // version register), and handle masks up to 15. No device IOTLB: the
        // board's unit has none, and no device here asks for translations.
        // Snoop control is honoured by construction: every access here is
        // coherent.
        //
        // Interrupt remapping only where the I/O APIC is beemu's (see
        // `offer_interrupt_remapping`). Windows 11 turns it on as soon as it
        // is offered and then programs the I/O APIC's entries in the
        // remappable format; KVM's in-kernel I/O APIC read those as ordinary
        // ones, the SATA controller's interrupt went astray, and Setup came
        // up saying a media driver was missing with its own DVD in the
        // drive. Without it, Windows' hypervisor reported internal
        // information 0x200000002 — bit 1 is "no interrupt remapping" — and
        // would not offer DMA protection. Extended interrupt mode goes with
        // it (bit 4), as on the board.
        let ir = if self.remapping { (1 << 3) | (1 << 4) } else { 0 };
        const QI: u64 = 1 << 1;
        const PT: u64 = 1 << 6;
        const SC: u64 = 1 << 7;
        const MHMV_15: u64 = 15 << 20;
        QI | ir | PT | SC | ((IVA / 16) << 8) | MHMV_15
    }

    fn gsts(&self) -> u32 {
        let mut s = 0;
        if self.gcmd & GCMD_TE != 0 {
            s |= GSTS_TES;
        }
        if self.gcmd & GCMD_IRE != 0 {
            s |= GSTS_IRTES;
        }
        if self.gcmd & GCMD_QIE != 0 {
            s |= GSTS_QIES;
        }
        if self.srs {
            s |= GSTS_SRS;
        }
        if self.sirtps {
            s |= GSTS_SIRTPS;
        }
        if self.cfis {
            s |= GSTS_CFIS;
        }
        s
    }

    fn read32(&self, offset: u64) -> u32 {
        let pair = |lo: u64| lo as u32;
        let high = |lo: u64| (lo >> 32) as u32;
        match offset {
            VER => 0x10, // revision 1.0
            CAP => pair(self.cap()),
            CAP_HI => high(self.cap()),
            ECAP => pair(self.ecap()),
            ECAP_HI => high(self.ecap()),
            GCMD => self.gcmd,
            GSTS => self.gsts(),
            RTADDR => pair(self.root),
            RTADDR_HI => high(self.root),
            FSTS => {
                let pending = self.fault_record.1 >> 63 != 0;
                self.fsts | if pending { FSTS_PPF } else { 0 }
            }
            FECTL => self.fectl,
            FAULT_RECORDS => pair(self.fault_record.0),
            FAULT_RECORD_PAGE_HI => high(self.fault_record.0),
            FAULT_RECORD_HI => pair(self.fault_record.1),
            FAULT_RECORD_TOP => high(self.fault_record.1),
            FEDATA => self.feedata,
            FEADDR => pair(self.feaddr),
            FEADDR_HI => high(self.feaddr),
            FEUADDR => self.feuaddr,
            IQH => self.iqh as u32,
            IQT => self.iqt as u32,
            IQA => pair(self.iqa),
            IQA_HI => high(self.iqa),
            ICS => self.ics,
            IRTA => pair(self.irta),
            IRTA_HI => high(self.irta),
            PQA => pair(self.pqa),
            PQA_HI => high(self.pqa),
            // The status bit follows the enable: nothing is in flight.
            PMEN => {
                let epm = self.pmen as u32 & PMEN_EPM;
                epm | if epm != 0 { PMEN_PRS } else { 0 }
            }
            PLMBASE => self.plm.0,
            PLMLIMIT => self.plm.1,
            PHMBASE => pair(self.phm.0),
            PHMBASE_HI => high(self.phm.0),
            PHMLIMIT => pair(self.phm.1),
            PHMLIMIT_HI => high(self.phm.1),
            // The completion status is the high half of an invalidation
            // register. Nothing is cached, so a written invalidation is
            // already complete and says so.
            IVA | IOTLB => 0,
            IVA_HI | IOTLB_HI | CCMD_HI => u32::from(self.inval_pending),
            _ => 0,
        }
    }

    fn read64(&self, offset: u64) -> u64 {
        u64::from(self.read32(offset)) | (u64::from(self.read32(offset + 4)) << 32)
    }

    /// The low and high halves of a 64-bit register. The machine delivers a
    /// guest's 64-bit store as two 32-bit writes, so every register the
    /// specification makes 64 bits wide is assembled from its halves here.
    fn write32(&mut self, offset: u64, value: u32) {
        let low = |old: u64, v: u32| (old & 0xFFFF_FFFF_0000_0000) | u64::from(v);
        let high = |old: u64, v: u32| (old & 0x0000_0000_FFFF_FFFF) | (u64::from(v) << 32);
        match offset {
            GCMD => {
                // The enables and the compatibility-format switch are state;
                // the rest are commands that complete and read back clear.
                let state = GCMD_TE | GCMD_IRE | GCMD_QIE | GCMD_CFI;
                let want = value & state;
                if value & GCMD_SRTP != 0 {
                    self.root &= ADDR;
                    self.srs = true;
                }
                if value & GCMD_SIRTP != 0 {
                    self.irt = self.irta;
                    self.sirtps = true;
                    self.irq_routes_stale = true;
                }
                self.cfis = value & GCMD_CFI != 0;
                if (self.gcmd ^ want) & (GCMD_IRE | GCMD_CFI) != 0 {
                    self.irq_routes_stale = true;
                }
                self.gcmd = (self.gcmd & !state) | want;
                if beemu_mem::debug_flag!("BEEMU_IOMMUDBG") {
                    eprintln!("beemu: iommu gcmd {value:#x} -> {:#x}", self.gcmd);
                }
            }
            // Only the mask is software's; the pending bit is the unit's,
            // and drops once no fault is left to report.
            FECTL => {
                self.fectl = (value & FECTL_IM) | (self.fectl & FECTL_IP);
            }
            FSTS => {
                self.fsts &= !(value & FSTS_W1C);
                if self.fault_record.1 >> 63 == 0 && self.fsts & FSTS_PFO == 0 {
                    self.fectl &= !FECTL_IP;
                }
            }
            // Writing one to the Fault bit releases the record.
            FAULT_RECORD_TOP => {
                if value & (1 << 31) != 0 {
                    self.fault_record.1 &= !(1 << 63);
                    if self.fsts & FSTS_PFO == 0 {
                        self.fectl &= !FECTL_IP;
                    }
                }
            }
            FEDATA => self.feedata = value,
            IQH => self.iqh = u64::from(value),
            IQT => {
                // The tail is a doorbell: the descriptors behind it are read
                // when the machine services the unit with a bus in hand.
                self.iqt = u64::from(value);
                self.queued = self.iqt & IQ_OFFSET != self.iqh & IQ_OFFSET;
            }
            // Write one to clear, as the status registers are.
            ICS => self.ics &= !value,
            PMEN => self.pmen = u64::from(value & PMEN_EPM),
            // Megabyte granularity: the low twenty bits are not writable.
            PLMBASE => self.plm.0 = value & !(PMR_GRANULE as u32),
            PLMLIMIT => self.plm.1 = value & !(PMR_GRANULE as u32),
            PHMBASE => self.phm.0 = low(self.phm.0, value) & !PMR_GRANULE,
            PHMBASE_HI => self.phm.0 = high(self.phm.0, value) & !PMR_GRANULE,
            PHMLIMIT => self.phm.1 = low(self.phm.1, value) & !PMR_GRANULE,
            PHMLIMIT_HI => self.phm.1 = high(self.phm.1, value) & !PMR_GRANULE,
            FEUADDR => self.feuaddr = value,
            RTADDR => self.root = low(self.root, value) & ADDR,
            RTADDR_HI => self.root = high(self.root, value) & ADDR,
            IQA => self.iqa = low(self.iqa, value),
            IQA_HI => self.iqa = high(self.iqa, value),
            IRTA => self.irta = low(self.irta, value),
            IRTA_HI => self.irta = high(self.irta, value),
            PQA => self.pqa = low(self.pqa, value),
            PQA_HI => self.pqa = high(self.pqa, value),
            FEADDR => self.feaddr = low(self.feaddr, value) & ADDR,
            FEADDR_HI => self.feaddr = high(self.feaddr, value) & ADDR,
            CCMD_HI | IVA_HI | IOTLB_HI => self.inval_pending = true,
            _ => {}
        }
    }

    fn write64(&mut self, offset: u64, value: u64) {
        self.write32(offset, value as u32);
        self.write32(offset + 4, (value >> 32) as u32);
    }
}

impl Mmio for Iommu {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        if beemu_mem::debug_flag!("BEEMU_IOMMUDBG") {
            eprintln!("beemu: iommu read {offset:#x} ({len})");
        }
        match len {
            8 => self.read64(offset),
            4 => u64::from(self.read32(offset)),
            _ => u64::from(self.read32(offset & !3)),
        }
    }

    fn mmio_write(&mut self, offset: u64, len: u8, value: u64) {
        if beemu_mem::debug_flag!("BEEMU_IOMMUDBG") {
            eprintln!("beemu: iommu write {offset:#x} ({len}) = {value:#x}");
        }
        match len {
            8 => self.write64(offset, value),
            _ => self.write32(offset & !3, value as u32),
        }
    }
}

/// A device's view of memory: every access translated through the unit with
/// the device's requester identifier.
///
/// Device models already take the machine's bus and reach guest memory
/// through it. Wrapping that bus is the whole integration: nothing in a
/// device has to know an IOMMU exists.
pub struct DmaBus<'a> {
    bus: &'a mut dyn Bus,
    iommu: Rc<RefCell<Iommu>>,
    requester: u16,
}

impl<'a> DmaBus<'a> {
    pub fn new(bus: &'a mut dyn Bus, iommu: Rc<RefCell<Iommu>>, requester: u16) -> Self {
        Self {
            bus,
            iommu,
            requester,
        }
    }

    fn phys(&self, addr: u64, write: bool) -> Option<u64> {
        self.iommu
            .borrow_mut()
            .translate(self.bus, self.requester, addr, write)
    }

    fn read_bytes(&self, mut addr: u64, dst: &mut [u8]) {
        let mut done = 0;
        while done < dst.len() {
            let chunk = (dst.len() - done).min(4096 - (addr as usize & 0xFFF));
            match self.phys(addr, false) {
                Some(phys) => self.bus.read_bytes(phys, &mut dst[done..done + chunk]),
                None => dst[done..done + chunk].fill(0),
            }
            addr = addr.wrapping_add(chunk as u64);
            done += chunk;
        }
    }

    fn write_bytes(&mut self, mut addr: u64, src: &[u8]) {
        let mut done = 0;
        while done < src.len() {
            let chunk = (src.len() - done).min(4096 - (addr as usize & 0xFFF));
            if let Some(phys) = self.phys(addr, true) {
                self.bus.write_bytes(phys, &src[done..done + chunk]);
            }
            addr = addr.wrapping_add(chunk as u64);
            done += chunk;
        }
    }
}

impl Bus for DmaBus<'_> {
    fn read8(&self, addr: u64) -> u8 {
        self.phys(addr, false).map_or(0, |p| self.bus.read8(p))
    }
    fn read16(&self, addr: u64) -> u16 {
        self.phys(addr, false).map_or(0, |p| self.bus.read16(p))
    }
    fn read32(&self, addr: u64) -> u32 {
        self.phys(addr, false).map_or(0, |p| self.bus.read32(p))
    }
    fn write8(&mut self, addr: u64, v: u8) {
        if let Some(p) = self.phys(addr, true) {
            self.bus.write8(p, v);
        }
    }
    fn write16(&mut self, addr: u64, v: u16) {
        if let Some(p) = self.phys(addr, true) {
            self.bus.write16(p, v);
        }
    }
    fn write32(&mut self, addr: u64, v: u32) {
        if let Some(p) = self.phys(addr, true) {
            self.bus.write32(p, v);
        }
    }
    fn read_bytes(&self, addr: u64, dst: &mut [u8]) {
        DmaBus::read_bytes(self, addr, dst);
    }
    fn write_bytes(&mut self, addr: u64, src: &[u8]) {
        DmaBus::write_bytes(self, addr, src);
    }
    fn move_mmio(&mut self, from: u64, to: u64) {
        self.bus.move_mmio(from, to);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::PhysBus;

    fn table(bus: &mut PhysBus, at: u64, entry: u64) {
        bus.load_ram(at, &entry.to_le_bytes());
    }

    /// An enabled unit with a three-level translation for requesters on bus
    /// zero, mapping one page.
    fn mapped(iova: u64, phys: u64, writable: bool) -> (Iommu, PhysBus) {
        let mut bus = PhysBus::new(0x100_000);
        let root = 0x1000u64;
        let context = 0x2000u64;
        let pdpt = 0x3000u64;
        let pd = 0x4000u64;
        let pt = 0x5000u64;
        table(&mut bus, root, PRESENT | context);
        table(
            &mut bus,
            context + 0x10 * 16,
            PRESENT | (if writable { WRITABLE } else { 0 }) | pt, // placeholder
        );
        // The context entry's second word carries the address width.
        let mut hi = [0u8; 8];
        hi[0] = 1; // three levels
        bus.load_ram(context + 0x10 * 16 + 8, &hi);
        // The low word is the page-table pointer, written properly now that
        // the address is known.
        table(&mut bus, context + 0x10 * 16, PRESENT | WRITABLE | pdpt);
        table(&mut bus, pdpt + ((iova >> 30) & 0x1FF) * 8, PRESENT | WRITABLE | pd);
        table(&mut bus, pd + ((iova >> 21) & 0x1FF) * 8, PRESENT | WRITABLE | pt);
        table(
            &mut bus,
            pt + ((iova >> 12) & 0x1FF) * 8,
            PRESENT | (if writable { WRITABLE } else { 0 }) | phys,
        );
        let mut iommu = Iommu::new();
        iommu.write64(RTADDR, root);
        iommu.write32(GCMD, GCMD_TE);
        (iommu, bus)
    }

    #[test]
    fn a_disabled_unit_is_an_identity_map() {
        let mut iommu = Iommu::new();
        let bus = PhysBus::new(0x1000);
        assert_eq!(iommu.translate(&bus, 0x10, 0xDEAD_0000, false), Some(0xDEAD_0000));
    }

    #[test]
    fn a_mapped_page_translates() {
        let (mut iommu, bus) = mapped(0x4000_0000, 0x8000, false);
        assert_eq!(
            iommu.translate(&bus, 0x10, 0x4000_0123, false),
            Some(0x8123)
        );
    }

    #[test]
    fn a_write_to_a_read_only_page_faults() {
        let (mut iommu, bus) = mapped(0x4000_0000, 0x8000, false);
        assert_eq!(iommu.translate(&bus, 0x10, 0x4000_0000, true), None);
        assert_ne!(iommu.gsts() & GSTS_TES, 0, "the unit stays enabled");
        assert_ne!(iommu.read32(FSTS) & FSTS_PPF, 0, "a fault is recorded");
    }

    /// A fault goes in the fault-recording register — source, reason, read
    /// or write, page — and leaves the fault-event address alone; writing
    /// the Fault bit back releases it. It used to be written into FEADDR
    /// and reported as an overflow.
    #[test]
    fn a_fault_is_recorded_where_software_reads_it() {
        let (mut iommu, bus) = mapped(0x4000_0000, 0x8000, false);
        iommu.write32(FEADDR, 0xFEE0_0000);
        assert_eq!(iommu.translate(&bus, 0x10, 0x4000_0123, true), None);
        assert_eq!(iommu.read32(FEADDR), 0xFEE0_0000, "the event address is untouched");
        assert_eq!(iommu.read32(FSTS) & (FSTS_PPF | FSTS_PFO), FSTS_PPF);
        assert_eq!(iommu.read64(FAULT_RECORDS), 0x4000_0000);
        let hi = iommu.read64(FAULT_RECORD_HI);
        assert_eq!(hi & 0xFFFF, 0x10, "the source");
        assert_eq!((hi >> 32) & 0xFF, u64::from(FAULT_WRITE), "the reason");
        assert_eq!(hi >> 62, 0b10, "a fault, on a write");
        assert_ne!(iommu.read32(FECTL) & FECTL_IP, 0);

        // A second fault before the first is released overflows.
        iommu.translate(&bus, 0x10, 0x4000_0000, true);
        assert_ne!(iommu.read32(FSTS) & FSTS_PFO, 0);

        iommu.write32(FAULT_RECORD_TOP, 1 << 31);
        iommu.write32(FSTS, FSTS_PFO);
        assert_eq!(iommu.read32(FSTS), 0, "released and cleared");
        assert_eq!(iommu.read32(FECTL) & FECTL_IP, 0);
    }

    /// A remappable message is looked up in the table: index from the
    /// address, vector, delivery, trigger and destination from the entry —
    /// an x2APIC destination's high bits in the address's upper half. An
    /// absent entry and a compatibility message (with CFI off) are blocked.
    #[test]
    fn interrupts_are_remapped_through_the_table() {
        let mut bus = PhysBus::new(0x10_0000);
        let mut iommu = Iommu::new();
        iommu.offer_interrupt_remapping();
        let table = 0x8000u64;
        // Entry 3: present, logical, level, fixed, vector 0x51, dest 0x10002.
        let entry = 1 | (1 << 2) | (1 << 4) | (0x51 << 16) | (0x0001_0002u64 << 32);
        bus.load_ram(table + 3 * 16, &entry.to_le_bytes());
        iommu.write64(IRTA, table | (1 << 11) | 3); // x2APIC mode, 16 entries
        iommu.write32(GCMD, GCMD_SIRTP);
        iommu.write32(GCMD, GCMD_IRE);
        assert!(iommu.take_irq_routes_stale());

        let message = 0xFEE0_0000 | (3 << 5) | (1 << 4);
        let (address, data) = iommu.remap(&bus, message, 0, 0xF7).expect("remapped");
        assert_eq!(address & 0xFFFF_FFFF, 0xFEE0_0000 | (2 << 12) | (1 << 2));
        assert_eq!(address >> 32, 0x0001_0000, "the destination's high bits");
        assert_eq!(data, 0x51 | (1 << 15) | (1 << 14));

        let absent = 0xFEE0_0000 | (4 << 5) | (1 << 4);
        assert_eq!(iommu.remap(&bus, absent, 0, 0xF7), None);
        assert_ne!(iommu.read32(FSTS) & FSTS_PPF, 0, "recorded");
        assert_eq!(iommu.remap(&bus, 0xFEE0_1000, 0x41, 0xF7), None, "compatibility blocked");
        iommu.write32(GCMD, GCMD_IRE | GCMD_CFI);
        assert_eq!(iommu.remap(&bus, 0xFEE0_1000, 0x41, 0xF7), Some((0xFEE0_1000, 0x41)));
    }

    /// Untranslated DMA into an enabled protected region is blocked.
    #[test]
    fn protected_memory_is_kept_from_untranslated_dma() {
        let mut iommu = Iommu::new();
        let bus = PhysBus::new(0x1000);
        iommu.write32(PLMBASE, 0x0100_0000);
        iommu.write32(PLMLIMIT, 0x01F0_0000);
        assert_eq!(iommu.translate(&bus, 0x10, 0x0180_0000, true), Some(0x0180_0000), "not yet enabled");
        iommu.write32(PMEN, PMEN_EPM);
        assert_ne!(iommu.read32(PMEN) & PMEN_PRS, 0);
        assert_eq!(iommu.translate(&bus, 0x10, 0x0180_0000, true), None);
        assert_eq!(iommu.translate(&bus, 0x10, 0x01FF_FFFF, false), None, "the limit's whole megabyte");
        assert_eq!(iommu.translate(&bus, 0x10, 0x0200_0000, false), Some(0x0200_0000));
    }

    /// A device with no context entry is let through unchanged: DMA can be in
    /// flight while the operating system is still programming the unit.
    #[test]
    fn an_unprogrammed_device_is_let_through() {
        let (mut iommu, bus) = mapped(0x4000_0000, 0x8000, true);
        assert_eq!(iommu.translate(&bus, 0x00A0, 0x1234_5000, false), Some(0x1234_5000));
        assert_ne!(iommu.read32(FSTS) & FSTS_PPF, 0, "the miss is recorded");
    }

    /// Once a context exists, an address it does not map is a real fault.
    #[test]
    fn an_unmapped_page_in_a_present_context_faults() {
        let (mut iommu, bus) = mapped(0x4000_0000, 0x8000, true);
        assert_eq!(iommu.translate(&bus, 0x10, 0x5000_0000, false), None);
        assert_ne!(iommu.read32(FSTS) & FSTS_PPF, 0);
    }

    #[test]
    fn the_dma_bus_reads_and_writes_through_the_unit() {
        let (iommu, mut bus) = mapped(0x4000_0000, 0x8000, true);
        bus.load_ram(0x8000, &[0x5A, 0, 0, 0]);
        let iommu = Rc::new(RefCell::new(iommu));
        {
            let dma = DmaBus::new(&mut bus, iommu.clone(), 0x10);
            assert_eq!(dma.read8(0x4000_0000), 0x5A);
        }
        {
            let mut dma = DmaBus::new(&mut bus, iommu.clone(), 0x10);
            dma.write8(0x4000_0001, 0x77);
        }
        assert_eq!(bus.read8(0x8001), 0x77);
    }

    /// Windows 11 queues an invalidation and a wait descriptor behind it,
    /// then spins on the wait's status word. Draining the queue without
    /// writing that word hung it at the boot logo.
    #[test]
    fn a_wait_descriptor_writes_its_status_word() {
        let mut bus = PhysBus::new(0x10_000);
        let queue = 0x4000u64;
        // A context-cache invalidation, then a wait with SW and IF.
        bus.load_ram(queue, &1u64.to_le_bytes());
        let wait = INV_WAIT | INV_WAIT_SW | INV_WAIT_IF | (0x1234_5678u64 << 32);
        bus.load_ram(queue + 16, &wait.to_le_bytes());
        bus.load_ram(queue + 24, &0x8000u64.to_le_bytes());
        let mut iommu = Iommu::new();
        iommu.write64(IQA, queue);
        iommu.write32(GCMD, GCMD_QIE);
        iommu.write32(IQT, 32);
        assert!(iommu.wants_service());
        assert_eq!(iommu.read32(IQH), 0, "nothing is done before the bus is in hand");
        iommu.service(&mut bus);
        assert_eq!(bus.read32(0x8000), 0x1234_5678);
        assert_eq!(iommu.read32(IQH), 32);
        assert_eq!(iommu.read32(ICS), ICS_IWC);
        assert!(!iommu.wants_service());
        iommu.write32(ICS, ICS_IWC);
        assert_eq!(iommu.read32(ICS), 0);
    }

    /// Each enable reports in the status bit of the same number, which is
    /// what an operating system polls for after setting it.
    #[test]
    fn enables_report_in_their_own_status_bits() {
        let mut iommu = Iommu::new();
        assert_eq!(iommu.ecap() & (1 << 3), 0, "interrupt remapping is not offered");
        assert_eq!((iommu.ecap() >> 8) & 0x3FF, IVA / 16, "IRO finds the IOTLB registers");
        assert_eq!((iommu.cap() >> 24) & 0x3FF, FAULT_RECORDS / 16);
        for bit in [GCMD_TE, GCMD_QIE, GCMD_IRE] {
            iommu.write32(GCMD, bit);
            assert_eq!(iommu.read32(GSTS) & bit, bit, "{bit:#x}");
        }
    }

    #[test]
    fn the_register_halves_are_assembled() {
        let mut iommu = Iommu::new();
        iommu.write32(RTADDR, 0x1234_5000);
        iommu.write32(RTADDR_HI, 0x0000_00AB);
        assert_eq!(iommu.root, 0x00AB_1234_5000);
    }
}
