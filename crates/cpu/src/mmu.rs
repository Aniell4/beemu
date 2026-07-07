//! Memory Management Unit: TLB and virtual-to-physical address translation.
//!
//! Phase 2e implements 32-bit paging with 4KB pages. Phase 3c extends to
//! 64-bit four-level paging (PML4 → PDP → PD → PT). The TLB is a small
//! direct-mapped cache (64 entries) that speeds up translation. On a TLB
//! miss, the MMU walks the page tables in guest physical memory. Page faults
//! (#PF) are reported via the `page_fault` field on the interpreter.
//!
//! Known limitations (documented for future phases):
//! - Instruction fetches are not translated (code pages must be physically
//!   contiguous). Data accesses only.
//! - Accessed/dirty bits in PDEs/PTEs are not updated (common in emulators).
//! - If a page fault occurs on a non-first memory access within a single
//!   instruction, partial side effects are not rolled back. Rare in practice.

/// TLB size (must be a power of 2 for direct-mapped indexing).
const TLB_SIZE: usize = 64;

/// A single TLB entry mapping a linear page to a physical frame.
#[derive(Clone, Copy)]
#[derive(Default)]
struct TlbEntry {
    valid: bool,
    /// Linear page number (linear_address >> 12). 64-bit for long mode.
    linear_page: u64,
    /// Physical frame base (physical_address & !0xFFF).
    phys_frame: u64,
    /// Page size in bytes (used to compute the frame mask for large pages).
    page_size: u64,
    writable: bool,
}

/// Translation Lookaside Buffer: a direct-mapped cache of page translations.
pub struct Tlb {
    entries: [TlbEntry; TLB_SIZE],
}

impl Tlb {
    pub fn new() -> Self {
        Self {
            entries: [TlbEntry::default(); TLB_SIZE],
        }
    }

    fn index(linear_page: u64) -> usize {
        (linear_page as usize) & (TLB_SIZE - 1)
    }

    /// Look up a linear page in the TLB. Returns the physical frame (without
    /// the page offset) if present and (for writes) the page is writable.
    /// `linear_page` is the linear address shifted right by 12 (the 4KB page
    /// number). For large pages (2MB/1GB), the caller must handle the offset
    /// within the large page separately.
    pub fn lookup(&self, linear_page: u64, is_write: bool) -> Option<TlbHit> {
        let idx = Self::index(linear_page);
        let e = &self.entries[idx];
        if e.valid && e.linear_page == linear_page {
            if is_write && !e.writable {
                return None;
            }
            Some(TlbHit {
                phys_frame: e.phys_frame,
                page_size: e.page_size,
            })
        } else {
            None
        }
    }

    /// Insert a translation into the TLB.
    pub fn insert(&mut self, linear_page: u64, phys_frame: u64, page_size: u64, writable: bool) {
        let idx = Self::index(linear_page);
        self.entries[idx] = TlbEntry {
            valid: true,
            linear_page,
            phys_frame,
            page_size,
            writable,
        };
    }

    /// Flush all entries (called on CR3 write).
    pub fn flush(&mut self) {
        for e in &mut self.entries {
            e.valid = false;
        }
    }

    /// Invalidate a single entry (called by INVLPG).
    pub fn invalidate(&mut self, linear_page: u64) {
        let idx = Self::index(linear_page);
        if self.entries[idx].linear_page == linear_page {
            self.entries[idx].valid = false;
        }
    }
}

impl Default for Tlb {
    fn default() -> Self {
        Self::new()
    }
}

/// A TLB hit result. `phys_frame` is the base of the physical page/frame,
/// and `page_size` is the page size (4096, 2097152, or 1073741824).
/// The caller computes the final physical address as:
///   `phys_frame | (linear_address & (page_size - 1))`
#[derive(Clone, Copy, Debug)]
pub struct TlbHit {
    pub phys_frame: u64,
    pub page_size: u64,
}

/// Page fault error code bits.
pub const PF_P: u32 = 1 << 0;
pub const PF_W: u32 = 1 << 1;
pub const PF_U: u32 = 1 << 2;
pub const PF_RSV: u32 = 1 << 3; // Reserved bit set in page table entry

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tlb_insert_and_lookup() {
        let mut tlb = Tlb::new();
        assert!(tlb.lookup(0x100, false).is_none());
        tlb.insert(0x100, 0x200_000, 4096, true);
        let hit = tlb.lookup(0x100, false).unwrap();
        assert_eq!(hit.phys_frame, 0x200_000);
        assert_eq!(hit.page_size, 4096);
    }

    #[test]
    fn tlb_write_protected() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, 4096, false);
        assert!(tlb.lookup(0x100, false).is_some());
        assert!(tlb.lookup(0x100, true).is_none());
    }

    #[test]
    fn tlb_flush() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, 4096, true);
        tlb.insert(0x200, 0x300_000, 4096, true);
        tlb.flush();
        assert!(tlb.lookup(0x100, false).is_none());
        assert!(tlb.lookup(0x200, false).is_none());
    }

    #[test]
    fn tlb_invalidate() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, 4096, true);
        tlb.invalidate(0x100);
        assert!(tlb.lookup(0x100, false).is_none());
    }

    #[test]
    fn tlb_direct_mapped_replacement() {
        let mut tlb = Tlb::new();
        let page_a = 0x100;
        let page_b = page_a + TLB_SIZE as u64;
        tlb.insert(page_a, 0xAAA_000, 4096, true);
        tlb.insert(page_b, 0xBBB_000, 4096, true);
        assert!(tlb.lookup(page_a, false).is_none());
        assert!(tlb.lookup(page_b, false).is_some());
    }

    #[test]
    fn tlb_large_page() {
        let mut tlb = Tlb::new();
        // 2MB page: page number = linear >> 21, but our TLB uses >> 12
        // for 4KB pages. For large pages, the caller stores the 2MB page
        // number as (linear >> 12) and sets page_size = 2MB. The caller
        // then masks with (page_size - 1) to get the offset.
        tlb.insert(0x200, 0x400_000_000, 2_097_152, true); // 2MB page
        let hit = tlb.lookup(0x200, false).unwrap();
        assert_eq!(hit.phys_frame, 0x400_000_000);
        assert_eq!(hit.page_size, 2_097_152);
    }
}
