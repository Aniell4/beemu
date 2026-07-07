//! Memory Management Unit: TLB and virtual-to-physical address translation.
//!
//! Phase 2e implements 32-bit paging with 4KB pages. The TLB is a small
//! direct-mapped cache (64 entries) that speeds up translation. On a TLB miss,
//! the MMU walks the two-level page table (page directory → page table) in
//! guest physical memory. Page faults (#PF) are reported via the
//! `page_fault` field on the interpreter.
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
    linear_page: u32,
    phys_frame: u64,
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

    fn index(linear_page: u32) -> usize {
        (linear_page as usize) & (TLB_SIZE - 1)
    }

    /// Look up a linear page in the TLB. Returns the physical frame if present
    /// and (for writes) the page is writable.
    pub fn lookup(&self, linear_page: u32, is_write: bool) -> Option<u64> {
        let idx = Self::index(linear_page);
        let e = &self.entries[idx];
        if e.valid && e.linear_page == linear_page {
            if is_write && !e.writable {
                return None; // TLB hit but write-protected — force a walk
            }
            Some(e.phys_frame)
        } else {
            None
        }
    }

    /// Insert a translation into the TLB.
    pub fn insert(&mut self, linear_page: u32, phys_frame: u64, writable: bool) {
        let idx = Self::index(linear_page);
        self.entries[idx] = TlbEntry {
            valid: true,
            linear_page,
            phys_frame,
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
    pub fn invalidate(&mut self, linear_page: u32) {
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

/// Page fault error code bits.
pub const PF_P: u32 = 1 << 0; // 0 = non-present, 1 = protection violation
pub const PF_W: u32 = 1 << 1; // 0 = read, 1 = write
pub const PF_U: u32 = 1 << 2; // 0 = supervisor, 1 = user

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tlb_insert_and_lookup() {
        let mut tlb = Tlb::new();
        assert!(tlb.lookup(0x100, false).is_none());
        tlb.insert(0x100, 0x200_000, true);
        assert_eq!(tlb.lookup(0x100, false), Some(0x200_000));
        assert_eq!(tlb.lookup(0x100, true), Some(0x200_000));
    }

    #[test]
    fn tlb_write_protected() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, false); // read-only
        assert_eq!(tlb.lookup(0x100, false), Some(0x200_000));
        assert_eq!(tlb.lookup(0x100, true), None); // write fails
    }

    #[test]
    fn tlb_flush() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, true);
        tlb.insert(0x200, 0x300_000, true);
        tlb.flush();
        assert!(tlb.lookup(0x100, false).is_none());
        assert!(tlb.lookup(0x200, false).is_none());
    }

    #[test]
    fn tlb_invalidate() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, true);
        tlb.invalidate(0x100);
        assert!(tlb.lookup(0x100, false).is_none());
    }

    #[test]
    fn tlb_direct_mapped_replacement() {
        let mut tlb = Tlb::new();
        // Pages 0x100 and 0x100 + TLB_SIZE map to the same index.
        let page_a = 0x100;
        let page_b = page_a + TLB_SIZE as u32;
        tlb.insert(page_a, 0xAAA_000, true);
        tlb.insert(page_b, 0xBBB_000, true); // evicts page_a
        assert!(tlb.lookup(page_a, false).is_none());
        assert_eq!(tlb.lookup(page_b, false), Some(0xBBB_000));
    }
}
