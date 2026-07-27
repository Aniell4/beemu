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
//! - If a page fault occurs on a non-first memory access within a single
//!   instruction, partial side effects are not rolled back. Rare in practice.
//!
//! Accessed/dirty bits ARE maintained (via the interpreter's deferred A/D
//! queue): skipping them is common in emulators but breaks Linux, whose
//! memory management trusts hardware-set D bits — a relocated (dirty) page
//! that looks clean can be dropped and silently refaulted from the file.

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
    /// False when any level of the walk set the NX bit, i.e. instruction fetches
    /// from this page must fault.
    executable: bool,
    /// Whether the leaf entry's Dirty bit is known set. A write hit on a
    /// non-dirty entry must fall back to a full walk so D gets set — caching
    /// the translation without this would leave pages clean forever.
    dirty: bool,
}

/// A translation cache laid out for compiled code to read directly.
///
/// The interpreter's own [`TlbEntry`] carries permissions, page size and dirty
/// state, all of which have to be *examined* on a hit. Emitted code cannot
/// afford that, so this is the answer to a narrower question: "this exact 4 KB
/// page, for this exact kind of access, with nothing left to check." An entry
/// only exists when the access needs no further examination at all, so a hit
/// is a tag compare and nothing else.
///
/// Separate tag and frame arrays with a power-of-two stride, because the probe
/// indexes them with a scaled register and a struct-of-arrays layout makes
/// that one instruction instead of a multiply.
///
/// `repr(C)`: the emitter addresses these by offset, so the layout is part of
/// the interface and is pinned by a test.
#[repr(C)]
pub struct JitTlb {
    /// Linear page number for a read that needs no checks, or [`NO_TAG`].
    pub rtag: [u64; TLB_SIZE],
    /// Physical frame base for that read.
    pub rframe: [u64; TLB_SIZE],
    /// Linear page number for a write that needs no checks: the page is
    /// present, writable, and already dirty, so nothing has to be updated.
    pub wtag: [u64; TLB_SIZE],
    pub wframe: [u64; TLB_SIZE],
}

/// A tag no linear page can have, marking an empty slot.
///
/// Linear addresses are canonical, so page numbers never reach all-ones.
pub const NO_TAG: u64 = u64::MAX;

impl Default for JitTlb {
    fn default() -> Self {
        Self::new()
    }
}

impl JitTlb {
    pub fn new() -> Self {
        Self {
            rtag: [NO_TAG; TLB_SIZE],
            rframe: [0; TLB_SIZE],
            wtag: [NO_TAG; TLB_SIZE],
            wframe: [0; TLB_SIZE],
        }
    }

    /// Index for a linear page. Compiled code computes the same thing.
    #[inline]
    pub fn index(linear_page: u64) -> usize {
        (linear_page as usize) & (TLB_SIZE - 1)
    }

    /// Offer a translation. `usable` says the frame is plain RAM the emitted
    /// code may address directly; anything else is refused, so a hit implies
    /// the access can be done with a load.
    pub fn fill(&mut self, linear_page: u64, frame: u64, write: bool, usable: bool) {
        if !usable || linear_page == NO_TAG {
            return;
        }
        let i = Self::index(linear_page);
        if write {
            self.wtag[i] = linear_page;
            self.wframe[i] = frame;
        }
        // A page that can be written can also be read.
        self.rtag[i] = linear_page;
        self.rframe[i] = frame;
    }

    pub fn flush(&mut self) {
        self.rtag = [NO_TAG; TLB_SIZE];
        self.wtag = [NO_TAG; TLB_SIZE];
    }

    /// Drop every write entry pointing into the given physical page.
    ///
    /// Called when a page becomes code. A compiled store bypasses the
    /// bookkeeping that invalidates translations, so once anything has been
    /// translated from a page, stores to it must go the slow way.
    pub fn forget_writes_to(&mut self, frame_page: u64) {
        for i in 0..TLB_SIZE {
            if self.wtag[i] != NO_TAG && self.wframe[i] >> 12 == frame_page {
                self.wtag[i] = NO_TAG;
            }
        }
    }

    /// Drop any entry covering `linear_page`.
    ///
    /// Only 4 KB translations are ever stored, so unlike the interpreter's TLB
    /// this needs no scan for a large page that happens to cover the address.
    pub fn invalidate(&mut self, linear_page: u64) {
        let i = Self::index(linear_page);
        if self.rtag[i] == linear_page {
            self.rtag[i] = NO_TAG;
        }
        if self.wtag[i] == linear_page {
            self.wtag[i] = NO_TAG;
        }
    }
}

/// Translation Lookaside Buffer: a direct-mapped cache of page translations.
pub struct Tlb {
    entries: [TlbEntry; TLB_SIZE],
    /// Lookups served from the cache, and lookups that needed a page walk.
    /// A walk is four dependent guest-memory reads plus accessed/dirty
    /// bookkeeping, so the hit rate is the number that says whether the cache
    /// is worth enlarging. Reported by `BEEMU_TLBSTAT`.
    hits: u64,
    misses: u64,
}

impl Tlb {
    pub fn new() -> Self {
        Self {
            entries: [TlbEntry::default(); TLB_SIZE],
            hits: 0,
            misses: 0,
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
    pub fn lookup(&mut self, linear_page: u64, is_write: bool, is_fetch: bool) -> Option<TlbHit> {
        let idx = Self::index(linear_page);
        let e = &self.entries[idx];
        if e.valid && e.linear_page == linear_page {
            if is_write && !e.writable {
                self.misses += 1;
                return None;
            }
            // First write to a clean page: fall back to the walk to set the
            // Dirty bit in the leaf entry.
            if is_write && !e.dirty {
                self.misses += 1;
                return None;
            }
            // Fall back to a full walk so the permission fault is raised there.
            if is_fetch && !e.executable {
                self.misses += 1;
                return None;
            }
            let hit = TlbHit {
                phys_frame: e.phys_frame,
                page_size: e.page_size,
            };
            self.hits += 1;
            Some(hit)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Hits and misses since reset.
    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    /// Insert a translation into the TLB. `dirty` records whether this walk
    /// set the leaf Dirty bit (i.e. it was a write walk).
    pub fn insert(
        &mut self,
        linear_page: u64,
        phys_frame: u64,
        page_size: u64,
        writable: bool,
        executable: bool,
        dirty: bool,
    ) {
        let idx = Self::index(linear_page);
        self.entries[idx] = TlbEntry {
            valid: true,
            linear_page,
            phys_frame,
            page_size,
            writable,
            executable,
            dirty,
        };
    }

    /// Flush all entries (called on CR3 write).
    pub fn flush(&mut self) {
        for e in &mut self.entries {
            e.valid = false;
        }
    }

    /// Invalidate the entry covering `linear_page` (called by INVLPG).
    ///
    /// A large-page translation is stored under the 4KB page number of the
    /// address that produced it, so INVLPG on any *other* address inside that
    /// 2MB/1GB page would miss it under a direct-mapped probe and leave a
    /// stale mapping behind. Scan instead, comparing against each entry's
    /// covered range — INVLPG is rare enough that 64 comparisons cost nothing.
    pub fn invalidate(&mut self, linear_page: u64) {
        let addr = linear_page << 12;
        for e in &mut self.entries {
            if !e.valid {
                continue;
            }
            let base = (e.linear_page << 12) & !(e.page_size - 1);
            if addr >= base && addr < base + e.page_size {
                e.valid = false;
            }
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
/// Fault was caused by an instruction fetch (requires EFER.NXE).
pub const PF_I: u32 = 1 << 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tlb_insert_and_lookup() {
        let mut tlb = Tlb::new();
        assert!(tlb.lookup(0x100, false, false).is_none());
        tlb.insert(0x100, 0x200_000, 4096, true, true, true);
        let hit = tlb.lookup(0x100, false, false).unwrap();
        assert_eq!(hit.phys_frame, 0x200_000);
        assert_eq!(hit.page_size, 4096);
    }

    #[test]
    fn tlb_write_protected() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, 4096, false, true, false);
        assert!(tlb.lookup(0x100, false, false).is_some());
        assert!(tlb.lookup(0x100, true, false).is_none());
    }

    #[test]
    fn tlb_flush() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, 4096, true, true, true);
        tlb.insert(0x200, 0x300_000, 4096, true, true, true);
        tlb.flush();
        assert!(tlb.lookup(0x100, false, false).is_none());
        assert!(tlb.lookup(0x200, false, false).is_none());
    }

    #[test]
    fn tlb_invalidate() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, 4096, true, true, true);
        tlb.invalidate(0x100);
        assert!(tlb.lookup(0x100, false, false).is_none());
    }

    #[test]
    fn invlpg_reaches_large_page_from_any_address_inside_it() {
        let mut tlb = Tlb::new();
        // A 2MB translation is stored under the 4KB page number of whichever
        // address produced it — here linear 0x2FF000, inside the 2MB page
        // based at 0x200000. INVLPG on any other address in that page must
        // still drop it, or the guest keeps using a mapping it just revoked.
        let produced_by = 0x2FF;
        tlb.insert(produced_by, 0x400_000, 2 * 1024 * 1024, true, true, true);
        tlb.invalidate(0x201);
        assert!(tlb.lookup(produced_by, false, false).is_none());
    }

    #[test]
    fn invlpg_leaves_neighbouring_4k_pages_alone() {
        let mut tlb = Tlb::new();
        tlb.insert(0x100, 0x200_000, 4096, true, true, true);
        tlb.invalidate(0x101);
        assert!(tlb.lookup(0x100, false, false).is_some());
    }

    #[test]
    fn tlb_direct_mapped_replacement() {
        let mut tlb = Tlb::new();
        let page_a = 0x100;
        let page_b = page_a + TLB_SIZE as u64;
        tlb.insert(page_a, 0xAAA_000, 4096, true, true, true);
        tlb.insert(page_b, 0xBBB_000, 4096, true, true, true);
        assert!(tlb.lookup(page_a, false, false).is_none());
        assert!(tlb.lookup(page_b, false, false).is_some());
    }

    #[test]
    fn tlb_large_page() {
        let mut tlb = Tlb::new();
        // 2MB page: page number = linear >> 21, but our TLB uses >> 12
        // for 4KB pages. For large pages, the caller stores the 2MB page
        // number as (linear >> 12) and sets page_size = 2MB. The caller
        // then masks with (page_size - 1) to get the offset.
        tlb.insert(0x200, 0x400_000_000, 2_097_152, true, true, true); // 2MB page
        let hit = tlb.lookup(0x200, false, false).unwrap();
        assert_eq!(hit.phys_frame, 0x400_000_000);
        assert_eq!(hit.page_size, 2_097_152);
    }
}
