//! The physical memory map: who owns each page.
//!
//! Every allocation the firmware or a loader makes changes it, and
//! `GetMemoryMap` hands it out whole. It is kept in a fixed array rather than
//! on the heap because the heap is carved out of it: growing a `Vec` here
//! would allocate pages, which would change the map being grown.

pub const PAGE: u64 = 0x1000;
pub const MAX_DESCRIPTORS: usize = 512;

/// Memory types, as the specification numbers them.
pub mod kind {
    pub const RESERVED: u32 = 0;
    pub const LOADER_CODE: u32 = 1;
    pub const LOADER_DATA: u32 = 2;
    pub const BOOT_SERVICES_CODE: u32 = 3;
    pub const BOOT_SERVICES_DATA: u32 = 4;
    pub const RUNTIME_SERVICES_CODE: u32 = 5;
    pub const RUNTIME_SERVICES_DATA: u32 = 6;
    pub const CONVENTIONAL: u32 = 7;
    pub const UNUSABLE: u32 = 8;
    pub const ACPI_RECLAIM: u32 = 9;
    pub const ACPI_NVS: u32 = 10;
    pub const MMIO: u32 = 11;
    pub const MMIO_PORT_SPACE: u32 = 12;
    pub const PAL_CODE: u32 = 13;
    pub const PERSISTENT: u32 = 14;
    /// The first type a caller may not ask for; above it are the ranges
    /// reserved for operating systems and OEMs, which are allowed.
    pub const MAX: u32 = 15;
}

/// Attribute bits.
pub mod attr {
    pub const UC: u64 = 0x1;
    pub const WC: u64 = 0x2;
    pub const WT: u64 = 0x4;
    pub const WB: u64 = 0x8;
    pub const RUNTIME: u64 = 0x8000_0000_0000_0000;
    /// What ordinary memory supports.
    pub const MEMORY: u64 = UC | WC | WT | WB;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Descriptor {
    pub kind: u32,
    pub base: u64,
    pub pages: u64,
    pub attr: u64,
}

impl Descriptor {
    pub fn end(&self) -> u64 {
        self.base + self.pages * PAGE
    }
}

/// How `allocate` may choose an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Anywhere. Below 4 GiB if there is room there: loaders written for
    /// thirty-two bit firmware still exist, and every firmware this one is
    /// compared with hands out low memory first.
    Anywhere,
    /// Anywhere whose last byte is at or below this address.
    Below(u64),
    /// Exactly here.
    At(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    OutOfResources,
    NotFound,
    InvalidParameter,
}

pub struct MemoryMap {
    descs: [Descriptor; MAX_DESCRIPTORS],
    len: usize,
    /// Changes every time the map does; `ExitBootServices` refuses a key
    /// that is not the current one.
    pub key: usize,
}

impl Default for MemoryMap {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryMap {
    pub const fn new() -> Self {
        MemoryMap {
            descs: [Descriptor {
                kind: 0,
                base: 0,
                pages: 0,
                attr: 0,
            }; MAX_DESCRIPTORS],
            len: 0,
            key: 1,
        }
    }

    pub fn descriptors(&self) -> &[Descriptor] {
        &self.descs[..self.len]
    }

    /// Set `[base, base + pages)` to `kind`, whatever it was before. This is
    /// how the map is first built, and how the firmware claims what it is
    /// already sitting in.
    pub fn set(&mut self, base: u64, pages: u64, kind: u32, attr: u64) -> Result<(), Error> {
        if pages == 0 {
            return Ok(());
        }
        let end = base + pages * PAGE;
        // Cut out whatever overlaps, keeping the parts outside.
        let mut i = 0;
        while i < self.len {
            let d = self.descs[i];
            if d.end() <= base || d.base >= end {
                i += 1;
                continue;
            }
            self.remove(i);
            if d.base < base {
                self.insert_sorted(Descriptor {
                    pages: (base - d.base) / PAGE,
                    ..d
                })?;
            }
            if d.end() > end {
                self.insert_sorted(Descriptor {
                    base: end,
                    pages: (d.end() - end) / PAGE,
                    ..d
                })?;
            }
            // Anything inserted lands in order, so start again from where
            // the removed one was; the inserted pieces are outside the range
            // and are stepped over.
        }
        self.insert_sorted(Descriptor {
            kind,
            base,
            pages,
            attr,
        })?;
        self.merge();
        self.key += 1;
        Ok(())
    }

    /// Take `pages` of conventional memory for `kind`.
    pub fn allocate(&mut self, placement: Placement, kind: u32, pages: u64) -> Result<u64, Error> {
        if pages == 0 {
            return Err(Error::InvalidParameter);
        }
        let size = pages * PAGE;
        let base = match placement {
            Placement::At(at) => {
                if !at.is_multiple_of(PAGE) {
                    return Err(Error::InvalidParameter);
                }
                let fits = self.descriptors().iter().any(|d| {
                    d.kind == kind::CONVENTIONAL && d.base <= at && at + size <= d.end()
                });
                if !fits {
                    return Err(Error::NotFound);
                }
                at
            }
            Placement::Below(max) => self.highest(size, max).ok_or(Error::OutOfResources)?,
            Placement::Anywhere => self
                .highest(size, 0xFFFF_FFFF)
                .or_else(|| self.highest(size, u64::MAX))
                .ok_or(Error::OutOfResources)?,
        };
        let attr = self
            .descriptors()
            .iter()
            .find(|d| d.base <= base && base < d.end())
            .map_or(attr::MEMORY, |d| d.attr);
        self.set(base, pages, kind, attr)?;
        Ok(base)
    }

    /// The highest address at which `size` bytes of conventional memory end
    /// at or below `max`.
    fn highest(&self, size: u64, max: u64) -> Option<u64> {
        self.descriptors()
            .iter()
            .rev()
            .filter(|d| d.kind == kind::CONVENTIONAL)
            .filter_map(|d| {
                let top = d.end().min(max.saturating_add(1)) & !(PAGE - 1);
                (top >= d.base + size).then(|| top - size)
            })
            .max()
    }

    /// Give back an allocation. It must be memory that was allocated: freeing
    /// conventional memory, or a range that reaches into something nobody
    /// allocated, is refused.
    pub fn free(&mut self, base: u64, pages: u64) -> Result<(), Error> {
        if !base.is_multiple_of(PAGE) || pages == 0 {
            return Err(Error::InvalidParameter);
        }
        let end = base + pages * PAGE;
        let mut covered = base;
        for d in self.descriptors() {
            if d.end() <= covered || d.base > covered {
                continue;
            }
            if !allocatable(d.kind) {
                return Err(Error::NotFound);
            }
            covered = d.end();
            if covered >= end {
                break;
            }
        }
        if covered < end {
            return Err(Error::NotFound);
        }
        let attr = self
            .descriptors()
            .iter()
            .find(|d| d.base <= base && base < d.end())
            .map_or(attr::MEMORY, |d| d.attr);
        self.set(base, pages, kind::CONVENTIONAL, attr)
    }

    /// The kind of the page holding `at`.
    pub fn kind_of(&self, at: u64) -> Option<u32> {
        self.descriptors()
            .iter()
            .find(|d| d.base <= at && at < d.end())
            .map(|d| d.kind)
    }

    fn remove(&mut self, i: usize) {
        self.descs.copy_within(i + 1..self.len, i);
        self.len -= 1;
    }

    fn insert_sorted(&mut self, d: Descriptor) -> Result<(), Error> {
        if self.len == MAX_DESCRIPTORS {
            return Err(Error::OutOfResources);
        }
        let at = self.descs[..self.len].partition_point(|x| x.base < d.base);
        self.descs.copy_within(at..self.len, at + 1);
        self.descs[at] = d;
        self.len += 1;
        Ok(())
    }

    /// Join neighbours of the same kind, so a map that has been allocated
    /// from and freed back is as short as it was.
    fn merge(&mut self) {
        let mut i = 0;
        while i + 1 < self.len {
            let (a, b) = (self.descs[i], self.descs[i + 1]);
            if a.kind == b.kind && a.attr == b.attr && a.end() == b.base {
                self.descs[i].pages += b.pages;
                self.remove(i + 1);
            } else {
                i += 1;
            }
        }
    }
}

/// Whether memory of this kind is the kind an allocation leaves behind.
fn allocatable(k: u32) -> bool {
    matches!(
        k,
        kind::LOADER_CODE
            | kind::LOADER_DATA
            | kind::BOOT_SERVICES_CODE
            | kind::BOOT_SERVICES_DATA
            | kind::RUNTIME_SERVICES_CODE
            | kind::RUNTIME_SERVICES_DATA
            | kind::ACPI_RECLAIM
            | kind::ACPI_NVS
            | kind::PERSISTENT
    ) || k >= 0x7000_0000
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> MemoryMap {
        let mut m = MemoryMap::new();
        m.set(0, 0x9F, kind::CONVENTIONAL, attr::MEMORY).unwrap();
        m.set(0x10_0000, (0xC000_0000 - 0x10_0000) / PAGE, kind::CONVENTIONAL, attr::MEMORY)
            .unwrap();
        m.set(0x1_0000_0000, 0x4_0000, kind::CONVENTIONAL, attr::MEMORY)
            .unwrap();
        m
    }

    #[test]
    fn anywhere_is_low_and_from_the_top() {
        let mut m = machine();
        let a = m.allocate(Placement::Anywhere, kind::LOADER_DATA, 2).unwrap();
        assert_eq!(a, 0xC000_0000 - 0x2000);
        let b = m.allocate(Placement::Anywhere, kind::LOADER_DATA, 1).unwrap();
        assert_eq!(b, a - 0x1000);
        // Same kind, adjacent: one descriptor.
        assert_eq!(
            m.descriptors()
                .iter()
                .filter(|d| d.kind == kind::LOADER_DATA)
                .count(),
            1
        );
    }

    #[test]
    fn exact_and_bounded_placements() {
        let mut m = machine();
        assert_eq!(
            m.allocate(Placement::At(0x100_0000), kind::LOADER_CODE, 16),
            Ok(0x100_0000)
        );
        // Taken now.
        assert_eq!(
            m.allocate(Placement::At(0x100_0000), kind::LOADER_CODE, 1),
            Err(Error::NotFound)
        );
        // Not memory at all.
        assert_eq!(
            m.allocate(Placement::At(0xA_0000), kind::LOADER_CODE, 1),
            Err(Error::NotFound)
        );
        let low = m.allocate(Placement::Below(0xF_FFFF), kind::BOOT_SERVICES_DATA, 1).unwrap();
        assert_eq!(low, 0x9E000);
    }

    #[test]
    fn freeing_puts_it_back_as_it_was() {
        let mut m = machine();
        let before = m.descriptors().to_vec();
        let a = m.allocate(Placement::At(0x20_0000), kind::LOADER_DATA, 4).unwrap();
        assert_eq!(m.descriptors().len(), before.len() + 2);
        m.free(a, 4).unwrap();
        assert_eq!(m.descriptors(), &before[..]);
        // Twice is refused.
        assert_eq!(m.free(a, 4), Err(Error::NotFound));
    }

    #[test]
    fn the_key_changes_with_the_map() {
        let mut m = machine();
        let k = m.key;
        m.allocate(Placement::Anywhere, kind::LOADER_DATA, 1).unwrap();
        assert_ne!(m.key, k);
    }

    #[test]
    fn set_cuts_through_what_was_there() {
        let mut m = machine();
        m.set(0xE_0000, 0x20, kind::RESERVED, 0).unwrap();
        m.set(0x9F000 - 0x1000, 2, kind::BOOT_SERVICES_DATA, attr::MEMORY).unwrap();
        let d = m.descriptors();
        for w in d.windows(2) {
            assert!(w[0].end() <= w[1].base, "{w:?} overlap");
        }
        assert_eq!(m.kind_of(0x9E000), Some(kind::BOOT_SERVICES_DATA));
        assert_eq!(m.kind_of(0x9F000), Some(kind::BOOT_SERVICES_DATA));
        assert_eq!(m.kind_of(0x9D000), Some(kind::CONVENTIONAL));
    }

    #[test]
    fn above_4g_when_low_memory_is_gone() {
        let mut m = MemoryMap::new();
        m.set(0x10_0000, 1, kind::CONVENTIONAL, attr::MEMORY).unwrap();
        m.set(0x1_0000_0000, 4, kind::CONVENTIONAL, attr::MEMORY).unwrap();
        assert_eq!(m.allocate(Placement::Anywhere, kind::LOADER_DATA, 2), Ok(0x1_0000_2000));
    }
}
