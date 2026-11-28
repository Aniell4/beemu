//! Memory services: pages, pools, the memory map, and the firmware's own
//! heap, which is a pool like any other.

use crate::efi::*;
use crate::global::Global;
use beemu_uefi::memmap::{attr, kind, MemoryMap, Placement, PAGE};
use core::alloc::{GlobalAlloc, Layout};
use core::ffi::c_void;

pub static MAP: Global<MemoryMap> = Global::new(MemoryMap::new());

pub fn map() -> &'static mut MemoryMap {
    MAP.get()
}

/// Allocate pages for the firmware itself.
pub fn pages(kind: u32, n: u64) -> Option<u64> {
    let at = map().allocate(Placement::Anywhere, kind, n).ok()?;
    // SAFETY: the pages were just allocated and are identity-mapped.
    unsafe { core::ptr::write_bytes(at as *mut u8, 0, (n * PAGE) as usize) };
    Some(at)
}

/// Pages below 4 GiB, for structures a 32-bit DMA engine has to reach.
pub fn low_pages(kind: u32, n: u64) -> Option<u64> {
    let at = map().allocate(Placement::Below(0xFFFF_FFFF), kind, n).ok()?;
    // SAFETY: as above.
    unsafe { core::ptr::write_bytes(at as *mut u8, 0, (n * PAGE) as usize) };
    Some(at)
}

fn valid_kind(k: u32) -> bool {
    k < kind::MAX && k != kind::RESERVED && k != kind::CONVENTIONAL && k != kind::UNUSABLE
        || k >= 0x7000_0000
}

fn status(e: beemu_uefi::memmap::Error) -> Status {
    match e {
        beemu_uefi::memmap::Error::OutOfResources => OUT_OF_RESOURCES,
        beemu_uefi::memmap::Error::NotFound => NOT_FOUND,
        beemu_uefi::memmap::Error::InvalidParameter => INVALID_PARAMETER,
    }
}

pub unsafe extern "efiapi" fn allocate_pages(how: u32, k: u32, n: usize, at: *mut u64) -> Status {
    if at.is_null() || !valid_kind(k) && k != kind::PERSISTENT {
        return INVALID_PARAMETER;
    }
    let placement = match how {
        ALLOCATE_ANY_PAGES => Placement::Anywhere,
        ALLOCATE_MAX_ADDRESS => Placement::Below(*at),
        ALLOCATE_ADDRESS => Placement::At(*at),
        _ => return INVALID_PARAMETER,
    };
    match map().allocate(placement, k, n as u64) {
        Ok(base) => {
            *at = base;
            SUCCESS
        }
        Err(e) => status(e),
    }
}

pub unsafe extern "efiapi" fn free_pages(at: u64, n: usize) -> Status {
    match map().free(at, n as u64) {
        Ok(()) => SUCCESS,
        Err(e) => status(e),
    }
}

/// The attribute a descriptor of this kind is reported with.
fn reported_attr(k: u32, a: u64) -> u64 {
    match k {
        kind::RUNTIME_SERVICES_CODE | kind::RUNTIME_SERVICES_DATA => a | attr::RUNTIME,
        _ => a,
    }
}

pub unsafe extern "efiapi" fn get_memory_map(
    size: *mut usize,
    out: *mut MemoryDescriptor,
    key: *mut usize,
    desc_size: *mut usize,
    version: *mut u32,
) -> Status {
    if size.is_null() {
        return INVALID_PARAMETER;
    }
    let m = map();
    let need = m.descriptors().len() * DESCRIPTOR_SIZE;
    if !desc_size.is_null() {
        *desc_size = DESCRIPTOR_SIZE;
    }
    if !version.is_null() {
        *version = DESCRIPTOR_VERSION;
    }
    if *size < need {
        *size = need;
        return BUFFER_TOO_SMALL;
    }
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    for (i, d) in m.descriptors().iter().enumerate() {
        let p = (out as *mut u8).add(i * DESCRIPTOR_SIZE);
        core::ptr::write_bytes(p, 0, DESCRIPTOR_SIZE);
        p.cast::<MemoryDescriptor>().write_unaligned(MemoryDescriptor {
            kind: d.kind,
            _pad: 0,
            physical_start: d.base,
            virtual_start: 0,
            pages: d.pages,
            attribute: reported_attr(d.kind, d.attr),
        });
    }
    *size = need;
    if !key.is_null() {
        *key = m.key;
    }
    SUCCESS
}

// --- pools ---------------------------------------------------------------------------

const POOL_MAGIC: u32 = 0x6C6F_6F70;
const HEADER: usize = 16;
/// Pools are carved from chunks of this many pages.
const CHUNK_PAGES: u64 = 16;
/// Anything this large gets pages of its own.
const BIG: usize = 16 * 1024;
const BIG_FLAG: u32 = 0x8000_0000;

#[repr(C)]
struct Header {
    magic: u32,
    /// The memory type, with BIG_FLAG for a block that is its own pages.
    kind: u32,
    /// Bytes in the block, header included.
    size: u64,
}

#[repr(C)]
struct Free {
    size: u64,
    next: *mut Free,
}

struct Pools {
    kinds: [u32; 24],
    lists: [*mut Free; 24],
    used: usize,
}

static POOLS: Global<Pools> = Global::new(Pools {
    kinds: [0; 24],
    lists: [core::ptr::null_mut(); 24],
    used: 0,
});

impl Pools {
    fn list(&mut self, k: u32) -> Option<&mut *mut Free> {
        let i = match self.kinds[..self.used].iter().position(|&x| x == k) {
            Some(i) => i,
            None if self.used < self.kinds.len() => {
                self.kinds[self.used] = k;
                self.used += 1;
                self.used - 1
            }
            None => return None,
        };
        Some(&mut self.lists[i])
    }
}

/// Put a free block back, in address order, joined to its neighbours.
unsafe fn insert(head: &mut *mut Free, at: *mut Free, size: u64) {
    let mut prev: *mut Free = core::ptr::null_mut();
    let mut cur = *head;
    while !cur.is_null() && (cur as usize) < at as usize {
        prev = cur;
        cur = (*cur).next;
    }
    (*at).size = size;
    (*at).next = cur;
    if !cur.is_null() && at as u64 + size == cur as u64 {
        (*at).size += (*cur).size;
        (*at).next = (*cur).next;
    }
    if prev.is_null() {
        *head = at;
    } else {
        (*prev).next = at;
        if prev as u64 + (*prev).size == at as u64 {
            (*prev).size += (*at).size;
            (*prev).next = (*at).next;
        }
    }
}

pub fn pool_alloc(k: u32, size: usize) -> *mut u8 {
    let need = (size + HEADER).next_multiple_of(16);
    // SAFETY: every pointer here is to memory this allocator owns.
    unsafe {
        if need >= BIG {
            let n = (need as u64).div_ceil(PAGE);
            let Ok(at) = map().allocate(Placement::Anywhere, k, n) else {
                return core::ptr::null_mut();
            };
            let h = at as *mut Header;
            h.write(Header {
                magic: POOL_MAGIC,
                kind: k | BIG_FLAG,
                size: n * PAGE,
            });
            return (at as *mut u8).add(HEADER);
        }
        let pools = POOLS.get();
        let Some(head) = pools.list(k) else {
            return core::ptr::null_mut();
        };
        loop {
            let mut prev: *mut Free = core::ptr::null_mut();
            let mut cur = *head;
            while !cur.is_null() {
                let have = (*cur).size as usize;
                if have >= need {
                    let next = (*cur).next;
                    let taken = if have - need >= 64 {
                        let rest = (cur as *mut u8).add(need) as *mut Free;
                        (*rest).size = (have - need) as u64;
                        (*rest).next = next;
                        if prev.is_null() {
                            *head = rest;
                        } else {
                            (*prev).next = rest;
                        }
                        need
                    } else {
                        if prev.is_null() {
                            *head = next;
                        } else {
                            (*prev).next = next;
                        }
                        have
                    };
                    let h = cur as *mut Header;
                    h.write(Header {
                        magic: POOL_MAGIC,
                        kind: k,
                        size: taken as u64,
                    });
                    return (cur as *mut u8).add(HEADER);
                }
                prev = cur;
                cur = (*cur).next;
            }
            // Nothing large enough: another chunk.
            let Ok(at) = map().allocate(Placement::Anywhere, k, CHUNK_PAGES) else {
                return core::ptr::null_mut();
            };
            insert(head, at as *mut Free, CHUNK_PAGES * PAGE);
        }
    }
}

/// # Safety
/// `p` came from `pool_alloc` and has not been freed.
pub unsafe fn pool_free(p: *mut u8) -> bool {
    if p.is_null() || (p as usize) < HEADER {
        return false;
    }
    let h = p.sub(HEADER) as *mut Header;
    if (*h).magic != POOL_MAGIC {
        return false;
    }
    (*h).magic = 0;
    let (k, size) = ((*h).kind, (*h).size);
    if k & BIG_FLAG != 0 {
        return map().free(h as u64, size / PAGE).is_ok();
    }
    let pools = POOLS.get();
    match pools.list(k) {
        Some(head) => {
            insert(head, h as *mut Free, size);
            true
        }
        None => false,
    }
}

pub unsafe extern "efiapi" fn allocate_pool(k: u32, size: usize, out: *mut *mut c_void) -> Status {
    if out.is_null() || !valid_kind(k) {
        return INVALID_PARAMETER;
    }
    let p = pool_alloc(k, size);
    if p.is_null() {
        return OUT_OF_RESOURCES;
    }
    *out = p.cast();
    SUCCESS
}

pub unsafe extern "efiapi" fn free_pool(p: *mut c_void) -> Status {
    if pool_free(p.cast()) {
        SUCCESS
    } else {
        INVALID_PARAMETER
    }
}

// --- the firmware's heap ---------------------------------------------------------------

pub struct Heap;

unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.align() <= 16 {
            return pool_alloc(kind::BOOT_SERVICES_DATA, l.size().max(1));
        }
        let n = (l.size() as u64).div_ceil(PAGE).max(1);
        match map().allocate(Placement::Anywhere, kind::BOOT_SERVICES_DATA, n) {
            Ok(at) => at as *mut u8,
            Err(_) => core::ptr::null_mut(),
        }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if l.align() <= 16 {
            pool_free(p);
        } else {
            let n = (l.size() as u64).div_ceil(PAGE).max(1);
            let _ = map().free(p as u64, n);
        }
    }
}

/// Copy `len` bytes, overlapping or not.
pub unsafe extern "efiapi" fn copy_mem(to: *mut c_void, from: *const c_void, len: usize) {
    core::ptr::copy(from.cast::<u8>(), to.cast::<u8>(), len);
}

pub unsafe extern "efiapi" fn set_mem(to: *mut c_void, len: usize, v: u8) {
    core::ptr::write_bytes(to.cast::<u8>(), v, len);
}
