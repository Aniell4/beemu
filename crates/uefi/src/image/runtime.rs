//! Runtime services: what is still there once the operating system owns the
//! machine — the clock, the variable store, reset, and the move to the
//! addresses the operating system chooses.
//!
//! Everything here has to work at two addresses. Until the operating system
//! calls `SetVirtualAddressMap` the firmware runs where the stub put it;
//! afterwards it runs wherever the operating system mapped it, and every
//! address the image holds has been moved by the relocations the build left
//! in it. So nothing here keeps a pointer it computed at run time, other
//! than the few the move itself converts, and nothing here touches boot
//! services memory, which the operating system has taken back by then.

use crate::arch::{outb, outw};
use crate::efi::*;
use crate::global::Global;
use beemu_uefi::guid::{self, Guid};
use core::ffi::c_void;

/// Variables, packed: a 32-byte header, the name, the data, each record
/// padded to eight bytes. In the image, so it is runtime memory.
const STORE: usize = 128 * 1024;
/// The most any one variable may hold.
const MAX_VARIABLE: usize = 32 * 1024;

struct Store {
    bytes: [u8; STORE],
    len: usize,
}

static VARS: Global<Store> = Global::new(Store {
    bytes: [0; STORE],
    len: 0,
});

static SCRATCH: Global<[u8; MAX_VARIABLE]> = Global::new([0; MAX_VARIABLE]);

struct Runtime {
    /// After ExitBootServices: variables without runtime access vanish.
    at_runtime: bool,
    virtual_mode: bool,
    /// The image as it is now, and its relocations, for the move.
    image_base: u64,
    relocs: u64,
    reloc_count: u32,
    /// Where the operating system put each runtime range.
    map: [(u64, u64, u64); 64],
    map_len: usize,
    /// The address-change notifications, copied out of boot services memory
    /// when that memory was given up.
    va_notify: [(usize, usize); 16],
    va_len: usize,
    monotonic_high: u32,
    /// The SPI controller's registers: physical until the move, then
    /// wherever the operating system mapped them. Zero for none.
    spibar: u64,
    /// How many 4 KiB blocks of flash the saved store last took.
    nv_blocks: usize,
}

static RT: Global<Runtime> = Global::new(Runtime {
    at_runtime: false,
    virtual_mode: false,
    image_base: 0,
    relocs: 0,
    reloc_count: 0,
    map: [(0, 0, 0); 64],
    map_len: 0,
    va_notify: [(0, 0); 16],
    va_len: 0,
    monotonic_high: 0,
    spibar: 0,
    nv_blocks: 0,
});

pub static RUNTIME_SERVICES: Global<RuntimeServices> = Global::new(RuntimeServices {
    hdr: TableHeader {
        signature: 0x5652_4553_544E_5552,
        revision: SPEC_REVISION,
        header_size: core::mem::size_of::<RuntimeServices>() as u32,
        crc32: 0,
        reserved: 0,
    },
    get_time,
    set_time,
    get_wakeup_time,
    set_wakeup_time,
    set_virtual_address_map,
    convert_pointer,
    get_variable,
    get_next_variable_name,
    set_variable,
    get_next_high_monotonic_count,
    reset_system,
    update_capsule,
    query_capsule_capabilities,
    query_variable_info,
});

/// Record where the image is and keep its relocations in runtime memory.
pub fn init(image_base: u64, relocs_in_flash: *const u32, count: u32) {
    let r = RT.get();
    r.image_base = image_base;
    let bytes = count as usize * 4;
    let p = crate::mem::pool_alloc(beemu_uefi::memmap::kind::RUNTIME_SERVICES_DATA, bytes.max(4));
    // SAFETY: `count` relocations in flash; `p` holds as many.
    unsafe { core::ptr::copy_nonoverlapping(relocs_in_flash as *const u8, p, bytes) };
    r.relocs = p as u64;
    r.reloc_count = count;
    crate::boot::checksum(RUNTIME_SERVICES.ptr().cast(), core::mem::size_of::<RuntimeServices>());
}

/// Boot services are over.
pub fn enter_runtime() {
    let r = RT.get();
    r.at_runtime = true;
    r.va_len = 0;
    for (f, ctx) in crate::events::virtual_address_notifications() {
        if r.va_len < r.va_notify.len() {
            r.va_notify[r.va_len] = (f, ctx);
            r.va_len += 1;
        }
    }
}

// --- time ------------------------------------------------------------------------------

unsafe extern "efiapi" fn get_time(t: *mut Time, caps: *mut TimeCapabilities) -> Status {
    if t.is_null() {
        return INVALID_PARAMETER;
    }
    *t = crate::time::read_rtc();
    if !caps.is_null() {
        *caps = TimeCapabilities {
            resolution: 1,
            accuracy: 50_000_000,
            sets_to_zero: 0,
        };
    }
    SUCCESS
}

unsafe extern "efiapi" fn set_time(t: *const Time) -> Status {
    if t.is_null() {
        return INVALID_PARAMETER;
    }
    let t = &*t;
    if !(1900..=9999).contains(&t.year) || !(1..=12).contains(&t.month) || !(1..=31).contains(&t.day) || t.hour > 23 || t.minute > 59 || t.second > 59 {
        return INVALID_PARAMETER;
    }
    crate::time::write_rtc(t);
    SUCCESS
}

unsafe extern "efiapi" fn get_wakeup_time(_e: *mut Bool, _p: *mut Bool, _t: *mut Time) -> Status {
    UNSUPPORTED
}

unsafe extern "efiapi" fn set_wakeup_time(_e: Bool, _t: *const Time) -> Status {
    UNSUPPORTED
}

// --- moving ------------------------------------------------------------------------------

unsafe extern "efiapi" fn set_virtual_address_map(
    size: usize,
    desc_size: usize,
    _version: u32,
    map: *mut MemoryDescriptor,
) -> Status {
    let r = RT.get();
    if !r.at_runtime || r.virtual_mode || map.is_null() || desc_size < 40 {
        return UNSUPPORTED;
    }
    r.map_len = 0;
    let mut new_base = None;
    for i in 0..size / desc_size {
        let d = ((map as *mut u8).add(i * desc_size) as *const MemoryDescriptor).read_unaligned();
        if d.attribute & beemu_uefi::memmap::attr::RUNTIME == 0 {
            continue;
        }
        if r.map_len < r.map.len() {
            r.map[r.map_len] = (d.physical_start, d.virtual_start, d.pages);
            r.map_len += 1;
        }
        let end = d.physical_start + d.pages * 4096;
        if (d.physical_start..end).contains(&r.image_base) && new_base.is_none() {
            new_base = Some(d.virtual_start + (r.image_base - d.physical_start));
        }
    }
    let Some(new_base) = new_base else {
        return NOT_FOUND;
    };
    // The notifications run first, while every address is still the one
    // they were registered at; they convert their own pointers.
    for i in 0..r.va_len {
        let (f, ctx) = r.va_notify[i];
        let f: EventNotify = core::mem::transmute(f);
        f(core::ptr::null_mut(), ctx as *mut c_void);
    }
    // The pointers the firmware set at run time.
    let st = crate::boot::SYSTEM_TABLE.get();
    st.runtime_services = convert(st.runtime_services as u64) as *mut RuntimeServices;
    st.firmware_vendor = convert(st.firmware_vendor as u64) as *const u16;
    st.configuration_table = convert(st.configuration_table as u64) as *mut ConfigurationTable;
    if r.spibar != 0 {
        r.spibar = convert(r.spibar);
    }
    // And the ones the build left: every address in the image. After this
    // loop no address held in memory is valid until the operating system
    // switches to its mapping, so nothing below follows one.
    let delta = new_base.wrapping_sub(r.image_base);
    let relocs = r.relocs as *const u32;
    let base = r.image_base;
    for i in 0..r.reloc_count as usize {
        let at = (base + *relocs.add(i) as u64) as *mut u64;
        at.write_unaligned(at.read_unaligned().wrapping_add(delta));
    }
    r.virtual_mode = true;
    r.image_base = new_base;
    crate::boot::checksum(RUNTIME_SERVICES.ptr().cast(), core::mem::size_of::<RuntimeServices>());
    crate::boot::checksum_system_table();
    SUCCESS
}

fn convert(phys: u64) -> u64 {
    let r = RT.get();
    for &(p, v, pages) in &r.map[..r.map_len] {
        if (p..p + pages * 4096).contains(&phys) {
            return v + (phys - p);
        }
    }
    phys
}

unsafe extern "efiapi" fn convert_pointer(disposition: usize, address: *mut *mut c_void) -> Status {
    if address.is_null() {
        return INVALID_PARAMETER;
    }
    let p = *address as u64;
    if p == 0 {
        return if disposition & OPTIONAL_PTR != 0 { SUCCESS } else { INVALID_PARAMETER };
    }
    let r = RT.get();
    for &(phys, v, pages) in &r.map[..r.map_len] {
        if (phys..phys + pages * 4096).contains(&p) {
            *address = (v + (p - phys)) as *mut c_void;
            return SUCCESS;
        }
    }
    NOT_FOUND
}

// --- variables ------------------------------------------------------------------------------

const HEADER: usize = 32;

#[derive(Clone, Copy)]
struct Record {
    at: usize,
    total: usize,
    attr: u32,
    name_bytes: usize,
    data_len: usize,
    guid: Guid,
}

fn rd32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn records() -> impl Iterator<Item = Record> {
    let s = VARS.get();
    let mut at = 0usize;
    core::iter::from_fn(move || {
        if at + HEADER > s.len {
            return None;
        }
        let b = &s.bytes;
        let total = rd32(b, at) as usize;
        if total < HEADER {
            return None;
        }
        let r = Record {
            at,
            total,
            attr: rd32(b, at + 4),
            name_bytes: rd32(b, at + 8) as usize,
            data_len: rd32(b, at + 12) as usize,
            guid: Guid::from_bytes(&b[at + 16..at + 32]),
        };
        at += total;
        Some(r)
    })
}

impl Record {
    fn name(&self) -> &'static [u8] {
        let s = VARS.get();
        &s.bytes[self.at + HEADER..self.at + HEADER + self.name_bytes]
    }
    fn data(&self) -> &'static [u8] {
        let s = VARS.get();
        let from = self.at + HEADER + self.name_bytes;
        &s.bytes[from..from + self.data_len]
    }
    fn visible(&self) -> bool {
        !RT.get().at_runtime || self.attr & VARIABLE_RUNTIME_ACCESS != 0
    }
}

/// A name as stored: UTF-16, little-endian, with its terminator.
unsafe fn name_bytes(name: *const Char16) -> Option<&'static [u8]> {
    let mut n = 0;
    while *name.add(n) != 0 {
        n += 1;
        if n > 1024 {
            return None;
        }
    }
    Some(core::slice::from_raw_parts(name as *const u8, (n + 1) * 2))
}

fn find(name: &[u8], g: &Guid) -> Option<Record> {
    records().find(|r| r.guid == *g && r.name() == name)
}

fn remove(r: Record) {
    let s = VARS.get();
    s.bytes.copy_within(r.at + r.total..s.len, r.at);
    s.len -= r.total;
}

fn append(name: &[u8], g: &Guid, attr: u32, data: &[u8]) -> Result<(), Status> {
    let s = VARS.get();
    let total = (HEADER + name.len() + data.len()).next_multiple_of(8);
    if s.len + total > STORE {
        return Err(OUT_OF_RESOURCES);
    }
    let at = s.len;
    let b = &mut s.bytes;
    b[at..at + total].fill(0);
    b[at..at + 4].copy_from_slice(&(total as u32).to_le_bytes());
    b[at + 4..at + 8].copy_from_slice(&attr.to_le_bytes());
    b[at + 8..at + 12].copy_from_slice(&(name.len() as u32).to_le_bytes());
    b[at + 12..at + 16].copy_from_slice(&(data.len() as u32).to_le_bytes());
    b[at + 16..at + 32].copy_from_slice(&g.to_bytes());
    b[at + HEADER..at + HEADER + name.len()].copy_from_slice(name);
    b[at + HEADER + name.len()..at + HEADER + name.len() + data.len()].copy_from_slice(data);
    s.len += total;
    Ok(())
}

/// Set a variable from the firmware's own side.
pub fn set(name: &str, g: &Guid, attr: u32, data: &[u8]) {
    let mut n: alloc::vec::Vec<u8> = alloc::vec::Vec::new();
    for c in name.encode_utf16().chain(core::iter::once(0)) {
        n.extend_from_slice(&c.to_le_bytes());
    }
    if let Some(r) = find(&n, g) {
        remove(r);
    }
    let _ = append(&n, g, attr, data);
    if attr & VARIABLE_NON_VOLATILE != 0 {
        save();
    }
}

pub fn get(name: &str, g: &Guid) -> Option<alloc::vec::Vec<u8>> {
    let mut n: alloc::vec::Vec<u8> = alloc::vec::Vec::new();
    for c in name.encode_utf16().chain(core::iter::once(0)) {
        n.extend_from_slice(&c.to_le_bytes());
    }
    find(&n, g).map(|r| r.data().to_vec())
}

unsafe extern "efiapi" fn get_variable(
    name: *const Char16,
    g: *const Guid,
    attr: *mut u32,
    size: *mut usize,
    data: *mut c_void,
) -> Status {
    if name.is_null() || g.is_null() || size.is_null() {
        return INVALID_PARAMETER;
    }
    let Some(n) = name_bytes(name) else {
        return INVALID_PARAMETER;
    };
    let Some(r) = find(n, &*g).filter(|r| r.visible()) else {
        return NOT_FOUND;
    };
    if !attr.is_null() {
        *attr = r.attr;
    }
    if *size < r.data_len {
        *size = r.data_len;
        return BUFFER_TOO_SMALL;
    }
    if data.is_null() && r.data_len > 0 {
        return INVALID_PARAMETER;
    }
    core::ptr::copy_nonoverlapping(r.data().as_ptr(), data.cast::<u8>(), r.data_len);
    *size = r.data_len;
    SUCCESS
}

unsafe extern "efiapi" fn get_next_variable_name(size: *mut usize, name: *mut Char16, g: *mut Guid) -> Status {
    if size.is_null() || name.is_null() || g.is_null() {
        return INVALID_PARAMETER;
    }
    let mut it = records().filter(|r| r.visible());
    let next = if *name == 0 {
        it.next()
    } else {
        let Some(current) = name_bytes(name) else {
            return INVALID_PARAMETER;
        };
        let cg = *g;
        if find(current, &cg).filter(|r| r.visible()).is_none() {
            return INVALID_PARAMETER;
        }
        let mut seen = false;
        it.find(|r| {
            if seen {
                return true;
            }
            if r.guid == cg && r.name() == current {
                seen = true;
            }
            false
        })
    };
    let Some(r) = next else {
        return NOT_FOUND;
    };
    if *size < r.name_bytes {
        *size = r.name_bytes;
        return BUFFER_TOO_SMALL;
    }
    core::ptr::copy_nonoverlapping(r.name().as_ptr(), name.cast::<u8>(), r.name_bytes);
    *g = r.guid;
    *size = r.name_bytes;
    SUCCESS
}

unsafe extern "efiapi" fn set_variable(
    name: *const Char16,
    g: *const Guid,
    attr: u32,
    size: usize,
    data: *const c_void,
) -> Status {
    // Whether the flash has to hear about it: a non-volatile variable made,
    // changed or deleted.
    let was_kept = !name.is_null()
        && !g.is_null()
        && name_bytes(name)
            .and_then(|n| find(n, &*g))
            .is_some_and(|r| r.attr & VARIABLE_NON_VOLATILE != 0);
    let s = change_variable(name, g, attr, size, data);
    if s == SUCCESS && (was_kept || attr & VARIABLE_NON_VOLATILE != 0) {
        save();
    }
    s
}

unsafe fn change_variable(
    name: *const Char16,
    g: *const Guid,
    attr: u32,
    size: usize,
    data: *const c_void,
) -> Status {
    if name.is_null() || g.is_null() || *name == 0 {
        return INVALID_PARAMETER;
    }
    let Some(n) = name_bytes(name) else {
        return INVALID_PARAMETER;
    };
    let rt = RT.get();
    let existing = find(n, &*g);
    // Runtime access without boot services access is not a combination.
    if attr & VARIABLE_RUNTIME_ACCESS != 0 && attr & VARIABLE_BOOTSERVICE_ACCESS == 0 {
        return INVALID_PARAMETER;
    }
    if rt.at_runtime {
        if attr != 0 && attr & VARIABLE_RUNTIME_ACCESS == 0 {
            return INVALID_PARAMETER;
        }
        if existing.is_some_and(|r| !r.visible()) {
            return NOT_FOUND;
        }
        // Volatile variables are a boot-time thing.
        if attr != 0 && attr & VARIABLE_NON_VOLATILE == 0 {
            return INVALID_PARAMETER;
        }
    }
    if attr & VARIABLE_HARDWARE_ERROR_RECORD != 0 {
        return INVALID_PARAMETER;
    }
    // A delete: no attributes, or no data.
    if attr & !VARIABLE_APPEND_WRITE == 0 || size == 0 && attr & VARIABLE_APPEND_WRITE == 0 {
        return match existing {
            Some(r) => {
                remove(r);
                SUCCESS
            }
            None => NOT_FOUND,
        };
    }
    if data.is_null() || size > MAX_VARIABLE {
        return INVALID_PARAMETER;
    }
    let mut bytes = core::slice::from_raw_parts(data as *const u8, size);
    // Authenticated writes carry a time stamp and a signature in front of
    // the data. The keys that would check them are not enrolled — the
    // machine is in setup mode — so the write is taken as the specification
    // takes it in setup mode, with the authentication stripped.
    if attr & VARIABLE_TIME_BASED_AUTHENTICATED_WRITE_ACCESS != 0 {
        match crate::secure::strip_authentication(bytes) {
            Some(rest) => bytes = rest,
            None => return SECURITY_VIOLATION,
        }
    }
    let stored_attr = attr & !VARIABLE_APPEND_WRITE;
    if let Some(r) = existing {
        if r.attr & !VARIABLE_TIME_BASED_AUTHENTICATED_WRITE_ACCESS != stored_attr & !VARIABLE_TIME_BASED_AUTHENTICATED_WRITE_ACCESS {
            return INVALID_PARAMETER;
        }
        if attr & VARIABLE_APPEND_WRITE != 0 {
            // Not on the stack: the operating system calls in on a kernel
            // stack, and Windows' are smaller than a variable can be.
            let joined = &mut SCRATCH.get()[..];
            let old = r.data();
            if old.len() + bytes.len() > MAX_VARIABLE {
                return OUT_OF_RESOURCES;
            }
            joined[..old.len()].copy_from_slice(old);
            joined[old.len()..old.len() + bytes.len()].copy_from_slice(bytes);
            let len = old.len() + bytes.len();
            remove(r);
            return match append(n, &*g, stored_attr, &joined[..len]) {
                Ok(()) => SUCCESS,
                Err(e) => e,
            };
        }
        remove(r);
    }
    match append(n, &*g, stored_attr, bytes) {
        Ok(()) => SUCCESS,
        Err(e) => e,
    }
}

unsafe extern "efiapi" fn query_variable_info(attr: u32, max: *mut u64, left: *mut u64, max_one: *mut u64) -> Status {
    if max.is_null() || left.is_null() || max_one.is_null() || attr == 0 {
        return INVALID_PARAMETER;
    }
    *max = STORE as u64;
    *left = (STORE - VARS.get().len) as u64;
    *max_one = MAX_VARIABLE as u64;
    SUCCESS
}

// --- keeping them ----------------------------------------------------------------------------
//
// The non-volatile variables live in the flash part's variable store, as a
// header — "BEEMUNV1", the length of what follows, its CRC — and then the
// records exactly as they are kept in memory. The store is read from flash
// as memory when the firmware starts, and written back through the SPI
// controller whenever a non-volatile variable changes, at boot or at
// runtime.

const NV_MAGIC: &[u8; 8] = b"BEEMUNV1";
const NV_HEADER: usize = 16;
const BLOCK: usize = 4096;

static NVBUF: Global<[u8; STORE + NV_HEADER]> = Global::new([0; STORE + NV_HEADER]);

const HSFSTS_CTL: u64 = 0x04;
const FADDR: u64 = 0x08;
const FDATA: u64 = 0x10;
const FDONE: u32 = 1 << 0;
const FCERR: u32 = 1 << 1;
const H_AEL: u32 = 1 << 2;
const FGO: u32 = 1 << 16;
const CYCLE_WRITE: u32 = 2;
const CYCLE_ERASE_4K: u32 = 3;

fn spi(off: u64) -> *mut u32 {
    (RT.get().spibar + off) as *mut u32
}

/// One hardware-sequenced cycle.
fn spi_cycle(cycle: u32, at: u32, n: usize) -> bool {
    // SAFETY: the controller's registers, mapped wherever they are now.
    unsafe {
        spi(FADDR).write_volatile(at);
        spi(HSFSTS_CTL).write_volatile(FDONE | FCERR | H_AEL);
        spi(HSFSTS_CTL).write_volatile(FGO | cycle << 17 | ((n as u32 - 1) & 0x3F) << 24);
        for _ in 0..1_000_000 {
            let st = spi(HSFSTS_CTL).read_volatile();
            if st & FDONE != 0 {
                return st & FCERR == 0;
            }
            core::hint::spin_loop();
        }
    }
    false
}

/// Give the variable store a flash part to live in.
pub fn attach_flash(spibar: u64) {
    RT.get().spibar = spibar;
}

/// Take in what the store held when the machine was last running.
pub fn load_persisted() {
    let flash = (beemu_uefi::layout::FLASH_BASE + beemu_uefi::layout::NVRAM_OFFSET) as *const u8;
    // SAFETY: the flash part is mapped during boot services.
    let head = unsafe { core::slice::from_raw_parts(flash, NV_HEADER) };
    if &head[..8] != NV_MAGIC {
        log!("variables: the store is empty");
        return;
    }
    let len = rd32(head, 8) as usize;
    if len > STORE {
        return;
    }
    // SAFETY: as above.
    let body = unsafe { core::slice::from_raw_parts(flash.add(NV_HEADER), len) };
    if beemu_uefi::crc32::crc32(body) != rd32(head, 12) {
        log!("variables: the store is damaged and is not used");
        return;
    }
    let s = VARS.get();
    s.bytes[..len].copy_from_slice(body);
    s.len = len;
    // Only whole, sane records are kept.
    let good: usize = records().map(|r| r.total).sum();
    s.len = good;
    RT.get().nv_blocks = (NV_HEADER + len).div_ceil(BLOCK);
    log!("variables: {} bytes from flash", good);
}

/// Write the non-volatile variables back to flash.
fn save() {
    let r = RT.get();
    if r.spibar == 0 {
        return;
    }
    let buf = NVBUF.get();
    let mut len = NV_HEADER;
    for rec in records().filter(|r| r.attr & VARIABLE_NON_VOLATILE != 0) {
        let s = VARS.get();
        buf[len..len + rec.total].copy_from_slice(&s.bytes[rec.at..rec.at + rec.total]);
        len += rec.total;
    }
    let body = (len - NV_HEADER) as u32;
    buf[..8].copy_from_slice(NV_MAGIC);
    buf[8..12].copy_from_slice(&body.to_le_bytes());
    let crc = beemu_uefi::crc32::crc32(&buf[NV_HEADER..len]);
    buf[12..16].copy_from_slice(&crc.to_le_bytes());
    let blocks = len.div_ceil(BLOCK);
    let base = beemu_uefi::layout::NVRAM_OFFSET as usize;
    for b in 0..blocks.max(r.nv_blocks) {
        if !spi_cycle(CYCLE_ERASE_4K, (base + b * BLOCK) as u32, 1) {
            return;
        }
    }
    for (i, chunk) in buf[..len].chunks(64).enumerate() {
        // An erased part is all ones; a chunk that is too needs no cycle.
        if chunk.iter().all(|&b| b == 0xFF) {
            continue;
        }
        let mut words = [0xFFFF_FFFFu32; 16];
        for (w, c) in words.iter_mut().zip(chunk.chunks(4)) {
            let mut b = [0xFF; 4];
            b[..c.len()].copy_from_slice(c);
            *w = u32::from_le_bytes(b);
        }
        for (k, w) in words.iter().enumerate() {
            // SAFETY: the controller's data registers.
            unsafe { spi(FDATA + k as u64 * 4).write_volatile(*w) };
        }
        if !spi_cycle(CYCLE_WRITE, (base + i * 64) as u32, chunk.len()) {
            return;
        }
    }
    r.nv_blocks = blocks;
}

// --- the rest ------------------------------------------------------------------------------

unsafe extern "efiapi" fn get_next_high_monotonic_count(out: *mut u32) -> Status {
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    let r = RT.get();
    r.monotonic_high += 1;
    *out = r.monotonic_high;
    SUCCESS
}

unsafe extern "efiapi" fn reset_system(kind: u32, _status: Status, _size: usize, _data: *const c_void) -> ! {
    match kind {
        RESET_SHUTDOWN => {
            // S5 through the chipset's power management block: PM1a_CNT,
            // `beemu_devices::acpi_pm::PM1_CNT`.
            outw(0x1804, 5 << 10 | 1 << 13);
        }
        _ => {
            // The reset control register: a full reset.
            outb(0xCF9, 0x02);
            outb(0xCF9, 0x06);
        }
    }
    loop {
        core::arch::asm!("cli", "hlt");
    }
}

unsafe extern "efiapi" fn update_capsule(_c: *mut *mut c_void, _n: usize, _sg: u64) -> Status {
    UNSUPPORTED
}

unsafe extern "efiapi" fn query_capsule_capabilities(_c: *mut *mut c_void, _n: usize, _max: *mut u64, _kind: *mut u32) -> Status {
    UNSUPPORTED
}

/// The variables every board has before anything has been installed.
pub fn defaults() {
    let bs_rt = VARIABLE_BOOTSERVICE_ACCESS | VARIABLE_RUNTIME_ACCESS;
    let nv = VARIABLE_NON_VOLATILE | bs_rt;
    let g = &guid::GLOBAL_VARIABLE;
    if get("PlatformLang", g).is_none() {
        set("PlatformLang", g, nv, b"en-US\0");
    }
    if get("Lang", g).is_none() {
        set("Lang", g, nv, b"eng\0");
    }
    set("PlatformLangCodes", g, bs_rt, b"en-US\0");
    set("LangCodes", g, bs_rt, b"eng\0");
    if get("Timeout", g).is_none() {
        set("Timeout", g, nv, &1u16.to_le_bytes());
    }
    // Booting to the setup screen is a thing an operating system may ask
    // for.
    set("OsIndicationsSupported", g, bs_rt, &1u64.to_le_bytes());
    // Boot options may name a key, and may be applications.
    set("BootOptionSupport", g, bs_rt, &0x0000_0003u32.to_le_bytes());
    // SecureBoot and SetupMode are the Secure Boot module's: they depend on
    // the keys.
    set("AuditMode", g, bs_rt, &[0]);
    set("DeployedMode", g, bs_rt, &[0]);
    let mut sigs = alloc::vec::Vec::new();
    for s in [crate::secure::CERT_SHA256, crate::secure::CERT_RSA2048, crate::secure::CERT_X509] {
        sigs.extend_from_slice(&s.to_bytes());
    }
    set("SignatureSupport", g, bs_rt, &sigs);
}
