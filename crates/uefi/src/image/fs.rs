//! The simple file system protocol, on every FAT volume the firmware finds.

use crate::block::BlockDev;
use crate::efi::*;
use crate::handles;
use alloc::boxed::Box;
use alloc::vec::Vec;
use beemu_uefi::fat::{self, Dir, Entry, Fat};
use beemu_uefi::guid::{self, Guid};
use core::ffi::c_void;

#[repr(C)]
pub struct Volume {
    proto: SimpleFileSystem,
    dev: *mut BlockDev,
    fat: Fat,
    cache_at: u64,
    cache: Vec<u8>,
}

const WINDOW: u64 = 64 * 1024;

/// The volume's bytes, with a window kept for the small reads a FAT walk is
/// made of: each step along a cluster chain is four bytes of the table.
struct Io<'a> {
    dev: &'a BlockDev,
    cache_at: &'a mut u64,
    cache: &'a mut Vec<u8>,
}

impl fat::Volume for Io<'_> {
    fn read(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), beemu_uefi::IoError> {
        self.read_cached(offset, buf).map_err(|()| beemu_uefi::IoError)
    }
}

impl Io<'_> {
    fn read_cached(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), ()> {
        if buf.len() as u64 > WINDOW / 4 {
            return self.dev.read_bytes(offset, buf);
        }
        let end = offset + buf.len() as u64;
        let hit = !self.cache.is_empty() && offset >= *self.cache_at && end <= *self.cache_at + self.cache.len() as u64;
        if !hit {
            let at = offset & !(WINDOW - 1);
            let size = (self.dev.media.last_block + 1) * self.dev.media.block_size as u64;
            let len = WINDOW.min(size.saturating_sub(at)).max(end - at);
            self.cache.resize(len as usize, 0);
            if self.dev.read_bytes(at, self.cache).is_err() {
                self.cache.clear();
                return self.dev.read_bytes(offset, buf);
            }
            *self.cache_at = at;
        }
        let from = (offset - *self.cache_at) as usize;
        buf.copy_from_slice(&self.cache[from..from + buf.len()]);
        Ok(())
    }
}

impl Volume {
    fn io(&mut self) -> (&Fat, Io<'_>) {
        // SAFETY: the device outlives the volume.
        let dev = unsafe { &*self.dev };
        (
            &self.fat,
            Io {
                dev,
                cache_at: &mut self.cache_at,
                cache: &mut self.cache,
            },
        )
    }
}

/// Put a file system on `dev` if it has a FAT volume.
pub fn probe(dev: *mut BlockDev) {
    // SAFETY: a live device.
    let d = unsafe { &*dev };
    let mut cache_at = 0;
    let mut cache = Vec::new();
    let mut io = Io {
        dev: d,
        cache_at: &mut cache_at,
        cache: &mut cache,
    };
    let Ok(f) = Fat::mount(&mut io) else {
        return;
    };
    log!("fs: {:?} volume, {} clusters", f.kind, f.clusters);
    let v = Box::into_raw(Box::new(Volume {
        proto: SimpleFileSystem {
            revision: 0x0001_0000,
            open_volume,
        },
        dev,
        fat: f,
        cache_at,
        cache,
    }));
    let mut h = d.handle;
    handles::install(&mut h, guid::SIMPLE_FILE_SYSTEM, v.cast());
}

/// One step of a path: the directory, and the entry that named it (none for
/// the root).
#[derive(Clone)]
struct Step {
    dir: Dir,
    entry: Option<Entry>,
}

#[repr(C)]
struct FileObj {
    proto: File,
    vol: *mut Volume,
    /// From the root to this file. The last step is the file itself.
    chain: Vec<Step>,
    runs: Vec<(u32, u32)>,
    pos: u64,
    listing: Option<Vec<Entry>>,
}

impl FileObj {
    fn entry(&self) -> Option<&Entry> {
        self.chain.last().and_then(|s| s.entry.as_ref())
    }
    fn is_dir(&self) -> bool {
        self.entry().is_none_or(|e| e.is_dir())
    }
    fn size(&self) -> u64 {
        self.entry().map_or(0, |e| e.size as u64)
    }
}

const FILE_PROTOCOL: File = File {
    revision: 0x0001_0000,
    open,
    close,
    delete,
    read,
    write,
    get_position,
    set_position,
    get_info,
    set_info,
    flush,
};

fn new_file(vol: *mut Volume, chain: Vec<Step>) -> Result<*mut File, Status> {
    // SAFETY: a live volume.
    let v = unsafe { &mut *vol };
    let runs = match chain.last().and_then(|s| s.entry.as_ref()) {
        Some(e) if !e.is_dir() && e.cluster != 0 => {
            let (f, mut io) = v.io();
            f.runs(&mut io, e.cluster).map_err(|_| VOLUME_CORRUPTED)?
        }
        _ => Vec::new(),
    };
    Ok(Box::into_raw(Box::new(FileObj {
        proto: FILE_PROTOCOL,
        vol,
        chain,
        runs,
        pos: 0,
        listing: None,
    }))
    .cast())
}

unsafe extern "efiapi" fn open_volume(this: *mut SimpleFileSystem, out: *mut *mut File) -> Status {
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    let v = this as *mut Volume;
    let root = (*v).fat.root();
    match new_file(v, alloc::vec![Step { dir: root, entry: None }]) {
        Ok(f) => {
            *out = f;
            SUCCESS
        }
        Err(e) => e,
    }
}

unsafe fn wide(s: *const Char16) -> Vec<u16> {
    let mut out = Vec::new();
    let mut p = s;
    while *p != 0 {
        out.push(*p);
        p = p.add(1);
    }
    out
}

unsafe extern "efiapi" fn open(this: *mut File, out: *mut *mut File, name: *const Char16, mode: u64, _attrs: u64) -> Status {
    if out.is_null() || name.is_null() {
        return INVALID_PARAMETER;
    }
    let me = &*(this as *mut FileObj);
    let vol = &mut *me.vol;
    let path = wide(name);
    let mut chain: Vec<Step> = if path.first() == Some(&(b'\\' as u16)) {
        me.chain[..1].to_vec()
    } else if me.is_dir() {
        me.chain.clone()
    } else {
        me.chain[..me.chain.len() - 1].to_vec()
    };
    for part in path.split(|&c| c == b'\\' as u16 || c == b'/' as u16) {
        if part.is_empty() || part == [b'.' as u16] {
            continue;
        }
        if part == [b'.' as u16, b'.' as u16] {
            if chain.len() > 1 {
                chain.pop();
            }
            continue;
        }
        let here = chain.last().unwrap();
        if here.entry.as_ref().is_some_and(|e| !e.is_dir()) {
            return NOT_FOUND;
        }
        let dir = here.dir;
        let (f, mut io) = vol.io();
        let entries = match f.list(&mut io, dir) {
            Ok(e) => e,
            Err(_) => return DEVICE_ERROR,
        };
        let Some(e) = entries.into_iter().find(|e| fat::same_name(&e.name, part)) else {
            // Nothing to create it on: the volume is read-only here.
            return if mode & FILE_MODE_CREATE != 0 { WRITE_PROTECTED } else { NOT_FOUND };
        };
        let next = if e.is_dir() {
            if e.cluster == 0 {
                f.root()
            } else {
                Dir::Cluster(e.cluster)
            }
        } else {
            dir
        };
        chain.push(Step {
            dir: next,
            entry: Some(e),
        });
    }
    if mode & FILE_MODE_WRITE != 0 {
        return WRITE_PROTECTED;
    }
    match new_file(me.vol, chain) {
        Ok(f) => {
            *out = f;
            SUCCESS
        }
        Err(e) => e,
    }
}

unsafe extern "efiapi" fn close(this: *mut File) -> Status {
    drop(Box::from_raw(this as *mut FileObj));
    SUCCESS
}

unsafe extern "efiapi" fn delete(this: *mut File) -> Status {
    close(this);
    WARN_DELETE_FAILURE
}

fn fat_time(date: u16, time: u16) -> Time {
    if date == 0 {
        return Time {
            time_zone: UNSPECIFIED_TIMEZONE,
            ..Time::default()
        };
    }
    Time {
        year: 1980 + (date >> 9),
        month: ((date >> 5) & 0xF) as u8,
        day: (date & 0x1F) as u8,
        hour: (time >> 11) as u8,
        minute: ((time >> 5) & 0x3F) as u8,
        second: ((time & 0x1F) * 2) as u8,
        time_zone: UNSPECIFIED_TIMEZONE,
        ..Time::default()
    }
}

/// A FileInfo for an entry (or the root, for none), in `out` if it fits.
unsafe fn file_info(f: &Fat, e: Option<&Entry>, size: *mut usize, out: *mut c_void) -> Status {
    let name: &[u16] = e.map_or(&[], |e| &e.name);
    let need = 80 + (name.len() + 1) * 2;
    if *size < need {
        *size = need;
        return BUFFER_TOO_SMALL;
    }
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    let p = out as *mut u8;
    core::ptr::write_bytes(p, 0, need);
    let file_size = e.map_or(0, |e| e.size as u64);
    let cb = f.cluster_bytes as u64;
    p.cast::<u64>().write_unaligned(need as u64);
    p.add(8).cast::<u64>().write_unaligned(file_size);
    p.add(16).cast::<u64>().write_unaligned(file_size.div_ceil(cb) * cb);
    if let Some(e) = e {
        p.add(24).cast::<Time>().write_unaligned(fat_time(e.created.0, e.created.1));
        p.add(40).cast::<Time>().write_unaligned(fat_time(e.accessed, 0));
        p.add(56).cast::<Time>().write_unaligned(fat_time(e.written.0, e.written.1));
    }
    let attr = e.map_or(FILE_DIRECTORY, |e| e.attr as u64 & 0x37);
    p.add(72).cast::<u64>().write_unaligned(attr);
    for (i, c) in name.iter().enumerate() {
        p.add(80 + i * 2).cast::<u16>().write_unaligned(*c);
    }
    *size = need;
    SUCCESS
}

unsafe extern "efiapi" fn read(this: *mut File, size: *mut usize, buf: *mut c_void) -> Status {
    if size.is_null() {
        return INVALID_PARAMETER;
    }
    let me = &mut *(this as *mut FileObj);
    let vol = &mut *me.vol;
    if me.is_dir() {
        if me.listing.is_none() {
            let dir = me.chain.last().unwrap().dir;
            let (f, mut io) = vol.io();
            match f.list(&mut io, dir) {
                Ok(l) => me.listing = Some(l),
                Err(_) => return DEVICE_ERROR,
            }
        }
        let list = me.listing.as_ref().unwrap();
        let Some(e) = list.get(me.pos as usize) else {
            *size = 0;
            return SUCCESS;
        };
        let s = file_info(&vol.fat, Some(e), size, buf);
        if s == SUCCESS {
            me.pos += 1;
        }
        return s;
    }
    let left = me.size().saturating_sub(me.pos);
    let n = (*size as u64).min(left) as usize;
    if n == 0 {
        *size = 0;
        return if me.pos > me.size() { DEVICE_ERROR } else { SUCCESS };
    }
    if buf.is_null() {
        return INVALID_PARAMETER;
    }
    let out = core::slice::from_raw_parts_mut(buf.cast::<u8>(), n);
    let (f, mut io) = vol.io();
    match f.read_chain(&mut io, &me.runs, me.pos, out) {
        Ok(done) => {
            me.pos += done as u64;
            *size = done;
            SUCCESS
        }
        Err(_) => DEVICE_ERROR,
    }
}

unsafe extern "efiapi" fn write(_this: *mut File, _size: *mut usize, _buf: *const c_void) -> Status {
    WRITE_PROTECTED
}

unsafe extern "efiapi" fn get_position(this: *mut File, pos: *mut u64) -> Status {
    let me = &*(this as *mut FileObj);
    if pos.is_null() {
        return INVALID_PARAMETER;
    }
    if me.is_dir() {
        return UNSUPPORTED;
    }
    *pos = me.pos;
    SUCCESS
}

unsafe extern "efiapi" fn set_position(this: *mut File, pos: u64) -> Status {
    let me = &mut *(this as *mut FileObj);
    if me.is_dir() {
        if pos != 0 {
            return UNSUPPORTED;
        }
        me.pos = 0;
        me.listing = None;
        return SUCCESS;
    }
    me.pos = if pos == u64::MAX { me.size() } else { pos };
    SUCCESS
}

unsafe extern "efiapi" fn get_info(this: *mut File, kind: *const Guid, size: *mut usize, buf: *mut c_void) -> Status {
    if kind.is_null() || size.is_null() {
        return INVALID_PARAMETER;
    }
    let me = &*(this as *mut FileObj);
    let vol = &*me.vol;
    let label: Vec<u16> = {
        let l = &vol.fat.label;
        let end = l.iter().rposition(|&c| c != b' ').map_or(0, |i| i + 1);
        let t = &l[..end];
        if t == b"NO NAME" {
            Vec::new()
        } else {
            t.iter().map(|&c| c as u16).collect()
        }
    };
    if *kind == guid::FILE_INFO {
        return file_info(&vol.fat, me.entry(), size, buf);
    }
    if *kind == guid::FILE_SYSTEM_INFO {
        let need = 36 + (label.len() + 1) * 2;
        if *size < need {
            *size = need;
            return BUFFER_TOO_SMALL;
        }
        if buf.is_null() {
            return INVALID_PARAMETER;
        }
        let p = buf as *mut u8;
        core::ptr::write_bytes(p, 0, need);
        p.cast::<u64>().write_unaligned(need as u64);
        *p.add(8) = 1;
        p.add(16).cast::<u64>().write_unaligned(vol.fat.total_bytes);
        p.add(24).cast::<u64>().write_unaligned(0);
        p.add(32).cast::<u32>().write_unaligned(vol.fat.cluster_bytes);
        for (i, c) in label.iter().enumerate() {
            p.add(36 + i * 2).cast::<u16>().write_unaligned(*c);
        }
        *size = need;
        return SUCCESS;
    }
    if *kind == guid::FILE_SYSTEM_VOLUME_LABEL {
        let need = (label.len() + 1) * 2;
        if *size < need {
            *size = need;
            return BUFFER_TOO_SMALL;
        }
        if buf.is_null() {
            return INVALID_PARAMETER;
        }
        let p = buf as *mut u16;
        for (i, c) in label.iter().enumerate() {
            p.add(i).write_unaligned(*c);
        }
        p.add(label.len()).write_unaligned(0);
        *size = need;
        return SUCCESS;
    }
    UNSUPPORTED
}

unsafe extern "efiapi" fn set_info(_this: *mut File, _kind: *const Guid, _size: usize, _buf: *const c_void) -> Status {
    WRITE_PROTECTED
}

unsafe extern "efiapi" fn flush(_this: *mut File) -> Status {
    SUCCESS
}
