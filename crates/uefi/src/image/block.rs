//! Block devices: each drive on the SATA controller, and each partition on
//! those, with the block and disk I/O protocols a loader reads them through.

use crate::ahci::{self, Port};
use crate::devpath::Builder;
use crate::efi::*;
use crate::global::Global;
use crate::handles;
use alloc::boxed::Box;
use alloc::vec::Vec;
use beemu_uefi::guid;
use beemu_uefi::part::{self, Partition, Scheme};
use core::ffi::c_void;

pub enum Backend {
    Port(usize),
    /// The NVMe drive, when the machine has one.
    Nvme,
    Part { parent: *mut BlockDev, start: u64 },
}

/// What a device's blocks are finally read from.
enum Under {
    Sata(&'static Port),
    Nvme(&'static crate::nvme::Drive),
}

#[repr(C)]
pub struct BlockDev {
    /// First, so the protocol's address is the device's.
    pub io: BlockIo,
    pub media: BlockIoMedia,
    pub backend: Backend,
    pub handle: Handle,
    pub path: *mut DevicePath,
    pub optical: bool,
}

#[repr(C)]
struct DiskDev {
    io: DiskIo,
    dev: *mut BlockDev,
}

static PORTS: Global<Vec<Port>> = Global::new(Vec::new());
static NVME: Global<Option<crate::nvme::Drive>> = Global::new(None);
pub static DEVICES: Global<Vec<*mut BlockDev>> = Global::new(Vec::new());

impl BlockDev {
    fn under(&self) -> Under {
        match self.backend {
            Backend::Port(i) => Under::Sata(&PORTS.get()[i]),
            // Only ever made by `init_nvme`, once the drive is there.
            Backend::Nvme => Under::Nvme(NVME.get().as_ref().expect("an NVMe device with no drive")),
            // SAFETY: a partition's parent outlives it.
            Backend::Part { parent, .. } => unsafe { (*parent).under() },
        }
    }

    fn flush(&self) -> Result<(), ()> {
        match self.under() {
            Under::Sata(p) => p.flush(),
            Under::Nvme(d) => d.flush(),
        }
    }

    /// Where this device's block zero is on the drive.
    fn base(&self) -> u64 {
        match self.backend {
            Backend::Port(_) | Backend::Nvme => 0,
            // SAFETY: as above.
            Backend::Part { parent, start } => (unsafe { (*parent).base() }) + start,
        }
    }

    pub fn read(&self, lba: u64, buf: *mut u8, n: usize) -> Result<(), ()> {
        if n == 0 {
            return Ok(());
        }
        if lba + n as u64 > self.media.last_block + 1 {
            return Err(());
        }
        match self.under() {
            Under::Sata(p) => p.read(self.base() + lba, buf, n),
            Under::Nvme(d) => d.read(self.base() + lba, buf, n),
        }
    }

    pub fn write(&self, lba: u64, buf: *const u8, n: usize) -> Result<(), ()> {
        if n == 0 {
            return Ok(());
        }
        if lba + n as u64 > self.media.last_block + 1 {
            return Err(());
        }
        match self.under() {
            Under::Sata(p) => p.write(self.base() + lba, buf, n),
            Under::Nvme(d) => d.write(self.base() + lba, buf, n),
        }
    }

    /// Bytes at a byte offset, through whole blocks.
    pub fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), ()> {
        let bs = self.media.block_size as u64;
        let first = offset / bs;
        let last = (offset + out.len() as u64).div_ceil(bs);
        let skip = (offset - first * bs) as usize;
        if skip == 0 && (out.len() as u64).is_multiple_of(bs) {
            return self.read(first, out.as_mut_ptr(), out.len() / bs as usize);
        }
        let mut tmp = alloc::vec![0u8; ((last - first) * bs) as usize];
        self.read(first, tmp.as_mut_ptr(), (last - first) as usize)?;
        out.copy_from_slice(&tmp[skip..skip + out.len()]);
        Ok(())
    }

    pub fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), ()> {
        let bs = self.media.block_size as u64;
        let first = offset / bs;
        let last = (offset + data.len() as u64).div_ceil(bs);
        let skip = (offset - first * bs) as usize;
        if skip == 0 && (data.len() as u64).is_multiple_of(bs) {
            return self.write(first, data.as_ptr(), data.len() / bs as usize);
        }
        let mut tmp = alloc::vec![0u8; ((last - first) * bs) as usize];
        self.read(first, tmp.as_mut_ptr(), (last - first) as usize)?;
        tmp[skip..skip + data.len()].copy_from_slice(data);
        self.write(first, tmp.as_ptr(), (last - first) as usize)
    }
}

impl part::Blocks for &BlockDev {
    fn block_size(&self) -> u32 {
        self.media.block_size
    }
    fn blocks(&self) -> u64 {
        self.media.last_block + 1
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), beemu_uefi::IoError> {
        self.read(lba, buf.as_mut_ptr(), buf.len() / self.media.block_size as usize)
            .map_err(|()| beemu_uefi::IoError)
    }
}

fn make(backend: Backend, media: BlockIoMedia, path: *mut DevicePath, optical: bool) -> *mut BlockDev {
    let d = Box::into_raw(Box::new(BlockDev {
        io: BlockIo {
            revision: BLOCK_IO_REVISION2,
            media: core::ptr::null_mut(),
            reset,
            read_blocks,
            write_blocks,
            flush_blocks,
        },
        media,
        backend,
        handle: core::ptr::null_mut(),
        path,
        optical,
    }));
    let disk = Box::into_raw(Box::new(DiskDev {
        io: DiskIo {
            revision: 0x0001_0000,
            read_disk,
            write_disk,
        },
        dev: d,
    }));
    // SAFETY: just made; neither is ever freed.
    unsafe {
        (*d).io.media = &mut (*d).media;
        let mut h: Handle = core::ptr::null_mut();
        handles::install(&mut h, guid::BLOCK_IO, d.cast());
        handles::install(&mut h, guid::DISK_IO, disk.cast());
        handles::install(&mut h, guid::DEVICE_PATH, path.cast());
        (*d).handle = h;
    }
    DEVICES.get().push(d);
    d
}

/// Bring up the drives and everything on them.
pub fn init(controller: &crate::pci::Function) {
    let ports = ahci::init(controller);
    *PORTS.get() = ports;
    for i in 0..PORTS.get().len() {
        let p = &PORTS.get()[i];
        let optical = p.kind == ahci::Kind::Optical;
        let path = Builder::new()
            .pci_root()
            .pci(controller.dev, controller.fun)
            .sata(p.index as u16)
            .finish();
        let media = BlockIoMedia {
            media_id: 0,
            removable_media: optical as u8,
            media_present: (p.blocks > 0) as u8,
            logical_partition: 0,
            read_only: optical as u8,
            write_caching: 0,
            block_size: p.block_size,
            io_align: 2,
            last_block: p.blocks.saturating_sub(1),
            lowest_aligned_lba: 0,
            logical_blocks_per_physical_block: 1,
            optimal_transfer_length_granularity: 0,
        };
        let dev = make(Backend::Port(i), media, path, optical);
        if p.blocks > 0 {
            partitions(dev);
        }
    }
}

/// Bring up the NVMe drive and everything on it.
///
/// Before the SATA controller's drives, when a machine has both: the
/// loader takes the first disk with something to boot on it, and a machine
/// given an NVMe drive keeps its system there.
pub fn init_nvme(controller: &crate::pci::Function) {
    let Some(drive) = crate::nvme::init(controller) else {
        return;
    };
    // Behind a root port, as an M.2 drive is: the port is part of its name.
    let root = Builder::new().pci_root();
    let root = match controller.parent {
        Some((dev, fun)) => root.pci(dev, fun),
        None => root,
    };
    let path = root.pci(controller.dev, controller.fun).nvme(1, drive.eui64).finish();
    let media = BlockIoMedia {
        media_id: 0,
        removable_media: 0,
        media_present: (drive.blocks > 0) as u8,
        logical_partition: 0,
        read_only: 0,
        write_caching: 0,
        block_size: drive.block_size,
        io_align: 2,
        last_block: drive.blocks.saturating_sub(1),
        lowest_aligned_lba: 0,
        logical_blocks_per_physical_block: 1,
        optimal_transfer_length_granularity: 0,
    };
    let present = drive.blocks > 0;
    *NVME.get() = Some(drive);
    let dev = make(Backend::Nvme, media, path, false);
    if present {
        partitions(dev);
    }
}

/// The partitions on a drive, each a device of its own.
fn partitions(dev: *mut BlockDev) {
    // SAFETY: a live device.
    let d = unsafe { &*dev };
    let found: Vec<Partition> = if d.optical {
        part::el_torito(&mut &*d)
    } else {
        part::partitions(&mut &*d)
    };
    if found.is_empty() && !d.optical {
        // A whole disk with a file system on it, and no table.
        crate::fs::probe(dev);
    }
    for p in found {
        let mut b = Builder::from_path(d.path);
        b = match p.scheme {
            Scheme::Mbr { kind, signature } => {
                let mut sig = [0u8; 16];
                sig[..4].copy_from_slice(&signature.to_le_bytes());
                let _ = kind;
                b.hard_drive(p.number, p.start, p.blocks, sig, 1, 1)
            }
            Scheme::Gpt { unique, .. } => b.hard_drive(p.number, p.start, p.blocks, unique.to_bytes(), 2, 2),
            Scheme::ElTorito { entry, .. } => b.cdrom(entry, p.start, p.blocks),
        };
        let media = BlockIoMedia {
            logical_partition: 1,
            last_block: p.blocks.saturating_sub(1),
            ..d.media
        };
        let child = make(
            Backend::Part {
                parent: dev,
                start: p.start,
            },
            media,
            b.finish(),
            d.optical,
        );
        log!(
            "block: partition {} at {} for {} blocks{}",
            p.number,
            p.start,
            p.blocks,
            if p.is_esp() { ", a system partition" } else { "" }
        );
        crate::fs::probe(child);
    }
}

pub fn from_handle(h: Handle) -> Option<&'static BlockDev> {
    let p = handles::get(h, &guid::BLOCK_IO)? as *mut BlockDev;
    // SAFETY: every BlockIo this firmware installs is a BlockDev; one a
    // loader installed would not be in the device list.
    DEVICES.get().contains(&p).then(|| unsafe { &*p })
}

// --- the protocols --------------------------------------------------------------------

unsafe extern "efiapi" fn reset(_this: *mut BlockIo, _ext: Bool) -> Status {
    SUCCESS
}

unsafe extern "efiapi" fn read_blocks(this: *mut BlockIo, media: u32, lba: u64, size: usize, buf: *mut c_void) -> Status {
    let d = &*(this as *mut BlockDev);
    if buf.is_null() {
        return INVALID_PARAMETER;
    }
    // The media never changes under a running firmware; an id that does not
    // match is a caller holding someone else's.
    if media != d.media.media_id {
        return MEDIA_CHANGED;
    }
    if d.media.media_present == 0 {
        return NO_MEDIA;
    }
    let bs = d.media.block_size as usize;
    if !size.is_multiple_of(bs) {
        return BAD_BUFFER_SIZE;
    }
    let n = size / bs;
    if n > 0 && lba + n as u64 - 1 > d.media.last_block {
        return INVALID_PARAMETER;
    }
    match d.read(lba, buf.cast(), n) {
        Ok(()) => SUCCESS,
        Err(()) => DEVICE_ERROR,
    }
}

unsafe extern "efiapi" fn write_blocks(this: *mut BlockIo, media: u32, lba: u64, size: usize, buf: *const c_void) -> Status {
    let d = &*(this as *mut BlockDev);
    if buf.is_null() {
        return INVALID_PARAMETER;
    }
    if media != d.media.media_id {
        return MEDIA_CHANGED;
    }
    if d.media.read_only != 0 {
        return WRITE_PROTECTED;
    }
    let bs = d.media.block_size as usize;
    if !size.is_multiple_of(bs) {
        return BAD_BUFFER_SIZE;
    }
    let n = size / bs;
    if n > 0 && lba + n as u64 - 1 > d.media.last_block {
        return INVALID_PARAMETER;
    }
    match d.write(lba, buf.cast(), n) {
        Ok(()) => SUCCESS,
        Err(()) => DEVICE_ERROR,
    }
}

unsafe extern "efiapi" fn flush_blocks(this: *mut BlockIo) -> Status {
    let d = &*(this as *mut BlockDev);
    match d.flush() {
        Ok(()) => SUCCESS,
        Err(()) => DEVICE_ERROR,
    }
}

unsafe extern "efiapi" fn read_disk(this: *mut DiskIo, media: u32, offset: u64, size: usize, buf: *mut c_void) -> Status {
    let d = &*(*(this as *mut DiskDev)).dev;
    if media != d.media.media_id {
        return MEDIA_CHANGED;
    }
    if size == 0 {
        return SUCCESS;
    }
    if buf.is_null() || offset + size as u64 > (d.media.last_block + 1) * d.media.block_size as u64 {
        return INVALID_PARAMETER;
    }
    let out = core::slice::from_raw_parts_mut(buf.cast::<u8>(), size);
    match d.read_bytes(offset, out) {
        Ok(()) => SUCCESS,
        Err(()) => DEVICE_ERROR,
    }
}

unsafe extern "efiapi" fn write_disk(this: *mut DiskIo, media: u32, offset: u64, size: usize, buf: *const c_void) -> Status {
    let d = &*(*(this as *mut DiskDev)).dev;
    if media != d.media.media_id {
        return MEDIA_CHANGED;
    }
    if d.media.read_only != 0 {
        return WRITE_PROTECTED;
    }
    if size == 0 {
        return SUCCESS;
    }
    if buf.is_null() || offset + size as u64 > (d.media.last_block + 1) * d.media.block_size as u64 {
        return INVALID_PARAMETER;
    }
    let data = core::slice::from_raw_parts(buf.cast::<u8>(), size);
    match d.write_bytes(offset, data) {
        Ok(()) => SUCCESS,
        Err(()) => DEVICE_ERROR,
    }
}
