//! Loading and starting images: boot loaders, drivers, applications.

use crate::devpath;
use crate::efi::*;
use crate::global::Global;
use crate::handles;
use alloc::boxed::Box;
use alloc::vec::Vec;
use beemu_uefi::guid;
use beemu_uefi::memmap::{kind, Placement, PAGE};
use beemu_uefi::pe;
use core::ffi::c_void;

pub struct ImageObj {
    pub handle: Handle,
    loaded: Box<LoadedImage>,
    base: u64,
    pages: u64,
    entry: u64,
    subsystem: u16,
    started: bool,
    /// Where `beemu_call_image` left the stack, for `Exit` to go back to.
    saved: u64,
    exit_data: (usize, *mut Char16),
}

static IMAGES: Global<Vec<*mut ImageObj>> = Global::new(Vec::new());
/// The images running, innermost last.
static RUNNING: Global<Vec<*mut ImageObj>> = Global::new(Vec::new());

fn find(h: Handle) -> Option<&'static mut ImageObj> {
    IMAGES
        .get()
        .iter()
        // SAFETY: images in the list are live.
        .find(|&&i| unsafe { (*i).handle == h })
        .map(|&i| unsafe { &mut *i })
}

/// The firmware's own image handle, which every image's parent chain ends
/// at.
pub fn register_firmware(handle: &mut Handle, base: u64, size: u64) {
    let loaded = Box::new(LoadedImage {
        revision: LOADED_IMAGE_REVISION,
        parent_handle: core::ptr::null_mut(),
        system_table: crate::boot::system_table(),
        device_handle: core::ptr::null_mut(),
        file_path: core::ptr::null_mut(),
        reserved: core::ptr::null_mut(),
        load_options_size: 0,
        load_options: core::ptr::null_mut(),
        image_base: base as *mut c_void,
        image_size: size,
        image_code_type: kind::BOOT_SERVICES_CODE,
        image_data_type: kind::BOOT_SERVICES_DATA,
        unload: None,
    });
    let p = Box::into_raw(loaded);
    handles::install(handle, guid::LOADED_IMAGE, p.cast());
}

/// Read a file through whatever file system protocol is on a handle, the
/// firmware's own or one a loader installed.
unsafe fn read_through(sfs: *mut SimpleFileSystem, path: &[u16]) -> Result<Vec<u8>, Status> {
    let mut root: *mut File = core::ptr::null_mut();
    let s = ((*sfs).open_volume)(sfs, &mut root);
    if is_error(s) {
        return Err(s);
    }
    let mut name: Vec<u16> = path.to_vec();
    name.push(0);
    let mut f: *mut File = core::ptr::null_mut();
    let s = ((*root).open)(root, &mut f, name.as_ptr(), FILE_MODE_READ, 0);
    ((*root).close)(root);
    if is_error(s) {
        return Err(s);
    }
    let mut size = 0usize;
    let s = ((*f).get_info)(f, &guid::FILE_INFO, &mut size, core::ptr::null_mut());
    if s != BUFFER_TOO_SMALL {
        ((*f).close)(f);
        return Err(if is_error(s) { s } else { LOAD_ERROR });
    }
    let mut info = alloc::vec![0u8; size];
    let s = ((*f).get_info)(f, &guid::FILE_INFO, &mut size, info.as_mut_ptr().cast());
    if is_error(s) {
        ((*f).close)(f);
        return Err(s);
    }
    if u64::from_le_bytes(info[72..80].try_into().unwrap()) & FILE_DIRECTORY != 0 {
        ((*f).close)(f);
        return Err(NOT_FOUND);
    }
    let len = u64::from_le_bytes(info[8..16].try_into().unwrap()) as usize;
    let mut data = alloc::vec![0u8; len];
    let mut n = len;
    let s = ((*f).read)(f, &mut n, data.as_mut_ptr().cast());
    ((*f).close)(f);
    if is_error(s) || n != len {
        return Err(if is_error(s) { s } else { LOAD_ERROR });
    }
    Ok(data)
}

/// Find the bytes of the image a device path names.
unsafe fn fetch(path: *mut DevicePath, boot_policy: Bool) -> Result<(Vec<u8>, Handle, *mut DevicePath), Status> {
    let mut rest = path;
    let mut h: Handle = core::ptr::null_mut();
    if handles::locate_device_path(&guid::SIMPLE_FILE_SYSTEM, &mut rest, &mut h) == SUCCESS {
        let file = devpath::file_path(rest).ok_or(NOT_FOUND)?;
        let sfs = handles::get(h, &guid::SIMPLE_FILE_SYSTEM).ok_or(NOT_FOUND)?;
        let data = read_through(sfs.cast(), &file)?;
        return Ok((data, h, rest));
    }
    for (g, policy) in [(guid::LOAD_FILE2, false), (guid::LOAD_FILE, true)] {
        if g == guid::LOAD_FILE2 && boot_policy != 0 {
            continue;
        }
        let mut rest = path;
        let mut h: Handle = core::ptr::null_mut();
        if handles::locate_device_path(&g, &mut rest, &mut h) != SUCCESS {
            continue;
        }
        let lf = handles::get(h, &g).ok_or(NOT_FOUND)? as *mut LoadFile;
        let mut size = 0usize;
        let s = ((*lf).load_file)(lf, rest, policy as u8, &mut size, core::ptr::null_mut());
        if s != BUFFER_TOO_SMALL {
            return Err(if is_error(s) { s } else { LOAD_ERROR });
        }
        let mut data = alloc::vec![0u8; size];
        let s = ((*lf).load_file)(lf, rest, policy as u8, &mut size, data.as_mut_ptr().cast());
        if is_error(s) {
            return Err(s);
        }
        data.truncate(size);
        return Ok((data, h, rest));
    }
    Err(NOT_FOUND)
}

pub unsafe extern "efiapi" fn load_image(
    boot_policy: Bool,
    parent: Handle,
    path: *mut DevicePath,
    src: *mut c_void,
    src_size: usize,
    out: *mut Handle,
) -> Status {
    if out.is_null() || handles::get(parent, &guid::LOADED_IMAGE).is_none() {
        return INVALID_PARAMETER;
    }
    let (data, device, file_path) = if !src.is_null() {
        let data = core::slice::from_raw_parts(src as *const u8, src_size).to_vec();
        let mut device: Handle = core::ptr::null_mut();
        let mut rest = path;
        if !path.is_null()
            && handles::locate_device_path(&guid::DEVICE_PATH, &mut rest, &mut device) != SUCCESS
        {
            device = core::ptr::null_mut();
            rest = path;
        }
        (data, device, rest)
    } else {
        if path.is_null() {
            return NOT_FOUND;
        }
        match fetch(path, boot_policy) {
            Ok(x) => x,
            Err(e) => return e,
        }
    };
    let img = match pe::parse(&data) {
        Ok(i) => i,
        Err(pe::PeError::Machine(_)) => return UNSUPPORTED,
        Err(_) => return LOAD_ERROR,
    };
    let (code, data_kind) = match img.subsystem {
        pe::SUBSYSTEM_APPLICATION => (kind::LOADER_CODE, kind::LOADER_DATA),
        pe::SUBSYSTEM_BOOT_DRIVER => (kind::BOOT_SERVICES_CODE, kind::BOOT_SERVICES_DATA),
        pe::SUBSYSTEM_RUNTIME_DRIVER => (kind::RUNTIME_SERVICES_CODE, kind::RUNTIME_SERVICES_DATA),
        _ => return UNSUPPORTED,
    };
    if let Err(s) = crate::secure::verify(&data, &img) {
        return s;
    }
    let pages = (img.image_size as u64).div_ceil(PAGE);
    // Where it was linked if that is free, which saves relocating it and is
    // where a loader that cannot be relocated has to be.
    let m = crate::mem::map();
    let base = match m.allocate(Placement::At(img.image_base), code, pages) {
        Ok(b) => b,
        Err(_) => match m.allocate(Placement::Anywhere, code, pages) {
            Ok(b) => b,
            Err(_) => return OUT_OF_RESOURCES,
        },
    };
    let mem = core::slice::from_raw_parts_mut(base as *mut u8, (pages * PAGE) as usize);
    if let Err(e) = img.load(&data, mem, base) {
        let _ = m.free(base, pages);
        log!("image: cannot load: {e:?}");
        return LOAD_ERROR;
    }
    crate::tpm::measure_image(&data, &img, base, path);

    let loaded = Box::new(LoadedImage {
        revision: LOADED_IMAGE_REVISION,
        parent_handle: parent,
        system_table: crate::boot::system_table(),
        device_handle: device,
        file_path: if file_path.is_null() {
            core::ptr::null_mut()
        } else {
            devpath::duplicate(file_path)
        },
        reserved: core::ptr::null_mut(),
        load_options_size: 0,
        load_options: core::ptr::null_mut(),
        image_base: base as *mut c_void,
        image_size: pages * PAGE,
        image_code_type: code,
        image_data_type: data_kind,
        unload: None,
    });
    let obj = Box::into_raw(Box::new(ImageObj {
        handle: core::ptr::null_mut(),
        loaded,
        base,
        pages,
        entry: base + img.entry as u64,
        subsystem: img.subsystem,
        started: false,
        saved: 0,
        exit_data: (0, core::ptr::null_mut()),
    }));
    let mut h: Handle = core::ptr::null_mut();
    let li = &mut *(*obj).loaded as *mut LoadedImage;
    handles::install(&mut h, guid::LOADED_IMAGE, li.cast());
    if !path.is_null() {
        handles::install(&mut h, guid::LOADED_IMAGE_DEVICE_PATH, devpath::duplicate(path).cast());
    }
    (*obj).handle = h;
    IMAGES.get().push(obj);
    log!("image: loaded at {base:#x}, {} KiB, entry {:#x}", pages * 4, (*obj).entry);
    *out = h;
    SUCCESS
}

unsafe fn unload(obj: *mut ImageObj) {
    let o = &mut *obj;
    let li = &mut *o.loaded as *mut LoadedImage;
    handles::uninstall(o.handle, guid::LOADED_IMAGE, li.cast());
    if let Some(dp) = handles::get(o.handle, &guid::LOADED_IMAGE_DEVICE_PATH) {
        handles::uninstall(o.handle, guid::LOADED_IMAGE_DEVICE_PATH, dp);
    }
    let _ = crate::mem::map().free(o.base, o.pages);
    IMAGES.get().retain(|&x| x != obj);
    drop(Box::from_raw(obj));
}

pub unsafe extern "efiapi" fn start_image(h: Handle, exit_size: *mut usize, exit_data: *mut *mut Char16) -> Status {
    let Some(o) = find(h) else {
        return INVALID_PARAMETER;
    };
    if o.started {
        return INVALID_PARAMETER;
    }
    o.started = true;
    let obj = o as *mut ImageObj;
    RUNNING.get().push(obj);
    log!("image: starting {:#x}", o.entry);
    let status = crate::arch::beemu_call_image(
        o.entry as usize,
        h,
        crate::boot::system_table(),
        &mut (*obj).saved,
    );
    RUNNING.get().retain(|&x| x != obj);
    log!("image: {:#x} returned {status:#x}", (*obj).entry);
    let (n, d) = (*obj).exit_data;
    if !exit_size.is_null() {
        *exit_size = n;
    }
    if !exit_data.is_null() {
        *exit_data = d;
    }
    // An application is gone when it returns; so is a driver that failed.
    if (*obj).subsystem == pe::SUBSYSTEM_APPLICATION || is_error(status) {
        unload(obj);
    }
    status
}

pub unsafe extern "efiapi" fn exit(h: Handle, status: Status, size: usize, data: *mut Char16) -> Status {
    let Some(o) = find(h) else {
        return INVALID_PARAMETER;
    };
    if !o.started {
        unload(o);
        return SUCCESS;
    }
    if RUNNING.get().last() != Some(&(o as *mut ImageObj)) {
        return INVALID_PARAMETER;
    }
    o.exit_data = (size, data);
    crate::arch::beemu_exit_image(&mut o.saved, status)
}

pub unsafe extern "efiapi" fn unload_image(h: Handle) -> Status {
    let Some(o) = find(h) else {
        return INVALID_PARAMETER;
    };
    if o.started {
        match o.loaded.unload {
            Some(f) => {
                let s = f(h);
                if is_error(s) {
                    return s;
                }
            }
            None => return UNSUPPORTED,
        }
    }
    unload(o);
    SUCCESS
}
