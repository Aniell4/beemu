//! Handles and the protocols installed on them: the database every loader
//! queries to find anything at all.

use crate::devpath;
use crate::efi::*;
use crate::global::Global;
use alloc::boxed::Box;
use alloc::vec::Vec;
use beemu_uefi::guid::{self, Guid};
use core::ffi::c_void;

struct Open {
    agent: Handle,
    controller: Handle,
    attributes: u32,
    count: u32,
}

struct Interface {
    guid: Guid,
    ptr: *mut c_void,
    opens: Vec<Open>,
}

/// What a handle points at. Its address is the handle.
pub struct HandleObj {
    magic: u64,
    protocols: Vec<Interface>,
}

const HANDLE_MAGIC: u64 = 0x656C_646E_6168_6265;

struct Notify {
    guid: Guid,
    event: Event,
    /// The registration key handed back; its address is what identifies it.
    key: Box<u8>,
    pending: Vec<Handle>,
}

struct Db {
    handles: Vec<*mut HandleObj>,
    notifies: Vec<Notify>,
}

static DB: Global<Db> = Global::new(Db {
    handles: Vec::new(),
    notifies: Vec::new(),
});

fn db() -> &'static mut Db {
    DB.get()
}

fn obj(h: Handle) -> Option<&'static mut HandleObj> {
    let h = h as *mut HandleObj;
    if h.is_null() || !db().handles.contains(&h) {
        return None;
    }
    // SAFETY: a handle in the list is a live HandleObj.
    let o = unsafe { &mut *h };
    (o.magic == HANDLE_MAGIC).then_some(o)
}

/// Install `iface` as `guid` on `*handle`, making the handle if it is null.
pub fn install(handle: &mut Handle, guid: Guid, iface: *mut c_void) -> Status {
    if handle.is_null() {
        let h = Box::into_raw(Box::new(HandleObj {
            magic: HANDLE_MAGIC,
            protocols: Vec::new(),
        }));
        db().handles.push(h);
        *handle = h.cast();
    }
    let Some(o) = obj(*handle) else {
        return INVALID_PARAMETER;
    };
    if o.protocols.iter().any(|p| p.guid == guid) {
        return INVALID_PARAMETER;
    }
    o.protocols.push(Interface {
        guid,
        ptr: iface,
        opens: Vec::new(),
    });
    let h = *handle;
    let mut fire = Vec::new();
    for n in db().notifies.iter_mut().filter(|n| n.guid == guid) {
        n.pending.push(h);
        fire.push(n.event);
    }
    for e in fire {
        crate::events::signal(e);
    }
    SUCCESS
}

pub fn uninstall(handle: Handle, guid: Guid, iface: *mut c_void) -> Status {
    let Some(o) = obj(handle) else {
        return INVALID_PARAMETER;
    };
    let Some(i) = o.protocols.iter().position(|p| p.guid == guid && p.ptr == iface) else {
        return NOT_FOUND;
    };
    o.protocols.remove(i);
    if o.protocols.is_empty() {
        let h = handle as *mut HandleObj;
        db().handles.retain(|&x| x != h);
        for n in db().notifies.iter_mut() {
            n.pending.retain(|&x| x != handle);
        }
        // SAFETY: made by Box::into_raw in `install`, now unreachable.
        unsafe { drop(Box::from_raw(h)) };
    }
    SUCCESS
}

pub fn get(handle: Handle, guid: &Guid) -> Option<*mut c_void> {
    obj(handle)?
        .protocols
        .iter()
        .find(|p| p.guid == *guid)
        .map(|p| p.ptr)
}

pub fn all() -> Vec<Handle> {
    db().handles.iter().map(|&h| h.cast()).collect()
}

pub fn with(guid: &Guid) -> Vec<Handle> {
    db().handles
        .iter()
        // SAFETY: handles in the list are live.
        .filter(|&&h| unsafe { (*h).protocols.iter().any(|p| p.guid == *guid) })
        .map(|&h| h.cast())
        .collect()
}

fn by_key(key: *mut c_void) -> Option<&'static mut Notify> {
    db().notifies
        .iter_mut()
        .find(|n| &*n.key as *const u8 as *mut c_void == key)
}

// --- the services ------------------------------------------------------------------

pub unsafe extern "efiapi" fn install_protocol_interface(
    handle: *mut Handle,
    guid: *const Guid,
    kind: u32,
    iface: *mut c_void,
) -> Status {
    if handle.is_null() || guid.is_null() || kind != 0 {
        return INVALID_PARAMETER;
    }
    install(&mut *handle, *guid, iface)
}

pub unsafe extern "efiapi" fn uninstall_protocol_interface(
    handle: Handle,
    guid: *const Guid,
    iface: *mut c_void,
) -> Status {
    if guid.is_null() {
        return INVALID_PARAMETER;
    }
    uninstall(handle, *guid, iface)
}

pub unsafe extern "efiapi" fn reinstall_protocol_interface(
    handle: Handle,
    guid: *const Guid,
    old: *mut c_void,
    new: *mut c_void,
) -> Status {
    if guid.is_null() {
        return INVALID_PARAMETER;
    }
    let Some(o) = obj(handle) else {
        return INVALID_PARAMETER;
    };
    match o.protocols.iter_mut().find(|p| p.guid == *guid && p.ptr == old) {
        Some(p) => p.ptr = new,
        None => return NOT_FOUND,
    }
    let mut fire = Vec::new();
    for n in db().notifies.iter_mut().filter(|n| n.guid == *guid) {
        n.pending.push(handle);
        fire.push(n.event);
    }
    for e in fire {
        crate::events::signal(e);
    }
    SUCCESS
}

pub unsafe extern "efiapi" fn handle_protocol(
    handle: Handle,
    guid: *const Guid,
    out: *mut *mut c_void,
) -> Status {
    open_protocol(
        handle,
        guid,
        out,
        crate::firmware_handle(),
        core::ptr::null_mut(),
        OPEN_PROTOCOL_BY_HANDLE_PROTOCOL,
    )
}

pub unsafe extern "efiapi" fn register_protocol_notify(
    guid: *const Guid,
    event: Event,
    key: *mut *mut c_void,
) -> Status {
    if guid.is_null() || key.is_null() || !crate::events::valid(event) {
        return INVALID_PARAMETER;
    }
    let n = Notify {
        guid: *guid,
        event,
        key: Box::new(0),
        pending: Vec::new(),
    };
    *key = &*n.key as *const u8 as *mut c_void;
    db().notifies.push(n);
    SUCCESS
}

fn search(kind: u32, guid: *const Guid, key: *mut c_void) -> Result<Vec<Handle>, Status> {
    match kind {
        ALL_HANDLES => Ok(all()),
        // SAFETY: checked for null.
        BY_PROTOCOL if !guid.is_null() => Ok(with(unsafe { &*guid })),
        BY_REGISTER_NOTIFY => {
            let n = by_key(key).ok_or(INVALID_PARAMETER)?;
            Ok(if n.pending.is_empty() {
                Vec::new()
            } else {
                alloc::vec![n.pending.remove(0)]
            })
        }
        _ => Err(INVALID_PARAMETER),
    }
}

pub unsafe extern "efiapi" fn locate_handle(
    kind: u32,
    guid: *const Guid,
    key: *mut c_void,
    size: *mut usize,
    out: *mut Handle,
) -> Status {
    if size.is_null() {
        return INVALID_PARAMETER;
    }
    let found = match search(kind, guid, key) {
        Ok(f) => f,
        Err(e) => return e,
    };
    if found.is_empty() {
        if !guid.is_null() {
            crate::log!("no handle with {:x?}", *guid);
        }
        return NOT_FOUND;
    }
    let need = found.len() * core::mem::size_of::<Handle>();
    if *size < need {
        *size = need;
        return BUFFER_TOO_SMALL;
    }
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    core::ptr::copy_nonoverlapping(found.as_ptr(), out, found.len());
    *size = need;
    SUCCESS
}

pub unsafe extern "efiapi" fn locate_handle_buffer(
    kind: u32,
    guid: *const Guid,
    key: *mut c_void,
    count: *mut usize,
    out: *mut *mut Handle,
) -> Status {
    if count.is_null() || out.is_null() {
        return INVALID_PARAMETER;
    }
    let found = match search(kind, guid, key) {
        Ok(f) => f,
        Err(e) => return e,
    };
    if found.is_empty() {
        *count = 0;
        if !guid.is_null() {
            crate::log!("no handle with {:x?}", *guid);
        }
        return NOT_FOUND;
    }
    let p = crate::mem::pool_alloc(
        beemu_uefi::memmap::kind::BOOT_SERVICES_DATA,
        found.len() * core::mem::size_of::<Handle>(),
    ) as *mut Handle;
    if p.is_null() {
        return OUT_OF_RESOURCES;
    }
    core::ptr::copy_nonoverlapping(found.as_ptr(), p, found.len());
    *count = found.len();
    *out = p;
    SUCCESS
}

pub unsafe extern "efiapi" fn locate_protocol(
    guid: *const Guid,
    key: *mut c_void,
    out: *mut *mut c_void,
) -> Status {
    if guid.is_null() || out.is_null() {
        return INVALID_PARAMETER;
    }
    let handle = if key.is_null() {
        with(&*guid).first().copied()
    } else {
        match by_key(key) {
            Some(n) if !n.pending.is_empty() => Some(n.pending.remove(0)),
            Some(_) => None,
            None => return INVALID_PARAMETER,
        }
    };
    match handle.and_then(|h| get(h, &*guid)) {
        Some(p) => {
            *out = p;
            SUCCESS
        }
        None => {
            *out = core::ptr::null_mut();
            // What a loader looked for and did not find is what it then
            // quietly does without — Windows' hypervisor loader among them.
            crate::log!("no protocol {:x?}", *guid);
            NOT_FOUND
        }
    }
}

pub unsafe extern "efiapi" fn locate_device_path(
    guid: *const Guid,
    path: *mut *mut DevicePath,
    out: *mut Handle,
) -> Status {
    if guid.is_null() || path.is_null() || (*path).is_null() || out.is_null() {
        return INVALID_PARAMETER;
    }
    let mut best: Option<(Handle, usize)> = None;
    for h in with(&*guid) {
        let Some(dp) = get(h, &guid::DEVICE_PATH) else {
            continue;
        };
        if let Some(n) = devpath::prefix_len(dp.cast(), *path) {
            if best.is_none_or(|(_, b)| n > b) {
                best = Some((h, n));
            }
        }
    }
    match best {
        Some((h, n)) => {
            *out = h;
            *path = (*path as *mut u8).add(n).cast();
            SUCCESS
        }
        None => NOT_FOUND,
    }
}

pub unsafe extern "efiapi" fn open_protocol(
    handle: Handle,
    guid: *const Guid,
    out: *mut *mut c_void,
    agent: Handle,
    controller: Handle,
    attributes: u32,
) -> Status {
    if guid.is_null() {
        return INVALID_PARAMETER;
    }
    if attributes != OPEN_PROTOCOL_TEST_PROTOCOL && out.is_null() {
        return INVALID_PARAMETER;
    }
    let Some(o) = obj(handle) else {
        return INVALID_PARAMETER;
    };
    let Some(p) = o.protocols.iter_mut().find(|p| p.guid == *guid) else {
        if !out.is_null() && attributes != OPEN_PROTOCOL_TEST_PROTOCOL {
            *out = core::ptr::null_mut();
        }
        return UNSUPPORTED;
    };
    if attributes & (OPEN_PROTOCOL_BY_DRIVER | OPEN_PROTOCOL_EXCLUSIVE) != 0 {
        let by_driver = |x: &Open| x.attributes & (OPEN_PROTOCOL_BY_DRIVER | OPEN_PROTOCOL_EXCLUSIVE) != 0;
        if let Some(held) = p.opens.iter().find(|x| by_driver(x)) {
            if held.agent == agent {
                *out = p.ptr;
                return ALREADY_STARTED;
            }
            return ACCESS_DENIED;
        }
    }
    if attributes != OPEN_PROTOCOL_TEST_PROTOCOL {
        *out = p.ptr;
    }
    if attributes & (OPEN_PROTOCOL_BY_HANDLE_PROTOCOL | OPEN_PROTOCOL_GET_PROTOCOL | OPEN_PROTOCOL_TEST_PROTOCOL) == 0
    {
        match p
            .opens
            .iter_mut()
            .find(|x| x.agent == agent && x.controller == controller && x.attributes == attributes)
        {
            Some(x) => x.count += 1,
            None => p.opens.push(Open {
                agent,
                controller,
                attributes,
                count: 1,
            }),
        }
    }
    SUCCESS
}

pub unsafe extern "efiapi" fn close_protocol(
    handle: Handle,
    guid: *const Guid,
    agent: Handle,
    controller: Handle,
) -> Status {
    if guid.is_null() {
        return INVALID_PARAMETER;
    }
    let Some(o) = obj(handle) else {
        return INVALID_PARAMETER;
    };
    let Some(p) = o.protocols.iter_mut().find(|p| p.guid == *guid) else {
        return NOT_FOUND;
    };
    let before = p.opens.len();
    p.opens.retain(|x| !(x.agent == agent && x.controller == controller));
    if p.opens.len() == before {
        // Opened with HandleProtocol or GET_PROTOCOL, which records nothing:
        // closing one of those is not an error any firmware reports.
        return SUCCESS;
    }
    SUCCESS
}

pub unsafe extern "efiapi" fn open_protocol_information(
    handle: Handle,
    guid: *const Guid,
    out: *mut *mut OpenProtocolInformationEntry,
    count: *mut usize,
) -> Status {
    if guid.is_null() || out.is_null() || count.is_null() {
        return INVALID_PARAMETER;
    }
    let Some(o) = obj(handle) else {
        return INVALID_PARAMETER;
    };
    let Some(p) = o.protocols.iter().find(|p| p.guid == *guid) else {
        return NOT_FOUND;
    };
    let n = p.opens.len();
    let buf = crate::mem::pool_alloc(
        beemu_uefi::memmap::kind::BOOT_SERVICES_DATA,
        n.max(1) * core::mem::size_of::<OpenProtocolInformationEntry>(),
    ) as *mut OpenProtocolInformationEntry;
    if buf.is_null() {
        return OUT_OF_RESOURCES;
    }
    for (i, x) in p.opens.iter().enumerate() {
        buf.add(i).write(OpenProtocolInformationEntry {
            agent_handle: x.agent,
            controller_handle: x.controller,
            attributes: x.attributes,
            open_count: x.count,
        });
    }
    *out = buf;
    *count = n;
    SUCCESS
}

pub unsafe extern "efiapi" fn protocols_per_handle(
    handle: Handle,
    out: *mut *mut *const Guid,
    count: *mut usize,
) -> Status {
    if out.is_null() || count.is_null() {
        return INVALID_PARAMETER;
    }
    let Some(o) = obj(handle) else {
        return INVALID_PARAMETER;
    };
    let n = o.protocols.len();
    let buf = crate::mem::pool_alloc(
        beemu_uefi::memmap::kind::BOOT_SERVICES_DATA,
        n.max(1) * core::mem::size_of::<*const Guid>(),
    ) as *mut *const Guid;
    if buf.is_null() {
        return OUT_OF_RESOURCES;
    }
    for (i, p) in o.protocols.iter().enumerate() {
        *buf.add(i) = &p.guid;
    }
    *out = buf;
    *count = n;
    SUCCESS
}

/// Pairs of (GUID, interface) out of the variadic argument list, up to the
/// null that ends it.
fn pairs(args: &[usize]) -> Vec<(Guid, *mut c_void)> {
    let mut out = Vec::new();
    for pair in args.chunks(2) {
        if pair[0] == 0 || pair.len() < 2 {
            break;
        }
        // SAFETY: a non-null GUID pointer from the caller.
        out.push((unsafe { *(pair[0] as *const Guid) }, pair[1] as *mut c_void));
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "efiapi" fn install_multiple_protocol_interfaces(
    handle: *mut Handle,
    a0: usize, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize, a6: usize, a7: usize,
    a8: usize, a9: usize, a10: usize, a11: usize, a12: usize, a13: usize, a14: usize,
    a15: usize, a16: usize, a17: usize, a18: usize, a19: usize, a20: usize, a21: usize,
    a22: usize, a23: usize, a24: usize, a25: usize, a26: usize, a27: usize, a28: usize,
    a29: usize,
) -> Status {
    if handle.is_null() {
        return INVALID_PARAMETER;
    }
    let args = [
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19,
        a20, a21, a22, a23, a24, a25, a26, a27, a28, a29,
    ];
    let list = pairs(&args);
    // A device path that is already installed somewhere may not be
    // installed again: that is how two drivers are kept from claiming one
    // device, and loaders that install a media path for an initrd count on it.
    for (g, p) in &list {
        if *g == guid::DEVICE_PATH && !p.is_null() {
            for h in with(&guid::DEVICE_PATH) {
                if let Some(dp) = get(h, &guid::DEVICE_PATH) {
                    let a = devpath::bytes(dp.cast(), false);
                    let b = devpath::bytes((*p).cast(), false);
                    if a == b {
                        return ALREADY_STARTED;
                    }
                }
            }
        }
    }
    let was_null = (*handle).is_null();
    let mut done = Vec::new();
    for (g, p) in &list {
        let s = install(&mut *handle, *g, *p);
        if is_error(s) {
            for (g, p) in done {
                uninstall(*handle, g, p);
            }
            if was_null {
                *handle = core::ptr::null_mut();
            }
            return s;
        }
        done.push((*g, *p));
    }
    SUCCESS
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "efiapi" fn uninstall_multiple_protocol_interfaces(
    handle: Handle,
    a0: usize, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize, a6: usize, a7: usize,
    a8: usize, a9: usize, a10: usize, a11: usize, a12: usize, a13: usize, a14: usize,
    a15: usize, a16: usize, a17: usize, a18: usize, a19: usize, a20: usize, a21: usize,
    a22: usize, a23: usize, a24: usize, a25: usize, a26: usize, a27: usize, a28: usize,
    a29: usize,
) -> Status {
    let args = [
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19,
        a20, a21, a22, a23, a24, a25, a26, a27, a28, a29,
    ];
    let list = pairs(&args);
    if list.iter().any(|(g, p)| get(handle, g) != Some(*p)) {
        return INVALID_PARAMETER;
    }
    for (g, p) in list {
        uninstall(handle, g, p);
    }
    SUCCESS
}

// --- drivers ------------------------------------------------------------------------

pub const DRIVER_BINDING: Guid = Guid::new(
    0x18A031AB,
    0xB443,
    0x4D1A,
    [0xA5, 0xC0, 0x0C, 0x09, 0x26, 0x1E, 0x9F, 0x71],
);

#[repr(C)]
struct DriverBinding {
    supported: unsafe extern "efiapi" fn(*mut DriverBinding, Handle, *mut DevicePath) -> Status,
    start: unsafe extern "efiapi" fn(*mut DriverBinding, Handle, *mut DevicePath) -> Status,
    stop: unsafe extern "efiapi" fn(*mut DriverBinding, Handle, usize, *mut Handle) -> Status,
    version: u32,
    image_handle: Handle,
    driver_binding_handle: Handle,
}

/// Offer a controller to every driver that has been loaded. The firmware's
/// own devices are bound already; this is for drivers a loader brings — a
/// file system driver for a partition the firmware cannot read.
pub unsafe extern "efiapi" fn connect_controller(
    controller: Handle,
    _drivers: *mut Handle,
    remaining: *mut DevicePath,
    recursive: Bool,
) -> Status {
    if obj(controller).is_none() {
        return INVALID_PARAMETER;
    }
    let mut started = false;
    for h in with(&DRIVER_BINDING) {
        let Some(b) = get(h, &DRIVER_BINDING) else {
            continue;
        };
        let b = b as *mut DriverBinding;
        if ((*b).supported)(b, controller, remaining) == SUCCESS
            && ((*b).start)(b, controller, remaining) == SUCCESS
        {
            started = true;
        }
    }
    // Recursion would offer the children a driver made; the drivers loaders
    // bring make none that anything here needs connected.
    let _ = recursive;
    if started {
        SUCCESS
    } else {
        NOT_FOUND
    }
}

pub unsafe extern "efiapi" fn disconnect_controller(
    controller: Handle,
    _driver: Handle,
    _child: Handle,
) -> Status {
    if obj(controller).is_none() {
        return INVALID_PARAMETER;
    }
    SUCCESS
}
