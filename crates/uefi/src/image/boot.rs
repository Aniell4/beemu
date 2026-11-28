//! The system table, the boot services table, and the services that belong
//! to neither memory, handles, events nor images.

use crate::efi::*;
use crate::global::Global;
use crate::{events, handles, image, mem};
use beemu_uefi::crc32::crc32;
use beemu_uefi::guid::{self, Guid};
use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, Ordering};

/// The board's firmware vendor, as its own firmware spells it.
pub static VENDOR: [u16; 20] = {
    let s = b"American Megatrends";
    let mut out = [0u16; 20];
    let mut i = 0;
    while i < s.len() {
        out[i] = s[i] as u16;
        i += 1;
    }
    out
};
/// Aptio V's core version, which is what the boards of this generation
/// report.
pub const FIRMWARE_REVISION: u32 = 0x0005_001B;

pub const MAX_TABLES: usize = 32;

pub static SYSTEM_TABLE: Global<SystemTable> = Global::new(SystemTable {
    hdr: TableHeader {
        signature: 0x5453_5953_2049_4249,
        revision: SPEC_REVISION,
        header_size: core::mem::size_of::<SystemTable>() as u32,
        crc32: 0,
        reserved: 0,
    },
    firmware_vendor: core::ptr::null(),
    firmware_revision: FIRMWARE_REVISION,
    console_in_handle: core::ptr::null_mut(),
    con_in: core::ptr::null_mut(),
    console_out_handle: core::ptr::null_mut(),
    con_out: core::ptr::null_mut(),
    standard_error_handle: core::ptr::null_mut(),
    std_err: core::ptr::null_mut(),
    runtime_services: core::ptr::null_mut(),
    boot_services: core::ptr::null_mut(),
    number_of_table_entries: 0,
    configuration_table: core::ptr::null_mut(),
});

pub static TABLES: Global<[ConfigurationTable; MAX_TABLES]> = Global::new(
    [ConfigurationTable {
        guid: Guid::new(0, 0, 0, [0; 8]),
        table: core::ptr::null_mut(),
    }; MAX_TABLES],
);

pub fn system_table() -> *mut SystemTable {
    SYSTEM_TABLE.ptr()
}

pub fn checksum(hdr: *mut TableHeader, size: usize) {
    // SAFETY: a table of `size` bytes starting with this header.
    unsafe {
        (*hdr).crc32 = 0;
        let bytes = core::slice::from_raw_parts(hdr as *const u8, size);
        (*hdr).crc32 = crc32(bytes);
    }
}

pub fn checksum_system_table() {
    checksum(SYSTEM_TABLE.ptr().cast(), core::mem::size_of::<SystemTable>());
}

static MONOTONIC: AtomicU64 = AtomicU64::new(0);

unsafe extern "efiapi" fn get_next_monotonic_count(out: *mut u64) -> Status {
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    *out = MONOTONIC.fetch_add(1, Ordering::Relaxed);
    SUCCESS
}

unsafe extern "efiapi" fn stall(us: usize) -> Status {
    crate::time::stall_us(us as u64);
    events::poll();
    SUCCESS
}

unsafe extern "efiapi" fn set_watchdog_timer(_t: usize, _code: u64, _size: usize, _data: *mut Char16) -> Status {
    // Accepted. A watchdog that reset a machine whose loader forgot to turn
    // it off would be faithful, and would be the only thing here that ever
    // reset a working machine.
    SUCCESS
}

unsafe extern "efiapi" fn calculate_crc32(data: *const c_void, size: usize, out: *mut u32) -> Status {
    if data.is_null() || size == 0 || out.is_null() {
        return INVALID_PARAMETER;
    }
    *out = crc32(core::slice::from_raw_parts(data.cast(), size));
    SUCCESS
}

pub unsafe extern "efiapi" fn install_configuration_table(g: *const Guid, table: *mut c_void) -> Status {
    if g.is_null() {
        return INVALID_PARAMETER;
    }
    let st = SYSTEM_TABLE.get();
    let t = TABLES.get();
    let n = st.number_of_table_entries;
    match t[..n].iter().position(|e| e.guid == *g) {
        Some(i) if table.is_null() => {
            t.copy_within(i + 1..n, i);
            st.number_of_table_entries -= 1;
        }
        Some(i) => t[i].table = table,
        None if table.is_null() => return NOT_FOUND,
        None if n == MAX_TABLES => return OUT_OF_RESOURCES,
        None => {
            t[n] = ConfigurationTable { guid: *g, table };
            st.number_of_table_entries += 1;
        }
    }
    checksum_system_table();
    // Anyone waiting on this table hears about it.
    events::signal_group(&*g);
    SUCCESS
}

unsafe extern "efiapi" fn exit_boot_services(_image: Handle, key: usize) -> Status {
    if key != mem::map().key {
        log!("ExitBootServices with a stale key");
        return INVALID_PARAMETER;
    }
    log!("ExitBootServices");
    crate::tpm::measure_exit_boot_services();
    events::signal_group(&guid::EVENT_GROUP_BEFORE_EXIT_BOOT_SERVICES);
    events::signal_group(&guid::EVENT_GROUP_EXIT_BOOT_SERVICES);
    crate::runtime::enter_runtime();
    crate::time::quiet_lapic();
    let st = SYSTEM_TABLE.get();
    st.console_in_handle = core::ptr::null_mut();
    st.con_in = core::ptr::null_mut();
    st.console_out_handle = core::ptr::null_mut();
    st.con_out = core::ptr::null_mut();
    st.standard_error_handle = core::ptr::null_mut();
    st.std_err = core::ptr::null_mut();
    st.boot_services = core::ptr::null_mut();
    checksum_system_table();
    SUCCESS
}

pub static BOOT_SERVICES: Global<BootServices> = Global::new(BootServices {
    hdr: TableHeader {
        signature: 0x5652_4553_544F_4F42,
        revision: SPEC_REVISION,
        header_size: core::mem::size_of::<BootServices>() as u32,
        crc32: 0,
        reserved: 0,
    },
    raise_tpl: events::raise_tpl,
    restore_tpl: events::restore_tpl,
    allocate_pages: mem::allocate_pages,
    free_pages: mem::free_pages,
    get_memory_map: mem::get_memory_map,
    allocate_pool: mem::allocate_pool,
    free_pool: mem::free_pool,
    create_event: events::create_event,
    set_timer: events::set_timer,
    wait_for_event: events::wait_for_event,
    signal_event: events::signal_event,
    close_event: events::close_event,
    check_event: events::check_event,
    install_protocol_interface: handles::install_protocol_interface,
    reinstall_protocol_interface: handles::reinstall_protocol_interface,
    uninstall_protocol_interface: handles::uninstall_protocol_interface,
    handle_protocol: handles::handle_protocol,
    reserved: core::ptr::null_mut(),
    register_protocol_notify: handles::register_protocol_notify,
    locate_handle: handles::locate_handle,
    locate_device_path: handles::locate_device_path,
    install_configuration_table,
    load_image: image::load_image,
    start_image: image::start_image,
    exit: image::exit,
    unload_image: image::unload_image,
    exit_boot_services,
    get_next_monotonic_count,
    stall,
    set_watchdog_timer,
    connect_controller: handles::connect_controller,
    disconnect_controller: handles::disconnect_controller,
    open_protocol: handles::open_protocol,
    close_protocol: handles::close_protocol,
    open_protocol_information: handles::open_protocol_information,
    protocols_per_handle: handles::protocols_per_handle,
    locate_handle_buffer: handles::locate_handle_buffer,
    locate_protocol: handles::locate_protocol,
    install_multiple_protocol_interfaces: handles::install_multiple_protocol_interfaces,
    uninstall_multiple_protocol_interfaces: handles::uninstall_multiple_protocol_interfaces,
    calculate_crc32,
    copy_mem: mem::copy_mem,
    set_mem: mem::set_mem,
    create_event_ex: events::create_event_ex,
});

/// Fill in the tables' pointers and checksums.
pub fn init() {
    let st = SYSTEM_TABLE.get();
    st.firmware_vendor = VENDOR.as_ptr();
    st.boot_services = BOOT_SERVICES.ptr();
    st.runtime_services = crate::runtime::RUNTIME_SERVICES.ptr();
    st.configuration_table = TABLES.ptr().cast();
    checksum(BOOT_SERVICES.ptr().cast(), core::mem::size_of::<BootServices>());
    checksum_system_table();
}
