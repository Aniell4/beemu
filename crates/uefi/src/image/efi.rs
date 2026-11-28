//! The UEFI ABI: tables, protocols and status codes, laid out as the
//! specification lays them out. Everything a loader touches is `repr(C)` and
//! every function it calls is `efiapi`.
//!
//! The constants are the specification's whole sets, used or not: a status
//! or a flag missing from its list is the one somebody then writes down
//! wrong.
#![allow(dead_code)]

use beemu_uefi::guid::Guid;
use core::ffi::c_void;

pub type Handle = *mut c_void;
pub type Event = *mut c_void;
pub type Status = usize;
pub type Char16 = u16;
pub type Bool = u8;

pub const SUCCESS: Status = 0;
const ERR: usize = 1 << 63;
pub const LOAD_ERROR: Status = ERR | 1;
pub const INVALID_PARAMETER: Status = ERR | 2;
pub const UNSUPPORTED: Status = ERR | 3;
pub const BAD_BUFFER_SIZE: Status = ERR | 4;
pub const BUFFER_TOO_SMALL: Status = ERR | 5;
pub const NOT_READY: Status = ERR | 6;
pub const DEVICE_ERROR: Status = ERR | 7;
pub const WRITE_PROTECTED: Status = ERR | 8;
pub const OUT_OF_RESOURCES: Status = ERR | 9;
pub const VOLUME_CORRUPTED: Status = ERR | 10;
pub const NO_MEDIA: Status = ERR | 12;
pub const MEDIA_CHANGED: Status = ERR | 13;
pub const NOT_FOUND: Status = ERR | 14;
pub const ACCESS_DENIED: Status = ERR | 15;
pub const TIMEOUT: Status = ERR | 18;
pub const NOT_STARTED: Status = ERR | 19;
pub const ALREADY_STARTED: Status = ERR | 20;
pub const ABORTED: Status = ERR | 21;
pub const SECURITY_VIOLATION: Status = ERR | 26;
pub const WARN_DELETE_FAILURE: Status = 2;

pub fn is_error(s: Status) -> bool {
    s & ERR != 0
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TableHeader {
    pub signature: u64,
    pub revision: u32,
    pub header_size: u32,
    pub crc32: u32,
    pub reserved: u32,
}

/// 2.70: the revision the Coffee Lake generation of boards report.
pub const SPEC_REVISION: u32 = 2 << 16 | 70;

#[repr(C)]
pub struct SystemTable {
    pub hdr: TableHeader,
    pub firmware_vendor: *const Char16,
    pub firmware_revision: u32,
    pub console_in_handle: Handle,
    pub con_in: *mut SimpleTextInput,
    pub console_out_handle: Handle,
    pub con_out: *mut SimpleTextOutput,
    pub standard_error_handle: Handle,
    pub std_err: *mut SimpleTextOutput,
    pub runtime_services: *mut RuntimeServices,
    pub boot_services: *mut BootServices,
    pub number_of_table_entries: usize,
    pub configuration_table: *mut ConfigurationTable,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ConfigurationTable {
    pub guid: Guid,
    pub table: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct MemoryDescriptor {
    pub kind: u32,
    pub _pad: u32,
    pub physical_start: u64,
    pub virtual_start: u64,
    pub pages: u64,
    pub attribute: u64,
}

/// What `GetMemoryMap` says a descriptor's size is. Larger than the
/// structure, as every firmware's is, so that a loader which steps through the
/// map by the structure's size instead of the size it was told is caught on
/// the first machine it meets rather than on the one where it matters.
pub const DESCRIPTOR_SIZE: usize = 48;
pub const DESCRIPTOR_VERSION: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Time {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub _pad1: u8,
    pub nanosecond: u32,
    pub time_zone: i16,
    pub daylight: u8,
    pub _pad2: u8,
}

pub const UNSPECIFIED_TIMEZONE: i16 = 0x07FF;

#[repr(C)]
pub struct TimeCapabilities {
    pub resolution: u32,
    pub accuracy: u32,
    pub sets_to_zero: Bool,
}

pub type EventNotify = unsafe extern "efiapi" fn(Event, *mut c_void);

/// Variadic in the specification. The Microsoft calling convention passes
/// variadic arguments exactly as it passes fixed ones — four in registers,
/// the rest on the stack — so a function declared with enough fixed
/// parameters reads them all; the list ends at the first null GUID, and
/// nothing past the caller's own arguments is looked at.
pub type MultipleInterfaces = unsafe extern "efiapi" fn(
    *mut Handle,
    usize, usize, usize, usize, usize, usize, usize, usize, usize, usize,
    usize, usize, usize, usize, usize, usize, usize, usize, usize, usize,
    usize, usize, usize, usize, usize, usize, usize, usize, usize, usize,
) -> Status;
pub type UninstallMultipleInterfaces = unsafe extern "efiapi" fn(
    Handle,
    usize, usize, usize, usize, usize, usize, usize, usize, usize, usize,
    usize, usize, usize, usize, usize, usize, usize, usize, usize, usize,
    usize, usize, usize, usize, usize, usize, usize, usize, usize, usize,
) -> Status;

#[repr(C)]
pub struct BootServices {
    pub hdr: TableHeader,
    pub raise_tpl: unsafe extern "efiapi" fn(usize) -> usize,
    pub restore_tpl: unsafe extern "efiapi" fn(usize),
    pub allocate_pages: unsafe extern "efiapi" fn(u32, u32, usize, *mut u64) -> Status,
    pub free_pages: unsafe extern "efiapi" fn(u64, usize) -> Status,
    pub get_memory_map: unsafe extern "efiapi" fn(
        *mut usize,
        *mut MemoryDescriptor,
        *mut usize,
        *mut usize,
        *mut u32,
    ) -> Status,
    pub allocate_pool: unsafe extern "efiapi" fn(u32, usize, *mut *mut c_void) -> Status,
    pub free_pool: unsafe extern "efiapi" fn(*mut c_void) -> Status,
    pub create_event: unsafe extern "efiapi" fn(
        u32,
        usize,
        Option<EventNotify>,
        *mut c_void,
        *mut Event,
    ) -> Status,
    pub set_timer: unsafe extern "efiapi" fn(Event, u32, u64) -> Status,
    pub wait_for_event: unsafe extern "efiapi" fn(usize, *const Event, *mut usize) -> Status,
    pub signal_event: unsafe extern "efiapi" fn(Event) -> Status,
    pub close_event: unsafe extern "efiapi" fn(Event) -> Status,
    pub check_event: unsafe extern "efiapi" fn(Event) -> Status,
    pub install_protocol_interface:
        unsafe extern "efiapi" fn(*mut Handle, *const Guid, u32, *mut c_void) -> Status,
    pub reinstall_protocol_interface:
        unsafe extern "efiapi" fn(Handle, *const Guid, *mut c_void, *mut c_void) -> Status,
    pub uninstall_protocol_interface:
        unsafe extern "efiapi" fn(Handle, *const Guid, *mut c_void) -> Status,
    pub handle_protocol: unsafe extern "efiapi" fn(Handle, *const Guid, *mut *mut c_void) -> Status,
    pub reserved: *mut c_void,
    pub register_protocol_notify:
        unsafe extern "efiapi" fn(*const Guid, Event, *mut *mut c_void) -> Status,
    pub locate_handle: unsafe extern "efiapi" fn(
        u32,
        *const Guid,
        *mut c_void,
        *mut usize,
        *mut Handle,
    ) -> Status,
    pub locate_device_path:
        unsafe extern "efiapi" fn(*const Guid, *mut *mut DevicePath, *mut Handle) -> Status,
    pub install_configuration_table: unsafe extern "efiapi" fn(*const Guid, *mut c_void) -> Status,
    pub load_image: unsafe extern "efiapi" fn(
        Bool,
        Handle,
        *mut DevicePath,
        *mut c_void,
        usize,
        *mut Handle,
    ) -> Status,
    pub start_image: unsafe extern "efiapi" fn(Handle, *mut usize, *mut *mut Char16) -> Status,
    pub exit: unsafe extern "efiapi" fn(Handle, Status, usize, *mut Char16) -> Status,
    pub unload_image: unsafe extern "efiapi" fn(Handle) -> Status,
    pub exit_boot_services: unsafe extern "efiapi" fn(Handle, usize) -> Status,
    pub get_next_monotonic_count: unsafe extern "efiapi" fn(*mut u64) -> Status,
    pub stall: unsafe extern "efiapi" fn(usize) -> Status,
    pub set_watchdog_timer: unsafe extern "efiapi" fn(usize, u64, usize, *mut Char16) -> Status,
    pub connect_controller:
        unsafe extern "efiapi" fn(Handle, *mut Handle, *mut DevicePath, Bool) -> Status,
    pub disconnect_controller: unsafe extern "efiapi" fn(Handle, Handle, Handle) -> Status,
    pub open_protocol: unsafe extern "efiapi" fn(
        Handle,
        *const Guid,
        *mut *mut c_void,
        Handle,
        Handle,
        u32,
    ) -> Status,
    pub close_protocol: unsafe extern "efiapi" fn(Handle, *const Guid, Handle, Handle) -> Status,
    pub open_protocol_information: unsafe extern "efiapi" fn(
        Handle,
        *const Guid,
        *mut *mut OpenProtocolInformationEntry,
        *mut usize,
    ) -> Status,
    pub protocols_per_handle:
        unsafe extern "efiapi" fn(Handle, *mut *mut *const Guid, *mut usize) -> Status,
    pub locate_handle_buffer: unsafe extern "efiapi" fn(
        u32,
        *const Guid,
        *mut c_void,
        *mut usize,
        *mut *mut Handle,
    ) -> Status,
    pub locate_protocol:
        unsafe extern "efiapi" fn(*const Guid, *mut c_void, *mut *mut c_void) -> Status,
    pub install_multiple_protocol_interfaces: MultipleInterfaces,
    pub uninstall_multiple_protocol_interfaces: UninstallMultipleInterfaces,
    pub calculate_crc32: unsafe extern "efiapi" fn(*const c_void, usize, *mut u32) -> Status,
    pub copy_mem: unsafe extern "efiapi" fn(*mut c_void, *const c_void, usize),
    pub set_mem: unsafe extern "efiapi" fn(*mut c_void, usize, u8),
    pub create_event_ex: unsafe extern "efiapi" fn(
        u32,
        usize,
        Option<EventNotify>,
        *const c_void,
        *const Guid,
        *mut Event,
    ) -> Status,
}

#[repr(C)]
pub struct OpenProtocolInformationEntry {
    pub agent_handle: Handle,
    pub controller_handle: Handle,
    pub attributes: u32,
    pub open_count: u32,
}

#[repr(C)]
pub struct RuntimeServices {
    pub hdr: TableHeader,
    pub get_time: unsafe extern "efiapi" fn(*mut Time, *mut TimeCapabilities) -> Status,
    pub set_time: unsafe extern "efiapi" fn(*const Time) -> Status,
    pub get_wakeup_time: unsafe extern "efiapi" fn(*mut Bool, *mut Bool, *mut Time) -> Status,
    pub set_wakeup_time: unsafe extern "efiapi" fn(Bool, *const Time) -> Status,
    pub set_virtual_address_map:
        unsafe extern "efiapi" fn(usize, usize, u32, *mut MemoryDescriptor) -> Status,
    pub convert_pointer: unsafe extern "efiapi" fn(usize, *mut *mut c_void) -> Status,
    pub get_variable: unsafe extern "efiapi" fn(
        *const Char16,
        *const Guid,
        *mut u32,
        *mut usize,
        *mut c_void,
    ) -> Status,
    pub get_next_variable_name:
        unsafe extern "efiapi" fn(*mut usize, *mut Char16, *mut Guid) -> Status,
    pub set_variable: unsafe extern "efiapi" fn(
        *const Char16,
        *const Guid,
        u32,
        usize,
        *const c_void,
    ) -> Status,
    pub get_next_high_monotonic_count: unsafe extern "efiapi" fn(*mut u32) -> Status,
    pub reset_system: unsafe extern "efiapi" fn(u32, Status, usize, *const c_void) -> !,
    pub update_capsule: unsafe extern "efiapi" fn(*mut *mut c_void, usize, u64) -> Status,
    pub query_capsule_capabilities:
        unsafe extern "efiapi" fn(*mut *mut c_void, usize, *mut u64, *mut u32) -> Status,
    pub query_variable_info: unsafe extern "efiapi" fn(u32, *mut u64, *mut u64, *mut u64) -> Status,
}

// --- device paths -----------------------------------------------------------

#[repr(C)]
pub struct DevicePath {
    pub kind: u8,
    pub sub: u8,
    pub len: [u8; 2],
}

// --- consoles ----------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InputKey {
    pub scan_code: u16,
    pub unicode_char: Char16,
}

#[repr(C)]
pub struct SimpleTextInput {
    pub reset: unsafe extern "efiapi" fn(*mut SimpleTextInput, Bool) -> Status,
    pub read_key_stroke: unsafe extern "efiapi" fn(*mut SimpleTextInput, *mut InputKey) -> Status,
    pub wait_for_key: Event,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KeyState {
    pub shift_state: u32,
    pub toggle_state: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KeyData {
    pub key: InputKey,
    pub state: KeyState,
}

#[repr(C)]
pub struct SimpleTextInputEx {
    pub reset: unsafe extern "efiapi" fn(*mut SimpleTextInputEx, Bool) -> Status,
    pub read_key_stroke_ex: unsafe extern "efiapi" fn(*mut SimpleTextInputEx, *mut KeyData) -> Status,
    pub wait_for_key_ex: Event,
    pub set_state: unsafe extern "efiapi" fn(*mut SimpleTextInputEx, *const u8) -> Status,
    pub register_key_notify: unsafe extern "efiapi" fn(
        *mut SimpleTextInputEx,
        *const KeyData,
        *mut c_void,
        *mut *mut c_void,
    ) -> Status,
    pub unregister_key_notify: unsafe extern "efiapi" fn(*mut SimpleTextInputEx, *mut c_void) -> Status,
}

#[repr(C)]
pub struct TextOutputMode {
    pub max_mode: i32,
    pub mode: i32,
    pub attribute: i32,
    pub cursor_column: i32,
    pub cursor_row: i32,
    pub cursor_visible: Bool,
}

#[repr(C)]
pub struct SimpleTextOutput {
    pub reset: unsafe extern "efiapi" fn(*mut SimpleTextOutput, Bool) -> Status,
    pub output_string: unsafe extern "efiapi" fn(*mut SimpleTextOutput, *const Char16) -> Status,
    pub test_string: unsafe extern "efiapi" fn(*mut SimpleTextOutput, *const Char16) -> Status,
    pub query_mode:
        unsafe extern "efiapi" fn(*mut SimpleTextOutput, usize, *mut usize, *mut usize) -> Status,
    pub set_mode: unsafe extern "efiapi" fn(*mut SimpleTextOutput, usize) -> Status,
    pub set_attribute: unsafe extern "efiapi" fn(*mut SimpleTextOutput, usize) -> Status,
    pub clear_screen: unsafe extern "efiapi" fn(*mut SimpleTextOutput) -> Status,
    pub set_cursor_position: unsafe extern "efiapi" fn(*mut SimpleTextOutput, usize, usize) -> Status,
    pub enable_cursor: unsafe extern "efiapi" fn(*mut SimpleTextOutput, Bool) -> Status,
    pub mode: *mut TextOutputMode,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PixelBitmask {
    pub red: u32,
    pub green: u32,
    pub blue: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GraphicsModeInfo {
    pub version: u32,
    pub horizontal_resolution: u32,
    pub vertical_resolution: u32,
    pub pixel_format: u32,
    pub pixel_information: PixelBitmask,
    pub pixels_per_scan_line: u32,
}

/// Blue, green, red, reserved: a byte each, in that order in memory.
pub const PIXEL_BGRX: u32 = 1;

#[repr(C)]
pub struct GraphicsOutputMode {
    pub max_mode: u32,
    pub mode: u32,
    pub info: *mut GraphicsModeInfo,
    pub size_of_info: usize,
    pub frame_buffer_base: u64,
    pub frame_buffer_size: usize,
}

#[repr(C)]
pub struct GraphicsOutput {
    pub query_mode: unsafe extern "efiapi" fn(
        *mut GraphicsOutput,
        u32,
        *mut usize,
        *mut *mut GraphicsModeInfo,
    ) -> Status,
    pub set_mode: unsafe extern "efiapi" fn(*mut GraphicsOutput, u32) -> Status,
    pub blt: unsafe extern "efiapi" fn(
        *mut GraphicsOutput,
        *mut u32,
        u32,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> Status,
    pub mode: *mut GraphicsOutputMode,
}

// --- storage -----------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BlockIoMedia {
    pub media_id: u32,
    pub removable_media: Bool,
    pub media_present: Bool,
    pub logical_partition: Bool,
    pub read_only: Bool,
    pub write_caching: Bool,
    pub block_size: u32,
    pub io_align: u32,
    pub last_block: u64,
    pub lowest_aligned_lba: u64,
    pub logical_blocks_per_physical_block: u32,
    pub optimal_transfer_length_granularity: u32,
}

#[repr(C)]
pub struct BlockIo {
    pub revision: u64,
    pub media: *mut BlockIoMedia,
    pub reset: unsafe extern "efiapi" fn(*mut BlockIo, Bool) -> Status,
    pub read_blocks: unsafe extern "efiapi" fn(*mut BlockIo, u32, u64, usize, *mut c_void) -> Status,
    pub write_blocks:
        unsafe extern "efiapi" fn(*mut BlockIo, u32, u64, usize, *const c_void) -> Status,
    pub flush_blocks: unsafe extern "efiapi" fn(*mut BlockIo) -> Status,
}

/// Revision 2: the media fields past `last_block` are there.
pub const BLOCK_IO_REVISION2: u64 = 0x0002_0001;

#[repr(C)]
pub struct DiskIo {
    pub revision: u64,
    pub read_disk: unsafe extern "efiapi" fn(*mut DiskIo, u32, u64, usize, *mut c_void) -> Status,
    pub write_disk: unsafe extern "efiapi" fn(*mut DiskIo, u32, u64, usize, *const c_void) -> Status,
}

#[repr(C)]
pub struct SimpleFileSystem {
    pub revision: u64,
    pub open_volume: unsafe extern "efiapi" fn(*mut SimpleFileSystem, *mut *mut File) -> Status,
}

#[repr(C)]
pub struct File {
    pub revision: u64,
    pub open: unsafe extern "efiapi" fn(*mut File, *mut *mut File, *const Char16, u64, u64) -> Status,
    pub close: unsafe extern "efiapi" fn(*mut File) -> Status,
    pub delete: unsafe extern "efiapi" fn(*mut File) -> Status,
    pub read: unsafe extern "efiapi" fn(*mut File, *mut usize, *mut c_void) -> Status,
    pub write: unsafe extern "efiapi" fn(*mut File, *mut usize, *const c_void) -> Status,
    pub get_position: unsafe extern "efiapi" fn(*mut File, *mut u64) -> Status,
    pub set_position: unsafe extern "efiapi" fn(*mut File, u64) -> Status,
    pub get_info: unsafe extern "efiapi" fn(*mut File, *const Guid, *mut usize, *mut c_void) -> Status,
    pub set_info: unsafe extern "efiapi" fn(*mut File, *const Guid, usize, *const c_void) -> Status,
    pub flush: unsafe extern "efiapi" fn(*mut File) -> Status,
}

pub const FILE_MODE_READ: u64 = 1;
pub const FILE_MODE_WRITE: u64 = 2;
pub const FILE_MODE_CREATE: u64 = 0x8000_0000_0000_0000;
pub const FILE_DIRECTORY: u64 = 0x10;

// --- images -------------------------------------------------------------------

#[repr(C)]
pub struct LoadedImage {
    pub revision: u32,
    pub parent_handle: Handle,
    pub system_table: *mut SystemTable,
    pub device_handle: Handle,
    pub file_path: *mut DevicePath,
    pub reserved: *mut c_void,
    pub load_options_size: u32,
    pub load_options: *mut c_void,
    pub image_base: *mut c_void,
    pub image_size: u64,
    pub image_code_type: u32,
    pub image_data_type: u32,
    pub unload: Option<unsafe extern "efiapi" fn(Handle) -> Status>,
}

pub const LOADED_IMAGE_REVISION: u32 = 0x1000;

#[repr(C)]
pub struct LoadFile {
    pub load_file: unsafe extern "efiapi" fn(
        *mut LoadFile,
        *mut DevicePath,
        Bool,
        *mut usize,
        *mut c_void,
    ) -> Status,
}

// --- events -------------------------------------------------------------------

pub const EVT_TIMER: u32 = 0x8000_0000;
pub const EVT_RUNTIME: u32 = 0x4000_0000;
pub const EVT_NOTIFY_WAIT: u32 = 0x0000_0100;
pub const EVT_NOTIFY_SIGNAL: u32 = 0x0000_0200;
pub const EVT_SIGNAL_EXIT_BOOT_SERVICES: u32 = 0x0000_0201;
pub const EVT_SIGNAL_VIRTUAL_ADDRESS_CHANGE: u32 = 0x6000_0202;

pub const TIMER_CANCEL: u32 = 0;
pub const TIMER_PERIODIC: u32 = 1;
pub const TIMER_RELATIVE: u32 = 2;

pub const TPL_APPLICATION: usize = 4;
pub const TPL_CALLBACK: usize = 8;
pub const TPL_NOTIFY: usize = 16;
pub const TPL_HIGH_LEVEL: usize = 31;

pub const OPEN_PROTOCOL_BY_HANDLE_PROTOCOL: u32 = 0x01;
pub const OPEN_PROTOCOL_GET_PROTOCOL: u32 = 0x02;
pub const OPEN_PROTOCOL_TEST_PROTOCOL: u32 = 0x04;
pub const OPEN_PROTOCOL_BY_CHILD_CONTROLLER: u32 = 0x08;
pub const OPEN_PROTOCOL_BY_DRIVER: u32 = 0x10;
pub const OPEN_PROTOCOL_EXCLUSIVE: u32 = 0x20;

pub const ALL_HANDLES: u32 = 0;
pub const BY_REGISTER_NOTIFY: u32 = 1;
pub const BY_PROTOCOL: u32 = 2;

pub const ALLOCATE_ANY_PAGES: u32 = 0;
pub const ALLOCATE_MAX_ADDRESS: u32 = 1;
pub const ALLOCATE_ADDRESS: u32 = 2;

// --- variables ----------------------------------------------------------------

pub const VARIABLE_NON_VOLATILE: u32 = 0x01;
pub const VARIABLE_BOOTSERVICE_ACCESS: u32 = 0x02;
pub const VARIABLE_RUNTIME_ACCESS: u32 = 0x04;
pub const VARIABLE_HARDWARE_ERROR_RECORD: u32 = 0x08;
pub const VARIABLE_TIME_BASED_AUTHENTICATED_WRITE_ACCESS: u32 = 0x20;
pub const VARIABLE_APPEND_WRITE: u32 = 0x40;

pub const RESET_COLD: u32 = 0;
pub const RESET_WARM: u32 = 1;
pub const RESET_SHUTDOWN: u32 = 2;
pub const RESET_PLATFORM_SPECIFIC: u32 = 3;

pub const OPTIONAL_PTR: usize = 1;
