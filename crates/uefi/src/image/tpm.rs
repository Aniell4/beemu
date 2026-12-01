//! Measured boot: the TPM, through its CRB interface; the event log; and the
//! TCG2 protocol an operating system's loader measures itself through.
//!
//! What the firmware measures is what a board's measures, in the PCRs the
//! TCG's PC Client profile assigns: its own version and code into PCR 0, the
//! Secure Boot configuration into PCR 7, every boot application into PCR 4,
//! the separators that close the pre-boot phase into 0 to 7, and the exit from
//! boot services into PCR 5. The log is where the ACPI TPM2 table says it is,
//! so an operating system that reads it from either place reads one log.

use crate::efi::*;
use crate::global::Global;
use alloc::vec::Vec;
use beemu_uefi::guid::{self, Guid};
use beemu_uefi::layout::{FINAL_EVENTS_LEN, FINAL_EVENTS_OFFSET, TPM_LOG_LEN, TPM_LOG_OFFSET};
use beemu_uefi::pe;
use beemu_uefi::sha256::sha256;
use beemu_uefi::tcg::{self, Log};
use core::ffi::c_void;

const CRB: u64 = 0xFED4_0000;
const LOC_STATE: u64 = 0x00;
const LOC_CTRL: u64 = 0x08;
const LOC_STS: u64 = 0x0C;
const CTRL_REQ: u64 = 0x40;
const CTRL_STS: u64 = 0x44;
const CTRL_START: u64 = 0x4C;
const CMD_LADDR: u64 = 0x5C;
const CMD_HADDR: u64 = 0x60;
const RSP_ADDR: u64 = 0x68;
const BUFFER_LEN: usize = 0xF80;

pub const FINAL_EVENTS_TABLE: Guid = Guid::new(
    0x1E2ED096,
    0x30E2,
    0x4254,
    [0xBD, 0x89, 0x86, 0x3B, 0xBE, 0xF8, 0x23, 0x25],
);

struct State {
    present: bool,
    log_at: u64,
    log_len: usize,
    log_last: usize,
    truncated: bool,
    /// The loader has the log: what is measured from now on also goes in
    /// the final events table, which is how it hears of it.
    handed_over: bool,
    final_at: u64,
    final_len: usize,
    /// "Calling EFI Application from Boot Option" and the separators are
    /// measured once, before the first boot option.
    boot_measured: bool,
}

static STATE: Global<State> = Global::new(State {
    present: false,
    log_at: 0,
    log_len: 0,
    log_last: 0,
    truncated: false,
    handed_over: false,
    final_at: 0,
    final_len: 0,
    boot_measured: false,
});

fn st() -> &'static mut State {
    STATE.get()
}

fn r32(off: u64) -> u32 {
    // SAFETY: the CRB's registers, at their architectural address.
    unsafe { core::ptr::read_volatile((CRB + off) as *const u32) }
}
fn w32(off: u64, v: u32) {
    // SAFETY: as above.
    unsafe { core::ptr::write_volatile((CRB + off) as *mut u32, v) }
}

fn wait(mut done: impl FnMut() -> bool, ms: u64) -> bool {
    let end = crate::time::now_ns() + ms * 1_000_000;
    while crate::time::now_ns() < end {
        if done() {
            return true;
        }
        core::hint::spin_loop();
    }
    done()
}

/// Send a command and read its response into `rsp`; the response's length.
fn submit(cmd: &[u8], rsp: &mut [u8]) -> Option<usize> {
    if !st().present || cmd.len() > BUFFER_LEN {
        return None;
    }
    if r32(LOC_STATE) & 0x02 == 0 {
        w32(LOC_CTRL, 1);
        if !wait(|| r32(LOC_STS) & 1 != 0, 750) {
            return None;
        }
    }
    w32(CTRL_REQ, 1);
    if !wait(|| r32(CTRL_REQ) & 1 == 0 && r32(CTRL_STS) & 2 == 0, 750) {
        return None;
    }
    let cmd_at = r32(CMD_LADDR) as u64 | (r32(CMD_HADDR) as u64) << 32;
    let rsp_at = r32(RSP_ADDR) as u64 | (r32(RSP_ADDR + 4) as u64) << 32;
    // SAFETY: the CRB's buffer, which the registers just named.
    unsafe { core::ptr::copy_nonoverlapping(cmd.as_ptr(), cmd_at as *mut u8, cmd.len()) };
    w32(CTRL_START, 1);
    if !wait(|| r32(CTRL_START) & 1 == 0, 30_000) {
        return None;
    }
    let mut head = [0u8; 10];
    // SAFETY: as above.
    unsafe { core::ptr::copy_nonoverlapping(rsp_at as *const u8, head.as_mut_ptr(), 10) };
    let len = (u32::from_be_bytes([head[2], head[3], head[4], head[5]]) as usize)
        .min(BUFFER_LEN)
        .min(rsp.len());
    // SAFETY: as above.
    unsafe { core::ptr::copy_nonoverlapping(rsp_at as *const u8, rsp.as_mut_ptr(), len) };
    w32(CTRL_REQ, 2);
    Some(len)
}

fn log_buf() -> &'static mut [u8] {
    // SAFETY: the log's place in the tables block, ACPI NVS memory the
    // firmware owns.
    unsafe { core::slice::from_raw_parts_mut(st().log_at as *mut u8, TPM_LOG_LEN as usize) }
}

/// Extend a PCR and log it.
pub fn measure_digest(pcr: u32, kind: u32, digest: &[u8; 32], data: &[u8]) {
    let s = st();
    if !s.present {
        return;
    }
    let mut rsp = [0u8; 64];
    let ok = submit(&tcg::extend_command(pcr, digest), &mut rsp)
        .and_then(|_| tcg::response_code(&rsp))
        .is_some_and(|rc| rc == 0);
    if !ok {
        log!("tpm: extending PCR {pcr} failed");
    }
    let entry = tcg::event2(pcr, kind, digest, data);
    let mut log = Log::resume(log_buf(), s.log_len, s.log_last);
    if log.append(&entry) {
        s.log_len = log.len;
        s.log_last = log.last;
    } else {
        // Extended but not logged: this PCR no longer replays from the log,
        // which is what an attestation check finds. Said, so it is not found
        // that way.
        log!("tpm: the log is full; PCR {pcr} event of {} bytes not logged", entry.len());
        s.truncated = true;
    }
    if s.handed_over {
        let at = s.final_at as *mut u8;
        if s.final_len + entry.len() <= FINAL_EVENTS_LEN as usize {
            // SAFETY: the final events table's place, which the firmware
            // owns.
            unsafe {
                core::ptr::copy_nonoverlapping(entry.as_ptr(), at.add(s.final_len), entry.len());
                let count = (at.add(8) as *mut u64).read_unaligned();
                (at.add(8) as *mut u64).write_unaligned(count + 1);
            }
            s.final_len += entry.len();
        }
    }
}

/// Measure `data`, which is also what is logged.
pub fn measure(pcr: u32, kind: u32, data: &[u8]) {
    measure_digest(pcr, kind, &sha256(data), data);
}

/// Bring the TPM up and take the first measurements.
pub fn init(tables: u64, crtm_version: &[u16], firmware: &[u8]) {
    let s = st();
    // A register block that answers as one: valid, and an interface
    // identifier that is not all ones.
    s.present = r32(LOC_STATE) & 0x80 != 0 && r32(0x30) != 0xFFFF_FFFF;
    if !s.present || tables == 0 {
        s.present = false;
        log!("tpm: none");
        return;
    }
    s.log_at = tables + TPM_LOG_OFFSET;
    s.final_at = tables + FINAL_EVENTS_OFFSET;
    let log = Log::new(log_buf());
    s.log_len = log.len;
    s.log_last = log.last;
    // The final events table: version 1, no events yet.
    // SAFETY: its place in the tables block.
    unsafe {
        core::ptr::write_bytes(s.final_at as *mut u8, 0, 16);
        (s.final_at as *mut u64).write_unaligned(1);
    }
    s.final_len = 16;

    let mut rsp = [0u8; 16];
    // Started already is as good as starting it.
    let rc = submit(&tcg::startup_command(), &mut rsp).and_then(|_| tcg::response_code(&rsp));
    log!("tpm: startup {:#x?}", rc);

    let mut version = Vec::new();
    for c in crtm_version.iter().chain(core::iter::once(&0)) {
        version.extend_from_slice(&c.to_le_bytes());
    }
    measure(0, tcg::EV_S_CRTM_VERSION, &version);
    let mut blob = Vec::new();
    blob.extend_from_slice(&(firmware.as_ptr() as u64).to_le_bytes());
    blob.extend_from_slice(&(firmware.len() as u64).to_le_bytes());
    measure_digest(0, tcg::EV_EFI_PLATFORM_FIRMWARE_BLOB, &sha256(firmware), &blob);

    let mut h: Handle = core::ptr::null_mut();
    crate::handles::install(&mut h, guid::TCG2, TCG2.ptr().cast());
    // SAFETY: the firmware's own service.
    unsafe { crate::boot::install_configuration_table(&FINAL_EVENTS_TABLE, s.final_at as *mut c_void) };
    log!("tpm: present, log at {:#x}", s.log_at);
}

/// The Secure Boot configuration, into PCR 7, closed by its separator.
pub fn measure_secure_boot_policy() {
    if !st().present {
        return;
    }
    let g = guid::GLOBAL_VARIABLE;
    let db = guid::IMAGE_SECURITY_DATABASE;
    for (name, owner) in [("SecureBoot", g), ("PK", g), ("KEK", g), ("db", db), ("dbx", db)] {
        let data = crate::runtime::get(name, &owner).unwrap_or_default();
        measure(7, tcg::EV_EFI_VARIABLE_DRIVER_CONFIG, &tcg::variable_data(&owner, name, &data));
    }
    let (digest, data) = tcg::separator();
    measure_digest(7, tcg::EV_SEPARATOR, &digest, &data);
}

/// Before the first boot option: the call into it, and the end of the
/// pre-boot phase in every other PCR.
pub fn measure_ready_to_boot() {
    let s = st();
    if !s.present || s.boot_measured {
        return;
    }
    s.boot_measured = true;
    measure(4, tcg::EV_EFI_ACTION, b"Calling EFI Application from Boot Option");
    let (digest, data) = tcg::separator();
    for pcr in 0..7 {
        measure_digest(pcr, tcg::EV_SEPARATOR, &digest, &data);
    }
}

pub fn measure_exit_boot_services() {
    measure(5, tcg::EV_EFI_ACTION, b"Exit Boot Services Invocation");
    measure(5, tcg::EV_EFI_ACTION, b"Exit Boot Services Returned with Success");
}

/// An image about to run: applications into PCR 4, drivers into PCR 2.
pub fn measure_image(file: &[u8], img: &pe::Image, base: u64, path: *mut DevicePath) {
    if !st().present {
        return;
    }
    let Some(digest) = img.authenticode(file) else {
        return;
    };
    let (pcr, kind) = match img.subsystem {
        pe::SUBSYSTEM_APPLICATION => (4, tcg::EV_EFI_BOOT_SERVICES_APPLICATION),
        pe::SUBSYSTEM_RUNTIME_DRIVER => (2, tcg::EV_EFI_RUNTIME_SERVICES_DRIVER),
        _ => (2, tcg::EV_EFI_BOOT_SERVICES_DRIVER),
    };
    let path_bytes = if path.is_null() {
        &[][..]
    } else {
        // SAFETY: a valid device path from the caller of LoadImage.
        unsafe { crate::devpath::bytes(path, true) }
    };
    let event = tcg::image_load_event(base, img.image_size as u64, img.image_base, path_bytes);
    measure_digest(pcr, kind, &digest, &event);
}

// --- the protocol --------------------------------------------------------------------

#[repr(C)]
pub struct Tcg2 {
    get_capability: unsafe extern "efiapi" fn(*mut Tcg2, *mut u8) -> Status,
    get_event_log: unsafe extern "efiapi" fn(*mut Tcg2, u32, *mut u64, *mut u64, *mut Bool) -> Status,
    hash_log_extend_event: unsafe extern "efiapi" fn(*mut Tcg2, u64, u64, u64, *const u8) -> Status,
    submit_command: unsafe extern "efiapi" fn(*mut Tcg2, u32, *const u8, u32, *mut u8) -> Status,
    get_active_pcr_banks: unsafe extern "efiapi" fn(*mut Tcg2, *mut u32) -> Status,
    set_active_pcr_banks: unsafe extern "efiapi" fn(*mut Tcg2, u32) -> Status,
    get_result_of_set_active_pcr_banks: unsafe extern "efiapi" fn(*mut Tcg2, *mut u32, *mut u32) -> Status,
}

static TCG2: Global<Tcg2> = Global::new(Tcg2 {
    get_capability,
    get_event_log,
    hash_log_extend_event,
    submit_command,
    get_active_pcr_banks,
    set_active_pcr_banks,
    get_result_of_set_active_pcr_banks,
});

/// The capability structure, version 1.1: 36 bytes, naturally aligned.
unsafe extern "efiapi" fn get_capability(_this: *mut Tcg2, cap: *mut u8) -> Status {
    if cap.is_null() {
        return INVALID_PARAMETER;
    }
    let size = *cap as usize;
    let mut c = [0u8; 36];
    c[0] = 36;
    c[1] = 1; // structure version 1.1
    c[2] = 1;
    c[3] = 1; // protocol version 1.1
    c[4] = 1;
    c[8..12].copy_from_slice(&tcg::HASH_ALG_SHA256.to_le_bytes());
    c[12..16].copy_from_slice(&tcg::LOG_FORMAT_TCG_2.to_le_bytes());
    c[16] = st().present as u8;
    c[18..20].copy_from_slice(&(BUFFER_LEN as u16).to_le_bytes());
    c[20..22].copy_from_slice(&(BUFFER_LEN as u16).to_le_bytes());
    // "INTC", as the TPM itself reports.
    c[24..28].copy_from_slice(&0x494E_5443u32.to_le_bytes());
    c[28..32].copy_from_slice(&1u32.to_le_bytes());
    c[32..36].copy_from_slice(&tcg::HASH_ALG_SHA256.to_le_bytes());
    // A caller with an older, smaller structure gets what fits in it.
    let n = if size == 0 { 36 } else { size.min(36) };
    if size != 0 && size < 28 {
        return BUFFER_TOO_SMALL;
    }
    c[0] = n as u8;
    core::ptr::copy_nonoverlapping(c.as_ptr(), cap, n);
    SUCCESS
}

unsafe extern "efiapi" fn get_event_log(
    _this: *mut Tcg2,
    format: u32,
    location: *mut u64,
    last: *mut u64,
    truncated: *mut Bool,
) -> Status {
    if format != tcg::LOG_FORMAT_TCG_2 {
        return INVALID_PARAMETER;
    }
    let s = st();
    if !s.present {
        for (p, v) in [(location, 0u64), (last, 0)] {
            if !p.is_null() {
                *p = v;
            }
        }
        if !truncated.is_null() {
            *truncated = 0;
        }
        return SUCCESS;
    }
    if !location.is_null() {
        *location = s.log_at;
    }
    if !last.is_null() {
        *last = s.log_at + s.log_last as u64;
    }
    if !truncated.is_null() {
        *truncated = s.truncated as u8;
    }
    if !s.handed_over {
        log!("tpm: log handed over, {} of {} bytes{}", s.log_len, TPM_LOG_LEN,
            if s.truncated { ", truncated" } else { "" });
    }
    s.handed_over = true;
    SUCCESS
}

const PE_COFF_IMAGE: u64 = 0x10;
const EXTEND_ONLY: u64 = 0x01;

unsafe extern "efiapi" fn hash_log_extend_event(
    _this: *mut Tcg2,
    flags: u64,
    data: u64,
    len: u64,
    event: *const u8,
) -> Status {
    if event.is_null() || (data == 0 && len != 0) {
        return INVALID_PARAMETER;
    }
    if !st().present {
        return DEVICE_ERROR;
    }
    // EFI_TCG2_EVENT: its size, then a packed header — header size,
    // version, PCR, event type — then the event data.
    let size = (event as *const u32).read_unaligned() as usize;
    let header = (event.add(4) as *const u32).read_unaligned() as usize;
    if size < 4 + header || header < 14 {
        return INVALID_PARAMETER;
    }
    let pcr = (event.add(10) as *const u32).read_unaligned();
    let kind = (event.add(14) as *const u32).read_unaligned();
    if pcr > 23 {
        return INVALID_PARAMETER;
    }
    let event_data = core::slice::from_raw_parts(event.add(4 + header), size - 4 - header);
    let bytes = core::slice::from_raw_parts(data as *const u8, len as usize);
    // Who measured what: a loader's own measurements are half of the log an
    // operating system replays, and a PCR that does not replay to its value
    // is found by reading these against the log.
    log!(
        "tpm: HashLogExtendEvent PCR {pcr} type {kind:#x} flags {flags:#x}, {len} bytes, {} bytes of event{}",
        event_data.len(),
        if st().handed_over { ", after the log was read" } else { "" }
    );
    let digest = if flags & PE_COFF_IMAGE != 0 {
        match pe::parse(bytes).ok().and_then(|i| i.authenticode(bytes)) {
            Some(d) => d,
            None => return UNSUPPORTED,
        }
    } else {
        sha256(bytes)
    };
    if flags & EXTEND_ONLY != 0 {
        let mut rsp = [0u8; 64];
        submit(&tcg::extend_command(pcr, &digest), &mut rsp);
    } else {
        measure_digest(pcr, kind, &digest, event_data);
    }
    SUCCESS
}

unsafe extern "efiapi" fn submit_command(
    _this: *mut Tcg2,
    in_size: u32,
    input: *const u8,
    out_size: u32,
    output: *mut u8,
) -> Status {
    if input.is_null() || output.is_null() {
        return INVALID_PARAMETER;
    }
    let cmd = core::slice::from_raw_parts(input, in_size as usize);
    let rsp = core::slice::from_raw_parts_mut(output, out_size as usize);
    match submit(cmd, rsp) {
        Some(_) => SUCCESS,
        None => DEVICE_ERROR,
    }
}

unsafe extern "efiapi" fn get_active_pcr_banks(_this: *mut Tcg2, banks: *mut u32) -> Status {
    if banks.is_null() {
        return INVALID_PARAMETER;
    }
    *banks = tcg::HASH_ALG_SHA256;
    SUCCESS
}

unsafe extern "efiapi" fn set_active_pcr_banks(_this: *mut Tcg2, banks: u32) -> Status {
    if banks == tcg::HASH_ALG_SHA256 {
        SUCCESS
    } else {
        INVALID_PARAMETER
    }
}

unsafe extern "efiapi" fn get_result_of_set_active_pcr_banks(
    _this: *mut Tcg2,
    present: *mut u32,
    response: *mut u32,
) -> Status {
    if present.is_null() {
        return INVALID_PARAMETER;
    }
    *present = 0;
    if !response.is_null() {
        *response = 0;
    }
    SUCCESS
}

/// The BIOS version the SMBIOS tables give, which is the CRTM's version.
pub fn crtm_version(smbios: u64) -> Vec<u16> {
    let fallback: Vec<u16> = "American Megatrends".encode_utf16().collect();
    if smbios == 0 {
        return fallback;
    }
    // SAFETY: the SMBIOS entry point and table, in memory the VMM wrote.
    unsafe {
        let entry = core::slice::from_raw_parts(smbios as *const u8, 0x1F);
        if &entry[..4] != b"_SM_" {
            return fallback;
        }
        let len = u16::from_le_bytes([entry[0x16], entry[0x17]]) as usize;
        let at = u32::from_le_bytes([entry[0x18], entry[0x19], entry[0x1A], entry[0x1B]]) as u64;
        let t = core::slice::from_raw_parts(at as *const u8, len);
        // Type 0 is first; its version is string number t[5].
        if t.len() < 6 || t[0] != 0 {
            return fallback;
        }
        let want = t[5] as usize;
        let strings = &t[t[1] as usize..];
        match strings.split(|&b| b == 0).nth(want.wrapping_sub(1)) {
            Some(s) if want > 0 && !s.is_empty() => s.iter().map(|&b| b as u16).collect(),
            _ => fallback,
        }
    }
}
