//! beemu's UEFI firmware.
//!
//! The reset stub (`reset.asm`) has put the processor in long mode, copied
//! this image to the top of the memory below 4 GiB and relocated it. From
//! here the firmware does what a board's DXE phase does: it takes stock of
//! memory, finds its devices, puts the services a loader calls in place, and
//! then looks for something to boot.

#![no_std]
#![no_main]

extern crate alloc;

#[macro_use]
mod serial;
mod ahci;
mod nvme;
mod arch;
mod block;
mod boot;
mod bootmgr;
mod console;
mod devpath;
mod efi;
mod events;
mod fs;
mod global;
mod gop;
mod handles;
mod image;
mod keyboard;
mod mem;
mod pci;
mod runtime;
mod secure;
mod time;
mod tpm;

use beemu_uefi::guid;
use beemu_uefi::layout::*;
use beemu_uefi::memmap::{attr, kind, PAGE};
use beemu_uefi::pack::Header;
use efi::Handle;

static FIRMWARE_HANDLE: global::Global<Handle> = global::Global::new(core::ptr::null_mut());

/// The firmware's own image handle: the parent of everything it loads.
pub fn firmware_handle() -> Handle {
    *FIRMWARE_HANDLE.get()
}

#[global_allocator]
static HEAP: mem::Heap = mem::Heap;

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    serial::force(format_args!("beemu-uefi: panic: {info}\r\n"));
    arch::halt_forever()
}

/// What the stub handed over, kept for as long as boot services last.
pub struct Platform {
    pub handoff: &'static Handoff,
    pub image_base: u64,
    pub image: Header,
    pub region: u64,
}

pub static PLATFORM: global::Global<Option<Platform>> = global::Global::new(None);

pub fn platform() -> &'static Platform {
    PLATFORM.get().as_ref().expect("platform recorded at entry")
}

/// The entry point the stub calls: the machine's description, where this
/// image is, and where the firmware's region starts.
///
/// # Safety
/// Called once, by the stub, with what it says it passes.
#[no_mangle]
pub unsafe extern "efiapi" fn _start(handoff: *const Handoff, image_base: u64, region: u64) -> ! {
    let handoff = &*handoff;
    serial::init(handoff.debug & DEBUG_SERIAL != 0);
    arch::init_tables();
    arch::quiet_pics();
    time::calibrate();
    let header = Header::parse(core::slice::from_raw_parts(
        (FLASH_BASE + IMAGE_OFFSET) as *const u8,
        beemu_uefi::pack::HEADER_LEN,
    ))
    .expect("the image the stub copied has a header");
    log!(
        "image at {image_base:#x}, {} KiB; region at {region:#x}; tsc {} MHz",
        header.mem_len / 1024,
        time::tsc_hz() / 1_000_000
    );
    *PLATFORM.get() = Some(Platform {
        handoff,
        image_base,
        image: header,
        region,
    });

    build_memory_map();
    map_upper_memory();
    time::init_lapic();

    boot::init();
    let relocs = (FLASH_BASE + IMAGE_OFFSET) as usize + header.relocs_at();
    runtime::init(image_base, relocs as *const u32, header.relocs);
    image::register_firmware(FIRMWARE_HANDLE.get(), image_base, header.mem_len as u64);

    let functions = pci::enumerate();
    for f in &functions {
        log!(
            "pci {:02x}:{:02x}.{} {:04x}:{:04x} class {:06x}",
            f.bus, f.dev, f.fun, f.vendor, f.device, f.class
        );
    }
    // The flash's controller, which the variable store is written through
    // for as long as the machine runs: its window is mapped for runtime.
    if let Some(spi) = functions
        .iter()
        .find(|f| f.bus == 0 && f.dev == 0x1F && f.fun == 5 && f.class >> 8 == 0x0C80)
    {
        spi.enable();
        let bar = spi.bar(0);
        if bar != 0 {
            let _ = mem::map().set(bar, 1, kind::MMIO, attr::UC | attr::RUNTIME);
            runtime::attach_flash(bar);
        }
    }
    runtime::load_persisted();
    runtime::defaults();
    secure::enroll(handoff.debug & SECURE_BOOT != 0);
    {
        // The firmware's own code as it sits in flash: the packed image and
        // the reset stub.
        let packed = header.relocs_at() + header.relocs as usize * 4;
        let code = core::slice::from_raw_parts((FLASH_BASE + IMAGE_OFFSET) as *const u8, packed);
        tpm::init(handoff.tables, &tpm::crtm_version(handoff.smbios), code);
        let stub = core::slice::from_raw_parts((FLASH_BASE + RESET_OFFSET) as *const u8, RESET_LEN as usize);
        let mut blob = alloc::vec::Vec::new();
        blob.extend_from_slice(&(FLASH_BASE + RESET_OFFSET).to_le_bytes());
        blob.extend_from_slice(&RESET_LEN.to_le_bytes());
        tpm::measure_digest(
            0,
            beemu_uefi::tcg::EV_EFI_PLATFORM_FIRMWARE_BLOB,
            &beemu_uefi::sha256::sha256(stub),
            &blob,
        );
        tpm::measure_secure_boot_policy();
    }
    connect_consoles(&functions);
    if let Some(nvme) = functions.iter().find(|f| f.class == 0x01_08_02) {
        block::init_nvme(nvme);
    }
    if let Some(sata) = functions.iter().find(|f| f.class == 0x01_06_01) {
        block::init(sata);
    }
    install_tables();
    boot::checksum_system_table();
    log!("boot services up, {} handles", handles::all().len());
    bootmgr::run()
}

/// The display, the console drawn on it and the keyboard, on the handles
/// the system table names.
fn connect_consoles(functions: &[pci::Function]) {
    let display = functions.iter().find(|f| f.class >> 8 == 0x0300);
    let h = platform().handoff;
    let preferred = (h.display_width != 0).then_some((h.display_width, h.display_height));
    let gop = display.and_then(|f| gop::init(f, preferred));
    if let (Some(f), Some(g)) = (display, gop) {
        let mut b = devpath::Builder::new().pci_root();
        if let Some((dev, fun)) = f.parent {
            b = b.pci(dev, fun);
        }
        let path = b.pci(f.dev, f.fun).finish();
        let mut h: Handle = core::ptr::null_mut();
        handles::install(&mut h, guid::GRAPHICS_OUTPUT, g.cast());
        handles::install(&mut h, guid::DEVICE_PATH, path.cast());
    }
    console::init();
    keyboard::init();
    keyboard::install_events();

    let st = boot::SYSTEM_TABLE.get();
    // The console's own handles, as a board's console splitter has: input
    // on one, output on another, the graphics protocol there too, because
    // a loader asks the console handle for it before it looks anywhere else.
    let mut out: Handle = core::ptr::null_mut();
    handles::install(&mut out, guid::SIMPLE_TEXT_OUTPUT, console::OUT.ptr().cast());
    if let Some(g) = gop {
        handles::install(&mut out, guid::GRAPHICS_OUTPUT, g.cast());
    }
    let mut input: Handle = core::ptr::null_mut();
    handles::install(&mut input, guid::SIMPLE_TEXT_INPUT, keyboard::IN.ptr().cast());
    handles::install(&mut input, guid::SIMPLE_TEXT_INPUT_EX, keyboard::IN_EX.ptr().cast());
    st.console_in_handle = input;
    st.con_in = keyboard::IN.ptr();
    st.console_out_handle = out;
    st.con_out = console::OUT.ptr();
    st.standard_error_handle = out;
    st.std_err = console::OUT.ptr();
}

/// The ACPI and SMBIOS tables the VMM wrote, published where an operating
/// system looks for them.
fn install_tables() {
    let h = platform().handoff;
    // SAFETY: the firmware's own services, called with valid arguments.
    unsafe {
        if h.rsdp != 0 {
            boot::install_configuration_table(&guid::ACPI_20_TABLE, h.rsdp as *mut _);
            boot::install_configuration_table(&guid::ACPI_10_TABLE, h.rsdp as *mut _);
        }
        if h.smbios != 0 {
            let anchor = core::slice::from_raw_parts(h.smbios as *const u8, 5);
            let g = if anchor == b"_SM3_" {
                guid::SMBIOS3_TABLE
            } else {
                guid::SMBIOS_TABLE
            };
            boot::install_configuration_table(&g, h.smbios as *mut _);
        }
    }
}

/// Map the memory above 4 GiB, which the stub's tables stop short of. With
/// gigabyte pages where the processor has them, which every processor this
/// machine could be has.
fn map_upper_memory() {
    let p = platform();
    let above = p.handoff.ram_above_4g;
    if above == 0 {
        return;
    }
    let pdpt = (p.region + REGION_TABLES + 0x1000) as *mut u64;
    let gigs = above.div_ceil(1 << 30);
    let huge = arch::cpuid(0x8000_0001, 0).3 & 1 << 26 != 0;
    for g in 0..gigs.min(508) {
        let at = (4 + g) << 30;
        let entry = if huge {
            at | 0x83
        } else {
            let Some(pd) = mem::pages(kind::BOOT_SERVICES_DATA, 1) else {
                return;
            };
            for i in 0..512u64 {
                // SAFETY: a page just allocated for this.
                unsafe { (pd as *mut u64).add(i as usize).write((at + (i << 21)) | 0x83) };
            }
            pd | 0x3
        };
        // SAFETY: the stub's PDPT, which maps nothing past its fourth entry.
        unsafe { pdpt.add(4 + g as usize).write_volatile(entry) };
    }
    // SAFETY: the same tables, with more in them.
    unsafe { arch::write_cr3(arch::read_cr3()) };
}

/// The memory map as the machine is when the firmware starts: the ranges
/// the handoff describes, with the firmware's own region taken out of them.
fn build_memory_map() {
    let p = platform();
    let m = mem::map();
    let h = p.handoff;
    for e in &h.map[..h.map_count as usize] {
        match e.kind {
            MAP_USABLE => {
                let base = e.base.next_multiple_of(PAGE);
                let end = (e.base + e.length) & !(PAGE - 1);
                if end > base {
                    let _ = m.set(base, (end - base) / PAGE, kind::CONVENTIONAL, attr::MEMORY);
                }
            }
            other => {
                let base = e.base & !(PAGE - 1);
                let end = (e.base + e.length).next_multiple_of(PAGE);
                let (k, a) = match other {
                    MAP_ACPI_RECLAIM => (kind::ACPI_RECLAIM, attr::MEMORY),
                    MAP_ACPI_NVS => (kind::ACPI_NVS, attr::MEMORY),
                    _ => (kind::RESERVED, 0),
                };
                let _ = m.set(base, (end - base) / PAGE, k, a);
            }
        }
    }
    // Page zero is never handed out: a null pointer that is also a valid
    // allocation turns every forgotten check into silent corruption.
    let _ = m.set(0, 1, kind::BOOT_SERVICES_DATA, attr::MEMORY);
    // The stub's page tables and the stack.
    let _ = m.set(p.region, REGION_IMAGE / PAGE, kind::BOOT_SERVICES_DATA, attr::MEMORY);
    // The image: all of it stays, because the runtime services are in it.
    let code = p.image.code_len as u64;
    let total = p.image.mem_len as u64;
    let _ = m.set(p.image_base, code / PAGE, kind::RUNTIME_SERVICES_CODE, attr::MEMORY);
    let _ = m.set(
        p.image_base + code,
        (total - code) / PAGE,
        kind::RUNTIME_SERVICES_DATA,
        attr::MEMORY,
    );
    // The flash part.
    let _ = m.set(FLASH_BASE, FLASH_LEN / PAGE, kind::RESERVED, 0);
}
