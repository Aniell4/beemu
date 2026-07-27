//! Linux/x86 boot-protocol loader — our own firmware, no third-party bootloader.
//!
//! This loads a `bzImage` kernel (and optional initramfs) directly into guest
//! memory and enters the kernel via the **32-bit boot protocol** (see the Linux
//! source `Documentation/arch/x86/boot.rst`). We build the `boot_params` "zero
//! page" ourselves — E820 map, command line, framebuffer/screen info, ramdisk
//! pointers — set up flat 32-bit protected-mode segments, and jump to the
//! kernel's 32-bit entry point at `code32_start` (0x100000 for a bzImage).
//!
//! This deliberately replaces the ISOLINUX/ISO path: there is no prebuilt guest
//! bootloader in the loop. Everything the kernel sees at entry is produced by
//! this file, exactly as a real BIOS/loader would, but in Rust.

use beemu_cpu::regs::CR0_PE;
use beemu_cpu::Interpreter;
use beemu_mem::PhysBus;
use beemu_cpu::regs::{RBX, RSP, RBP, RSI, RDI};

// ---- guest physical layout we choose for the load ----

/// `boot_params` (the "zero page") — one 4 KiB page.
const ZEROPAGE_ADDR: u64 = 0x1_0000;
/// Kernel command line (ASCII, NUL-terminated).
const CMDLINE_ADDR: u64 = 0x2_0000;
/// Our tiny GDT (null + flat code + flat data).
const GDT_ADDR: u64 = 0x600;
/// Protected-mode kernel image load address (fixed for a bzImage).
const KERNEL_LOAD_ADDR: u64 = 0x10_0000;
/// Scratch stack pointer at entry; the kernel resets its own stack immediately.
const BOOT_STACK: u64 = 0x8000;

// ---- setup_header field offsets (within the boot sector / boot_params) ----

const HDR_SETUP_SECTS: usize = 0x1F1;
const HDR_BOOT_FLAG: usize = 0x1FE;
const HDR_MAGIC: usize = 0x202;
const HDR_VERSION: usize = 0x206;
const HDR_TYPE_OF_LOADER: usize = 0x210;
const HDR_LOADFLAGS: usize = 0x211;
const HDR_CODE32_START: usize = 0x214;
const HDR_RAMDISK_IMAGE: usize = 0x218;
const HDR_RAMDISK_SIZE: usize = 0x21C;
const HDR_CMD_LINE_PTR: usize = 0x228;
const HDR_END: usize = 0x270; // copy the whole setup_header up to here

// ---- boot_params (zero page) field offsets ----

const BP_E820_ENTRIES: u64 = 0x1E8;
const BP_E820_TABLE: u64 = 0x2D0;

/// LOADED_HIGH: the protected-mode kernel is loaded at 0x100000, not 0x10000.
const LOADFLAG_LOADED_HIGH: u8 = 0x01;

/// An E820 memory-map entry (base, length, type).
struct E820Entry {
    base: u64,
    size: u64,
    kind: u32,
}

const E820_RAM: u32 = 1;
const E820_RESERVED: u32 = 2;

/// Load a bzImage (+ optional initrd) and set `cpu` up to enter the kernel.
///
/// Returns the entry point (linear address) on success, or an error string if
/// the image is not a valid, new-enough bzImage.
pub fn load_bzimage(
    cpu: &mut Interpreter,
    bus: &mut PhysBus,
    kernel: &[u8],
    initrd: &[u8],
    cmdline: &str,
    ram_size: usize,
) -> Result<u64, String> {
    if kernel.len() < 0x1000 {
        return Err(format!("kernel too small ({} bytes)", kernel.len()));
    }
    // Validate the bzImage header.
    if &kernel[HDR_MAGIC..HDR_MAGIC + 4] != b"HdrS" {
        return Err("missing 'HdrS' magic — not a Linux bzImage".into());
    }
    if u16::from_le_bytes([kernel[HDR_BOOT_FLAG], kernel[HDR_BOOT_FLAG + 1]]) != 0xAA55 {
        return Err("missing 0xAA55 boot flag".into());
    }
    let version = u16::from_le_bytes([kernel[HDR_VERSION], kernel[HDR_VERSION + 1]]);
    if version < 0x0205 {
        return Err(format!(
            "boot protocol {major}.{minor:02} too old (need >= 2.05)",
            major = version >> 8,
            minor = version & 0xFF
        ));
    }

    // setup_sects == 0 is shorthand for 4 (legacy).
    let setup_sects = {
        let s = kernel[HDR_SETUP_SECTS];
        if s == 0 { 4 } else { s as usize }
    };
    // The protected-mode kernel starts after the boot sector + setup sectors.
    let pm_offset = (setup_sects + 1) * 512;
    if pm_offset >= kernel.len() {
        return Err("kernel image truncated (no protected-mode payload)".into());
    }
    let pm_kernel = &kernel[pm_offset..];

    // 1. Load the protected-mode kernel at 0x100000.
    bus.load_ram(KERNEL_LOAD_ADDR, pm_kernel);

    // 2. Build the zero page: start from all-zero, copy the setup_header in.
    let mut zp = vec![0u8; 0x1000];
    zp[HDR_SETUP_SECTS..HDR_END].copy_from_slice(&kernel[HDR_SETUP_SECTS..HDR_END]);

    // Loader-controlled header fields.
    zp[HDR_TYPE_OF_LOADER] = 0xFF; // "undefined / custom" loader
    zp[HDR_LOADFLAGS] = LOADED_HIGH_ONLY;
    write_u32(&mut zp, HDR_CODE32_START, KERNEL_LOAD_ADDR as u32);
    write_u32(&mut zp, HDR_CMD_LINE_PTR, CMDLINE_ADDR as u32);

    // 3. Optional initrd, loaded high (just under the top of RAM, page-aligned).
    if !initrd.is_empty() {
        let addr = ((ram_size as u64 - initrd.len() as u64) & !0xFFF).min(0x7FFF_0000);
        bus.load_ram(addr, initrd);
        write_u32(&mut zp, HDR_RAMDISK_IMAGE, addr as u32);
        write_u32(&mut zp, HDR_RAMDISK_SIZE, initrd.len() as u32);
    }

    // 4. Screen info — advertise VGA colour text 80x25 so `vgacon` works; the
    //    serial console (console=ttyS0) is the primary channel regardless.
    zp[0x06] = 0x03; // orig_video_mode = 3
    zp[0x07] = 80; // orig_video_cols
    zp[0x0E] = 25; // orig_video_lines
    zp[0x0F] = 0x22; // orig_video_isVGA = VIDEO_TYPE_VGAC
    write_u16(&mut zp, 0x10, 16); // orig_video_points

    // 5. E820 memory map.
    let map = build_e820(ram_size);
    zp[BP_E820_ENTRIES as usize] = map.len() as u8;
    for (i, e) in map.iter().enumerate() {
        let off = BP_E820_TABLE as usize + i * 20;
        write_u64(&mut zp, off, e.base);
        write_u64(&mut zp, off + 8, e.size);
        write_u32(&mut zp, off + 16, e.kind);
    }

    // Commit the zero page and command line to guest RAM.
    bus.load_ram(ZEROPAGE_ADDR, &zp);
    let mut cmd = cmdline.as_bytes().to_vec();
    cmd.push(0);
    bus.load_ram(CMDLINE_ADDR, &cmd);

    // 6. A flat GDT: null, 0x08 = 4 GiB 32-bit code, 0x10 = 4 GiB 32-bit data.
    let gdt = build_flat_gdt();
    bus.load_ram(GDT_ADDR, &gdt);

    // 7. Enter the kernel via the 32-bit boot protocol.
    enter_protected_flat(cpu, KERNEL_LOAD_ADDR, ZEROPAGE_ADDR);

    Ok(KERNEL_LOAD_ADDR)
}

/// LOADED_HIGH set, everything else clear (verbose, don't keep segments, no heap).
const LOADED_HIGH_ONLY: u8 = LOADFLAG_LOADED_HIGH;

/// Construct a plausible E820 map for `ram_size` bytes of RAM.
fn build_e820(ram_size: usize) -> Vec<E820Entry> {
    let ram_size = ram_size as u64;
    let mut v = vec![
        // Low conventional memory (leave the last KiB for the EBDA).
        E820Entry { base: 0x0000_0000, size: 0x0009_FC00, kind: E820_RAM },
        E820Entry { base: 0x0009_FC00, size: 0x0000_0400, kind: E820_RESERVED },
        // Legacy VGA / option-ROM / BIOS window.
        E820Entry { base: 0x000A_0000, size: 0x0006_0000, kind: E820_RESERVED },
    ];
    // Extended memory above 1 MiB.
    if ram_size > 0x10_0000 {
        v.push(E820Entry {
            base: 0x0010_0000,
            size: ram_size - 0x0010_0000,
            kind: E820_RAM,
        });
    }
    // Platform MMIO windows below 4 GiB, reserved so the guest never treats
    // them as RAM (coherent with the devices we actually expose).
    v.push(E820Entry { base: 0xFEC0_0000, size: 0x0001_0000, kind: E820_RESERVED }); // IOAPIC
    v.push(E820Entry { base: 0xFED0_0000, size: 0x0001_0000, kind: E820_RESERVED }); // HPET
    v.push(E820Entry { base: 0xFEE0_0000, size: 0x0010_0000, kind: E820_RESERVED }); // LAPIC
    v
}

/// Build a 3-entry GDT: null, flat 32-bit code (0x08), flat 32-bit data (0x10).
fn build_flat_gdt() -> [u8; 24] {
    let mut g = [0u8; 24];
    // 0x08: code — base 0, limit 0xFFFFF, G=1 D=1, access 0x9A (present, code, R).
    g[8..16].copy_from_slice(&descriptor(0, 0xFFFFF, 0x9A, 0xC));
    // 0x10: data — base 0, limit 0xFFFFF, G=1 D=1, access 0x92 (present, data, W).
    g[16..24].copy_from_slice(&descriptor(0, 0xFFFFF, 0x92, 0xC));
    g
}

/// Encode a legacy 8-byte GDT descriptor.
fn descriptor(base: u32, limit: u32, access: u8, flags: u8) -> [u8; 8] {
    [
        (limit & 0xFF) as u8,
        ((limit >> 8) & 0xFF) as u8,
        (base & 0xFF) as u8,
        ((base >> 8) & 0xFF) as u8,
        ((base >> 16) & 0xFF) as u8,
        access,
        (((limit >> 16) & 0x0F) as u8) | ((flags & 0x0F) << 4),
        ((base >> 24) & 0xFF) as u8,
    ]
}

/// Put the CPU in flat 32-bit protected mode (paging off) and set the entry
/// state the Linux 32-bit boot protocol requires: ESI = boot_params, EFLAGS
/// with IF clear, EIP = entry.
fn enter_protected_flat(cpu: &mut Interpreter, entry: u64, boot_params: u64) {
    use beemu_cpu::regs::SegCache;

    let r = &mut cpu.regs;
    r.cr0 = CR0_PE;
    r.cr2 = 0;
    r.cr3 = 0;
    r.cr4 = 0;
    r.efer = 0;

    let code = SegCache { base: 0, raw_limit: 0xFFFFF, access: 0x9A, flags: 0xC, valid: true, selector: 0x08 };
    let data = SegCache { base: 0, raw_limit: 0xFFFFF, access: 0x92, flags: 0xC, valid: true, selector: 0x10 };

    r.seg.cs = 0x08;
    r.seg.ds = 0x10;
    r.seg.es = 0x10;
    r.seg.ss = 0x10;
    r.seg.fs = 0x10;
    r.seg.gs = 0x10;
    r.seg_cache.cs = code;
    r.seg_cache.ds = data;
    r.seg_cache.es = data;
    r.seg_cache.ss = data;
    r.seg_cache.fs = data;
    r.seg_cache.gs = data;

    r.gdtr_base = GDT_ADDR;
    r.gdtr_limit = 0x17;
    r.idtr_base = 0;
    r.idtr_limit = 0;

    r.rip = entry;
    r.gpr[RSI] = boot_params;
    r.gpr[RBP] = 0;
    r.gpr[RDI] = 0;
    r.gpr[RBX] = 0;
    r.gpr[RSP] = BOOT_STACK;
    r.rflags = 0x0002; // reserved bit set, IF clear
    r.a20_enabled = true;

    cpu.tlb.flush();
}

// ---- little-endian scratch-buffer writers ----

fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
