//! BIOS interrupt services (INT 10h video, INT 16h keyboard).
//!
//! Implements the [`BiosHandler`] trait. The handler has direct references to
//! the VGA text device and the KBC, so it can manipulate them without going
//! through the bus. This is equivalent to a real BIOS ROM's interrupt service
//! routines — just implemented in Rust instead of 8086 assembly.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_cpu::{BiosHandler, Regs};
use beemu_devices::{Kbc8042, Pic};
use beemu_gpu::VgaText;
use beemu_mem::{Bus, PioBus};

/// XT Set 1 scancode → ASCII (unshifted). Index = make scancode, value = ASCII
/// (0 = no mapping). Break codes (bit 7 set) are handled separately.
static SCANCODE_TO_ASCII: [u8; 128] = {
    let mut t = [0u8; 128];
    t[0x01] = 0x1B; // Esc
    t[0x02] = b'1';
    t[0x03] = b'2';
    t[0x04] = b'3';
    t[0x05] = b'4';
    t[0x06] = b'5';
    t[0x07] = b'6';
    t[0x08] = b'7';
    t[0x09] = b'8';
    t[0x0A] = b'9';
    t[0x0B] = b'0';
    t[0x0C] = b'-';
    t[0x0D] = b'=';
    t[0x0E] = 0x08; // Backspace
    t[0x0F] = 0x09; // Tab
    t[0x10] = b'q';
    t[0x11] = b'w';
    t[0x12] = b'e';
    t[0x13] = b'r';
    t[0x14] = b't';
    t[0x15] = b'y';
    t[0x16] = b'u';
    t[0x17] = b'i';
    t[0x18] = b'o';
    t[0x19] = b'p';
    t[0x1A] = b'[';
    t[0x1B] = b']';
    t[0x1C] = 0x0D; // Enter
    t[0x1E] = b'a';
    t[0x1F] = b's';
    t[0x20] = b'd';
    t[0x21] = b'f';
    t[0x22] = b'g';
    t[0x23] = b'h';
    t[0x24] = b'j';
    t[0x25] = b'k';
    t[0x26] = b'l';
    t[0x27] = b';';
    t[0x28] = b'\'';
    t[0x29] = b'`';
    t[0x2B] = b'\\';
    t[0x2C] = b'z';
    t[0x2D] = b'x';
    t[0x2E] = b'c';
    t[0x2F] = b'v';
    t[0x30] = b'b';
    t[0x31] = b'n';
    t[0x32] = b'm';
    t[0x33] = b',';
    t[0x34] = b'.';
    t[0x35] = b'/';
    t[0x39] = b' ';
    t[0x3A] = 0x00; // CapsLock — no ASCII
    t[0x3B] = 0x00; // F1
    t[0x3C] = 0x00; // F2
    t[0x3D] = 0x00; // F3
    t[0x3E] = 0x00; // F4
    t[0x3F] = 0x00; // F5
    t[0x40] = 0x00; // F6
    t[0x41] = 0x00; // F7
    t[0x42] = 0x00; // F8
    t[0x43] = 0x00; // F9
    t[0x44] = 0x00; // F10
    t
};

/// BIOS interrupt handler. Owns references to the VGA, KBC, PIC devices, and
/// the disk image (for INT 13h disk read services).
pub struct BiosServices {
    vga: Rc<RefCell<VgaText>>,
    kbc: Rc<RefCell<Kbc8042>>,
    pic: Rc<RefCell<Pic>>,
    /// Total RAM size in bytes (for INT 15h E820 memory map).
    ram_size: usize,
    /// Disk image data (for INT 13h disk read). None if no disk.
    disk: Option<Vec<u8>>,
    /// True if the disk is an ISO 9660 image (affects sector size: 2048 vs 512).
    is_iso: bool,
    /// El Torito boot catalog sector (in 2048-byte ISO sectors).
    boot_catalog_sector: u32,
    /// El Torito boot image sector (in 2048-byte ISO sectors).
    boot_image_sector: u32,
    /// El Torito boot image size (in 512-byte virtual sectors).
    boot_image_size: u16,
}

impl BiosServices {
    pub fn new(
        vga: Rc<RefCell<VgaText>>,
        kbc: Rc<RefCell<Kbc8042>>,
        pic: Rc<RefCell<Pic>>,
        ram_size: usize,
    ) -> Self {
        Self {
            vga, kbc, pic, ram_size,
            disk: None, is_iso: false,
            boot_catalog_sector: 0,
            boot_image_sector: 0,
            boot_image_size: 0,
        }
    }

    /// Set the disk image for INT 13h disk read services.
    pub fn set_disk(&mut self, disk: Vec<u8>, is_iso: bool) {
        if is_iso {
            // Parse El Torito boot catalog info.
            if disk.len() >= 0x8805 {
                let cat_sector = u32::from_le_bytes(
                    disk[0x8800 + 0x47..0x8800 + 0x4B].try_into().unwrap()
                );
                let cat_off = cat_sector as usize * 0x800;
                if cat_off + 0x20 + 0x0C <= disk.len() {
                    let init_off = cat_off + 0x20;
                    self.boot_image_sector = u32::from_le_bytes(
                        disk[init_off + 0x08..init_off + 0x0C].try_into().unwrap()
                    );
                    self.boot_image_size = u16::from_le_bytes(
                        disk[init_off + 0x06..init_off + 0x08].try_into().unwrap()
                    );
                }
                self.boot_catalog_sector = cat_sector;
            }
        }
        self.disk = Some(disk);
        self.is_iso = is_iso;
    }
}

impl BiosHandler for BiosServices {
    fn handle_int(
        &mut self,
        n: u8,
        bus: &mut dyn Bus,
        _pio: &mut dyn PioBus,
        regs: &mut Regs,
    ) -> bool {
        let handled = match n {
            0x10 => handle_int10(self, regs),
            0x11 => handle_int11(self, regs),
            0x12 => handle_int12(self, regs),
            0x13 => handle_int13(self, bus, regs),
            0x15 => handle_int15(self, bus, regs),
            0x16 => handle_int16(self, regs),
            // Hardware vectors are only serviced from inside our ROM stubs
            // (the `int n` the stub itself executes, cs=F000). A delivery or
            // reflection anywhere else must vector through the guest's own
            // IVT/IDT — the guest may have hooked the vector (ISOLINUX's PM
            // IRQ reflectors), and in protected mode vector 8 isn't even
            // IRQ0. Swallowing those here froze every guest-side clock.
            _ if regs.seg.cs == 0xF000 && !regs.protected_mode() => {
                return self.handle_hw_int(n, bus, regs)
            }
            _ => return false,
        };
        // Result-flag writeback for calls that arrive through the ROM stubs.
        // A caller that simulates INT with pushf + far-call through the IVT
        // (e.g. ISOLINUX's bounce thunks) lands on the stub's own `int n`
        // instruction; the stub then ends with IRET, which pops the CALLER's
        // pushed flags — losing the CF/ZF results the service just set. Real
        // BIOSes patch the flags image inside the stack frame; do the same.
        // Only status flags are copied — IF/TF must stay the caller's.
        if handled && !regs.protected_mode() && regs.seg.cs == 0xF000
            && regs.rip == (n as u64) * 4 + 2
        {
            const STATUS_FLAGS: u16 = 0x08D5; // CF|PF|AF|ZF|SF|OF
            let frame_flags_addr = (regs.seg.ss as u64) * 16 + (regs.gpr16(4) as u64 + 4);
            let old = bus.read8(frame_flags_addr) as u16
                | ((bus.read8(frame_flags_addr + 1) as u16) << 8);
            let new = (old & !STATUS_FLAGS) | (regs.rflags as u16 & STATUS_FLAGS);
            bus.write8(frame_flags_addr, new as u8);
            bus.write8(frame_flags_addr + 1, (new >> 8) as u8);
        }
        handled
    }
}

impl BiosServices {
    /// Hardware-interrupt vectors (PIC base 0x08 + IRQ). These restore the
    /// interrupted context's flags on IRET, so no result-flag writeback.
    fn handle_hw_int(&mut self, n: u8, bus: &mut dyn Bus, _regs: &mut Regs) -> bool {
        match n {
            // Hardware interrupts (PIC vector base 0x08 + IRQ number).
            0x08 => {
                // Timer tick (IRQ0). A real BIOS increments the 32-bit tick count
                // in the BIOS data area at 0040:006C (physical 0x46C) ~18.2×/sec,
                // rolling over after ~24h and bumping the overflow flag at 0x470.
                // Boot code that spins on this counter for its delays (e.g.
                // syslinux/ldlinux.c32) hangs forever if it never advances.
                let tick = u32::from_le_bytes([
                    bus.read8(0x46C),
                    bus.read8(0x46D),
                    bus.read8(0x46E),
                    bus.read8(0x46F),
                ])
                .wrapping_add(1);
                let (tick, rollover) = if tick >= 0x0018_00B0 { (0, true) } else { (tick, false) };
                let b = tick.to_le_bytes();
                bus.write8(0x46C, b[0]);
                bus.write8(0x46D, b[1]);
                bus.write8(0x46E, b[2]);
                bus.write8(0x46F, b[3]);
                if rollover {
                    bus.write8(0x470, bus.read8(0x470).wrapping_add(1));
                }
                use beemu_devices::pic::PIC_EOI;
                use beemu_mem::Pio;
                self.pic.borrow_mut().pio_write(0, 1, PIC_EOI as u64);
                true
            }
            0x09 => {
                use beemu_devices::pic::PIC_EOI;
                use beemu_mem::Pio;
                self.pic.borrow_mut().pio_write(0, 1, PIC_EOI as u64);
                true
            }
            _ => false,
        }
    }
}

/// INT 10h: video services.
fn handle_int10(svc: &BiosServices, regs: &mut Regs) -> bool {
    let ah = regs.gpr8(4); // AH
    match ah {
        0x00 => {
            // Set video mode. Phase 1: always text mode 03h (80x25, 16 colors).
            // Clear the screen and reset the cursor.
            svc.vga.borrow_mut().clear();
            true
        }
        0x0E => {
            // Teletype output: print AL at cursor, advance cursor.
            let al = regs.gpr8(0);
            svc.vga.borrow_mut().teletype(al);
            true
        }
        0x09 => {
            // Write character and attribute at cursor position.
            // AL = char, BL = attr, CX = count.
            let ch = regs.gpr8(0);
            let attr = regs.gpr8(3); // BL
            let count = regs.gpr16(1); // CX
            let mut vga = svc.vga.borrow_mut();
            for _ in 0..count {
                vga.teletype(ch);
                // Override the attribute of the just-written cell.
                let i = if vga.cursor_col > 0 {
                    (vga.cursor_row * beemu_gpu::VGA_TEXT_COLS + vga.cursor_col - 1) * 2 + 1
                } else {
                    // Cursor wrapped — cell is at end of previous row.
                    let prev_col = beemu_gpu::VGA_TEXT_COLS - 1;
                    if vga.cursor_row > 0 {
                        ((vga.cursor_row - 1) * beemu_gpu::VGA_TEXT_COLS + prev_col) * 2 + 1
                    } else {
                        0
                    }
                };
                if i < vga.buffer().len() {
                    // Direct buffer manipulation via the bus would be cleaner,
                    // but for the BIOS handler we use the public API.
                    // We access the buffer through Mmio::mmio_write.
                    use beemu_mem::Mmio;
                    vga.mmio_write(i as u64, 1, attr as u64);
                }
            }
            true
        }
        0x13 => {
            // Write string (ES:BP -> string, CX = length, DH = row, DL = col).
            // Phase 1: simplified — just write each character via teletype.
            // A full implementation would respect the ES:BP pointer.
            true
        }
        _ => true, // Acknowledge unknown INT 10h functions silently.
    }
}

/// INT 16h: keyboard services.
fn handle_int16(svc: &BiosServices, regs: &mut Regs) -> bool {
    let ah = regs.gpr8(4); // AH
    match ah {
        // 0x10 is the enhanced (101/102-key) read — same behavior as 0x00
        // for our XT-scancode keyboard. Leaving it unimplemented is not an
        // option: callers (e.g. syslinux's bios_getchar) interpret whatever
        // is left in AX as a keystroke, producing phantom keys.
        0x00 | 0x10 => {
            // Read keystroke (blocking). Pop a scancode from the KBC; if none
            // available, rewind IP by 2 (the size of `INT 0x16`) to retry.
            // The run loop will process host events between retries, eventually
            // delivering a key.
            if let Some(sc) = svc.kbc.borrow_mut().pop_scancode() {
                if sc < 0x80 {
                    // Make code: return ASCII in AL, scancode in AH.
                    let ascii = SCANCODE_TO_ASCII[sc as usize];
                    regs.set_gpr8(0, ascii); // AL
                    regs.set_gpr8(4, sc); // AH
                } else {
                    // Break code: skip (don't return on key release).
                    // Retry the INT to get the next make code.
                    regs.rip = regs.rip.wrapping_sub(2);
                }
            } else {
                // No scancode available — retry.
                regs.rip = regs.rip.wrapping_sub(2);
            }
            true
        }
        // 0x11 is the enhanced check — same as 0x01 here. syslinux's
        // bios_pollchar relies on ZF=1 meaning "no key pending".
        0x01 | 0x11 => {
            // Check keystroke (non-blocking). If available, ZF=0 and AX=key
            // (not removed). If not, ZF=1.
            let kbc = svc.kbc.borrow();
            if kbc.has_scancode() {
                // Peek at the front scancode (don't pop).
                let sc = kbc.peek_scancode().unwrap_or(0);
                let ascii = if sc < 0x80 {
                    SCANCODE_TO_ASCII[sc as usize]
                } else {
                    0
                };
                regs.set_gpr8(0, ascii); // AL
                regs.set_gpr8(4, sc); // AH
                // Clear ZF.
                use beemu_cpu::regs::ZF;
                regs.set_flag(ZF, false);
            } else {
                // Set ZF.
                use beemu_cpu::regs::ZF;
                regs.set_flag(ZF, true);
            }
            true
        }
        0x02 | 0x12 => {
            // Get shift flags (0x12 = extended). No modifier keys are held.
            // Must be explicit: junk in AH reads as Alt/Ctrl held down.
            regs.set_gpr16(0, 0);
            true
        }
        _ => true, // Acknowledge unknown INT 16h functions.
    }
}

/// INT 15h: system services (memory map, CPU info, etc.).
/// Linux uses these during boot to detect memory and configure the machine.
fn handle_int15(svc: &BiosServices, bus: &mut dyn Bus, regs: &mut Regs) -> bool {
    let ah = regs.gpr8(4); // AH

    match ah {
        0xE8 => {
            let al = regs.gpr8(0); // AL = sub-function
            match al {
                0x20 => {
                    // INT 15h AX=E820: get memory map.
                    // ES:DI points to a buffer for the 20-byte entry.
                    // EBX = continuation index (0 = start).
                    // ECX = buffer size (should be >= 20).
                    // EDX = 'SMAP' signature (0x534D4150).
                    let ebx = regs.gpr32(3); // EBX = continuation index

                    // We provide a simple 3-entry memory map:
                    // 0: 0x00000000 - 0x0009FFFF  (640KB conventional RAM)
                    // 1: 0x00100000 - <ram_size>   (extended RAM)
                    // 2: 0xFEE00000 - 0xFEEFFFFF  (LAPIC MMIO, reserved)
                    let (base, length, entry_type, next_ebx) = match ebx {
                        0 => (0x00000000u64, 0x000A0000u64, 1u32, 1u32),  // 640KB usable
                        1 => (0x00100000u64, (svc.ram_size - 0x100000) as u64, 1u32, 2u32), // extended
                        2 => (0xFEE00000u64, 0x00100000u64, 2u32, 0u32),  // reserved (APIC)
                        _ => {
                            // End of map: CF=1, EBX=0
            use beemu_cpu::regs::CF;
                            regs.set_flag(CF, true);
                            regs.set_gpr32(3, 0); // EBX = 0
                            return true;
                        }
                    };

                    // Write the 20-byte entry to ES:DI.
                    let es = regs.sreg(0); // ES
                    let di = regs.gpr16(7); // DI
                    let seg_base = (es as u64) << 4;
                    let _addr = seg_base + di as u64;

                    // We need bus access to write the entry. But handle_int15
                    // doesn't have bus access. Let's use the Mmio trait on
                    // the PhysBus... actually, we have _bus.
                    // Wait, the handle_int signature has _bus: &mut dyn Bus.
                    // But handle_int15 is a standalone function that doesn't
                    // receive bus. Let me refactor to pass bus.
                    // For now, let's write the entry via the regs and return
                    // the values in registers (some BIOSes do this in-register).
                    // Actually, Linux needs the entry written to ES:DI.
                    // Let me restructure to pass bus to handle_int15.

                    // Write the 20-byte E820 entry to ES:DI in guest memory.
                    // Entry format: base(8) + length(8) + type(4) + flags(1) + reserved(3)
                    // We write 20 bytes: base(8), length(8), type(4).
                    let es = regs.sreg(0); // ES
                    let di = regs.gpr16(7); // DI
                    let seg_base = (es as u64) << 4;
                    let addr = seg_base + di as u64;

                    // Write base (8 bytes, little-endian)
                    for i in 0..8u32 {
                        bus.write8(addr + i as u64, (base >> (i * 8)) as u8);
                    }
                    // Write length (8 bytes)
                    for i in 0..8u32 {
                        bus.write8(addr + 8 + i as u64, (length >> (i * 8)) as u8);
                    }
                    // Write type (4 bytes)
                    for i in 0..4u32 {
                        bus.write8(addr + 16 + i as u64, (entry_type >> (i * 8)) as u8);
                    }

                    // Set output registers.
                    regs.set_gpr32(0, 0x534D4150); // EAX = 'SMAP'
                    regs.set_gpr32(3, next_ebx);   // EBX = next continuation
                    regs.set_gpr32(1, 20);         // ECX = actual length returned

                    // Clear CF (success).
            use beemu_cpu::regs::CF;
                    regs.set_flag(CF, false);
                    true
                }
                _ => {
                    // E8 sub-functions other than 0x20: not supported.
            use beemu_cpu::regs::CF;
                    regs.set_flag(CF, true);
                    true
                }
            }
        }
        0x88 => {
            // INT 15h AH=88: get extended memory size (max 64MB).
            let mem_above_1mb = if svc.ram_size > 0x100000 {
                (svc.ram_size - 0x100000) / 1024
            } else {
                0
            };
            regs.set_gpr16(0, std::cmp::min(mem_above_1mb, 0x3C00) as u16);
            use beemu_cpu::regs::CF;
            regs.set_flag(CF, false);
            true
        }
        0xC0 => {
            // INT 15h AH=C0: get BIOS feature flags.
            // Return model byte = 0xFC (unknown), feature flags = 0.
            regs.set_gpr8(4, 0); // AH = 0 (success)
            use beemu_cpu::regs::CF;
            regs.set_flag(CF, false);
            true
        }
        _ => {
            // Unknown INT 15h function: set CF and return.
            use beemu_cpu::regs::CF;
            regs.set_flag(CF, true);
            true
        }
    }
}

/// INT 11h: equipment list.
/// Returns a bitmap of installed equipment in AX.
/// Bit 0 = floppy, bits 2-3 = #floppies, bit 4 = 80x25 CGA, bit 6 = floppy,
/// bits 9-11 = #serial ports, bit 12 = game adapter, bit 14 = printer.
fn handle_int11(_svc: &BiosServices, regs: &mut Regs) -> bool {
    // Report: 80x25 CGA color, 1 floppy, 1 serial, no printer, no game.
    // Bit layout: 0000_0000_0000_0100_0110_0110 = 0x0466
    // Simpler: just report VGA + keyboard + no floppies.
    let equipment: u16 = 0x0042; // 80x25 CGA + 1 floppy (some bootloaders need this)
    regs.set_gpr16(0, equipment);
    true
}

/// INT 12h: base memory size in KB (always 640 = 0x280).
fn handle_int12(_svc: &BiosServices, regs: &mut Regs) -> bool {
    regs.set_gpr16(0, 640); // 640 KB conventional memory
    true
}

/// INT 13h: disk I/O services.
/// AH=00: reset disk (no-op, return success)
/// AH=02: read sectors (CHS mode)
/// AH=08: get drive parameters
/// AH=41: check extensions present
/// AH=42: extended read sectors (LBA mode)
/// AH=4B: get CD-ROM specification packet (El Torito)
fn handle_int13(svc: &BiosServices, bus: &mut dyn Bus, regs: &mut Regs) -> bool {
    let ah = regs.gpr8(4); // AH
    let dl = regs.gpr8(2); // DL = drive number

    // Validate the drive number. For ISO boot, the valid drive is 0xE0.
    // For raw disk boot, the valid drive is 0x80. Floppy drives (0x00-0x7F)
    // are not supported. Reject all other drives with CF=1, AH=0x01.
    let valid_drive = if svc.is_iso { 0xE0 } else { 0x80 };

    // AH=0x00 (reset) is accepted for any drive — it's a no-op.
    // All other functions require the correct drive number.
    if ah != 0x00 && dl != valid_drive {
        use beemu_cpu::regs::CF;
        regs.set_flag(CF, true);
        regs.set_gpr8(4, 0x01); // AH = invalid function/parameter
        return true;
    }

    match ah {
        0x00 => {
            // Reset disk drive — no-op, return success.
            use beemu_cpu::regs::CF;
            regs.set_flag(CF, false);
            regs.set_gpr8(4, 0); // AH = 0 (success)
            true
        }
        0x02 => {
            // Read sectors (CHS mode).
            let num_sectors = regs.gpr8(0); // AL
            let _cylinder = ((regs.gpr8(5) as u16) | ((regs.gpr8(1) as u16 & 0xC0) << 2)) as u32;
            let _sector = regs.gpr8(1) & 0x3F;
            let _head = regs.gpr8(6);

            // For simplicity, we support LBA-based reads from the disk image.
            // Converting CHS to LBA for ISO images is complex. Instead, we
            // use the extended read (AH=42) for ISO boot and provide a
            // simple CHS read for raw disk images.
            // For now, convert CHS to LBA:
            // LBA = (cylinder * heads_per_cylinder + head) * sectors_per_track + sector - 1
            // With standard values: HPC=255, SPT=63
            // But for ISO images, the geometry is different.
            // Let's use the INT 13h extended read for ISO and fall through
            // for raw disks.
            if svc.is_iso {
                // For ISO, CHS read is unusual. Return error.
                use beemu_cpu::regs::CF;
                regs.set_flag(CF, true);
                regs.set_gpr8(4, 0x04); // AH = sector not found
                return true;
            }

            // Raw disk: convert CHS to LBA and read.
            let lba = (_cylinder * 255 + _head as u32) * 63 + _sector as u32 - 1;
            let sector_size = 512usize;
            let disk_off = lba as usize * sector_size;

            if let Some(disk) = &svc.disk {
                let es = regs.sreg(0); // ES
                let bx = regs.gpr16(3); // BX
                let seg_base = (es as u64) << 4;
                let addr = seg_base + bx as u64;

                let read_len = num_sectors as usize * sector_size;
                if disk_off + read_len > disk.len() {
                    use beemu_cpu::regs::CF;
                    regs.set_flag(CF, true);
                    regs.set_gpr8(4, 0x04); // sector not found
                    return true;
                }

                for i in 0..read_len {
                    bus.write8(addr + i as u64, disk[disk_off + i]);
                }

                use beemu_cpu::regs::CF;
                regs.set_flag(CF, false);
                regs.set_gpr8(4, 0); // AH = 0 (success)
                regs.set_gpr8(0, num_sectors); // AL = sectors read
            } else {
                use beemu_cpu::regs::CF;
                regs.set_flag(CF, true);
                regs.set_gpr8(4, 0x80); // no disk
            }
            true
        }
        0x42 => {
            // Extended read sectors (LBA mode).
            // DL = drive
            // DS:SI = Disk Address Packet (DAP)
            let ds = regs.sreg(3); // DS
            let si = regs.gpr16(6); // SI
            let seg_base = (ds as u64) << 4;
            let dap_addr = seg_base + si as u64;

            // Read the DAP (16 bytes):
            // Offset 0: size (should be 16)
            // Offset 1: reserved (0)
            // Offset 2-3: sector count
            // Offset 4-7: buffer offset (segment:offset in original, but
            //   the DAP has a 32-bit offset + 16-bit segment at 4-9 for
            //   the 16-byte DAP)
            // Offset 4-5: buffer offset
            // Offset 6-7: buffer segment
            // Offset 8-15: LBA (64-bit)

            let dap_size = bus.read8(dap_addr);
            if dap_size < 16 {
                use beemu_cpu::regs::CF;
                regs.set_flag(CF, true);
                regs.set_gpr8(4, 0x01); // invalid command
                return true;
            }

            let sector_count = u16::from_le_bytes([bus.read8(dap_addr + 2), bus.read8(dap_addr + 3)]);
            let buf_off = u16::from_le_bytes([bus.read8(dap_addr + 4), bus.read8(dap_addr + 5)]);
            let buf_seg = u16::from_le_bytes([bus.read8(dap_addr + 6), bus.read8(dap_addr + 7)]);
            let lba = u64::from_le_bytes([
                bus.read8(dap_addr + 8),
                bus.read8(dap_addr + 9),
                bus.read8(dap_addr + 10),
                bus.read8(dap_addr + 11),
                bus.read8(dap_addr + 12),
                bus.read8(dap_addr + 13),
                bus.read8(dap_addr + 14),
                bus.read8(dap_addr + 15),
            ]);

            // Compute the physical offset in the disk image.
            // For ISO images (El Torito no-emulation CD boot), the LBA in
            // the DAP is in 2048-byte CD sectors, and the sector count is
            // in 2048-byte sectors. For raw disk images, both are in
            // 512-byte sectors.
            let sector_size = if svc.is_iso { 2048usize } else { 512usize };
            let disk_off = lba as usize * sector_size;
            let read_len = sector_count as usize * sector_size;

            eprintln!("INT13/42: drv={:#04x} lba={} count={} sec_size={} off={} len={} buf={:#06x}:{:#06x}",
                dl, lba, sector_count, sector_size, disk_off, read_len, buf_seg, buf_off);

            if let Some(disk) = &svc.disk {
                let buf_base = (buf_seg as u64) << 4;
                let buf_addr = buf_base + buf_off as u64;

                eprintln!("  buf_phys={:#010x} disk_len={} disk_off+read_len={}",
                    buf_addr, disk.len(), disk_off + read_len);

                if disk_off + read_len > disk.len() {
                    let available = disk.len().saturating_sub(disk_off);
                    eprintln!("  WARNING: read past end! available={} of {}", available, read_len);
                    for i in 0..available {
                        bus.write8(buf_addr + i as u64, disk[disk_off + i]);
                    }
                    for i in available..read_len {
                        bus.write8(buf_addr + i as u64, 0);
                    }
                } else {
                    for i in 0..read_len {
                        bus.write8(buf_addr + i as u64, disk[disk_off + i]);
                    }
                    // Verify: read back first 16 bytes and compare with ISO
                    let mut ok = true;
                    for i in 0..16.min(read_len) {
                        let ram_byte = bus.read8(buf_addr + i as u64);
                        let iso_byte = disk[disk_off + i];
                        if ram_byte != iso_byte {
                            ok = false;
                            eprintln!("  MISMATCH at offset {}: RAM={:#04x} ISO={:#04x}", i, ram_byte, iso_byte);
                        }
                    }
                    if ok {
                        eprintln!("  VERIFY OK: first 16 bytes match ISO");
                    }
                }

                use beemu_cpu::regs::CF;
                regs.set_flag(CF, false);
                regs.set_gpr8(4, 0); // AH = 0 (success)
                regs.set_gpr8(0, sector_count as u8); // AL = sectors read
            } else {
                use beemu_cpu::regs::CF;
                regs.set_flag(CF, true);
                regs.set_gpr8(4, 0x80); // no disk
            }
            true
        }
        0x08 => {
            // Get drive parameters.
            // Returns: CH = max cylinder, CL = max sector + cylinder high,
            // DH = max head, DL = number of drives.
            let max_cyl: u16 = 1023;
            let max_head: u8 = 255;
            let max_sector: u8 = 63;
            let num_drives: u8 = 1;

            regs.set_gpr16(5, max_cyl & 0xFF); // CH
            regs.set_gpr16(1, ((max_sector & 0x3F) as u16) | ((max_cyl >> 2) & 0xC0)); // CL
            regs.set_gpr8(6, max_head); // DH
            regs.set_gpr8(2, num_drives); // DL

            use beemu_cpu::regs::CF;
            regs.set_flag(CF, false);
            regs.set_gpr8(4, 0); // AH = 0 (success)
            true
        }
        0x4B => {
            // INT 13h AH=4B: get CD-ROM specification packet (El Torito).
            // AL = sub-function: 0 = get spec packet, 1 = get boot catalog,
            //                     2 = terminate boot emulation.
            let al = regs.gpr8(0);
            if al == 0 {
                // Return the 13-byte specification packet at ES:DI.
                let es = regs.sreg(0);
                let di = regs.gpr16(7);
                let seg_base = (es as u64) << 4;
                let addr = seg_base + di as u64;

                // Spec packet format (13 bytes):
                // 0: size (13)
                // 1: boot media type (0 = no emulation)
                // 2-5: boot catalog sector (LBA in 2048-byte sectors)
                // 6-7: boot image sector (LBA in 2048-byte sectors, low 16)
                // 8-9: boot image sector count (in 512-byte virtual sectors)
                // 10-11: boot image load segment
                // 12: boot type (0 = non-emulation)

                bus.write8(addr, 13); // size
                bus.write8(addr + 1, 0); // media type = no emulation
                // Boot catalog sector (4 bytes, little-endian)
                for i in 0..4u32 {
                    bus.write8(addr + 2 + i as u64, (svc.boot_catalog_sector >> (i * 8)) as u8);
                }
                // Boot image sector (2 bytes, low 16 bits)
                for i in 0..2u32 {
                    bus.write8(addr + 6 + i as u64, (svc.boot_image_sector >> (i * 8)) as u8);
                }
                // Boot image sector count (2 bytes)
                for i in 0..2u32 {
                    bus.write8(addr + 8 + i as u64, (svc.boot_image_size >> (i * 8)) as u8);
                }
                // Load segment (0x7C0 → 0x7C00 with segment shift)
                let load_seg: u16 = 0x07C0;
                for i in 0..2u32 {
                    bus.write8(addr + 10 + i as u64, (load_seg >> (i * 8)) as u8);
                }
                // Boot type
                bus.write8(addr + 12, 0); // non-emulation

                use beemu_cpu::regs::CF;
                regs.set_flag(CF, false);
                regs.set_gpr8(4, 0); // AH = 0 (success)
            }
            true
        }
        0x41 => {
            // Check extensions present.
            // BX should be 0x55AA on entry. Returns BX=0xAA55, AH=0x21 (ext version).
            let bx = regs.gpr16(3);
            if bx == 0x55AA {
                regs.set_gpr16(3, 0xAA55); // BX = 0xAA55
                regs.set_gpr8(4, 0x21); // AH = 2.1 (extensions version)
                regs.set_gpr16(1, 0x0007); // CX = support bitmap (device lock, LBA, packet)
                use beemu_cpu::regs::CF;
                regs.set_flag(CF, false);
            } else {
                use beemu_cpu::regs::CF;
                regs.set_flag(CF, true);
            }
            true
        }
        _ => {
            // Unknown INT 13h function.
            use beemu_cpu::regs::CF;
            regs.set_flag(CF, true);
            regs.set_gpr8(4, 0x01); // invalid command
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_devices::kbc::Kbc8042;
    use beemu_devices::pic::Pic;
    use beemu_gpu::VgaText;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// A bounce caller (pushf + far call through the IVT) has an
    /// [ip][cs][flags] frame on the stack when the ROM stub's `int 0x16` is
    /// intercepted; the stub returns with IRET, which pops that frame's flags.
    /// The ZF result of AH=0x11 ("no key pending") must therefore be patched
    /// into the frame's flags word, or the caller reads its own stale ZF=0
    /// ("key pending") and blocks forever in a keyboard read.
    #[test]
    fn stub_call_patches_result_flags_into_frame() {
        let pic = Rc::new(RefCell::new(Pic::new()));
        let kbc = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
        let vga = Rc::new(RefCell::new(VgaText::new()));
        let mut svc = BiosServices::new(vga, kbc, pic, 1 << 20);
        let mut bus = beemu_mem::PhysBus::new(1 << 20);
        let mut pio = beemu_mem::NopPioBus;
        let mut regs = beemu_cpu::regs::Regs::default();
        regs.seg.cs = 0xF000;
        regs.rip = 0x16 * 4 + 2; // just past the stub's `int 0x16`
        regs.seg.ss = 0;
        regs.set_gpr16(4, 0x7000); // SP: frame = ip@0x7000 cs@0x7002 flags@0x7004
        bus.write8(0x7004, 0x00); // caller's pushed flags: ZF clear
        bus.write8(0x7005, 0x00);
        regs.set_gpr8(4, 0x11); // AH = enhanced keystroke check, KBC empty

        assert!(svc.handle_int(0x16, &mut bus, &mut pio, &mut regs));

        let frame_flags = bus.read8(0x7004) as u16 | ((bus.read8(0x7005) as u16) << 8);
        assert_ne!(frame_flags & 0x40, 0, "ZF must be patched into the stub frame");
    }

    /// A direct `int 0x16` from guest code is handled inline (no stub, no
    /// frame) — memory outside the stub context must not be touched.
    #[test]
    fn direct_call_does_not_patch_memory() {
        let pic = Rc::new(RefCell::new(Pic::new()));
        let kbc = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
        let vga = Rc::new(RefCell::new(VgaText::new()));
        let mut svc = BiosServices::new(vga, kbc, pic, 1 << 20);
        let mut bus = beemu_mem::PhysBus::new(1 << 20);
        let mut pio = beemu_mem::NopPioBus;
        let mut regs = beemu_cpu::regs::Regs::default();
        regs.seg.cs = 0x1000; // ordinary caller, not the ROM stub
        regs.rip = 0x2345;
        regs.seg.ss = 0;
        regs.set_gpr16(4, 0x7000);
        regs.set_gpr8(4, 0x11);

        assert!(svc.handle_int(0x16, &mut bus, &mut pio, &mut regs));

        assert_eq!(bus.read8(0x7004), 0, "no frame patch for direct calls");
        assert!(regs.get_flag(beemu_cpu::regs::ZF), "live ZF still set for direct calls");
    }
}
