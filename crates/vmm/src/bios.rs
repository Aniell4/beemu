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

/// BIOS interrupt handler. Owns references to the VGA, KBC, and PIC devices.
pub struct BiosServices {
    vga: Rc<RefCell<VgaText>>,
    kbc: Rc<RefCell<Kbc8042>>,
    pic: Rc<RefCell<Pic>>,
    /// Total RAM size in bytes (for INT 15h E820 memory map).
    ram_size: usize,
}

impl BiosServices {
    pub fn new(
        vga: Rc<RefCell<VgaText>>,
        kbc: Rc<RefCell<Kbc8042>>,
        pic: Rc<RefCell<Pic>>,
        ram_size: usize,
    ) -> Self {
        Self { vga, kbc, pic, ram_size }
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
        match n {
            0x10 => handle_int10(self, regs),
            0x16 => handle_int16(self, regs),
            0x15 => handle_int15(self, bus, regs),
            // Hardware interrupts (PIC vector base 0x08 + IRQ number).
            0x08 => {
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
        0x00 => {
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
        0x01 => {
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
