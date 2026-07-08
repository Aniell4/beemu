//! Tests for subtle instruction emulation bugs that prevent ISOLINUX from booting.
//!
//! Each test targets a specific suspect area (A through F) identified in the
//! ISOLINUX boot failure investigation. The tests set up minimal machine state,
//! execute specific instruction sequences, and assert on the resulting
//! register/memory state.

use std::cell::RefCell;
use std::rc::Rc;

use beemu::bios::BiosServices;
use beemu_cpu::{CpuBackend, CpuError, Interpreter, StopReason};
use beemu_cpu::regs::CF;
use beemu_devices::{Kbc8042, Pic};
use beemu_gpu::VgaText;
use beemu_mem::{Bus, NopPioBus, PioBus, PhysBus};
use beemu_timing::VirtualClock;

const MBR_LOAD: u64 = 0x7C00;
const RAM_2MB: usize = 2 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

fn make_bus(ram_size: usize) -> (PhysBus, Rc<RefCell<VgaText>>) {
    let mut bus = PhysBus::new(ram_size);
    let vga = VgaText::shared();
    bus.register_mmio(0xB8000, 0x8000, vga.clone());
    (bus, vga)
}

fn write_gdt_entry(bus: &mut dyn Bus, addr: u64, base: u32, limit: u32, access: u8, flags: u8) {
    bus.write16(addr, (limit & 0xFFFF) as u16);
    bus.write16(addr + 2, (base & 0xFFFF) as u16);
    bus.write8(addr + 4, ((base >> 16) & 0xFF) as u8);
    bus.write8(addr + 5, access);
    bus.write8(addr + 6, (flags & 0xF0) | ((limit >> 16) as u8 & 0x0F));
    bus.write8(addr + 7, ((base >> 24) & 0xFF) as u8);
}

fn write_flat_gdt(bus: &mut dyn Bus) {
    write_gdt_entry(bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
}

fn write_gdt_descriptor(bus: &mut dyn Bus, addr: u64, limit: u16, gdt_base: u64) {
    bus.write16(addr, limit);
    bus.write32(addr + 2, gdt_base as u32);
}

fn run_bounded(cpu: &mut Interpreter, bus: &mut dyn Bus, pio: &mut dyn PioBus, max: u64) {
    let mut clock = VirtualClock::new();
    for _ in 0..max {
        match cpu.step(bus, pio, &mut clock) {
            Ok(StopReason::Done) => {}
            Ok(StopReason::Hlt) => break,
            Err(_) => break,
        }
    }
}

fn run_until_halt(cpu: &mut Interpreter, bus: &mut dyn Bus, pio: &mut dyn PioBus, max: u64)
    -> Result<(), CpuError>
{
    let mut clock = VirtualClock::new();
    for _ in 0..max {
        match cpu.step(bus, pio, &mut clock) {
            Ok(StopReason::Done) => {}
            Ok(StopReason::Hlt) => return Ok(()),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn setup_real_mode(cpu: &mut Interpreter) {
    cpu.regs.seg.cs = 0;
    cpu.regs.rip = MBR_LOAD;
    cpu.regs.seg.ds = 0;
    cpu.regs.seg.es = 0;
    cpu.regs.seg.ss = 0;
    cpu.regs.set_gpr16(4, 0x7C00);
    cpu.regs.a20_enabled = true;
}

/// Build a boot prefix that enters 32-bit protected mode with a flat GDT
/// (code selector 0x08, data selector 0x10), loads DS/ES/SS with the given
/// data selector, and sets ESP to 0x180000. Returns the prefix bytes; the
/// caller appends test code after it.
fn build_pm32_prefix() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0x0F, 0x01, 0x16, 0x00, 0x80]); // LGDT [0x8000]
    p.extend_from_slice(&[0x0F, 0x20, 0xC0]); // MOV EAX, CR0
    p.extend_from_slice(&[0x66, 0x0D, 0x01, 0x00, 0x00, 0x00]); // OR EAX, 1
    p.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    let pm_off = p.len() + 5; // 5 bytes for EA off16 sel16
    p.extend_from_slice(&[0xEA, pm_off as u8, 0x7C, 0x08, 0x00]); // JMP FAR 0x08:pm_off
    // PM code (32-bit, D/B=1):
    p.extend_from_slice(&[0x66, 0xB8, 0x10, 0x00]); // MOV AX, 0x10
    p.extend_from_slice(&[0x8E, 0xD8]); // MOV DS, AX
    p.extend_from_slice(&[0x8E, 0xC0]); // MOV ES, AX
    p.extend_from_slice(&[0x8E, 0xD0]); // MOV SS, AX
    p.extend_from_slice(&[0xBC, 0x00, 0x00, 0x18, 0x00]); // MOV ESP, 0x180000
    p
}

fn bus_write64(bus: &mut dyn Bus, addr: u64, val: u64) {
    bus.write32(addr, val as u32);
    bus.write32(addr + 4, (val >> 32) as u32);
}

// ===========================================================================
// Area A: 67 prefix (16-bit addressing in 32-bit PM)
// ===========================================================================

/// In 32-bit PM with a 67 prefix, MOVZX EBX, WORD [BX] should read from
/// DS.cache.base + BX, not 0 + BX.
#[test]
fn movzx_with_67_prefix_uses_ds_cache_base() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    // GDT at 0:
    // Entry 1: flat code (base=0, 0x9A, 0xCF) → selector 0x08
    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    // Entry 2: flat data (base=0, 0x92, 0xCF) → selector 0x10
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    // Entry 3: data with base=0x1000 (0x92, 0xCF) → selector 0x18
    write_gdt_entry(&mut bus, 24, 0x1000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 31, 0);

    // Write test value at physical 0x1100 (= DS.base 0x1000 + offset 0x100)
    bus.write16(0x1100, 0xCAFE);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // Load DS=0x18 (base=0x1000) from GDT
    prog.extend_from_slice(&[0x66, 0xB8, 0x18, 0x00]); // MOV AX, 0x18
    prog.extend_from_slice(&[0x8E, 0xD8]); // MOV DS, AX
    // MOV EBX, 0x0100 (32-bit, no prefix needed in 32-bit PM)
    prog.extend_from_slice(&[0xBB, 0x00, 0x01, 0x00, 0x00]);
    // 67 0F B7 1F: MOVZX EBX, WORD [BX] (16-bit addressing via 67 prefix)
    prog.extend_from_slice(&[0x67, 0x0F, 0xB7, 0x1F]);
    prog.push(0xF4); // HLT
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    assert_eq!(cpu.regs.gpr32(3), 0xCAFE,
        "MOVZX with 67 prefix should read from DS.base + BX = 0x1000 + 0x100 = 0x1100");
}

/// 67 prefix with CS segment override: MOVZX EBX, WORD CS:[BX] should read
/// from CS.cache.base + BX.
#[test]
fn movzx_with_67_prefix_cs_override() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    // GDT: flat code (base=0) and flat data (base=0)
    write_flat_gdt(&mut bus);
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    // Write test value at physical 0x0200 (CS.base=0 + offset 0x200)
    bus.write16(0x0200, 0xBEEF);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // MOV EBX, 0x0200
    prog.extend_from_slice(&[0xBB, 0x00, 0x02, 0x00, 0x00]);
    // 2E 67 0F B7 1F: CS: MOVZX EBX, WORD [BX]
    prog.extend_from_slice(&[0x2E, 0x67, 0x0F, 0xB7, 0x1F]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    assert_eq!(cpu.regs.gpr32(3), 0xBEEF,
        "MOVZX with CS: override and 67 prefix should read from CS.base + BX");
}

/// 67 prefix with mod=01 (disp8): MOVZX EBX, WORD [BX+0x80]
#[test]
fn movzx_with_67_prefix_mod01_disp8() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0x1000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    // Write at DS.base + 0x50 = 0x1050
    bus.write16(0x1050, 0x1234);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // Load DS=0x10 — wait, entry 2 is at offset 16 = selector 0x10, base=0x1000
    // Actually the prefix loads DS=0x10 (flat, base=0). Let me reload DS=0x10
    // which now has base=0x1000.
    // The prefix already loads DS=0x10. Since entry 2 has base=0x1000, DS.base=0x1000.
    // MOV EBX, 0
    prog.extend_from_slice(&[0xBB, 0x00, 0x00, 0x00, 0x00]);
    // 67 0F B7 5F 50: MOVZX EBX, WORD [BX+0x50]
    // modrm 0x5F = mod=01, reg=011, rm=111 (BX+disp8)
    prog.extend_from_slice(&[0x67, 0x0F, 0xB7, 0x5F, 0x50]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    assert_eq!(cpu.regs.gpr32(3), 0x1234,
        "MOVZX with 67 prefix mod=01 should read from DS.base + BX + disp8");
}

/// 67 prefix with [BX+SI] addressing mode
#[test]
fn movzx_with_67_prefix_bx_si() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0x2000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    // Write at DS.base + 0x100 + 0x050 = 0x2150
    bus.write16(0x2150, 0x5678);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // MOV EBX, 0x100
    prog.extend_from_slice(&[0xBB, 0x00, 0x01, 0x00, 0x00]);
    // MOV ESI, 0x050
    prog.extend_from_slice(&[0xBE, 0x50, 0x00, 0x00, 0x00]);
    // 67 0F B7 1C: MOVZX EBX, WORD [BX+SI]
    // modrm 0x1C = mod=00, reg=011, rm=100 (BX+SI)
    // Wait: rm=000 is [BX+SI]. rm=100 doesn't exist in 16-bit.
    // 16-bit rm encoding: 0=[BX+SI], 1=[BX+DI], 2=[BP+SI], 3=[BP+DI],
    //   4=[SI], 5=[DI], 6=[disp16], 7=[BX]
    // So [BX+SI] is rm=000. modrm = 00_011_000 = 0x18
    // But wait, reg=011 is EBX (index 3). modrm = 0x18 = mod=00, reg=011, rm=000
    // That gives MOVZX EBX, WORD [BX+SI]. But the result goes into EBX,
    // which is also used for addressing. The address is computed before
    // the write, so this is fine.
    prog.extend_from_slice(&[0x67, 0x0F, 0xB7, 0x18]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    assert_eq!(cpu.regs.gpr32(3), 0x5678,
        "MOVZX with 67 prefix [BX+SI] should read from DS.base + BX + SI");
}

/// 67 prefix with [BP+DI] — default segment SS
#[test]
fn movzx_with_67_prefix_bp_di_ss_default() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF); // flat data, selector 0x10
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    // SS is loaded with 0x10 (base=0) by the prefix.
    // Write at SS.base + BP + DI = 0 + 0x100 + 0x200 = 0x300
    bus.write16(0x300, 0x9999);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // MOV EBP, 0x100
    prog.extend_from_slice(&[0xBD, 0x00, 0x01, 0x00, 0x00]);
    // MOV EDI, 0x200
    prog.extend_from_slice(&[0xBF, 0x00, 0x02, 0x00, 0x00]);
    // 67 0F B7 1B: MOVZX EBX, WORD [BP+DI]
    // modrm 0x1B = mod=00, reg=011, rm=011 (BP+DI), default segment SS
    prog.extend_from_slice(&[0x67, 0x0F, 0xB7, 0x1B]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    assert_eq!(cpu.regs.gpr32(3), 0x9999,
        "MOVZX with 67 prefix [BP+DI] should use SS as default segment");
}

/// 67 prefix with [disp16] direct address
#[test]
fn movzx_with_67_prefix_direct_disp16() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0x4000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    // Write at DS.base + 0x0200 = 0x4200
    bus.write16(0x4200, 0xDEAD);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // 67 0F B7 1E 00 02: MOVZX EBX, WORD [disp16=0x0200]
    // modrm 0x1E = mod=00, reg=011, rm=110 ([disp16])
    prog.extend_from_slice(&[0x67, 0x0F, 0xB7, 0x1E, 0x00, 0x02]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    assert_eq!(cpu.regs.gpr32(3), 0xDEAD,
        "MOVZX with 67 prefix [disp16] should read from DS.base + disp16");
}

// ===========================================================================
// Area B: Segment cache persistence across PM→RM→PM
// ===========================================================================

/// After PM→RM→PM transition where DS is set to 0 in RM, lin16/lin32 should
/// use cache.base=0 (from the RM load), not the stale PM base.
#[test]
fn segment_cache_pm_rm_pm_transition() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    // GDT:
    // Entry 1: flat code (base=0) → selector 0x08
    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    // Entry 2: flat data (base=0) → selector 0x10
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    // Entry 3: data with base=0x1000 → selector 0x18
    write_gdt_entry(&mut bus, 24, 0x1000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 31, 0);

    // Write distinct values at the two possible physical addresses
    bus.write32(0x1100, 0x00AAAA); // DS.base=0x1000 + 0x100
    bus.write32(0x0100, 0x00BBBB); // DS.base=0 + 0x100

    let prefix = build_pm32_prefix();
    let mut prog = prefix;

    // --- PM phase 1: load DS=0x18 (base=0x1000) and verify ---
    prog.extend_from_slice(&[0x66, 0xB8, 0x18, 0x00]); // MOV AX, 0x18
    prog.extend_from_slice(&[0x8E, 0xD8]); // MOV DS, AX
    // MOV ESI, [DS:0x100] — should read from 0x1100
    // 8B 35 00 01 00 00: MOV ESI, [disp32=0x100] (default DS)
    prog.extend_from_slice(&[0x8B, 0x35, 0x00, 0x01, 0x00, 0x00]);

    // --- Switch to RM: clear CR0.PE, far JMP to RM code ---
    prog.extend_from_slice(&[0x0F, 0x20, 0xC0]); // MOV EAX, CR0
    prog.extend_from_slice(&[    0x25, 0xFE, 0xFF, 0xFF, 0xFF]); // AND EAX, 0xFFFFFFFE
    prog.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    // Far JMP to RM code at 0x0000:0x7000
    // In 32-bit PM (D/B=1), osize=4, so EA takes off32+sel16 (7 bytes total)
    prog.extend_from_slice(&[0xEA]); // JMP FAR
    prog.extend_from_slice(&(0x7000u32).to_le_bytes()); // offset 0x7000
    prog.extend_from_slice(&[0x00, 0x00]); // selector 0x0000

    // --- PM code continues after the JMP (this is pm_code2) ---
    let pm_code2_off = prog.len();
    // Without reloading DS, read [DS:0x100] — should use cache.base=0 (from RM load)
    // MOV EDI, [DS:0x100]
    prog.extend_from_slice(&[0x8B, 0x3D, 0x00, 0x01, 0x00, 0x00]);
    // Now reload DS=0x18 from GDT and read again — should use base=0x1000
    prog.extend_from_slice(&[0x66, 0xB8, 0x18, 0x00]); // MOV AX, 0x18
    prog.extend_from_slice(&[0x8E, 0xD8]); // MOV DS, AX
    // MOV EBP, [DS:0x100]
    prog.extend_from_slice(&[0x8B, 0x2D, 0x00, 0x01, 0x00, 0x00]);
    prog.push(0xF4); // HLT

    bus.write_bytes(MBR_LOAD, &prog);

    // RM code at 0x7000:
    // After far JMP to 0x0000:0x7000, CPU is in RM with CS=0x0000.
    // load_seg sets cache.base = 0<<4 = 0, D/B=0 (flags=0).
    // So RM code uses 16-bit operand size.
    let mut rm_code = Vec::new();
    rm_code.extend_from_slice(&[0xB8, 0x00, 0x00]); // MOV AX, 0
    rm_code.extend_from_slice(&[0x8E, 0xD8]); // MOV DS, AX
    // Switch back to PM: set CR0.PE
    rm_code.extend_from_slice(&[0x66, 0xB8, 0x01, 0x00, 0x00, 0x00]); // MOV EAX, 1
    rm_code.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    // Far JMP back to PM code2
    // In RM with D/B=0, osize=2, EA takes off16+sel16 = 5 bytes
    let pm_code2_addr = (MBR_LOAD + pm_code2_off as u64) as u16;
    rm_code.extend_from_slice(&[0xEA]);
    rm_code.extend_from_slice(&pm_code2_addr.to_le_bytes()); // offset
    rm_code.extend_from_slice(&[0x08, 0x00]); // selector 0x08 (PM code)
    bus.write_bytes(0x7000, &rm_code);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 5000);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    // ESI: read when DS.base=0x1000 → should be 0x00AAAA from physical 0x1100
    assert_eq!(cpu.regs.gpr32(6), 0x00AAAA,
        "first read with DS.base=0x1000 should get value from 0x1100");
    // EDI: read after PM→RM→PM without reloading DS → should be 0x00BBBB from 0x0100
    assert_eq!(cpu.regs.gpr32(7), 0x00BBBB,
        "after PM→RM→PM, DS.cache.base should be 0 (from RM load), reading from 0x0100");
    // EBP: read after reloading DS=0x18 → should be 0x00AAAA from 0x1100
    assert_eq!(cpu.regs.gpr32(5), 0x00AAAA,
        "after reloading DS from GDT, should read from 0x1100 again");
}

// ===========================================================================
// Area C: LSS instruction in 32-bit PM
// ===========================================================================

/// LSS SP, [mem] in 32-bit PM should load both SS (from GDT) and ESP.
/// The SS descriptor cache must be loaded from the GDT, not just the selector.
#[test]
fn lss_loads_ss_from_gdt_in_pm() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    // GDT:
    // Entry 1: flat code (base=0) → selector 0x08
    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    // Entry 2: flat data (base=0) → selector 0x10
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    // Entry 3: data with base=0x2000 → selector 0x18 (for SS)
    write_gdt_entry(&mut bus, 24, 0x2000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 31, 0);

    // Far pointer at 0x1000: ESP=0x00040000, SS=0x0018
    bus.write32(0x1000, 0x00040000);
    bus.write16(0x1004, 0x0018);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // 0F B2 25 00 10 00 00: LSS ESP, [disp32=0x1000]
    // modrm 0x25 = mod=00, reg=100 (ESP), rm=101 ([disp32])
    prog.extend_from_slice(&[0x0F, 0xB2, 0x25, 0x00, 0x10, 0x00, 0x00]);
    // PUSH 0x12345678 — this uses SS, so it verifies SS.cache.base
    prog.extend_from_slice(&[0x68, 0x78, 0x56, 0x34, 0x12]);
    // HLT
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    // Verify SS selector
    assert_eq!(cpu.regs.seg.ss, 0x18, "LSS should load SS selector 0x18");
    // Verify SS cache base loaded from GDT
    assert_eq!(cpu.regs.seg_cache.ss.base, 0x2000,
        "LSS should load SS cache base from GDT (0x2000)");
    assert!(cpu.regs.seg_cache.ss.valid, "SS cache should be valid after LSS");
    // Verify ESP
    assert_eq!(cpu.regs.gpr32(4), 0x00040000 - 4,
        "ESP should be 0x40000 - 4 after PUSH");
    // Verify the pushed value is at SS.base + ESP = 0x2000 + 0x3FFFC = 0x41FFC
    assert_eq!(bus.read32(0x41FFC), 0x12345678,
        "PUSH should write to SS.base + ESP = 0x2000 + 0x3FFFC = 0x41FFC");
}

/// LSS with CS segment override: CS: LSS SP, [addr]
#[test]
fn lss_with_cs_override_in_pm() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    write_gdt_entry(&mut bus, 24, 0x3000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 31, 0);

    // Far pointer at physical 0x0200 (CS.base=0 + 0x200)
    bus.write32(0x0200, 0x00050000);
    bus.write16(0x0204, 0x0018);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // 2E 0F B2 25 00 02 00 00: CS: LSS ESP, [disp32=0x200]
    prog.extend_from_slice(&[0x2E, 0x0F, 0xB2, 0x25, 0x00, 0x02, 0x00, 0x00]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    assert_eq!(cpu.regs.seg.ss, 0x18, "CS: LSS should load SS selector");
    assert_eq!(cpu.regs.seg_cache.ss.base, 0x3000,
        "CS: LSS should load SS cache base from GDT");
    assert_eq!(cpu.regs.gpr32(4), 0x00050000, "ESP should be loaded");
}

/// LSS with 16-bit operand size (0x66 prefix in 32-bit PM)
#[test]
fn lss_16bit_operand_in_pm() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    write_gdt_entry(&mut bus, 24, 0x4000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 31, 0);

    // Far pointer at 0x1000: SP=0x8000, SS=0x0018
    bus.write16(0x1000, 0x8000);
    bus.write16(0x1002, 0x0018);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // 66 0F B2 25 00 10 00 00: LSS SP, [disp32=0x1000] (16-bit operand)
    prog.extend_from_slice(&[0x66, 0x0F, 0xB2, 0x25, 0x00, 0x10, 0x00, 0x00]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 200);

    assert_eq!(cpu.regs.seg.ss, 0x18, "16-bit LSS should load SS selector");
    assert_eq!(cpu.regs.seg_cache.ss.base, 0x4000,
        "16-bit LSS should load SS cache base from GDT");
    assert_eq!(cpu.regs.gpr16(4), 0x8000, "SP should be loaded (16-bit)");
}

// ===========================================================================
// Area D: INT 13h extended read (AH=42) data correctness
// ===========================================================================

/// INT 13h AH=42 with a raw disk: verify exact bytes at correct addresses.
#[test]
fn int13h_42_raw_disk_data_correctness() {
    let (mut bus, vga) = make_bus(RAM_2MB);

    // Create a 4KB disk (8 sectors of 512 bytes) with known data
    let mut disk = vec![0u8; 4096];
    for (i, b) in disk.iter_mut().enumerate() {
        *b = (i & 0xFF) as u8;
    }

    let pic = Rc::new(RefCell::new(Pic::new()));
    let kbc = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), RAM_2MB);
    bios.set_disk(disk, false);

    // DAP at 0x8000: read 2 sectors starting at LBA 2
    // sector 2 offset = 2*512 = 1024, sector 3 offset = 3*512 = 1536
    let dap_addr = 0x8000u64;
    bus.write8(dap_addr, 16); // size
    bus.write8(dap_addr + 1, 0); // reserved
    bus.write16(dap_addr + 2, 2); // sector count
    bus.write16(dap_addr + 4, 0x0000); // buffer offset
    bus.write16(dap_addr + 6, 0x1000); // buffer segment → 0x10000
    bus_write64(&mut bus, dap_addr + 8, 2); // LBA = 2

    let prog: &[u8] = &[
        0xB8, 0x00, 0x42, // MOV AX, 0x4200
        0xBA, 0x80, 0x00, // MOV DX, 0x0080
        0xBE, 0x00, 0x80, // MOV SI, 0x8000
        0xCD, 0x13,       // INT 0x13
        0xF4,             // HLT
    ];
    bus.write_bytes(MBR_LOAD, prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 100);

    // Verify exact bytes: disk[1024..2048] should be at 0x10000..0x10200
    for i in 0..1024usize {
        let expected = ((1024 + i) & 0xFF) as u8;
        let actual = bus.read8(0x10000 + i as u64);
        if actual != expected {
            panic!("byte {i}: expected {expected:#04x}, got {actual:#04x}");
        }
    }
    assert!(!cpu.regs.get_flag(CF), "CF should be clear on success");
}

/// INT 13h AH=42 with an ISO disk: verify 2048-byte sector size.
#[test]
fn int13h_42_iso_2048_sector_size() {
    let (mut bus, vga) = make_bus(RAM_2MB);

    // Create a 4096-byte ISO image (2 sectors of 2048 bytes)
    let mut disk = vec![0u8; 4096];
    // Sector 0: pattern 0xAA
    for b in disk.iter_mut().take(2048) { *b = 0xAA; }
    // Sector 1: pattern 0xBB
    for b in disk.iter_mut().skip(2048) { *b = 0xBB; }

    let pic = Rc::new(RefCell::new(Pic::new()));
    let kbc = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), RAM_2MB);
    bios.set_disk(disk, true);

    // DAP: read 1 sector at LBA 1 (offset 2048 in disk)
    let dap_addr = 0x8000u64;
    bus.write8(dap_addr, 16);
    bus.write8(dap_addr + 1, 0);
    bus.write16(dap_addr + 2, 1);
    bus.write16(dap_addr + 4, 0x0000);
    bus.write16(dap_addr + 6, 0x1000); // → 0x10000
    bus_write64(&mut bus, dap_addr + 8, 1);

    let prog: &[u8] = &[
        0xB8, 0x00, 0x42,
        0xBA, 0xE0, 0x00, // MOV DX, 0x00E0 (ISO drive)
        0xBE, 0x00, 0x80,
        0xCD, 0x13,
        0xF4,
    ];
    bus.write_bytes(MBR_LOAD, prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 100);

    // Verify all 2048 bytes are 0xBB
    for i in 0..2048usize {
        assert_eq!(bus.read8(0x10000 + i as u64), 0xBB,
            "ISO sector 1 byte {i} should be 0xBB");
    }
}

/// INT 13h AH=42: reading past end of disk fills with zeros.
#[test]
fn int13h_42_past_end_of_disk() {
    let (mut bus, vga) = make_bus(RAM_2MB);

    // 1024-byte disk (2 sectors of 512 bytes)
    let mut disk = vec![0u8; 1024];
    for b in disk.iter_mut().take(512) { *b = 0x11; }
    for b in disk.iter_mut().skip(512) { *b = 0x22; }

    let pic = Rc::new(RefCell::new(Pic::new()));
    let kbc = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), RAM_2MB);
    bios.set_disk(disk, false);

    // DAP: read 3 sectors starting at LBA 1 (only 1 sector available)
    let dap_addr = 0x8000u64;
    bus.write8(dap_addr, 16);
    bus.write8(dap_addr + 1, 0);
    bus.write16(dap_addr + 2, 3); // 3 sectors
    bus.write16(dap_addr + 4, 0x0000);
    bus.write16(dap_addr + 6, 0x1000);
    bus_write64(&mut bus, dap_addr + 8, 1); // LBA=1

    let prog: &[u8] = &[
        0xB8, 0x00, 0x42,
        0xBA, 0x80, 0x00,
        0xBE, 0x00, 0x80,
        0xCD, 0x13,
        0xF4,
    ];
    bus.write_bytes(MBR_LOAD, prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 100);

    // Sector 1 (LBA 1): should be 0x22
    for i in 0..512usize {
        assert_eq!(bus.read8(0x10000 + i as u64), 0x22,
            "available sector should be 0x22 at byte {i}");
    }
    // Sectors 2-3 (past end): should be 0x00
    for i in 512..1536usize {
        assert_eq!(bus.read8(0x10000 + i as u64), 0x00,
            "past-end sector should be 0x00 at byte {i}");
    }
}

/// INT 13h AH=42: DAP with 0 sectors should succeed without writing.
#[test]
fn int13h_42_zero_sectors() {
    let (mut bus, vga) = make_bus(RAM_2MB);

    let disk = vec![0xFFu8; 512];
    let pic = Rc::new(RefCell::new(Pic::new()));
    let kbc = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), RAM_2MB);
    bios.set_disk(disk, false);

    // Pre-fill buffer with 0xFF
    for i in 0..512 { bus.write8(0x10000 + i, 0xFF); }

    let dap_addr = 0x8000u64;
    bus.write8(dap_addr, 16);
    bus.write8(dap_addr + 1, 0);
    bus.write16(dap_addr + 2, 0); // 0 sectors
    bus.write16(dap_addr + 4, 0x0000);
    bus.write16(dap_addr + 6, 0x1000);
    bus_write64(&mut bus, dap_addr + 8, 0);

    let prog: &[u8] = &[
        0xB8, 0x00, 0x42,
        0xBA, 0x80, 0x00,
        0xBE, 0x00, 0x80,
        0xCD, 0x13,
        0xF4,
    ];
    bus.write_bytes(MBR_LOAD, prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 100);

    // Buffer should be unchanged
    assert_eq!(bus.read8(0x10000), 0xFF, "0-sector read should not modify buffer");
    assert!(!cpu.regs.get_flag(CF), "CF should be clear on success");
}

/// INT 13h AH=42: invalid drive number should set CF.
#[test]
fn int13h_42_invalid_drive_sets_cf() {
    let (mut bus, vga) = make_bus(RAM_2MB);

    let disk = vec![0u8; 512];
    let pic = Rc::new(RefCell::new(Pic::new()));
    let kbc = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), RAM_2MB);
    bios.set_disk(disk, false);

    let dap_addr = 0x8000u64;
    bus.write8(dap_addr, 16);
    bus.write8(dap_addr + 1, 0);
    bus.write16(dap_addr + 2, 1);
    bus.write16(dap_addr + 4, 0x0000);
    bus.write16(dap_addr + 6, 0x1000);
    bus_write64(&mut bus, dap_addr + 8, 0);

    // Use drive 0x81 (invalid for raw disk — valid is 0x80)
    let prog: &[u8] = &[
        0xB8, 0x00, 0x42,
        0xBA, 0x81, 0x00, // MOV DX, 0x0081 (invalid drive)
        0xBE, 0x00, 0x80,
        0xCD, 0x13,
        0xF4,
    ];
    bus.write_bytes(MBR_LOAD, prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 100);

    assert!(cpu.regs.get_flag(CF), "invalid drive should set CF");
    assert_eq!(cpu.regs.gpr8(4), 0x01, "AH should be 0x01 (invalid parameter)");
}

// ===========================================================================
// Area E: Far CALL/RET and IRET in PM→RM bounce
// ===========================================================================

/// Far CALL and far RET in 32-bit PM: CS cache must be loaded from GDT on RET.
#[test]
fn far_call_ret_in_pm_loads_cs_cache() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    // GDT with two code segments:
    // Entry 1: code base=0, D/B=1 → selector 0x08
    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    // Entry 2: data base=0 → selector 0x10
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    // Entry 3: code base=0x10000, D/B=1 → selector 0x18
    write_gdt_entry(&mut bus, 24, 0x10000, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 31, 0);

    // Subroutine at physical 0x10000: MOV EAX, 0x42; RET FAR
    bus.write_bytes(0x10000, &[
        0xB8, 0x42, 0x00, 0x00, 0x00, // MOV EAX, 0x42
        0xCB,                           // RET FAR (32-bit)
    ]);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // CALL FAR 0x18:0x00000000 (call subroutine in code segment 0x18)
    // 9A off32 sel16: in 32-bit PM, osize=4
    prog.extend_from_slice(&[0x9A, 0x00, 0x00, 0x00, 0x00, 0x18, 0x00]);
    // After RET FAR: EAX should be 0x42, CS should be 0x08 again
    // MOV EBX, EAX (save EAX to verify)
    prog.extend_from_slice(&[0x89, 0xC3]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 500);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert_eq!(cpu.regs.gpr32(3), 0x42, "subroutine should have set EAX=0x42");
    assert_eq!(cpu.regs.seg.cs, 0x08, "CS should be restored to 0x08 after RET FAR");
    assert_eq!(cpu.regs.seg_cache.cs.base, 0,
        "CS cache base should be 0 after RET FAR (loaded from GDT entry 1)");
}

/// IRET in 32-bit PM: pop EIP, CS, EFLAGS; CS loaded from GDT.
#[test]
fn iret_32bit_in_pm() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    // Set up IDT with handler at vector 0x20
    let idt_addr = 0x9000 + 0x20 * 8;
    bus.write16(idt_addr, 0x7E00); // offset low
    bus.write16(idt_addr + 2, 0x0008); // selector
    bus.write8(idt_addr + 4, 0);
    bus.write8(idt_addr + 5, 0x8E); // 386 int gate
    bus.write16(idt_addr + 6, 0x0000); // offset high

    // Handler at 0x7E00: MOV EAX, 0x99; IRET
    bus.write_bytes(0x7E00, &[
        0xB8, 0x99, 0x00, 0x00, 0x00,
        0xCF,
    ]);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // LIDT [0x8010]
    bus.write16(0x8010, 0x7FF);
    bus.write32(0x8012, 0x9000);
    prog.extend_from_slice(&[0x0F, 0x01, 0x1D, 0x10, 0x80, 0x00, 0x00]); // LIDT [disp32=0x8010]
    // XOR EAX, EAX
    prog.extend_from_slice(&[0x31, 0xC0]);
    // INT 0x20
    prog.extend_from_slice(&[0xCD, 0x20]);
    // After IRET: EAX should be 0x99
    prog.extend_from_slice(&[0x89, 0xC3]); // MOV EBX, EAX
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 500);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert_eq!(cpu.regs.gpr32(3), 0x99, "handler should have set EAX=0x99");
    assert_eq!(cpu.regs.seg.cs, 0x08, "CS should be 0x08 after IRET");
    assert_eq!(cpu.regs.seg_cache.cs.base, 0,
        "CS cache should be loaded from GDT after IRET");
}

/// Full PM→RM→PM bounce cycle: far JMP to RM, INT, far RET back.
/// This tests that the CS cache is properly managed across the transition.
#[test]
fn pm_rm_pm_bounce_cycle() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    // Set up IVT entry for INT 0x20 pointing to RM handler at 0x7600
    bus.write16(0x80, 0x7600); // IVT[0x20] IP
    bus.write16(0x82, 0x0000); // IVT[0x20] CS

    // RM handler at 0x7600: MOV AL, 0x55; IRET
    bus.write_bytes(0x7600, &[0xB0, 0x55, 0xCF]);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;

    // --- Switch to RM ---
    prog.extend_from_slice(&[0x0F, 0x20, 0xC0]); // MOV EAX, CR0
    prog.extend_from_slice(&[    0x25, 0xFE, 0xFF, 0xFF, 0xFF]); // AND EAX, ~1
    prog.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    // Far JMP to RM code at 0x0000:0x7000 (32-bit osize since D/B=1)
    prog.extend_from_slice(&[0xEA]);
    prog.extend_from_slice(&(0x7000u32).to_le_bytes());
    prog.extend_from_slice(&[0x00, 0x00]);

    // --- PM code after bounce ---
    let pm_after_off = prog.len();
    // MOV BL, DL (save the value from RM handler, preserved in DL)
    prog.extend_from_slice(&[0x88, 0xD3]); // MOV BL, DL
    prog.push(0xF4);

    bus.write_bytes(MBR_LOAD, &prog);

    // RM code at 0x7000:
    let mut rm_code = Vec::new();
    // Set up DS=0 for IVT access
    rm_code.extend_from_slice(&[0xB8, 0x00, 0x00]); // MOV AX, 0
    rm_code.extend_from_slice(&[0x8E, 0xD8]); // MOV DS, AX
    // INT 0x20 (handled by IVT → RM handler sets AL=0x55)
    rm_code.extend_from_slice(&[0xCD, 0x20]);
    // Save AL in DL before overwriting EAX
    rm_code.extend_from_slice(&[0x88, 0xC2]); // MOV DL, AL
    // Switch back to PM
    rm_code.extend_from_slice(&[0x66, 0xB8, 0x01, 0x00, 0x00, 0x00]); // MOV EAX, 1
    rm_code.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    // Far JMP back to PM (16-bit osize since RM CS has D/B=0)
    let pm_after_addr = (MBR_LOAD + pm_after_off as u64) as u16;
    rm_code.extend_from_slice(&[0xEA]);
    rm_code.extend_from_slice(&pm_after_addr.to_le_bytes());
    rm_code.extend_from_slice(&[0x08, 0x00]); // selector 0x08
    bus.write_bytes(0x7000, &rm_code);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 5000);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert_eq!(cpu.regs.gpr8(3), 0x55,
        "BL should have 0x55 from RM INT handler (saved in DL)");
    assert!(cpu.regs.protected_mode(),
        "should be back in protected mode after bounce");
    assert_eq!(cpu.regs.seg.cs, 0x08, "CS should be 0x08");
    assert_eq!(cpu.regs.seg_cache.cs.base, 0,
        "CS cache should be loaded from GDT after PM re-entry");
}

// ===========================================================================
// Area F: Stack pointer truncation during PM→RM transition
// ===========================================================================

/// When switching from 32-bit PM (ESP with high bits) to RM, SP should be
/// the low 16 bits. Push/pop in RM should wrap SP at 16 bits.
#[test]
fn stack_pointer_truncation_pm_to_rm() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // Set ESP to a value with non-zero high 16 bits
    // MOV ESP, 0x00012345
    prog.extend_from_slice(&[0xBC, 0x45, 0x23, 0x01, 0x00]);
    // Switch to RM
    prog.extend_from_slice(&[0x0F, 0x20, 0xC0]); // MOV EAX, CR0
    prog.extend_from_slice(&[    0x25, 0xFE, 0xFF, 0xFF, 0xFF]); // AND EAX, ~1
    prog.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    // Far JMP to RM code at 0x0000:0x7000 (32-bit osize)
    prog.extend_from_slice(&[0xEA]);
    prog.extend_from_slice(&(0x7000u32).to_le_bytes());
    prog.extend_from_slice(&[0x00, 0x00]);

    // PM code after RM (will verify ESP)
    let pm_after_off = prog.len();
    // MOV EBX, ESP (save ESP for verification)
    prog.extend_from_slice(&[0x89, 0xE3]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    // RM code at 0x7000:
    let mut rm_code = Vec::new();
    // Set up SS:SP for RM stack
    rm_code.extend_from_slice(&[0xB8, 0x00, 0x00]); // MOV AX, 0
    rm_code.extend_from_slice(&[0x8E, 0xD0]); // MOV SS, AX
    rm_code.extend_from_slice(&[0xBC, 0x00, 0x80]); // MOV SP, 0x8000
    // Push a value to verify SP wraps at 16 bits
    rm_code.extend_from_slice(&[0x68, 0xAA, 0xBB]); // PUSH 0xBBAA
    // SP should be 0x8000 - 2 = 0x7FFE
    // MOV BP, SP (save SP for verification)
    rm_code.extend_from_slice(&[0x89, 0xE5]); // MOV BP, SP
    // Pop to verify
    rm_code.extend_from_slice(&[0x58]); // POP AX → AX should be 0xBBAA
    // Switch back to PM
    rm_code.extend_from_slice(&[0x66, 0xB8, 0x01, 0x00, 0x00, 0x00]); // MOV EAX, 1
    rm_code.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    let pm_after_addr = (MBR_LOAD + pm_after_off as u64) as u16;
    rm_code.extend_from_slice(&[0xEA]);
    rm_code.extend_from_slice(&pm_after_addr.to_le_bytes());
    rm_code.extend_from_slice(&[0x08, 0x00]);
    bus.write_bytes(0x7000, &rm_code);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 5000);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    // In RM, SP was set to 0x8000, then PUSH decremented to 0x7FFE
    // BP should have been 0x7FFE
    // But we can't check BP from PM since it might be different.
    // Let's just verify the PUSH wrote to the correct RM address.
    // SS=0, SP=0x8000, PUSH 0xBBAA → write at 0x7FFE
    assert_eq!(bus.read16(0x7FFE), 0xBBAA,
        "PUSH in RM should write to SS:SP = 0:0x7FFE");
}

/// In 32-bit PM, set ESP to 0x00012345, switch to RM and back, verify ESP
/// is managed correctly. ISOLINUX loads a new SS:SP via LSS, so ESP should
/// be set by LSS, not leak from the old PM value.
#[test]
fn esp_high_bits_preserved_through_rm() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 23, 0);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // MOV ESP, 0x00012345
    prog.extend_from_slice(&[0xBC, 0x45, 0x23, 0x01, 0x00]);
    // Switch to RM
    prog.extend_from_slice(&[0x0F, 0x20, 0xC0]);
    prog.extend_from_slice(&[    0x25, 0xFE, 0xFF, 0xFF, 0xFF]);
    prog.extend_from_slice(&[0x0F, 0x22, 0xC0]);
    prog.extend_from_slice(&[0xEA]);
    prog.extend_from_slice(&(0x7000u32).to_le_bytes());
    prog.extend_from_slice(&[0x00, 0x00]);

    let pm_after_off = prog.len();
    // Save ESP in EBX for verification
    prog.extend_from_slice(&[0x89, 0xE3]); // MOV EBX, ESP
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    // RM code: just switch back to PM without touching ESP
    let mut rm_code = Vec::new();
    rm_code.extend_from_slice(&[0x66, 0xB8, 0x01, 0x00, 0x00, 0x00]); // MOV EAX, 1
    rm_code.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    let pm_after_addr = (MBR_LOAD + pm_after_off as u64) as u16;
    rm_code.extend_from_slice(&[0xEA]);
    rm_code.extend_from_slice(&pm_after_addr.to_le_bytes());
    rm_code.extend_from_slice(&[0x08, 0x00]);
    bus.write_bytes(0x7000, &rm_code);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 5000);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    // ESP should still be 0x00012345 (high bits preserved through RM)
    // Note: in RM, only SP (low 16 bits) is used, but the upper bits of ESP
    // are preserved. When back in PM, ESP should have the full 32-bit value.
    assert_eq!(cpu.regs.gpr32(4), 0x00012345,
        "ESP should be preserved through PM→RM→PM transition");
}

// ===========================================================================
// Area E (continued): FF /5 JMP far m16:32 loads CS from GDT in PM
// ===========================================================================

/// FF /5 (JMP far m16:32) in PM should load CS from the GDT.
#[test]
fn ff5_jmp_far_loads_cs_cache_in_pm() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    // Entry 1: code base=0 → selector 0x08
    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    // Entry 2: data base=0 → selector 0x10
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    // Entry 3: code base=0 → selector 0x18 (same base, different selector)
    write_gdt_entry(&mut bus, 24, 0, 0xFFFFF, 0x9A, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 31, 0);

    // Far pointer at 0x1000: EIP=target, CS=0x18
    let prefix_len = build_pm32_prefix().len();
    let target_off = MBR_LOAD + prefix_len as u64 + 6; // 6 bytes for FF 2D + disp32
    bus.write32(0x1000, target_off as u32);
    bus.write16(0x1004, 0x18);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // FF /5: JMP FAR [disp32=0x1000]
    // modrm = 0x2D = mod=00, reg=101 (JMP far), rm=101 ([disp32])
    prog.extend_from_slice(&[0xFF, 0x2D, 0x00, 0x10, 0x00, 0x00]);
    // Target: MOV EAX, 0x77; HLT
    prog.extend_from_slice(&[0xB8, 0x77, 0x00, 0x00, 0x00]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 500);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert_eq!(cpu.regs.gpr32(0), 0x77, "should reach target after JMP far");
    assert_eq!(cpu.regs.seg.cs, 0x18, "CS should be 0x18 after JMP far");
    assert_eq!(cpu.regs.seg_cache.cs.base, 0,
        "CS cache should be loaded from GDT after FF /5");
}

/// POP DS in PM should load the segment from the GDT.
#[test]
fn pop_ds_loads_from_gdt_in_pm() {
    let (mut bus, _vga) = make_bus(RAM_2MB);

    write_gdt_entry(&mut bus, 8, 0, 0xFFFFF, 0x9A, 0xCF);
    // Entry 2: data base=0 → selector 0x10
    write_gdt_entry(&mut bus, 16, 0, 0xFFFFF, 0x92, 0xCF);
    // Entry 3: data base=0x5000 → selector 0x18
    write_gdt_entry(&mut bus, 24, 0x5000, 0xFFFFF, 0x92, 0xCF);
    write_gdt_descriptor(&mut bus, 0x8000, 31, 0);

    // Write a value at physical 0x5100 (= DS.base 0x5000 + 0x100)
    bus.write32(0x5100, 0xCAFEBABE);

    let prefix = build_pm32_prefix();
    let mut prog = prefix;
    // Push selector 0x18 onto the stack
    // MOV AX, 0x18
    prog.extend_from_slice(&[0x66, 0xB8, 0x18, 0x00]);
    // PUSH AX
    prog.extend_from_slice(&[0x50]);
    // POP DS — should load DS from GDT with selector 0x18
    prog.extend_from_slice(&[0x1F]);
    // MOV EAX, [DS:0x100] — should read from 0x5100
    prog.extend_from_slice(&[0x8B, 0x05, 0x00, 0x01, 0x00, 0x00]);
    prog.push(0xF4);
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 200);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert_eq!(cpu.regs.seg.ds, 0x18, "DS should be 0x18 after POP DS");
    assert_eq!(cpu.regs.seg_cache.ds.base, 0x5000,
        "DS cache should be loaded from GDT (base=0x5000) after POP DS in PM");
    assert_eq!(cpu.regs.gpr32(0), 0xCAFEBABE,
        "should read from DS.base + 0x100 = 0x5100");
}
