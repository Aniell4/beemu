//! Integration tests for the full boot path from BIOS to long mode.
//!
//! These tests exercise the complete CPU pipeline: real-mode MBR execution,
//! protected-mode transition, 32-bit paging, 64-bit long mode, SYSCALL/SYSRET,
//! exception delivery, BIOS services (INT 13h / INT 15h), and A20 gate
//! behaviour.

use std::cell::RefCell;
use std::rc::Rc;

use beemu::bios::BiosServices;
use beemu_cpu::{CpuBackend, CpuError, Interpreter, StopReason};
use beemu_cpu::regs::CF;
use beemu_devices::{IdeController, Kbc8042, Lapic, Pic};
use beemu_gpu::{VgaText, VGA_TEXT_BASE, VGA_TEXT_LEN};
use beemu_mem::{Bus, NopPioBus, Pio, PioBus, PioBusImpl, PhysBus};
use beemu_timing::VirtualClock;
use beemu_cpu::regs::{RAX, RBX};

const MBR_LOAD: u64 = 0x7C00;
const RAM_4MB: usize = 4 * 1024 * 1024;
const RAM_2MB: usize = 2 * 1024 * 1024;
const RAM_1MB: usize = 1024 * 1024;

// ---- helpers ----

struct CapturingSerial {
    output: Vec<u8>,
}
impl CapturingSerial {
    fn new() -> Self {
        Self { output: Vec::new() }
    }
}
impl Pio for CapturingSerial {
    fn pio_read(&mut self, _port: u16, _len: u8) -> u64 { 0xFF }
    fn pio_write(&mut self, _port: u16, _len: u8, val: u64) {
        self.output.push(val as u8);
    }
}

fn load_firmware(name: &str) -> Vec<u8> {
    let dir = env!("BEEMU_FIRMWARE_OUT");
    std::fs::read(format!("{dir}/{name}"))
        .unwrap_or_else(|e| panic!("failed to read firmware {name} from {dir}: {e}"))
}

fn vga_contains(vga: &VgaText, needle: &str) -> bool {
    let buf = vga.buffer();
    let text: String = (0..buf.len())
        .step_by(2)
        .map(|i| { let ch = buf[i]; if (0x20..0x7f).contains(&ch) { ch as char } else { ' ' } })
        .collect();
    text.contains(needle)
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

fn make_bus_with_vga(ram_size: usize) -> (PhysBus, Rc<RefCell<VgaText>>) {
    let mut bus = PhysBus::new(ram_size);
    let vga = VgaText::shared();
    bus.register_mmio(VGA_TEXT_BASE, VGA_TEXT_LEN, vga.clone());
    (bus, vga)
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

fn bus_write64(bus: &mut dyn Bus, addr: u64, val: u64) {
    bus.write32(addr, val as u32);
    bus.write32(addr + 4, (val >> 32) as u32);
}

fn bus_read64(bus: &dyn Bus, addr: u64) -> u64 {
    let lo = bus.read32(addr) as u64;
    let hi = bus.read32(addr + 4) as u64;
    (hi << 32) | lo
}

fn write_flat_gdt(bus: &mut dyn Bus, base: u64) {
    bus.write16(base + 8, 0xFFFF); bus.write16(base + 10, 0); bus.write8(base + 12, 0);
    bus.write8(base + 13, 0x9A); bus.write8(base + 14, 0xCF); bus.write8(base + 15, 0);
    bus.write16(base + 16, 0xFFFF); bus.write16(base + 18, 0); bus.write8(base + 20, 0);
    bus.write8(base + 21, 0x92); bus.write8(base + 22, 0xCF); bus.write8(base + 23, 0);
}

fn write_lm_gdt(bus: &mut dyn Bus, base: u64) {
    bus.write16(base + 8, 0xFFFF); bus.write16(base + 10, 0); bus.write8(base + 12, 0);
    bus.write8(base + 13, 0x9A); bus.write8(base + 14, 0xA0); bus.write8(base + 15, 0);
    bus.write16(base + 16, 0xFFFF); bus.write16(base + 18, 0); bus.write8(base + 20, 0);
    bus.write8(base + 21, 0x92); bus.write8(base + 22, 0xCF); bus.write8(base + 23, 0);
}

fn write_gdtr(bus: &mut dyn Bus, addr: u64, limit: u16, gdt_base: u64) {
    bus.write16(addr, limit);
    bus.write32(addr + 2, gdt_base as u32);
}

fn setup_32bit_paging(bus: &mut dyn Bus, pd_addr: u64) {
    bus.write32(pd_addr, (pd_addr + 0x1000) as u32 | 0x03);
    for i in 0..1024u32 {
        bus.write32(pd_addr + 0x1000 + (i as u64) * 4, (i * 0x1000) | 0x03);
    }
}

fn setup_pae_paging_2mb(bus: &mut dyn Bus, pml4_addr: u64) {
    let pdp = pml4_addr + 0x1000;
    let pd = pml4_addr + 0x2000;
    bus_write64(bus, pml4_addr, pdp | 0x01);
    bus_write64(bus, pdp, pd | 0x01);
    bus_write64(bus, pd, 0x83);
}

fn build_lm_boot_prefix(bus: &mut PhysBus, cr3: u64, efer_bits: u32) -> Vec<u8> {
    write_lm_gdt(bus, 0);
    write_gdtr(bus, 0x8000, 23, 0);
    let mut p = Vec::new();
    p.extend_from_slice(&[0x0F, 0x01, 0x16, 0x00, 0x80]); // LGDT [0x8000]
    p.extend_from_slice(&[0x66, 0xB8, 0x20, 0x00, 0x00, 0x00]); // MOV EAX, 0x20
    p.extend_from_slice(&[0x0F, 0x22, 0xE0]); // MOV CR4, EAX
    p.extend_from_slice(&[0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0]); // MOV ECX, MSR_EFER
    p.extend_from_slice(&[0x66, 0xB8]); // MOV EAX, efer_bits
    p.extend_from_slice(&efer_bits.to_le_bytes());
    p.extend_from_slice(&[0x66, 0x31, 0xD2]); // XOR EDX, EDX
    p.extend_from_slice(&[0x0F, 0x30]); // WRMSR
    p.extend_from_slice(&[0x66, 0xB8]); // MOV EAX, cr3
    p.extend_from_slice(&(cr3 as u32).to_le_bytes());
    p.extend_from_slice(&[0x0F, 0x22, 0xD8]); // MOV CR3, EAX
    p.extend_from_slice(&[0x66, 0xB8, 0x01, 0x00, 0x00, 0x80]); // MOV EAX, 0x80000001
    p.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    let pm_off = p.len() + 8;
    let pm_addr = 0x7C00 + pm_off;
    p.extend_from_slice(&[0x66, 0xEA]);
    p.extend_from_slice(&(pm_addr as u32).to_le_bytes());
    p.extend_from_slice(&[0x08, 0x00]);
    p
}

// ---- Phase 0: HELLO MBR ----

#[test]
fn phase0_hello_mbr() {
    let hello = load_firmware("hello.bin");
    assert_eq!(hello.len(), 512, "hello.bin must be a 512-byte MBR");

    let (mut bus, vga) = make_bus_with_vga(RAM_1MB);
    bus.load_ram(MBR_LOAD, &hello);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);

    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 500);

    assert!(vga_contains(&vga.borrow(), "HELLO"), "VGA should contain HELLO");
}

// ---- Phase 1: Real-mode I/O ----

#[test]
fn phase1_real_mode_io() {
    let phase1 = load_firmware("phase1.bin");
    assert_eq!(phase1.len(), 512);

    let ram_size = RAM_1MB;
    let (mut bus, vga) = make_bus_with_vga(ram_size);
    bus.load_ram(MBR_LOAD, &phase1);

    let mut pio = PioBusImpl::new();

    let serial: Rc<RefCell<CapturingSerial>> = Rc::new(RefCell::new(CapturingSerial::new()));
    pio.register(0x3F8, 8, serial.clone());

    let pic: Rc<RefCell<Pic>> = Rc::new(RefCell::new(Pic::new()));
    let kbc: Rc<RefCell<Kbc8042>> = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    pio.register(0x60, 5, kbc.clone());

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);

    let bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), ram_size);
    let _ = bios; // no disk needed for phase 1
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    run_bounded(&mut cpu, &mut bus, &mut pio, 2000);

    let captured = serial.borrow().output.clone();
    let uart_text = String::from_utf8_lossy(&captured);
    assert!(
        uart_text.contains("UART debug active"),
        "UART should have debug output, got: {uart_text:?}"
    );

    assert!(
        vga_contains(&vga.borrow(), "beemu Phase 1"),
        "VGA should contain the Phase 1 prompt"
    );
}

// ---- Phase 2: 32-bit PM kernel ----

#[test]
fn phase2_pm_kernel() {
    let phase2 = load_firmware("phase2.bin");
    assert_eq!(phase2.len(), 512);

    let ram_size = RAM_2MB;
    let (mut bus, vga) = make_bus_with_vga(ram_size);
    bus.load_ram(MBR_LOAD, &phase2);

    let mut pio = PioBusImpl::new();

    let mut disk = vec![0u8; 512];
    disk[..15].copy_from_slice(b"DISK_READ_TEST!");
    let ide: Rc<RefCell<IdeController>> = Rc::new(RefCell::new(IdeController::primary(disk)));
    pio.register(0x1F0, 8, ide.clone());
    pio.register(0x3F6, 1, ide.clone());

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);

    run_bounded(&mut cpu, &mut bus, &mut pio, 20000);

    assert!(
        vga_contains(&vga.borrow(), "beemu Phase 2"),
        "VGA should contain the Phase 2 banner"
    );

    let mut sector_data = [0u8; 16];
    bus.read_bytes(0x10000, &mut sector_data);
    assert_eq!(
        &sector_data[..15],
        b"DISK_READ_TEST!",
        "disk sector 0 data should be at 0x10000"
    );
}

// ---- Phase 3: 64-bit long mode ----

#[test]
fn phase3_long_mode() {
    let phase3 = load_firmware("phase3.bin");
    assert_eq!(phase3.len(), 512);

    let ram_size = RAM_4MB;
    let (mut bus, vga) = make_bus_with_vga(ram_size);
    bus.load_ram(MBR_LOAD, &phase3);

    let lapic: Rc<RefCell<Lapic>> = Rc::new(RefCell::new(Lapic::new()));
    bus.register_mmio(Lapic::BASE, 0x1000, lapic.clone());

    setup_pae_paging_2mb(&mut bus, 0x10000);

    let pdp = 0x11000u64;
    bus_write64(&mut bus, pdp + 3 * 8, 0xC0000000u64 | 0x83);

    let mut pio = PioBusImpl::new();
    let serial: Rc<RefCell<CapturingSerial>> = Rc::new(RefCell::new(CapturingSerial::new()));
    pio.register(0x3F8, 8, serial.clone());

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);

    run_bounded(&mut cpu, &mut bus, &mut pio, 5000);

    assert!(
        cpu.regs.long_mode_active(),
        "CPU should be in 64-bit long mode (EFER.LMA=1)"
    );
    assert!(
        vga_contains(&vga.borrow(), "beemu Phase 3"),
        "VGA should contain the Phase 3 banner"
    );
}

// ---- GDT/IDT setup and far JMP to PM ----

#[test]
fn lgdt_lidt_and_far_jmp_to_pm() {
    let (mut bus, _vga) = make_bus_with_vga(RAM_2MB);

    write_flat_gdt(&mut bus, 0);
    write_gdtr(&mut bus, 0x8000, 23, 0);

    bus.write16(0x8010, 0x07FF);
    bus.write32(0x8012, 0x1000);

    let idt_vec = 0x1000 + 0x20 * 8;
    bus.write16(idt_vec, 0x7E00);
    bus.write16(idt_vec + 2, 0x0008);
    bus.write8(idt_vec + 4, 0);
    bus.write8(idt_vec + 5, 0x8E);
    bus.write16(idt_vec + 6, 0x0000);

    bus.write_bytes(0x7E00, &[0xB8, 0x42, 0x00, 0x00, 0x00, 0xCF]);

    let prog: &[u8] = &[
        0x0F, 0x01, 0x16, 0x00, 0x80, // LGDT [0x8000]
        0x0F, 0x01, 0x1E, 0x10, 0x80, // LIDT [0x8010]
        0x0F, 0x20, 0xC0, // MOV EAX, CR0
        0x66, 0x0D, 0x01, 0x00, 0x00, 0x00, // OR EAX, 1
        0x0F, 0x22, 0xC0, // MOV CR0, EAX
        0xEA, 0x1B, 0x7C, 0x08, 0x00, // JMP FAR 0x08:0x7C1B
        0x66, 0xB8, 0x10, 0x00, // MOV AX, 0x10
        0x8E, 0xD8, // MOV DS, AX
        0x8E, 0xD0, // MOV SS, AX
        0xBC, 0x00, 0x00, 0x10, 0x00, // MOV ESP, 0x100000
        0x31, 0xC0, // XOR EAX, EAX
        0xCD, 0x20, // INT 0x20
        0xF4, // HLT
    ];
    bus.write_bytes(MBR_LOAD, prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);

    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 1000);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert_eq!(cpu.regs.gdtr_limit, 23, "LGDT should load limit");
    assert_eq!(cpu.regs.gdtr_base, 0, "LGDT should load base");
    assert_eq!(cpu.regs.idtr_limit, 0x07FF, "LIDT should load limit");
    assert_eq!(cpu.regs.idtr_base, 0x1000, "LIDT should load base");
    assert!(cpu.regs.protected_mode(), "should be in protected mode");
    assert_eq!(cpu.regs.seg.cs, 0x08, "CS should be selector 0x08");
    assert_eq!(cpu.regs.gpr32(0), 0x42, "IDT handler should have set EAX=0x42");
}

// ---- 32-bit paging: identity-mapped ----

#[test]
fn paging_32bit_identity_mapped() {
    let (mut bus, _vga) = make_bus_with_vga(RAM_2MB);

    write_flat_gdt(&mut bus, 0);
    write_gdtr(&mut bus, 0x8000, 23, 0);
    setup_32bit_paging(&mut bus, 0x10000);

    let mut prog = Vec::new();
    prog.extend_from_slice(&[0x0F, 0x01, 0x16, 0x00, 0x80]); // LGDT
    prog.extend_from_slice(&[0x66, 0xB8, 0x00, 0x00, 0x01, 0x00]); // MOV EAX, 0x10000
    prog.extend_from_slice(&[0x0F, 0x22, 0xD8]); // MOV CR3, EAX
    prog.extend_from_slice(&[0x0F, 0x20, 0xC0]); // MOV EAX, CR0
    prog.extend_from_slice(&[0x66, 0x0D, 0x01, 0x00, 0x00, 0x80]); // OR EAX, 0x80000001
    prog.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
    let pm_off = prog.len() + 8;
    let pm_addr = 0x7C00 + pm_off;
    prog.extend_from_slice(&[0x66, 0xEA]);
    prog.extend_from_slice(&(pm_addr as u32).to_le_bytes());
    prog.extend_from_slice(&[0x08, 0x00]);
    // 32-bit PM code:
    prog.extend_from_slice(&[0x66, 0xB8, 0x10, 0x00]); // MOV AX, 0x10
    prog.extend_from_slice(&[0x8E, 0xD8]); // MOV DS, AX
    prog.extend_from_slice(&[0x8E, 0xC0]); // MOV ES, AX
    prog.extend_from_slice(&[0x8E, 0xD0]); // MOV SS, AX
    prog.extend_from_slice(&[0xBC, 0x00, 0x00, 0x18, 0x00]); // MOV ESP, 0x180000
    // MOV dword [0x100000], 0xDEADBEEF
    prog.extend_from_slice(&[0xC7, 0x05, 0x00, 0x00, 0x10, 0x00, 0xEF, 0xBE, 0xAD, 0xDE]);
    // MOV EAX, [0x100000]
    prog.extend_from_slice(&[0xA1, 0x00, 0x00, 0x10, 0x00]);
    prog.push(0xF4); // HLT
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 2000);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert!(cpu.regs.paging_enabled(), "paging should be enabled");
    assert_eq!(cpu.regs.gpr32(0), 0xDEADBEEF, "should read back written value");
    assert_eq!(bus.read32(0x100000), 0xDEADBEEF, "physical memory should have the value");
}

// ---- 64-bit paging: 2MB identity + 4KB remap ----

#[test]
fn paging_64bit_2mb_and_4kb() {
    let (mut bus, _vga) = make_bus_with_vga(RAM_4MB);

    let pml4 = 0x100000u64;
    let pdp = 0x101000u64;
    let pd = 0x102000u64;
    let pt = 0x103000u64;

    write_lm_gdt(&mut bus, 0);
    write_gdtr(&mut bus, 0x8000, 23, 0);

    bus_write64(&mut bus, pml4, pdp | 0x01);
    bus_write64(&mut bus, pdp, pd | 0x01);
    bus_write64(&mut bus, pd, 0x83); // PD[0] = 2MB page at phys 0
    bus_write64(&mut bus, pd + 2 * 8, pt | 0x01); // PD[2] -> PT for 0x400000
    // PT[0] = 4KB page -> phys 0x180000 (must not overlap with page tables at 0x100000-0x103FFF)
    bus_write64(&mut bus, pt, 0x180000 | 0x03);

    let prefix = build_lm_boot_prefix(&mut bus, pml4, 0x100); // EFER.LME
    let mut prog = prefix;
    // 64-bit code:
    // MOV RAX, 0xDEADBEEFCAFEBABE
    prog.extend_from_slice(&[0x48, 0xB8, 0xBE, 0xBA, 0xFE, 0xCA, 0xEF, 0xBE, 0xAD, 0xDE]);
    // MOV [0x180000], RAX (RIP-relative, within 2MB identity page, doesn't overlap page tables)
    let rip1 = 0x7C00 + prog.len() + 7;
    let disp1 = 0x180000u64.wrapping_sub(rip1 as u64) as i32;
    prog.extend_from_slice(&[0x48, 0x89, 0x05]);
    prog.extend_from_slice(&disp1.to_le_bytes());
    // Read from 0x400000 (maps to phys 0x100000): MOV RBX, [RIP+disp]
    let rip2 = 0x7C00 + prog.len() + 7;
    let disp2 = 0x400000u64.wrapping_sub(rip2 as u64) as i32;
    prog.extend_from_slice(&[0x48, 0x8B, 0x1D]);
    prog.extend_from_slice(&disp2.to_le_bytes());
    prog.push(0xF4); // HLT
    bus.write_bytes(MBR_LOAD, &prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 2000);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert!(cpu.regs.long_mode_active(), "should be in 64-bit long mode");
    // Diagnostic: verify page tables are intact. The walker sets the
    // architectural Accessed/Dirty bits (0x20/0x40), so mask those out.
    assert_eq!(bus_read64(&bus, pml4) & !0x60, pdp | 0x01, "PML4[0] should be intact");
    assert_eq!(bus_read64(&bus, pd + 2 * 8) & !0x60, pt | 0x01, "PD[2] -> PT should be intact");
    assert_ne!(bus_read64(&bus, pml4) & 0x20, 0, "walker must set the Accessed bit");
    // The MOV to 0x180000 went through the 2MB leaf at PD[0]: Dirty must be
    // set there. The 4KB leaf at PT[0] was only read: Accessed, not Dirty.
    assert_ne!(bus_read64(&bus, pd) & 0x40, 0, "write walk must set Dirty on the 2MB leaf");
    assert_ne!(bus_read64(&bus, pt) & 0x20, 0, "read walk must set Accessed on the 4KB leaf");
    assert_eq!(bus_read64(&bus, pt) & 0x40, 0, "read-only page must stay clean");
    // The write went to phys 0x180000 via 2MB identity page; the read from
    // linear 0x400000 maps to phys 0x180000 via the 4KB page.
    assert_eq!(bus.read32(0x180000), 0xCAFEBABE, "physical 0x180000 should have low 32 bits of written value");
    assert_eq!(
        cpu.regs.gpr[RBX], 0xDEADBEEFCAFEBABE,
        "4KB page at 0x400000 should read the value written via 2MB page at 0x180000"
    );
}

// ---- SYSCALL/SYSRET round-trip ----

#[test]
fn syscall_sysret_roundtrip() {
    let (mut bus, _vga) = make_bus_with_vga(RAM_4MB);

    let pml4 = 0x100000u64;
    setup_pae_paging_2mb(&mut bus, pml4);

    let prefix = build_lm_boot_prefix(&mut bus, pml4, 0x101); // EFER.SCE | LME
    let mut prog = prefix;

    // In 64-bit mode the default operand size is 32-bit — no 0x66 prefix needed.
    prog.extend_from_slice(&[0xB9, 0x81, 0x00, 0x00, 0xC0]); // MOV ECX, MSR_STAR
    prog.extend_from_slice(&[0xB8, 0x00, 0x00, 0x00, 0x00]); // MOV EAX, 0 (low32)
    prog.extend_from_slice(&[0xBA, 0x08, 0x00, 0x1B, 0x00]); // MOV EDX, 0x001B0008
    prog.extend_from_slice(&[0x0F, 0x30]); // WRMSR
    prog.extend_from_slice(&[0xB9, 0x82, 0x00, 0x00, 0xC0]); // MOV ECX, MSR_LSTAR
    let handler_addr = 0x8000u32;
    prog.extend_from_slice(&[0xB8]); // MOV EAX, handler_addr
    prog.extend_from_slice(&handler_addr.to_le_bytes());
    prog.extend_from_slice(&[0x31, 0xD2]); // XOR EDX, EDX
    prog.extend_from_slice(&[0x0F, 0x30]); // WRMSR

    // 64-bit user code:
    prog.extend_from_slice(&[0x48, 0x31, 0xC0]); // XOR RAX, RAX
    prog.extend_from_slice(&[0x0F, 0x05]); // SYSCALL
    prog.extend_from_slice(&[0xF4]); // HLT

    bus.write_bytes(MBR_LOAD, &prog);

    let handler: &[u8] = &[
        0x48, 0xC7, 0xC0, 0x42, 0x00, 0x00, 0x00, // MOV RAX, 0x42
        0x0F, 0x07, // SYSRET
    ];
    bus.write_bytes(0x8000, handler);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    let mut pio = NopPioBus;
    let r = run_until_halt(&mut cpu, &mut bus, &mut pio, 2000);
    assert!(r.is_ok(), "CPU error: {:?}", r.err());

    assert!(cpu.regs.long_mode_active(), "should be in long mode");
    assert_eq!(cpu.regs.gpr[RAX], 0x42, "RAX should be 0x42 after SYSCALL/SYSRET");
}

// ---- Page fault with correct CR2 ----

#[test]
fn page_fault_delivered_with_cr2() {
    let (mut bus, _vga) = make_bus_with_vga(RAM_2MB);

    write_flat_gdt(&mut bus, 0);
    write_gdtr(&mut bus, 0x8000, 23, 0);
    setup_32bit_paging(&mut bus, 0x10000);

    let mut prog = Vec::new();
    prog.extend_from_slice(&[0x0F, 0x01, 0x16, 0x00, 0x80]); // LGDT
    prog.extend_from_slice(&[0x66, 0xB8, 0x00, 0x00, 0x01, 0x00]); // MOV EAX, 0x10000
    prog.extend_from_slice(&[0x0F, 0x22, 0xD8]); // MOV CR3
    prog.extend_from_slice(&[0x0F, 0x20, 0xC0]); // MOV EAX, CR0
    prog.extend_from_slice(&[0x66, 0x0D, 0x01, 0x00, 0x00, 0x80]); // OR EAX, PE|PG
    prog.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0
    let pm_off = prog.len() + 8;
    let pm_addr = 0x7C00 + pm_off;
    prog.extend_from_slice(&[0x66, 0xEA]);
    prog.extend_from_slice(&(pm_addr as u32).to_le_bytes());
    prog.extend_from_slice(&[0x08, 0x00]);
    // PM code:
    prog.extend_from_slice(&[0x66, 0xB8, 0x10, 0x00]); // MOV AX, 0x10
    prog.extend_from_slice(&[0x8E, 0xD8]); // MOV DS
    prog.extend_from_slice(&[0x8E, 0xD0]); // MOV SS
    prog.extend_from_slice(&[0xBC, 0x00, 0x00, 0x18, 0x00]); // MOV ESP, 0x180000
    // MOV EBX, [0x05000000] -- unmapped, should #PF (use EBX so EAX is preserved)
    prog.extend_from_slice(&[0x8B, 0x1D, 0x00, 0x00, 0x00, 0x05]);
    prog.push(0xF4); // HLT (shouldn't reach)
    bus.write_bytes(MBR_LOAD, &prog);

    // #PF handler: POP EBX (discard error code); MOV EAX, 0xFE; HLT
    // Using HLT instead of IRET avoids the fault-retry loop that would
    // overwrite EAX with 0 on each faulting instruction re-execution.
    bus.write_bytes(0x7F00, &[
        0x5B,                          // POP EBX (discard error code)
        0xB8, 0xFE, 0x00, 0x00, 0x00, // MOV EAX, 0xFE
        0xF4,                          // HLT
    ]);

    // IDT entry for #PF (vector 0x0E)
    let idt_addr = 0x9000 + 0x0E * 8;
    bus.write16(idt_addr, 0x7F00);
    bus.write16(idt_addr + 2, 0x0008);
    bus.write8(idt_addr + 4, 0);
    bus.write8(idt_addr + 5, 0x8E);
    bus.write16(idt_addr + 6, 0x0000);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    cpu.regs.idtr_base = 0x9000;
    cpu.regs.idtr_limit = 0x7FF;
    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 500);

    assert_eq!(cpu.regs.gpr32(0), 0xFE, "#PF handler should have set EAX=0xFE");
    assert_eq!(cpu.regs.cr2, 0x05000000, "CR2 should be the faulting address");
}

// ---- INT 13h extended read ----

#[test]
fn int13h_extended_read() {
    let ram_size = RAM_1MB;
    let (mut bus, vga) = make_bus_with_vga(ram_size);

    let mut disk = vec![0u8; 512];
    disk[..13].copy_from_slice(b"INT13-sector0");
    let pic: Rc<RefCell<Pic>> = Rc::new(RefCell::new(Pic::new()));
    let kbc: Rc<RefCell<Kbc8042>> = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), ram_size);
    bios.set_disk(disk, false);

    // DAP at 0x8000: size=16, count=1, buf_off=0, buf_seg=0x1000, LBA=0
    bus.write8(0x8000, 16);
    bus.write8(0x8001, 0);
    bus.write16(0x8002, 1);
    bus.write16(0x8004, 0x0000);
    bus.write16(0x8006, 0x1000);
    bus_write64(&mut bus, 0x8008, 0);

    let prog: &[u8] = &[
        0xB8, 0x00, 0x42, // MOV AX, 0x4200 (AH=0x42)
        0xBA, 0x80, 0x00, // MOV DX, 0x0080 (DL=0x80)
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

    let mut buf = [0u8; 16];
    bus.read_bytes(0x10000, &mut buf);
    assert_eq!(
        &buf[..13],
        b"INT13-sector0",
        "INT 13h AH=42 should read sector 0 into buffer"
    );
    assert!(!cpu.regs.get_flag(CF), "CF should be clear on success");
}

// ---- INT 15h E820 memory map ----

#[test]
fn int15h_e820_memory_map() {
    let ram_size = RAM_4MB;
    let (mut bus, vga) = make_bus_with_vga(ram_size);

    let pic: Rc<RefCell<Pic>> = Rc::new(RefCell::new(Pic::new()));
    let kbc: Rc<RefCell<Kbc8042>> = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    let bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), ram_size);

    let prog: &[u8] = &[
        0xB8, 0x20, 0xE8, // MOV AX, 0xE820
        0xBF, 0x00, 0x80, // MOV DI, 0x8000
        0xCD, 0x15,       // INT 0x15
        0xF4,             // HLT
    ];
    bus.write_bytes(MBR_LOAD, prog);

    let mut cpu = Interpreter::new();
    setup_real_mode(&mut cpu);
    cpu.regs.seg.es = 0;
    cpu.regs.set_gpr32(3, 0); // EBX = 0 (start)
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut pio = NopPioBus;
    run_bounded(&mut cpu, &mut bus, &mut pio, 100);

    let base = bus_read64(&bus, 0x8000);
    let length = bus_read64(&bus, 0x8008);
    let entry_type = bus.read32(0x8010);

    assert_eq!(base, 0, "E820 entry 0 base should be 0");
    assert_eq!(length, 0xA0000, "E820 entry 0 length should be 640KB");
    assert_eq!(entry_type, 1, "E820 entry 0 type should be 1 (usable)");

    assert_eq!(cpu.regs.gpr16(0), 0x4150, "AX should be low 16 of 'SMAP'");
    assert_eq!(cpu.regs.gpr16(3), 1, "BX should be next continuation (1)");
    assert!(!cpu.regs.get_flag(CF), "CF should be clear on success");
}

// ---- A20 gate: wrap and unwrap at 1 MB ----

#[test]
fn a20_gate_wrap_and_unwrap() {
    // With A20 disabled: address 0xFFFF:0x0010 = 0x100000 wraps to 0x000000.
    {
        let mut bus = PhysBus::new(RAM_2MB);
        let prog: &[u8] = &[
            0xB8, 0xFF, 0xFF, // MOV AX, 0xFFFF
            0x8E, 0xD8,       // MOV DS, AX
            0xBE, 0x10, 0x00, // MOV SI, 0x0010
            0xC6, 0x04, 0x42, // MOV byte [SI], 0x42
            0xF4,             // HLT
        ];
        bus.write_bytes(MBR_LOAD, prog);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = MBR_LOAD;
        cpu.regs.set_gpr16(4, 0x7000);
        cpu.regs.a20_enabled = false;

        let mut pio = NopPioBus;
        run_bounded(&mut cpu, &mut bus, &mut pio, 100);

        assert_eq!(
            bus.read8(0x00000), 0x42,
            "with A20 disabled, write to 0x100000 should wrap to 0x000000"
        );
        assert_eq!(
            bus.read8(0x100000), 0x00,
            "with A20 disabled, 0x100000 should not be written"
        );
    }

    // With A20 enabled: same address does not wrap.
    {
        let mut bus = PhysBus::new(RAM_2MB);
        let prog: &[u8] = &[
            0xB8, 0xFF, 0xFF, // MOV AX, 0xFFFF
            0x8E, 0xD8,       // MOV DS, AX
            0xBE, 0x10, 0x00, // MOV SI, 0x0010
            0xC6, 0x04, 0x42, // MOV byte [SI], 0x42
            0xF4,             // HLT
        ];
        bus.write_bytes(MBR_LOAD, prog);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = MBR_LOAD;
        cpu.regs.set_gpr16(4, 0x7000);
        cpu.regs.a20_enabled = true;

        let mut pio = NopPioBus;
        run_bounded(&mut cpu, &mut bus, &mut pio, 100);

        assert_eq!(
            bus.read8(0x100000), 0x42,
            "with A20 enabled, write to 0x100000 should not wrap"
        );
        assert_eq!(
            bus.read8(0x000000), 0x00,
            "with A20 enabled, 0x000000 should not be written"
        );
    }
}
