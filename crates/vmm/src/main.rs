//! beemu — the VM binary. Wires memory, devices, CPU, timing, and the host
//! display into an interactive machine.
//!
//! Usage:
//!   beemu                     — boot the built-in Phase 3 kernel
//!   beemu <disk-image>        — boot from a disk image file (raw or ISO)
//!   BEEMU_HEADLESS=1 beemu    — headless mode (terminal output, no SDL window)

use beemu::bios;

use std::cell::{Cell, RefCell};
use std::env;
use std::rc::Rc;
use std::time::{Duration, Instant};

use beemu_cpu::{CpuBackend, CpuError, Interpreter, StopReason};
use beemu_devices::{Hpet, IdeController, IntelHostBridge, IoApic, IrqController, Kbc8042, Lapic, PciHostBridge, Pic, Pit, Uart16550};
use beemu_gpu::{VgaText, VGA_TEXT_BASE, VGA_TEXT_LEN};
use beemu_host_ui::{run_terminal, Display, InputEvent};
use beemu_mem::{PhysBus, Pio, PioBusImpl};
use beemu_platform::MachineProfile;
use beemu_timing::VirtualClock;

use bios::BiosServices;

/// Embedded Phase-3 kernel (fallback when no disk image is provided).
const PHASE3_MBR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/phase3.bin"));

/// Real-mode MBR load address.
const MBR_LOAD: u64 = 0x7C00;

/// Safety cap per batch of instructions before yielding to the event loop.
const BATCH_SIZE: u64 = 500_000;
/// Safety cap so a runaway guest can't loop forever.
const MAX_INSTRUCTIONS: u64 = 10_000_000_000;
/// Target frame rate for display updates.
const FRAME_INTERVAL: Duration = Duration::from_millis(16);

/// RAM size for disk-image boot (256 MB).
const RAM_SIZE_DISK: usize = 256 * 1024 * 1024;
/// RAM size for built-in kernel boot (4 MB — enough for page tables).
const RAM_SIZE_BUILTIN: usize = 4 * 1024 * 1024;

fn main() {
    let args: Vec<String> = env::args().collect();
    let disk_path = if args.len() >= 2 {
        Some(args[1].as_str())
    } else {
        None
    };

    let profile = MachineProfile::intel_q370_coffee_lake();
    println!("beemu: target profile = {}", profile.name);

    // Load disk image if provided.
    let disk_data: Vec<u8> = if let Some(path) = disk_path {
        println!("beemu: loading disk image from {path}");
        match std::fs::read(path) {
            Ok(data) => {
                println!("beemu: disk image loaded ({} bytes, {} sectors)",
                    data.len(), data.len() / 512);
                data
            }
            Err(e) => {
                eprintln!("beemu: failed to read disk image: {e}");
                std::process::exit(1);
            }
        }
    } else {
        println!("beemu: no disk image specified, booting built-in Phase 3 kernel");
        Vec::new()
    };

    let booting_disk = !disk_data.is_empty();
    let ram_size = if booting_disk { RAM_SIZE_DISK } else { RAM_SIZE_BUILTIN };

    // Physical address space (RAM).
    let mut bus = PhysBus::new(ram_size);

    // VGA text device at 0xB8000.
    let vga: Rc<RefCell<VgaText>> = VgaText::shared();
    bus.register_mmio(VGA_TEXT_BASE, VGA_TEXT_LEN, vga.clone());

    // Port I/O bus with all devices.
    let mut pio = PioBusImpl::new();

    // PIC (8259A interrupt controller).
    let pic: Rc<RefCell<Pic>> = Rc::new(RefCell::new(Pic::new()));
    pio.register(0x20, 2, pic.clone());

    // UART (serial port COM1 at 0x3F8).
    let uart: Rc<RefCell<Uart16550>> = Rc::new(RefCell::new(Uart16550::com1()));
    pio.register(0x3F8, 8, uart.clone());

    // PIT (8253 timer at 0x40).
    let pit: Rc<RefCell<Pit>> = Rc::new(RefCell::new(Pit::new(pic.clone())));
    pio.register(0x40, 4, pit.clone());

    // KBC (8042 keyboard controller at 0x60-0x64).
    let kbc: Rc<RefCell<Kbc8042>> = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    pio.register(0x60, 5, kbc.clone());

    // PCI host bridge.
    let pci_hb: Rc<RefCell<PciHostBridge>> = Rc::new(RefCell::new(PciHostBridge::new()));
    pci_hb.borrow_mut().register(Box::new(IntelHostBridge::new()));
    pio.register(0xCF8, 1, pci_hb.clone());
    pio.register(0xCFC, 4, pci_hb.clone());

    // IDE/ATA controller (primary, ports 0x1F0-0x1F7 + 0x3F6).
    let ide: Rc<RefCell<IdeController>> = if booting_disk {
        Rc::new(RefCell::new(IdeController::primary(disk_data)))
    } else {
        Rc::new(RefCell::new(IdeController::with_size(32768)))
    };
    pio.register(0x1F0, 8, ide.clone());
    pio.register(0x3F6, 1, ide.clone());

    // A20 gate / System Control port A (port 0x92).
    // Uses shared Cell<bool> for A20 state and reset request.
    let a20_state: Rc<Cell<bool>> = Rc::new(Cell::new(true)); // A20 enabled by BIOS
    let a20_port: Rc<RefCell<A20Port>> = Rc::new(RefCell::new(A20Port::new(a20_state.clone())));
    let reset_requested = a20_port.borrow().reset_requested.clone();
    pio.register(0x92, 1, a20_port.clone());

    // LAPIC (MMIO at 0xFEE00000).
    let lapic: Rc<RefCell<Lapic>> = Rc::new(RefCell::new(Lapic::new()));
    bus.register_mmio(Lapic::BASE, 0x1000, lapic.clone());

    // IOAPIC (MMIO at 0xFEC00000).
    let ioapic: Rc<RefCell<IoApic>> = Rc::new(RefCell::new(IoApic::new(lapic.clone())));
    bus.register_mmio(IoApic::BASE, 0x1000, ioapic.clone());

    // HPET (MMIO at 0xFED00000).
    let hpet: Rc<RefCell<Hpet>> = Rc::new(RefCell::new(Hpet::new(ioapic.clone())));
    bus.register_mmio(Hpet::BASE, 0x1000, hpet.clone());

    // Set up the CPU and load the boot sector.
    let mut cpu = Interpreter::new();
    let is_iso;

    if booting_disk {
        // Detect ISO 9660 images (El Torito boot) vs raw disk images.
        let disk_file = std::fs::read(disk_path.unwrap()).unwrap();
        is_iso = disk_file.len() >= 0x8801
            && &disk_file[0x8001..0x8006] == b"CD001";

        let boot_code: Vec<u8> = if is_iso {
            println!("beemu: ISO 9660 image detected, parsing El Torito boot record");
            // Read the El Torito Boot Record Volume Descriptor at sector 17 (offset 0x8800).
            // The boot catalog sector is at offset 0x47 in the boot record.
            let boot_catalog_sector =
                u32::from_le_bytes(disk_file[0x8800 + 0x47..0x8800 + 0x4B].try_into().unwrap());
            let cat_off = boot_catalog_sector as usize * 0x800;
            // The initial/default boot entry is at offset 0x20 in the boot catalog.
            let init_off = cat_off + 0x20;
            let boot_image_sector =
                u32::from_le_bytes(disk_file[init_off + 0x08..init_off + 0x0C].try_into().unwrap());
            let boot_image_sectors =
                u16::from_le_bytes(disk_file[init_off + 0x06..init_off + 0x08].try_into().unwrap());
            // The size is in 512-byte sectors. For ISO, the boot image data
            // starts at the given ISO sector (2048 bytes each).
            let bi_off = boot_image_sector as usize * 0x800;
            // Load enough sectors to cover the boot image. For isolinux,
            // the BIOS loads the specified number of 512-byte sectors.
            let load_size = (boot_image_sectors as usize * 512).min(0x8000); // cap at 32KB
            // But the data in the ISO is in 2048-byte sectors. We need to
            // read from the ISO's 2048-byte sectors and extract 512-byte
            // virtual sectors.
            let mut boot_data = Vec::with_capacity(load_size);
            let mut remaining = load_size;
            let mut iso_offset = bi_off;
            while remaining > 0 && iso_offset < disk_file.len() {
                let chunk_end = (iso_offset + 0x800).min(disk_file.len());
                let chunk = &disk_file[iso_offset..chunk_end];
                let take = chunk.len().min(remaining);
                boot_data.extend_from_slice(&chunk[..take]);
                remaining -= take;
                iso_offset += 0x800;
            }
            println!(
                "beemu: El Torito boot image at ISO sector {}, {} bytes loaded",
                boot_image_sector, boot_data.len()
            );
            boot_data
        } else {
            // Raw disk image: load the first 512 bytes (MBR).
            println!("beemu: raw disk image, loading MBR from sector 0");
            disk_file[..512.min(disk_file.len())].to_vec()
        };

        if boot_code.len() < 512 {
            eprintln!("beemu: boot code too small ({} bytes)", boot_code.len());
            std::process::exit(1);
        }

        // Load the boot code into memory at 0x7C00.
        let load_len = boot_code.len().min(0x8000); // cap at 32KB
        bus.load_ram(MBR_LOAD, &boot_code[..load_len]);

        // Populate the real-mode IVT with BIOS handler stubs.
        // ISOLINUX's bounce code reads the IVT to find BIOS handler addresses,
        // then jumps to them directly (not via INT). We need real handler
        // code at those addresses that executes the corresponding INT and IRETs.
        // Our BiosHandler intercepts the INT and handles it in Rust.
        //
        // We place the stubs at 0xF000:0x0000 + (vector * 4). Each stub is:
        //   INT n    ; 2 bytes (CD xx)
        //   IRET     ; 1 byte (CF)
        //   Total: 3 bytes per stub.
        // The IVT entry for vector N points to 0xF000:(N * 4).
        for vec in 0..256u32 {
            let stub_ip = (vec * 4) as u16;
            let ivt_addr = vec * 4;
            // Write IVT entry: IP=stub_ip, CS=0xF000
            let ivt_entry = [
                (stub_ip & 0xFF) as u8,
                (stub_ip >> 8) as u8,
                0x00, // CS low = 0x00
                0xF0, // CS high = 0xF0
            ];
            bus.load_ram(ivt_addr as u64, &ivt_entry);
            // Write the stub at 0xF000:stub_ip = physical 0xF0000 + stub_ip
            let stub_phys = 0xF0000u64 + stub_ip as u64;
            let stub_code = [0xCD, vec as u8, 0xCF]; // INT n; IRET
            bus.load_ram(stub_phys, &stub_code);
        }

        // Set real-mode entry state (BIOS standard).
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = MBR_LOAD;
        cpu.regs.seg.ds = 0;
        cpu.regs.seg.es = 0;
        cpu.regs.seg.ss = 0;
        cpu.regs.set_gpr16(4, 0x7C00); // SP
        // DL = boot drive number (0x80 for first disk, 0xE0 for CD).
        cpu.regs.set_gpr8(2, if is_iso { 0xE0 } else { 0x80 });
    } else {
        is_iso = false;
        // Boot the built-in Phase 3 kernel.
        assert!(PHASE3_MBR.len() == 512, "built-in MBR must be 512 bytes");
        bus.load_ram(MBR_LOAD, PHASE3_MBR);

        // Set up PAE page tables for long mode (identity-map first 2MB).
        let pml4e = (0x11000u64 | 0x03).to_le_bytes();
        let pdpe = (0x12000u64 | 0x03).to_le_bytes();
        let pde = (0x83u64).to_le_bytes();
        bus.load_ram(0x10000, &pml4e);
        bus.load_ram(0x11000, &pdpe);
        bus.load_ram(0x12000, &pde);

        cpu.regs.seg.cs = 0;
        cpu.regs.rip = MBR_LOAD;
        cpu.regs.seg.ds = 0;
        cpu.regs.seg.es = 0;
        cpu.regs.seg.ss = 0;
        cpu.regs.set_gpr16(4, 0x7C00); // SP
    }

    // Install BIOS services (INT 10h, 11h, 12h, 13h, 15h, 16h, IRQs).
    let ram_size_for_bios = ram_size;
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), ram_size_for_bios);
    if booting_disk {
        let disk_copy = std::fs::read(disk_path.unwrap()).unwrap_or_default();
        let disk_is_iso = disk_copy.len() >= 0x8801
            && &disk_copy[0x8001..0x8006] == b"CD001";
        bios.set_disk(disk_copy, disk_is_iso);
    }
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut clock = VirtualClock::new();

    // Initialize the PIC.
    {
        use beemu_devices::pic::{ICW1_ICW4, ICW4_8086};
        let mut p = pic.borrow_mut();
        p.pio_write(0, 1, ICW1_ICW4 as u64);
        p.pio_write(1, 1, 0x08);
        p.pio_write(1, 1, ICW4_8086 as u64);
        p.pio_write(1, 1, 0x00);
    }

    // Program the PIT.
    {
        use beemu_devices::pit::MODE_CMD;
        let mut p = pit.borrow_mut();
        p.pio_write(MODE_CMD, 1, 0x34u64);
        p.pio_write(0x40, 1, 0x00);
        p.pio_write(0x40, 1, 0x01);
    }

    // Display: try SDL, fall back to terminal.
    let headless = env::var("BEEMU_HEADLESS").is_ok();
    let mut display = if headless {
        None
    } else {
        match Display::new() {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("beemu: SDL display unavailable ({e}); using terminal.");
                None
            }
        }
    };

    // Interactive run loop.
    let mut instructions: u64 = 0;
    let mut halted = false;
    let mut errored = false;
    let mut last_frame = Instant::now();
    let mut last_tick = Instant::now();
    let mut last_terminal_print = Instant::now();

    // Ring buffer for last N instructions before crash.
    let trace_buf: Rc<RefCell<std::collections::VecDeque<String>>> =
        Rc::new(RefCell::new(std::collections::VecDeque::with_capacity(2000)));
    let mut prev_cs: u16 = 0;

    loop {
        // 0. If errored, stop everything.
        if errored {
            break;
        }

        // 1. Deliver pending interrupts (only if not errored).
        if !errored && cpu.regs.get_flag(beemu_cpu::regs::IF) {
            let vec = lapic.borrow_mut().ack_interrupt()
                .or_else(|| pic.borrow_mut().ack_interrupt());
            if let Some(vec) = vec {
                let cs_before_int = cpu.regs().seg.cs;
                let rip_before_int = cpu.regs().rip;
                if let Err(e) = cpu.interrupt(&mut bus, &mut pio, vec) {
                    eprintln!("beemu: interrupt delivery error: {e}");
                    break;
                }
                let cs_after_int = cpu.regs().seg.cs;
                if cs_after_int != cs_before_int {
                    eprintln!("### INT CS CHANGED: {cs_before_int:#06x}->{cs_after_int:#06x} ### vec={:#04x} instr={instructions} rip_before={rip_before_int:#018x} rip_after={:#018x} cr0={:#010x}",
                        vec, cpu.regs().rip, cpu.regs().cr0);
                }
                halted = false;
            }
        }

        // 2. Execute a batch of instructions.
        // Sync A20 state from the shared Cell to the CPU.
        cpu.regs.a20_enabled = a20_state.get();
        if !halted {
            for _ in 0..BATCH_SIZE {
                if instructions >= MAX_INSTRUCTIONS {
                    eprintln!("beemu: instruction cap reached ({MAX_INSTRUCTIONS})");
                    halted = true;
                    break;
                }

                // Ring-buffer trace: always capture last 2000 instructions.
                // Also force-log when CS changes (to catch mode transitions).
                {
                    let rip = cpu.regs().rip;
                    let cs = cpu.regs().seg.cs;
                    let cs_changed = cs != prev_cs;
                    if cs_changed {
                        // Log a separator for the transition
                        let entry = format!(
                            "=== CS CHANGE: {}->{:#06x} === {instructions}: rip={rip:#018x} cr0={:#010x} flags={:#06x} ax={:#06x} bx={:#06x} sp={:#06x}",
                            prev_cs, cs, cpu.regs().cr0, cpu.regs().rflags & 0xFFFF,
                            cpu.regs().gpr16(0), cpu.regs().gpr16(3), cpu.regs().gpr16(4),
                        );
                        let mut buf = trace_buf.borrow_mut();
                        if buf.len() >= 2000 { buf.pop_front(); }
                        buf.push_back(entry);
                    }
                    prev_cs = cs;

                    let cs_base: u64 = if cpu.regs().protected_mode() {
                        cpu.regs().seg_cache.cs.base as u64
                    } else {
                        (cpu.regs().seg.cs as u64) << 4
                    };
                    let phys = cs_base + rip;
                    let b0 = beemu_mem::Bus::read8(&bus, phys);
                    let b1 = beemu_mem::Bus::read8(&bus, phys + 1);
                    let entry = format!(
                        "{instructions}: rip={rip:#018x} phys={phys:#010x} op={b0:02x}{b1:02x} cs={:#06x} ds={:#06x} es={:#06x} ss={:#06x} ax={:#06x} bx={:#06x} cx={:#06x} dx={:#06x} si={:#06x} di={:#06x} bp={:#06x} sp={:#06x} flags={:#06x} cr0={:#010x}",
                        cpu.regs().seg.cs, cpu.regs().seg.ds, cpu.regs().seg.es, cpu.regs().seg.ss,
                        cpu.regs().gpr16(0), cpu.regs().gpr16(3), cpu.regs().gpr16(1), cpu.regs().gpr16(2),
                        cpu.regs().gpr16(6), cpu.regs().gpr16(7), cpu.regs().gpr16(5), cpu.regs().gpr16(4),
                        cpu.regs().rflags & 0xFFFF, cpu.regs().cr0,
                    );
                    let mut buf = trace_buf.borrow_mut();
                    if buf.len() >= 2000 { buf.pop_front(); }
                    buf.push_back(entry);
                }

                // Verbose trace when BEEMU_TRACE is set.
                if std::env::var("BEEMU_TRACE").is_ok() {
                    let rip = cpu.regs().rip;
                    let b0 = beemu_mem::Bus::read8(&bus, rip);
                    let b1 = beemu_mem::Bus::read8(&bus, rip + 1);
                    eprintln!("TRACE {instructions}: rip={rip:#018x} op={b0:02x}{b1:02x} cs={:#06x} ax={:#06x} bx={:#06x} cx={:#06x} dx={:#06x} sp={:#010x} flags={:#06x}",
                        cpu.regs().seg.cs, cpu.regs().gpr16(0), cpu.regs().gpr16(3),
                        cpu.regs().gpr16(1), cpu.regs().gpr16(2), cpu.regs().rsp,
                        cpu.regs().rflags & 0xFFFF);
                }

                let cs_before = cpu.regs().seg.cs;
                let rip_before = cpu.regs().rip;
                // Detect reboot: RIP=0x7C00 and CS=0x0000 means ISOLINUX restarted
                if rip_before == 0x7C00 && cs_before == 0x0000 && instructions > 100000 {
                    eprintln!("=== REBOOT at instruction {instructions} (natural reset) ===");
                    errored = true;
                    break;
                }
                // Trace the checksum comparison at 0x85DF (ES: CMP EAX, [0x3ADC])
                if rip_before == 0x85DF && cs_before == 0x0000 {
                    let es_base: u64 = if cpu.regs().protected_mode() { cpu.regs().seg_cache.es.base as u64 } else { (cpu.regs().seg.es as u64) << 4 };
                    let cmp_addr = es_base + 0x3ADC;
                    let expected = beemu_mem::Bus::read32(&bus, cmp_addr);
                    let actual = cpu.regs().gpr32(0);
                    eprintln!("CHECKSUM CMP: EAX={actual:#010x} vs [ES:0x3ADC]={expected:#010x} (phys={cmp_addr:#010x}) CX={}", cpu.regs().gpr16(1));
                }

                match cpu.step(&mut bus, &mut pio, &mut clock) {
                    Ok(StopReason::Done) => {
                        // Check if CS changed during this step
                        let cs_after = cpu.regs().seg.cs;
                        if cs_after != cs_before {
                        let entry = format!(
                            "### CS CHANGED: {cs_before:#06x}->{cs_after:#06x} ### instr={instructions} rip_before={rip_before:#018x} rip_after={:#018x} cr0={:#010x} sp={:#06x} ds={:#06x} es={:#06x} ss={:#06x} flags={:#06x}",
                            cpu.regs().rip, cpu.regs().cr0, cpu.regs().gpr16(4),
                            cpu.regs().seg.ds, cpu.regs().seg.es, cpu.regs().seg.ss,
                            cpu.regs().rflags & 0xFFFF,
                        );
                        let mut buf = trace_buf.borrow_mut();
                        if buf.len() >= 2000 { buf.pop_front(); }
                        buf.push_back(entry.clone());
                        // Also print to stderr immediately so we get ALL CS changes
                        eprintln!("{entry}");
                    }
                        instructions += 1;
                    }
                    Ok(StopReason::Hlt) => {
                        halted = true;
                        break;
                    }
                    Err(CpuError::Unimplemented { ip, opcode, note }) => {
                        eprintln!(
                            "beemu: unimplemented @{ip:#018x}: opcode {opcode:#06x} ({note})"
                        );
                        eprintln!("=== LAST 200 INSTRUCTIONS BEFORE CRASH ===");
                        for line in trace_buf.borrow().iter() {
                            eprintln!("  {line}");
                        }
                        eprintln!("=== END TRACE ===");
                        errored = true;
                        break;
                    }
                    Err(e) => {
                        eprintln!("beemu: CPU error: {e}");
                        halted = true;
                        break;
                    }
                }
            }
        }

        // 2b. Handle fast reset via port 0x92.
        if reset_requested.get() {
            reset_requested.set(false);
            eprintln!("beemu: fast reset — reinitializing CPU to real mode");
            // Reset CPU to real mode entry state (BIOS reset vector).
            // RAM contents are preserved (ISOLINUX relies on this —
            // ldlinux.c32 stays loaded in high memory after reset).
            cpu.regs.cr0 = 0;
            cpu.regs.efer = 0;
            cpu.regs.seg.cs = 0;
            cpu.regs.rip = MBR_LOAD;
            cpu.regs.seg.ds = 0;
            cpu.regs.seg.es = 0;
            cpu.regs.seg.ss = 0;
            cpu.regs.set_gpr16(4, 0x7C00); // SP
            cpu.regs.set_gpr8(2, if is_iso { 0xE0 } else { 0x80 }); // DL
            cpu.regs.rflags = 0x0002;
            cpu.regs.set_flag(beemu_cpu::regs::IF, true);
            cpu.regs.a20_enabled = true;
            cpu.tlb.flush();
            // Invalidate all segment caches.
            for i in 0..6u8 {
                cpu.regs.seg_cache_mut(i).valid = false;
            }
            halted = false;
            // Re-populate IVT stubs (they might have been overwritten).
            for vec in 0..256u32 {
                let stub_ip = (vec * 4) as u16;
                let ivt_entry = [
                    (stub_ip & 0xFF) as u8,
                    (stub_ip >> 8) as u8,
                    0x00, 0xF0,
                ];
                bus.load_ram((vec * 4) as u64, &ivt_entry);
                let stub_phys = 0xF0000u64 + stub_ip as u64;
                let stub_code = [0xCD, vec as u8, 0xCF];
                bus.load_ram(stub_phys, &stub_code);
            }
        }

        // 3. Tick timers.
        let now = Instant::now();
        let elapsed = now.duration_since(last_tick);
        last_tick = now;
        let elapsed_nanos = elapsed.as_nanos() as u64;
        pit.borrow_mut().tick(elapsed_nanos);
        lapic.borrow_mut().tick(elapsed_nanos);
        hpet.borrow_mut().tick(elapsed_nanos);

        // 4. Poll host events.
        let mut should_quit = false;
        if let Some(d) = &mut display {
            for ev in d.poll_events() {
                match ev {
                    InputEvent::Quit => should_quit = true,
                    InputEvent::KeyDown(sc) => {
                        kbc.borrow_mut().push_scancode(sc);
                    }
                    InputEvent::KeyUp(sc) => {
                        kbc.borrow_mut().push_scancode(sc);
                    }
                }
            }
        }

        // 5. Render.
        if let Some(d) = &mut display {
            if now.duration_since(last_frame) >= FRAME_INTERVAL {
                d.present(&vga.borrow());
                last_frame = now;
            }
        } else if headless
            && now.duration_since(last_terminal_print) >= Duration::from_secs(5) {
                run_terminal(&vga.borrow());
                last_terminal_print = now;
            }

        if should_quit {
            break;
        }

        // 6. Sleep if halted with no pending interrupts.
        if halted && !pic.borrow().pending_irqs() && lapic.borrow().pending_vector.is_none() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // Final screen dump.
    if headless {
        run_terminal(&vga.borrow());
    }

    println!(
        "beemu: halted after {instructions} instructions, tsc={:#x}, rip={:#018x}",
        clock.tsc(),
        cpu.regs().rip
    );
}

/// System Control port A (port 0x92): A20 gate control + fast reset.
/// Bit 0 = A20 enable. Bit 1 = fast reset (resets the CPU).
struct A20Port {
    val: u8,
    a20_state: Rc<Cell<bool>>,
    reset_requested: Rc<Cell<bool>>,
}

impl A20Port {
    fn new(a20_state: Rc<Cell<bool>>) -> Self {
        Self {
            val: 0,
            a20_state,
            reset_requested: Rc::new(Cell::new(false)),
        }
    }
}

impl beemu_mem::Pio for A20Port {
    fn pio_read(&mut self, _port: u16, _len: u8) -> u64 {
        self.val as u64
    }
    fn pio_write(&mut self, _port: u16, _len: u8, val: u64) {
        let v = val as u8;
        let a20 = v & 1 != 0;
        let reset = v & 2 != 0;
        self.val = v;
        self.a20_state.set(a20);
        if reset {
            self.reset_requested.set(true);
            eprintln!("A20: RESET requested (port 0x92 = {:#04x})", v);
        }
    }
}
