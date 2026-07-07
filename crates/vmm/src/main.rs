//! beemu — the VM binary. Wires memory, devices, CPU, timing, and the host
//! display into an interactive machine.
//!
//! Phase 1 run loop: interleaves CPU execution with SDL event polling, PIT
//! ticking, and display rendering (~60 fps). When the guest HLTs, the loop
//! keeps ticking timers and checking for interrupts to wake it.

mod bios;

use std::cell::RefCell;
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

/// Embedded Phase-3 kernel: 64-bit long-mode test with LAPIC.
const PHASE3_MBR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/phase3.bin"));

/// Real-mode MBR load address.
const MBR_LOAD: u64 = 0x7C00;

/// Safety cap per batch of instructions before yielding to the event loop.
const BATCH_SIZE: u64 = 10_000;
/// Safety cap so a runaway guest can't loop forever.
const MAX_INSTRUCTIONS: u64 = 100_000_000;
/// Target frame rate for display updates.
const FRAME_INTERVAL: Duration = Duration::from_millis(16);

fn main() {
    let profile = MachineProfile::intel_q370_coffee_lake();
    println!("beemu: target profile = {}", profile.name);
    println!("beemu: Phase 3 — 64-bit long mode, LAPIC, HPET");

    assert!(
        PHASE3_MBR.len() == 512,
        "MBR must be exactly 512 bytes, got {}",
        PHASE3_MBR.len()
    );

    // 4 MB of RAM (enough for page tables and MMIO regions).
    let mut bus = PhysBus::new(4 * 1024 * 1024);

    // VGA text device at 0xB8000.
    let vga: Rc<RefCell<VgaText>> = VgaText::shared();
    bus.register_mmio(VGA_TEXT_BASE, VGA_TEXT_LEN, vga.clone());

    // Port I/O bus with all Phase 1 devices.
    let mut pio = PioBusImpl::new();

    // PIC (interrupt controller) — shared so other devices can raise IRQs.
    let pic: Rc<RefCell<Pic>> = Rc::new(RefCell::new(Pic::new()));
    // Register PIC at its I/O ports (command=0x20, data=0x21).
    pio.register(0x20, 2, pic.clone());

    // UART (serial port COM1 at 0x3F8).
    let uart: Rc<RefCell<Uart16550>> = Rc::new(RefCell::new(Uart16550::com1()));
    pio.register(0x3F8, 8, uart.clone());

    // PIT (programmable interval timer at 0x40).
    let pit: Rc<RefCell<Pit>> = Rc::new(RefCell::new(Pit::new(pic.clone())));
    pio.register(0x40, 4, pit.clone());

    // KBC (keyboard controller at 0x60-0x64).
    let kbc: Rc<RefCell<Kbc8042>> = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    pio.register(0x60, 5, kbc.clone());

    // PCI host bridge (config space at 0xCF8/0xCFC).
    let pci_hb: Rc<RefCell<PciHostBridge>> = Rc::new(RefCell::new(PciHostBridge::new()));
    pci_hb.borrow_mut().register(Box::new(IntelHostBridge::new()));
    pio.register(0xCF8, 1, pci_hb.clone()); // config address
    pio.register(0xCFC, 4, pci_hb.clone()); // config data

    // IDE/ATA controller (primary, ports 0x1F0-0x1F7 + 0x3F6).
    // 16 MB disk image (32768 sectors).
    let ide: Rc<RefCell<IdeController>> =
        Rc::new(RefCell::new(IdeController::with_size(32768)));
    pio.register(0x1F0, 8, ide.clone());
    pio.register(0x3F6, 1, ide.clone());

    // Local APIC (MMIO at 0xFEE00000).
    let lapic: Rc<RefCell<Lapic>> = Rc::new(RefCell::new(Lapic::new()));
    bus.register_mmio(Lapic::BASE, 0x1000, lapic.clone());

    // I/O APIC (MMIO at 0xFEC00000).
    let ioapic: Rc<RefCell<IoApic>> = Rc::new(RefCell::new(IoApic::new(lapic.clone())));
    bus.register_mmio(IoApic::BASE, 0x1000, ioapic.clone());

    // HPET (MMIO at 0xFED00000).
    let hpet: Rc<RefCell<Hpet>> = Rc::new(RefCell::new(Hpet::new(ioapic.clone())));
    bus.register_mmio(Hpet::BASE, 0x1000, hpet.clone());

    // Load the MBR and set the BIOS-standard real-mode entry state.
    bus.load_ram(MBR_LOAD, PHASE3_MBR);

    // Set up PAE page tables for long mode (identity-map first 2MB).
    // PML4 at 0x10000, PDP at 0x11000, PD at 0x12000.
    let pml4e = (0x11000u64 | 0x03).to_le_bytes();
    let pdpe = (0x12000u64 | 0x03).to_le_bytes();
    let pde = (0x83u64).to_le_bytes(); // 2MB page, P=1, R/W=1, PS=1
    bus.load_ram(0x10000, &pml4e);
    bus.load_ram(0x11000, &pdpe);
    bus.load_ram(0x12000, &pde);
    let mut cpu = Interpreter::new();
    cpu.regs.seg.cs = 0;
    cpu.regs.rip = MBR_LOAD;
    cpu.regs.seg.ds = 0;
    cpu.regs.seg.es = 0;
    cpu.regs.seg.ss = 0;
    cpu.regs.set_gpr16(4, 0x7C00); // SP

    // Install BIOS services (INT 10h, INT 16h, timer/keyboard IRQs).
    let bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone());
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut clock = VirtualClock::new();

    // Initialize the PIC: vector base 0x08, unmask IRQ 0 (timer) and IRQ 1 (keyboard).
    {
        use beemu_devices::pic::{ICW1_ICW4, ICW4_8086};
        let mut p = pic.borrow_mut();
        p.pio_write(0, 1, ICW1_ICW4 as u64); // ICW1
        p.pio_write(1, 1, 0x08); // ICW2: vector base 0x08
        p.pio_write(1, 1, ICW4_8086 as u64); // ICW4: 8086 mode
        p.pio_write(1, 1, 0x00); // OCW1: unmask all IRQs
    }

    // Program the PIT: channel 0, mode 2 (rate generator), reload ~65536
    // (~18.2 Hz, the classic PC timer tick).
    {
        use beemu_devices::pit::MODE_CMD;
        let mut p = pit.borrow_mut();
        // Control word: ch0, access=3 (lobyte+hibyte), mode 2, binary.
        p.pio_write(MODE_CMD, 1, 0x34u64);
        p.pio_write(0x40, 1, 0x00); // Low byte of reload
        p.pio_write(0x40, 1, 0x01); // High byte of reload (0x0100 = 256)
        // This gives ~4660 Hz (1193182/256), fast enough for interactive testing.
    }

    // Display: try SDL, fall back to terminal.
    let headless = std::env::var("BEEMU_HEADLESS").is_ok();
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
    let mut last_frame = Instant::now();
    let mut last_tick = Instant::now();
    let mut last_terminal_print = Instant::now();

    loop {
        // 1. Deliver pending interrupts (if IF=1 and not halted by error).
        // Check both the LAPIC and the PIC for pending interrupts.
        if cpu.regs.get_flag(beemu_cpu::regs::IF) {
            let vec = lapic.borrow_mut().ack_interrupt()
                .or_else(|| pic.borrow_mut().ack_interrupt());
            if let Some(vec) = vec {
                if let Err(e) = cpu.interrupt(&mut bus, &mut pio, vec) {
                    eprintln!("beemu: interrupt delivery error: {e}");
                    break;
                }
                halted = false;
            }
        }

        // 2. Execute a batch of instructions (unless halted).
        if !halted {
            for _ in 0..BATCH_SIZE {
                if instructions >= MAX_INSTRUCTIONS {
                    eprintln!("beemu: instruction cap reached ({MAX_INSTRUCTIONS})");
                    halted = true;
                    break;
                }
                match cpu.step(&mut bus, &mut pio, &mut clock) {
                    Ok(StopReason::Done) => instructions += 1,
                    Ok(StopReason::Hlt) => {
                        halted = true;
                        break;
                    }
                    Err(CpuError::Unimplemented { ip, opcode, note }) => {
                        eprintln!(
                            "beemu: unimplemented @{ip:#06x}: opcode {opcode:#06x} ({note})"
                        );
                        halted = true;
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

        // 3. Tick timers by elapsed wall-clock time.
        let now = Instant::now();
        let elapsed = now.duration_since(last_tick);
        last_tick = now;
        let elapsed_nanos = elapsed.as_nanos() as u64;
        pit.borrow_mut().tick(elapsed_nanos);
        lapic.borrow_mut().tick(elapsed_nanos);
        hpet.borrow_mut().tick(elapsed_nanos);

        // 4. Poll host events (keyboard, quit).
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

        // 5. Render the display (~60 fps).
        if let Some(d) = &mut display {
            if now.duration_since(last_frame) >= FRAME_INTERVAL {
                d.present(&vga.borrow());
                last_frame = now;
            }
        } else if headless {
            // In headless mode, print the screen periodically (every 2 seconds).
            if now.duration_since(last_terminal_print) >= Duration::from_secs(2) {
                run_terminal(&vga.borrow());
                last_terminal_print = now;
            }
        }

        if should_quit {
            break;
        }

        // 6. If halted and no interrupts pending, sleep briefly to avoid
        //    burning 100% CPU.
        if halted && !pic.borrow().pending_irqs() && lapic.borrow().pending_vector.is_none() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // Final screen dump.
    if headless {
        run_terminal(&vga.borrow());
    }

    println!(
        "beemu: halted after {instructions} instructions, tsc={:#x}, rip={:#06x}",
        clock.tsc(),
        cpu.regs().rip
    );
}
