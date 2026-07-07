//! beemu — the VM binary. Wires memory, devices, CPU, timing, and the host
//! display; loads the Phase-0 boot sector and runs it.
//!
//! Phase 0 model: run the guest to completion (until `HLT`), then display the
//! final framebuffer. Interactive concurrent mode arrives in Phase 1.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_cpu::{CpuBackend, CpuError, Interpreter, StopReason};
use beemu_gpu::{VgaText, VGA_TEXT_BASE, VGA_TEXT_LEN};
use beemu_host_ui as host_ui;
use beemu_mem::PhysBus;
use beemu_platform::MachineProfile;
use beemu_timing::VirtualClock;

/// Embedded Phase-0 boot sector, assembled from `firmware/mbr/hello.S` by
/// build.rs.
const HELLO_MBR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hello.bin"));

/// Real-mode MBR load address.
const MBR_LOAD: u64 = 0x7C00;
/// Safety cap so a runaway guest can't loop forever in the run loop.
const MAX_INSTRUCTIONS: u64 = 1_000_000;

fn main() {
    let profile = MachineProfile::intel_q370_coffee_lake();
    println!("beemu: target profile = {}", profile.name);

    assert!(
        HELLO_MBR.len() == 512,
        "MBR must be exactly 512 bytes, got {}",
        HELLO_MBR.len()
    );

    // 1 MiB of flat RAM.
    let mut bus = PhysBus::new(1024 * 1024);

    // VGA text device at 0xB8000; shared between the bus and the display.
    let vga: Rc<RefCell<VgaText>> = VgaText::shared();
    bus.register_mmio(VGA_TEXT_BASE, VGA_TEXT_LEN, vga.clone());

    // Load the MBR and set the BIOS-standard real-mode entry state.
    bus.load_ram(MBR_LOAD, HELLO_MBR);
    let mut cpu = Interpreter::new();
    cpu.regs.seg.cs = 0;
    cpu.regs.rip = MBR_LOAD;
    cpu.regs.seg.ds = 0;
    cpu.regs.seg.es = 0;
    cpu.regs.seg.ss = 0;
    cpu.regs.set_gpr16(4, 0x7C00); // SP

    let mut clock = VirtualClock::new();

    // Run to completion.
    let mut instructions: u64 = 0;
    let outcome: Result<StopReason, CpuError> = loop {
        if instructions >= MAX_INSTRUCTIONS {
            eprintln!("beemu: instruction cap reached ({MAX_INSTRUCTIONS}), halting.");
            break Ok(StopReason::Hlt);
        }
        match cpu.step(&mut bus, &mut clock) {
            Ok(StopReason::Done) => instructions += 1,
            Ok(StopReason::Hlt) => break Ok(StopReason::Hlt),
            Err(e) => break Err(e),
        }
    };

    match &outcome {
        Ok(StopReason::Hlt) => {
            println!(
                "beemu: guest halted after {instructions} instructions, tsc={:#x}, rip={:#06x}",
                clock.tsc(),
                cpu.regs().rip
            );
        }
        Ok(StopReason::Done) => {
            println!("beemu: run loop exited (Done) after {instructions} instructions");
        }
        Err(e) => {
            eprintln!("beemu: CPU error: {e}");
            eprintln!(
                "beemu: halted after {instructions} instructions, rip={:#06x}",
                cpu.regs().rip
            );
        }
    }

    // Show the framebuffer.
    host_ui::run(vga);
}
