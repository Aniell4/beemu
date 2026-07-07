# Phase 1 — Real-mode breadth + basic I/O

**Goal:** transform beemu from a "run-to-completion" demo into an interactive
machine with port I/O, serial output, timer interrupts, keyboard input, and
BIOS interrupt services — enough to boot a real MBR bootloader and read a
keystroke.

**Milestone:** a custom MBR boots, prints a prompt via INT 10h, waits for a
keystroke via INT 16h, echoes it back, and loops. The UART outputs debug
messages to the host terminal. The PIT fires IRQ 0 periodically.

## Scope

### New infrastructure

- **Port I/O (PIO)**: a `Pio` device trait and `PioBus` dispatcher (the I/O
  address space, separate from memory). `CpuBackend::step` gains a `&mut dyn
  PioBus` parameter. The CPU implements `IN`/`OUT` instructions.
- **Interrupt pipeline**: a `Pic` (8259A) device that collects IRQs from
  devices, prioritizes them, and presents interrupt vectors to the CPU. The
  run loop checks the PIC between instructions; when IF=1 and an IRQ is
  pending, it calls `cpu.interrupt(n, bus)` which does the real-mode INT
  sequence (push flags/CS/IP, load from IVT, clear IF/TF).
- **Wall-clock timing**: the `VirtualClock` gains wall-clock time
  (`std::time::Instant`) for device timers. The PIT fires at its configured
  rate in real time regardless of emulator speed. (TSC advancement remains
  instruction-count-based — that's a Phase 5 concern.)
- **Interactive run loop**: the vmm interleaves CPU execution with SDL event
  polling, PIT ticking, and display rendering (~60 fps). When the guest HLTs,
  the loop keeps ticking timers and checking for interrupts to wake it.

### New devices (all in `devices`, all implement `Pio` + `Device`)

- **16550 UART** (COM1, ports 0x3F8-0x3FF): serial output to host stdout.
  The primary debug channel. Writes to the data register (0x3F8) output a
  byte; the line status register (0x3FD) always reports transmit-ready.
- **8259A PIC** (master: 0x20-0x21, slave: 0xA0-0xA1): interrupt controller
  with 8 IRQ lines, masking, prioritization, EOI, and vector base. Also
  implements the `IrqController` trait (`ack_interrupt() -> Option<u8>`).
- **8253 PIT** (0x40-0x43): programmable interval timer. Channel 0 raises
  IRQ 0 at a configurable rate. Driven by wall-clock time via `tick(nanos)`.
- **8042 PS/2 KBC** (0x60 data, 0x64 status/command): keyboard controller.
  Host SDL key events → XT Set 1 scancodes → output buffer → IRQ 1. The guest
  reads port 0x60 to get scancodes.

### CPU additions

- `IN`/`OUT` (0xE4-0xE7, 0xEC-0xEF): port I/O with imm8 or DX port, AL/AX data.
- `IRET` (0xCF): pop IP, CS, flags (restores IF/TF).
- `PUSHF` (0x9C) / `POPF` (0x9D): push/pop RFLAGS.
- `LAHF` (0x9F) / `SAHF` (0x9E): load/store AH from/to low byte of flags.
- `XLAT` (0xD7): `[DS:BX+AL] -> AL` table lookup.
- Public `interrupt(n, bus)` method on `Interpreter` for external interrupt
  delivery.

### BIOS interrupt services

A built-in BIOS service layer that intercepts specific INT vectors and handles
them in Rust (the guest sees these as if a real BIOS ROM were present; a real
BIOS (SeaBIOS) can replace this later):

- **INT 10h** (video): AH=0x00 set mode, AH=0x0E teletype output (print char,
  advance cursor, scroll on overflow), AH=0x09 write char+attr at cursor.
- **INT 16h** (keyboard): AH=0x00 read key (blocks until available; returns
  scancode in AH, ASCII in AL), AH=0x01 check key (ZF=1 if none).

The VGA text device owns the cursor position (row, col) since the cursor is a
VGA hardware feature.

### Display refactor (`host-ui`)

`Display` struct with:
- `Display::new()` — create the SDL2 window.
- `Display::present(&VgaText)` — render the current VGA buffer (called ~60fps).
- `Display::poll_events() -> Vec<InputEvent>` — keyboard events + quit.
- Terminal fallback under `BEEMU_HEADLESS`.

### Keyboard mapping

SDL2 scancodes → XT Set 1 scancodes (make = scancode, break = scancode | 0x80).
Phase 1 covers basic keys: letters, digits, enter, space, escape, backspace,
tab, shift. Extended keys (arrows, etc.) deferred.

## Definition of done

- [ ] `cargo build` clean, `cargo test` green, `cargo clippy --all-targets` zero warnings.
- [ ] UART test: a guest program writes "Hello, UART!" to port 0x3F8; output appears on host stdout.
- [ ] PIC test: unit test for IRQ raising, prioritization, EOI, vector delivery.
- [ ] PIT test: unit test for countdown and IRQ firing at the correct rate.
- [ ] KBC test: unit test for scancode buffering and IRQ raising.
- [ ] CPU tests: IN/OUT, IRET, PUSHF/POPF, LAHF/SAHF, interrupt delivery.
- [ ] Interactive milestone: `cargo run` opens a window, the MBR prints a prompt, the user types a key and sees it echoed. `BEEMU_HEADLESS=1 cargo run` with scripted input works for CI.
- [ ] Commits in logical steps with descriptive messages.

## What Phase 1 does NOT do

- No protected mode, no paging (Phase 2).
- No disk I/O (Phase 2).
- No real BIOS firmware (SeaBIOS) — built-in BIOS services suffice for Phase 1.
- No CPUID/MSR tables (Phase 4).
- No anti-detection hardening (Phase 4-5).
- No extended keyboard scancodes (arrows, function keys beyond F1-F10).
