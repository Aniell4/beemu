# Phase 0 — Scaffold & first pixels

**Goal:** prove the end-to-end pipeline works — CPU fetch/decode/execute, memory, a VGA text-mode device, and a host display — by rendering "HELLO" from a hand-assembled MBR.

**Milestone:** a hand-assembled 512-byte MBR at 0x7C00 prints "HELLO" to the screen via the VGA text buffer at 0xB8000, shown in an SDL2 window (terminal fallback while SDL2 dev libs are absent).

## Scope (deliberately tiny)

- Cargo workspace with the initial crate set (see `ARCHITECTURE.md`). Empty crates are fine; we fill what Phase 0 needs.
- **Memory**: flat 1 MiB guest physical space. VGA text buffer (0xB8000–0xBFFFF) mapped to a `VgaText` device backing store; the rest is RAM.
- **CPU**: real mode only. Register file (GPRs + RFLAGS + segment registers + RIP + the bare minimum). A decoder for the ~20 instructions the boot sector uses. No paging, no segmentation enforcement beyond real-mode limits, no exceptions beyond `#UD` for an unimplemented opcode (we halt with a diagnostic).
- **Devices**: `Device` trait (mmio/pio/reset) + a `VgaText` device (16-color text, 80×25, cursor) at 0xB8000. This is the start of the GPU seam (later refactored into `gpu`).
- **Timing**: `VirtualClock` that advances a virtual TSC by retired-instruction count (plumbing for Phase 5; not yet calibrated).
- **Firmware**: a tiny inline BIOS stub (not SeaBIOS yet) that sets segment registers, points RIP at 0x7C00, and transfers control to a loaded MBR image.
- **Host UI**: SDL2 window rendering the 80×25 text buffer as a grid of glyphs. Terminal fallback (render the buffer to stdout) if SDL2 dev libs aren't installed.
- **vmm binary**: wires memory + cpu + vga + clock + ui; loads the MBR; runs the fetch-decode-execute loop until `HLT`.

## The boot sector

A 512-byte MBR (hand-assembled, committed under `firmware/mbr/hello.bin` with a build script or a small `.S` assembled by the host toolchain) that:
1. Sets up segment registers (real mode, CS=0).
2. Writes "HELLO" (with attribute bytes) to 0xB8000.
3. `HLT`s (or loops on `hlt`).

Built via `nasm`/`clang -f bin` from `hello.S`; the resulting `.bin` is embedded via `include_bytes!`.

## Instructions to implement (real mode, 16-bit default operand)

The minimum set to make the boot sector work, plus a few obviously-needed ones so Phase 1 doesn't start from zero:

- Data movement: `MOV r/m, imm`, `MOV r, r/m`, `MOV r/m, r`, `MOV r/m, sreg`, `XCHG`
- Arithmetic: `ADD`, `SUB`, `INC`, `DEC`, `CMP` (forms: r/m + r/imm)
- Logic: `AND`, `OR`, `XOR`, `TEST`
- Control: `JMP` (short/near), `Jcc` (rel8), `LOOP`, `HLT`, `CLI`, `STI`
- Stack: `PUSH`, `POP`
- Memory: `LEA`, plus direct memory operands (`mov [0xB8000], ax`)
- Prefixes: operand-size (0x66), address-size (0x67), segment overrides (0x26/2E/36/3E/64/65)

Each new encoding form gets a unit test in `cpu`.

## Definition of done

- [ ] Workspace builds: `cargo build` clean.
- [ ] `cargo run` loads `hello.bin`, executes it, and "HELLO" appears in the window/terminal.
- [ ] `cargo test` passes (decoder unit tests for every implemented instruction form).
- [ ] The `Device` trait, `CpuBackend` trait skeleton, `GpuBackend` trait skeleton, `VirtualClock`, and `MachineProfile` placeholder all exist with at least a stub — the seams are in place even if Phase 0 only uses a subset.
- [ ] One commit per logical step (workspace scaffold; memory+cpu skeleton; decoder; vga; boot sector; display; timing/profile stubs).

## What Phase 0 deliberately does NOT do

- No segmentation enforcement, no protected mode, no paging.
- No interrupts/exceptions beyond `#UD`-on-unknown-opcode (halt with diagnostic).
- No real BIOS (SeaBIOS comes in Phase 1).
- No keyboard, no serial, no PIT, no PIC.
- No disk.
- No CPUID/MSR tables (stubbed).
- No anti-detection hardening (the `MachineProfile` is a placeholder).

These all arrive in their named phases.
