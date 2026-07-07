# beemu

**beemu** (bee emulator) is a from-scratch, full-system x86-64 virtual machine written in Rust.

## Goals

- **Full x86-64 emulation** — real mode → protected mode → long mode, capable of booting Linux and ultimately Windows.
- **Lowest detectability** — a guest should not be able to tell it is running in a VM. Every fingerprint (CPUID, MSRs, SMBIOS/DMI, ACPI, PCI device IDs, MAC OUI, disk model strings, VBIOS, timing) is driven by a single coherent `MachineProfile` and hardened against deep timing/quirk analysis.
- **No VM escape** — pure software emulation means the guest physically cannot touch host memory; the host is never a resource the guest can address.
- **Learn systems architecture** — built ground-up, not derived from QEMU/Bochs/Hyper-V. Reference implementations are read for understanding, never copied.

## Non-goals

- Paravirtualization (virtio devices are detectable and avoided).
- Maximum performance at the cost of stealth (a software JIT is preferred over VT-x for the stealthy fast path; VT-x is an optional less-stealthy toggle).
- Running as a Type-2 hypervisor on a host it does not own.

## Design summary

| Axis | Decision |
|---|---|
| Language | Rust (memory safety eliminates whole classes of VM-escape bugs in device emulation) |
| Emulation | **Hybrid**: pure software interpreter first (reference + stealthiest), software JIT (cranelift) and VT-x as swappable `CpuBackend` implementations later |
| Target ISA | x86-64 (long-mode legacy path required for Windows) |
| Target machine | Intel Q370 chipset / Coffee Lake (see `docs/MACHINE_PROFILE.md`) |
| Firmware | BIOS (SeaBIOS) first; UEFI added in Phase 6 for modern Windows |
| GPU | Framebuffer-only now via a `GpuBackend` trait seam; Vulkan translation later |
| Anti-detection | Deep timing/hardware-quirk evasion (research-grade) |

See `docs/` for the full plan:
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — subsystems, seams, crate layout
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — phased milestones from "HELLO" to "Windows + 3D"
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — locked design decisions and rationale
- [`docs/MACHINE_PROFILE.md`](docs/MACHINE_PROFILE.md) — the single source of truth for the fake-real machine identity

## Status

Phase 1 — real-mode I/O, interrupts, keyboard, serial: **done**. The VM now has
port I/O (IN/OUT), a 16550 UART (serial debug to stdout), an 8259A PIC
(interrupt controller), an 8253 PIT (wall-clock-driven timer), an 8042 PS/2
KBC (keyboard), BIOS INT 10h/16h services, and an interactive run loop. The
Phase 1 MBR prints a UART debug message, shows a VGA prompt, and waits for
keystrokes. See [`docs/ROADMAP.md`](docs/ROADMAP.md) for what's next (Phase 2:
protected mode / 32-bit).

## Prerequisites

- Rust (rustc/cargo, edition 2021).
- `nasm` — assembles the boot sector from source (build.rs).
- `libsdl2-dev` and `libsdl2-ttf-dev` — the display window (SDL2_ttf + a
  system monospace font such as DejaVu Sans Mono).

On Debian/Ubuntu: `sudo apt-get install nasm libsdl2-dev libsdl2-ttf-dev`.

## Build & run

```sh
cargo run                       # opens an SDL2 window showing the framebuffer
BEEMU_HEADLESS=1 cargo run      # headless: dumps the VGA text buffer to stdout
cargo test                      # decoder + interpreter unit tests
cargo clippy --all-targets      # zero warnings
```
