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

Phase 3 — long mode / 64-bit: **in progress**. beemu now supports full x86-64
long mode: REX prefixes, 64-bit GPRs (RAX-R15), four-level paging (PML4→PDP→
PD→PT with 4KB/2MB/1GB pages), RIP-relative addressing, SYSCALL/SYSRET,
SWAPGS, LAPIC, IOAPIC, and HPET. A 64-bit kernel boots in long mode and
prints to VGA and serial. The next step is booting a real Linux kernel. See
[`docs/ROADMAP.md`](docs/ROADMAP.md) for the full plan.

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
