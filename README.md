# beemu

**beemu** (bee emulator) is a from-scratch, full-system x86-64 virtual machine written in Rust.

The name is a homage to [Beemo](https://beemo.gg/), the Discord bot by
[ayubun](https://github.com/ayubun).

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

Phase 3 — long mode / 64-bit: **in progress**. beemu supports full x86-64
long mode: REX prefixes, 64-bit GPRs (RAX-R15), four-level paging (PML4→PDP→
PD→PT with 4KB/2MB/1GB pages), RIP-relative addressing, SYSCALL/SYSRET,
SWAPGS, SSE2, the x87 FPU, LAPIC, IOAPIC and HPET.

**A real Linux distribution boots from an ISO to a login prompt.** Nothing in
the path is borrowed: our own firmware reads the disc, parses the El Torito
boot record, and hands control to the image's own bootloader.

    cargo run --release -- alpine-virt-3.24.1-x86_64.iso

That runs the whole chain — firmware → El Torito → ISOLINUX → the Alpine 6.18
kernel → its initramfs → the ATAPI CD-ROM → package installation into a tmpfs
root → `switch_root` → OpenRC → a getty on `/dev/tty1`:

    Welcome to Alpine Linux 3.24
    Kernel 6.18.35-0-virt on x86_64 (/dev/tty1)

    localhost login:

The machine stays OS-agnostic: it boots what the disc contains and knows
nothing about Linux. An ISO is attached as an ATAPI CD-ROM and any other image
as an ATA disk, so a guest sees the medium it expects.

There is also an opt-in developer harness that loads a `bzImage` directly
through our implementation of the Linux/x86 boot protocol
(`crates/vmm/src/linux_boot.rs`), analogous to QEMU's `-kernel`. It skips the
firmware and bootloader, which makes a bug in guest userspace far quicker to
reproduce:

    BEEMU_KERNEL=vmlinuz-virt BEEMU_INITRD=initramfs cargo run --release -- disk.iso

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the plan and the debug environment
variables at the top of `crates/vmm/src/main.rs` (`BEEMU_TRACE`,
`BEEMU_PROGRESS`, `BEEMU_DUMP`, `BEEMU_WATCH`, `BEEMU_SYSLOG`, `BEEMU_IDEDBG`,
`BEEMU_KEYS`) for the tooling used to find the bugs along the way.

Under KVM the machine has `BEEMU_CPUS` processors (four by default, capped at
the host's count), presented as that many cores with Hyper-Threading off —
which a board's firmware can set up on real hardware. A processor that is
idle halts inside the kernel and costs the host nothing.

The machine has a TPM 2.0 (the chipset's firmware TPM, behind its CRB
interface) whose cryptography is done by `swtpm`, which needs to be installed
(`apt install swtpm swtpm-tools`). Each boot disk gets its own TPM, kept under
`~/.local/share/beemu/tpm/`. `BEEMU_TPM=off` leaves it out,
`BEEMU_TPM_STATE=<dir>` chooses where it is kept, and `BEEMU_TPMDBG` traces
every command and its result.

`BEEMU_FIRMWARE=uefi` gives the machine UEFI firmware instead of the BIOS:
beemu's own, written from scratch in `crates/uefi` and kept in a flash part
at the top of the address space, where the processor's first fetch lands. It
finds its disks and discs on the SATA controller, reads FAT, and boots
`\EFI\BOOT\BOOTX64.EFI` or whatever boot options the operating system has
written. Under KVM only, for now. `BEEMU_UEFIDBG` has it describe what it is
doing on the first serial port.

## Prerequisites

- Rust (rustc/cargo, edition 2021), and the bare-metal target the UEFI
  firmware is built for: `rustup target add x86_64-unknown-none`.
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

### Machines and the dashboard

A machine can be described on the command line instead of in variables:

```sh
beemu --name win --engine hardware --memory 4096 --cpus 4 --firmware uefi \
      --tpm on --secure-boot off --sata /vm/win.img:64 --headless [disc.iso]
```

Saved machines are `key = value` files in `~/.local/share/beemu/machines/`.
`beemu --dashboard` serves a page on `http://127.0.0.1:8642/` (`--port` to
change it) that lists them, starts them, shows each running machine's screen
live and takes keyboard and mouse input for it, presses its power and reset
buttons, edits its settings, and shows what it costs the host. Machines
started from a terminal appear there too: every running machine keeps a
control socket in `$XDG_RUNTIME_DIR/beemu/<pid>/` (protocol in
`crates/vmm/src/control.rs`). A machine started from the dashboard runs as its
own process and keeps running if the dashboard stops; its output goes to
`~/.local/share/beemu/machines/logs/`.
