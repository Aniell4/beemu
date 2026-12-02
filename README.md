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

**Windows 10 runs under KVM, on beemu's own UEFI firmware, to the desktop and
in daily use**: online through the emulated Intel 82574L, with sound, USB
keyboard and an absolute USB pointer, a TPM 2.0 with measured boot, and
hibernation. The host's graphics card can be given to it (see *Graphics card
passthrough*). The detector [VMAware](https://github.com/kernelwernel/VMAware)
2.8.2 finds 2 of its 84 checks and concludes "Running on bare metal"; see
*Detection* for the two that remain.

The software interpreter, the original engine, boots Linux; that milestone is
below.

### The interpreter

Phase 3 — long mode / 64-bit. beemu supports full x86-64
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

### Under KVM

Under KVM the machine has `BEEMU_CPUS` processors (four by default, capped at
the host's count). The processor the guest finds is the host's, so an even
count is presented as cores of two threads each, as Hyper-Threading has them,
numbered the way the host's own processor numbers them; an odd count is
single-threaded cores. A processor that is idle halts inside the kernel and
costs the host nothing. `VMCALL` and `VMMCALL` raise the invalid-opcode fault
they raise on a processor with no hypervisor underneath, rather than being
answered.

The chipset's DMA remapping unit is fitted and described in a DMAR table.
The cards that do DMA are in its device scopes and their accesses are
translated through the guest's second-level page tables with the device's own
requester identifier; a passed-through card is left out, because the host's
unit resolves its DMA already. The unit's power and thermal registers, the
branch-trace registers, the platform identity and the power meters are
answered by the machine as the processor does — including faulting on the
registers that do not exist, and on the paravirtual registers a bare
processor has no handler for. The processor's own CPUID leaves for power,
frequency and monitor support are put back where the kernel cleared them.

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

`--resolution WxH` sets the mode the firmware starts the display in; `host`
(the default) is the host monitor's, as a board starts in its monitor's
preferred mode. `--network beemu0` (the only interface used) or
`--no-network`. `--passthrough 0000:01:00.0` gives the machine that host PCI
device; `none` gives it none.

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

A machine with a display opens its own native window when it powers on, and
the dashboard can open one for any running machine. The pointer is absolute,
so the guest's cursor is where the host's is; Ctrl+Alt+Enter toggles full
screen.

### Graphics card passthrough

A machine's `passthrough` setting gives it a host PCI device through VFIO: in
practice the graphics card, which the guest then drives with the vendor's own
driver (NVIDIA's, for a GeForce). It sits behind a chipset root port at
00:1B.0, on bus 04, with all of guest memory mapped for its DMA and its
interrupts delivered by the kernel. The device must be bound to `vfio-pci` on
the host before the machine starts, which means booting the host so that its
own driver never takes it. The beemu window still shows the emulated display,
not the card's outputs.

### Detection

What VMAware 2.8.2 still finds, and why:

- **Virtual GPU.** It asks whether the primary display supports gamma ramps;
  the emulated display runs Windows' Basic Display driver, which does not.
  With a monitor on a passed-through card, the card would be primary.
- **Timing.** It times `CPUID` against a fence sequence, using a counting
  thread on another processor as its clock. On Intel processors `CPUID`
  always leaves the guest under VT-x, and the round trip alone costs more
  than the check allows (measured: 25.8 times the reference, against a limit
  of 2.75). Its clock is not the TSC, so adjusting the guest's TSC does not
  hide it. Every hypervisor on Intel hardware is found by this check.

A different form of the same probe — pairing `CPUID` with `RDTSC` — is what
`scripts/host-kvm/cpuid-timing.patch` answers. The host TSC a nested guest
spends on its own `CPUID` round trip is taken out of that guest's clock, so
the instruction stops being visible through the TSC. The compensation is per
entry, not an accumulating correction, so the guest's clock still tracks
wall time; the fixed part of the exit is a module parameter,
`lab_cpuid_cost`, because the handler cannot measure the exit around itself.

Two checks pass only with a patched host KVM: an Intel processor that
single-steps onto a hardware breakpoint reports both causes in DR6, and the
`CPUID`/`RDTSC` pairing has the round trip taken out of the guest's clock.
`scripts/host-kvm/build.sh` rebuilds the running Ubuntu kernel's KVM modules
from Ubuntu's own source with those changes, and installs them for that
kernel only. After a kernel update, run it again (`--load` reloads KVM when
no machine is running; `--remove` returns to the stock modules).
