# beemu

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.webp">
    <img src="docs/logo.webp" width="280" alt="The beemu logo: an angry bee in front of a gear, between the words BEE and EMU">
  </picture>
</p>

**beemu** (bee emulator) is a from-scratch, full-system x86-64 virtual machine written in Rust.

The name is a homage to [Beemo](https://beemo.gg/), the Discord bot by
[ayubun](https://github.com/ayubun).

The source lives at [rate.pp.ua/Aniell4/beemu](https://rate.pp.ua/Aniell4/beemu)
and is mirrored at [github.com/Aniell4/beemu](https://github.com/Aniell4/beemu).
The project page is [aniell4.dev/projects/beemu](https://aniell4.dev/projects/beemu/).

## Goals

- **Full x86-64 emulation** — real mode → protected mode → long mode, capable of booting Linux and ultimately Windows.
- **Hardware fidelity** — a guest should not be able to tell beemu from the real PC it models. This is what malware analysis needs, since evasive samples look for a virtual machine before they do anything, and it is the hardest test of how well the hardware is modelled. Every fingerprint (CPUID, MSRs, SMBIOS/DMI, ACPI, PCI device IDs, MAC OUI, disk model strings, VBIOS, timing) is driven by a single coherent `MachineProfile` and checked against deep timing/quirk analysis; *Detection* has the measurements.
- **No VM escape** — under the software engines the guest physically cannot touch host memory; the host is never a resource the guest can address. Under KVM, and with a passed-through card, the boundary is the processor's and the IOMMU's, as for any hardware-assisted VM.
- **Learn systems architecture** — built ground-up, not derived from QEMU/Bochs/Hyper-V. Reference implementations are read for understanding, never copied.

## Non-goals

- Paravirtualization (virtio devices are detectable and avoided).
- Maximum performance at the cost of fidelity. The software engines stay as the reference; under KVM an exit is made cheaper only where the guest still sees the answers a bare processor gives.
- Running as a Type-2 hypervisor on a host it does not own.
- Tooling aimed at a particular product. beemu models a machine and is measured against open detectors; what runs in the guest is not its subject.

## Design summary

| Axis | Decision |
|---|---|
| Language | Rust (memory safety eliminates whole classes of VM-escape bugs in device emulation) |
| Emulation | **Hybrid**, as swappable `CpuBackend` implementations: the software interpreter (the reference, and the definition of correct behaviour), beemu's own block translator, and the processor itself through KVM |
| Target ISA | x86-64 (long-mode legacy path required for Windows) |
| Target machine | Intel Q370 chipset / Coffee Lake (see `docs/MACHINE_PROFILE.md`) |
| Firmware | beemu's own: a legacy BIOS, and a UEFI written from scratch in `crates/uefi` (KVM only) |
| GPU | A VESA framebuffer via a `GpuBackend` trait seam, or the host's graphics card passed through with VFIO; Vulkan translation later |
| Fidelity | Timing and hardware quirks modelled deeply enough that open VM detectors find nothing, and measured (see *Detection*) |

See `docs/` for the full plan:
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — subsystems, seams, crate layout
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — phased milestones from "HELLO" to "Windows + 3D"
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — locked design decisions and rationale
- [`docs/MACHINE_PROFILE.md`](docs/MACHINE_PROFILE.md) — the single source of truth for the fake-real machine identity

## Status

**Windows 10 runs under KVM, on beemu's own UEFI firmware, to the desktop and
in daily use**: online through the emulated Intel 82574L, with sound, USB
keyboard and an absolute USB pointer, a TPM 2.0 with measured boot, and
hibernation. **Windows 11 boots too**, with the chipset's DMA remapping unit
fitted, and with `--vbs on` Windows' own hypervisor launches and VBS runs
inside the guest (this needs the patched host KVM; see *Host KVM patches*).
The host's graphics card can be given to it (see *Graphics card
passthrough*), and a disk may be an NVMe drive the firmware boots from.

Measured on 3 December 2026 with Windows 11, VBS and memory integrity running
(properties {1,2,3,7}) and a GTX 1050 Ti passed through: Windows reaches
logon in 82 s (170 to 250 s before the nested-exit work), `CPUID` costs about
3,200 cycles in the guest (27,000 before), the guest clock is exact against
the host, and the detector [VMAware](https://github.com/kernelwernel/VMAware)
2.8.2 found 1 of its 84 checks. On 5 December, with the guest's display
coming from the passed-through card itself, it finds none of the 84 and
concludes "Running on bare metal"; see *Detection*.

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

Further options:

| Option | What it does |
|---|---|
| `--nvme path[:size[:ro]]` | An NVMe drive in an M.2 slot, which is the disk the machine boots. `--sata` and `--disk` take the same form |
| `--vbs on` | The guest runs Windows' hypervisor for VBS/HVCI. The host's CPUID timing compensation is switched off for it, because the secure kernel's TSC synchronisation does not survive the compensated clock |
| `--monitor <edid file>` | A monitor for the passed-through card to find on its HDMI port, for a card with nothing plugged in or with dead ports. Without one its driver lights no display |
| `--card-screen on` | Show what the passed-through card itself is showing, at the card's own resolution and rate, in place of the firmware display's picture |
| `--pin-cpus on` | Give each guest processor a host processor of its own, in pairs that share a core as the guest is told they do |
| `--keyboard-like vid:pid`, `--mouse-like vid:pid` | Model the machine's keyboard and mouse on ones plugged into this host: the same descriptors and reports, read from the host at each start |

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
own driver never takes it. By default the beemu window shows the emulated
display.

`--monitor <edid file>` gives a card with dead or empty ports a monitor to
find. The driver looks for one by working the port's two data-channel wires
through a register; beemu answers that register with a model of the monitor's
end (`crates/vmm/src/ddc.rs`) and reads the hot-plug line as plugged. Nothing
is installed in the guest. Worked out on a GTX 1050 Ti: with an EDID for
1920x1080 at 240 Hz, Windows reports the card driving that mode.

`--card-screen on` shows the card's own picture in the window. The frame on
screen is copied off the card through a channel of beemu's own on the card's
copy engine, in about three milliseconds, and the pointer is taken from the
register the driver writes it to. It needs nothing in the guest, and it shows
the screens nothing running in the guest may capture, such as a UAC prompt or
the logon screen. NVIDIA cards only.

### Frames from a program in the guest

Without a passed-through card's picture, the guest's screen is the basic
display adapter's, sixty frames a second however fast a program draws. A
program in the guest that has frames sooner can hand them to the window:
it keeps them in locked memory with a tag at the start of each page, and
beemu, which maps all guest memory already, finds the pages by their tags.
`guest/beemufb` is the writing end and a test picture; `guest/obs-beemu` is an
OBS output plugin built on it. The sender also reports the pointer's place
and shape, so the window draws the pointer over whatever frame it has.

### Detection

On 5 December 2026 VMAware 2.8.2 finds 0 of its 84 checks and concludes
"Running on bare metal". That run was Windows 11 with VBS and memory
integrity configured on, a GTX 1050 Ti passed through, the guest's display
coming from the card (`--monitor`, `--card-screen`), and the patched host KVM
loaded. It is a result for that configuration, not for every way of running
beemu.

The two checks it found on 2 December, and what became of them:

- **Virtual GPU.** It asks whether the primary display supports gamma ramps;
  the emulated display runs Windows' Basic Display driver, which does not.
  With `--monitor` the passed-through card has a monitor and is the primary
  display, so the real card's driver answers. Not found on 5 December. A
  machine shown through the emulated display should still be found by it.
- **Timing.** It times `CPUID` against a fence sequence, using a counting
  thread on another processor as its clock, so adjusting the guest's TSC does
  not hide it. On 2 December the round trip measured 25.8 times the
  reference, against a limit of 2.75. Every measurement in the commit log
  since `db-passthrough.patch` (3 December) no longer finds it; `CPUID` in
  the guest went from about 27,000 cycles to about 3,200 over the same work.

A different form of the same probe — pairing `CPUID` with `RDTSC` — is what
`scripts/host-kvm/cpuid-timing.patch` answers. The host TSC a nested guest
spends on its own `CPUID` round trip is taken out of that guest's clock, so
the instruction stops being visible through the TSC. The compensation is per
entry, not an accumulating correction, so the guest's clock still tracks
wall time; the fixed part of the exit is a module parameter,
`lab_cpuid_cost`, because the handler cannot measure the exit around itself.

Three checks pass only with a patched host KVM: an Intel processor that
single-steps onto a hardware breakpoint reports both causes in DR6; the
`CPUID`/`RDTSC` pairing has the round trip taken out of the guest's clock;
and a single-stepped instruction, which VMAware times against a
software-raised exception, costs the same as on a processor (ratio 1.01,
from 6.5) because the guest's `#DB` is delivered natively.
`scripts/host-kvm/build.sh` rebuilds the running Ubuntu kernel's KVM modules
from Ubuntu's own source with those changes, and installs them for that
kernel only. After a kernel update, run it again (`--load` reloads KVM when
no machine is running; `--remove` returns to the stock modules).

### Host KVM patches

`scripts/host-kvm/` holds the changes `build.sh` applies:

| Patch | What it is for |
|---|---|
| `00-mbec-backport.patch` | Nested MBEC (Paolo Bonzini's series, rebased onto Ubuntu's 7.0). Without it Hyper-V emulates MBEC for HVCI and every system call faults to it |
| `singlestep-breakpoint.patch` | A single step onto a hardware breakpoint reports both causes in DR6 |
| `cpuid-timing.patch` | The `CPUID` round trip taken out of a nested guest's clock. Switched off for a `--vbs` guest |
| `db-passthrough.patch` | The guest's `#DB` delivered natively |
| `tune-nested-exits.patch` | Under Windows' own hypervisor, L0 answers what L1 has been seen to answer the same way (`CPUID`, side-effect-free `RDMSR`, descriptor stores, one port read), keeps the guest's performance counters loaded between exits, and makes the round trip itself cheaper |

**What these give up on the host.** Each is a module parameter, so each can
be put back:

- `db-passthrough.patch` removes the interception that guarded against
  CVE-2015-8104, a hostile guest wedging a host core. `lab_db_passthrough=0`
  restores it.
- `tune-nested-exits.patch` leaves out the IBPB on each L2-to-L1 exit
  (`lab_nested_ibpb`, off), which removes L1's branch-injection protection
  from its own guest.
- `build.sh` changes two host settings that persist across reboots:
  `/etc/modprobe.d/beemu-kvm.conf` loads `kvm_intel` with
  `enable_mediated_pmu=1`, and `/etc/sysctl.d/60-beemu-kvm.conf` turns the
  NMI watchdog off, which gives up the host's hard-lockup detector. While a
  machine runs, host `perf` cannot profile guest time.

`build.sh --remove` returns to the stock modules and undoes both settings.
Only run guests you trust on a host patched this way.
