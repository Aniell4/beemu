# Roadmap

Each phase ends in a visible, verifiable milestone. Phases are deliberately ordered so that every phase is real systems-arch learning and each milestone is demonstrable on its own.

Honest scale: reaching "Windows boots + 3D + deep timing evasion" is a multi-year effort. Phases 0–3 deliver visible wins fast (hello-world → Linux shell). Detailed per-phase plans live in `docs/phases/`.

---

## Phase 0 — Scaffold & first pixels

Cargo workspace, flat 1MB RAM, fetch-decode-execute in real mode, ~20 common instructions, minimal BIOS stub that jumps to a boot sector, VGA text-mode device (0xB8000) + SDL window (or terminal fallback while SDL2 dev libs are absent).

**Milestone:** a hand-assembled MBR prints "HELLO" to the screen. Proves CPU + mem + VGA + UI end-to-end.

## Phase 1 — Real-mode breadth + basic I/O

Broaden decoder, 8042 PS/2 keyboard, 16550 UART (serial = best debug channel ever), 8253 PIT, real-mode IVT + `INT n`, basic IRQ via PIC.

**Milestone:** boot a real MBR bootloader (e.g. MikeOS / SeaBIOS real-mode init), read a keystroke.

## Phase 2 — Protected mode / 32-bit

GDT/IDT, segment descriptors, CR0/CR3/CR4, 32-bit paging, full 8259A, ring 0–3, exceptions (#GP/#PF/#UD/#DF/#SS/#NP), PCI config space + first PCI device, IDE/ATA disk + tiny disk image.

**Milestone:** boot a small 32-bit kernel (osdev-style or KolibriOS) to a shell, reading from disk.

## Phase 3 — Long mode / 64-bit

PAE → 4-level paging, the full long-mode transition, REX prefixes, 64-bit insns, `syscall/sysret/swapgs`, LAPIC + IOAPIC (replaces PIC), HPET.

**Milestone:** boot a **real Linux kernel + initrd to a shell**, `uname -a`, `ls`. First big win.

## Phase 4 — Platform realism + anti-detection foundation

Stand up `MachineProfile` (Intel Q370 + i7-8700 + dGPU), generate coherent SMBIOS/DMI + ACPI (RSDP/XSDT/FADT/DSDT/MADT/HPET/MCFG) + MPTable + PCI IDs + MAC OUI + disk strings + VBIOS + CPUID leaves + MSR whitelist — all from the profile.

**Milestone:** Linux boots; `dmidecode`/`lscpu`/`lspci -nn` show a coherent real machine; a common anti-VM script reports "bare metal."

## Phase 5 — Deep timing & hardware-quirk evasion

Deterministic CPI-based TSC advance calibrated to profile CPU; APIC/HPET/PIT consistent with TSC; mask RDTSC/RDTSCP/rdpmc; model cache hierarchy enough for plausible Flush+Reload patterns (research-grade, iterative); instruction-cycle anomaly suppression (CPUID/INVD/etc.).

**Milestone:** timing-based detections (CPUID-cycle, RDTSC-delta analysis) return bare-metal-like values. Documented residual limits.

**Status (KVM):** this phase is the interpreter's. Under KVM the guest runs on the host's clocks, and a `CPUID` timing check against a counter thread on another processor cannot be passed on Intel hardware (README, *Detection*). Everything else VMAware 2.8.2 checks for passes except the virtual GPU check.

## Phase 6 — Windows prep (big lift)

Fuller ACPI DSDT (`_SB`/`_OSC`/`_PRW`), MCFG/ECAM, AHCI, fuller PCI tree, VGA+VBE+VBIOS, **UEFI** (Windows 10/11 want it), xHCI USB (PS/2-only is itself a fingerprint).

**Milestone:** Windows installer reaches the partition screen, then boots to desktop. Second big win.

**Status:** reached under KVM. Windows 10 installs and runs on beemu's own UEFI firmware, with AHCI (NCQ), xHCI keyboard and pointer, the 82574L network card, HD Audio, a TPM with measured boot, and the host's graphics card through VFIO.

## Phase 7 — GPU 3D (the seam we left open)

Realistic 3D options to decide then: (a) virtio-gpu+virgl (paravirt, detectable, functional) or (b) emulate an older **Intel iGPU with open docs** (i915/G45-class — looks like real hw, Linux driver exists). Full NVIDIA/AMD emulation is infeasible without proprietary firmware.

**Milestone:** guest runs glxgears / a Windows game via Vulkan translation.

## Phase 8 — Perf: software JIT (and optionally VT-x)

cranelift JIT for ~5–10× speedup *without* sacrificing stealth (we still own semantics). VT-x as an optional "fast/less-stealthy" toggle.

**Milestone:** Linux boot/app perf within 2–5× native (JIT) or near-native (VT-x mode).

---

## Cross-cutting work (continuous)

- **Decoder correctness**: the x86 decoder is a beast; unit-test every encoding form as it's added.
- **Differential testing**: harness to run instruction snippets on the real host CPU and in beemu, diff architectural state; also full-system diffs vs QEMU once we boot real kernels.
- **Documentation**: each phase gets a `docs/phases/phase-N.md` writeup of what was built and learned.
