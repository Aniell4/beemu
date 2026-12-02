# Architecture

## What we're building

A **full-system x86-64 emulator** in Rust. Not a hypervisor: we own 100% of guest-observable state, so a guest physically cannot address host memory (no-escape by construction) and every fingerprint is ours to control (lowest detectability).

A clean accel-backend seam lets a **software JIT** (cranelift, preferred — keeps stealth) and/or **VT-x/KVM** (fast, less stealthy) slot in later as alternative `CpuBackend` implementations. All backends must produce identical observable state, verified by differential testing.

## Subsystems

| Subsystem | Role |
|---|---|
| **CPU core** | x86-64 decoder + executor, register file (GPRs, RFLAGS, seg regs, GDTR/IDTR/LDTR/TR, CR0–8, DR0–7), x87/MMX/SSE/AVX state, mode state machine (real→protected→long→SMM), ring 0–3, MMU (segmentation + 4 paging modes + TLB), exceptions/IDT, I/O ports, MSRs, CPUID, TSC |
| **Accel backend (`CpuBackend` trait)** | Interpreter (first), software JIT via cranelift (preferred perf path — keeps stealth), VT-x/KVM (optional fast mode). All must produce identical observable state. |
| **Memory** | Guest physical space = RAM device + MMIO regions; phys→host mapping; DMA bus |
| **Devices (`Device` trait)** | uniform mmio/pio/pci-config/dma/reset interface |
| **Chipset/platform** | root complex, LPC/ICH, 8259 PIC, IOAPIC, LAPIC, 8253 PIT, HPET, 16550 UART, 8042 PS/2 KBC, RTC/CMOS, 8237 DMA, ACPI PM |
| **`MachineProfile`** | single source of truth for the fake-real identity → drives CPUID leaves, MSR whitelist, SMBIOS/DMI, ACPI OEM, PCI device map, MAC OUI, disk model strings, VBIOS |
| **Timing/TSC (`timing`)** | first-class virtual clock: TSC advances by modeled retired-instruction × CPI + mem latency, calibrated to the profile CPU; APIC/HPET/PIT derive from it so everything's consistent |
| **GPU (`GpuBackend` trait)** | framebuffer-only impl now; Vulkan-translation impl later (the shared seam = guest command-stream parser) |
| **Firmware** | BIOS (SeaBIOS, readable) first → UEFI (OVMF/custom) for modern Windows |
| **Disk** | IDE/ATA first → AHCI/SATA for realism (virtio-blk avoided — detectable) |
| **Host UI** | SDL2/winit window, input injection |
| **Verification** | decoder unit tests + **differential testing** (run snippets on real CPU and in emu, diff state; also vs QEMU full-system) — correctness at this scale is hopeless without this |

## Architectural seams (baked in from day 1)

The three "later" choices (VT-x, 3D, deep evasion) only work if the seams exist early. Retrofitting them is painful.

1. **`CpuBackend` trait** — semantics live in `cpu`; interpreter is the reference; JIT/VT-x must match it (differential-tested).
2. **`GpuBackend` trait** — framebuffer-only now, Vulkan later; shared guest-facing command parser.
3. **`MachineProfile` as the single fingerprint source** — *the* lever for deep anti-detection. Without it, SMBIOS says "ASUS" while PCI says "Bochs" → instant detection.
4. **Virtual clock/TSC as a first-class subsystem** — deep-evasion timing can't be bolted on. Even Phase 0 advances TSC by an instruction-count model, not raw host clock, so the plumbing is there.
5. **`Device` trait with MMIO/PIO/PCI/DMA** — platform wiring becomes data-driven from the profile.
6. **Differential test harness early** — the only credible path to correctness.

## Crate layout (Cargo workspace)

```
beemu/
  crates/
    cpu/          decoder + interpreter + regs + MMU + MSRs/CPUID tables
    cpu-jit/      (later) cranelift software JIT
    kvm/          the KVM backend: /dev/kvm ioctls, processors, VFIO passthrough
    mem/          guest phys memory + MMIO dispatch + DMA
    devices/      PIC/IOAPIC/LAPIC/PIT/HPET/UART/KBC/RTC, AHCI, xHCI+HID, e1000, HDA, TPM
    platform/     chipset wiring + MachineProfile
    gpu/          GPU device + GpuBackend trait (framebuffer impl)
    gpu-vulkan/   (later) 3D translation backend
    timing/       virtual clock + TSC/CPI model
    uefi/         beemu's own UEFI firmware (built for x86_64-unknown-none)
    host-ui/      SDL frontend: the machine's window and the manager
    vmm/          the binary: BIOS, ACPI/SMBIOS generation, dashboard, wiring
```

`cpu-jit` and `gpu-vulkan` do not exist yet. The KVM backend arrived before
the JIT and is what Windows runs on; it does not go through the
`CpuBackend` trait or the differential harness, which remain the
interpreter's. `scripts/host-kvm/` patches the host's own KVM where a guest
can observe it.

Start small: a couple of crates, split as boundaries harden. The accel + GPU seams being separate crates *forces* clean interfaces.

## Reference material (read, don't copy)

- **Intel SDM Vol 1–4** (free PDFs) — esp. Vol 2 (insn ref) & Vol 3 (system prog). The bible.
- **AMD64 APM Vol 2** — often clearer on system programming.
- **OSDev Wiki** — "what do I need to boot" checklists.
- **Bochs** source (C) — cleanest reference for a full x86 PC emulator.
- **QEMU** q35/ich9 + TCG — device set & ACPI table shapes.
- **SeaBIOS** — readable real BIOS; a good thing to actually run.
- **virglrenderer/virgil3d** — the 3D-translation seam reference.
- **cranelift** — later JIT; **KVM API docs** — later VT-x.
