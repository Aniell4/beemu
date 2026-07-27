# Design decisions

Locked-in choices and the reasoning behind each. Change these only with an explicit decision and an update here.

## 1. Language: Rust

Memory safety eliminates whole classes of VM-escape bugs: a buggy device emulator in C/C++ can corrupt host memory and give a malicious guest a path out. In Rust, device-emulation bugs can corrupt *guest* state (a correctness bug) but cannot, by the language, corrupt host process memory (not an escape). For a project whose hard goals include **no escape** and **lowest detectability**, this is foundational. We have rustc/cargo installed; ecosystem (sdl2, cranelift) is excellent.

## 2. Emulation strategy: Hybrid (pure software first; JIT and VT-x as swappable backends)

- **Pure software interpreter first.** It is the reference implementation and the stealthiest path: we control 100% of what the guest sees, and the guest physically cannot touch host memory (no-escape by construction).
- **Software JIT (cranelift) later** as the preferred performance path — still pure software, still stealthy, ~5–10× faster.
- **VT-x/KVM later** as an optional "fast/less-stealthy" toggle for when speed matters more than perfect stealth.

All three implement the same `CpuBackend` trait and must produce identical observable architectural state, verified by differential testing. The interpreter is the reference; JIT/VT-x are validated against it.

## 3. Target ISA: x86-64

Required to run Windows. The legacy mess (real mode → protected mode → long mode, segmentation, 4 paging modes, SSE/AVX) **is** the systems-architecture learning. Hardest but most usable per the project's own criterion.

## 4. Target machine: Intel Q370 / Coffee Lake

Profile in `docs/MACHINE_PROFILE.md`. Intel chosen for:
- Best-documented chipset (Intel ICH/PCH datasheets are public and thorough; AMD equivalents are sparser).
- Coffee Lake / Q370 is a well-understood, broadly-supported platform (Linux + Windows 10/11 both run cleanly).
- Openly-documented Intel integrated graphics (i915/G45-class) is the realistic future 3D target (Phase 7).

## 5. Firmware: BIOS first, UEFI in Phase 6

- **BIOS (SeaBIOS) first**: far easier to get Linux booting; SeaBIOS is readable and a good thing to actually run; real-mode init is the natural Phase 0–2 path.
- **UEFI (OVMF or custom) in Phase 6**: Windows 10/11 require it. Added only once the platform is realistic enough to support it.

## 6. GPU: framebuffer-only now, 3D later, via a `GpuBackend` trait seam

- **Now**: a fake-real-identity GPU (real PCI vendor/device IDs, VBIOS strings) that only renders a 2D linear framebuffer. Best detectability/effort ratio.
- **Later (Phase 7)**: Vulkan translation backend behind the same seam; the shared part is the guest command-stream parser.
- Full NVIDIA/AMD emulation is infeasible without proprietary firmware. The realistic 3D target is an older **Intel iGPU with open docs**.

## 7. Anti-detection: deep timing/hardware-quirk evasion

Beyond masking CPUID/MSR/SMBIOS/PCI strings (covers ~90% of checks), we pursue research-grade evasion:
- Deterministic CPI-based TSC advance calibrated to the profile CPU.
- APIC/HPET/PIT timing consistent with the TSC.
- RDTSC/RDTSCP/rdpmc masking.
- Cache-hierarchy modeling enough for plausible Flush+Reload patterns.
- Instruction-cycle anomaly suppression (CPUID/INVD/etc.).

Some residuals are nearly impossible to fully hide in pure emulation; those are documented as known limits rather than pretended solved.

## 8. No paravirtualization

virtio devices are trivially detectable and avoided. We emulate real hardware (IDE/ATA → AHCI, VGA → Intel iGPU, 8259/IOAPIC/LAPIC, etc.) so the guest sees a coherent real machine, not a "virtio-blk + QEMU stdvga" giveaway.

## 9. Verification: differential testing as a first-class harness

Correctness at this scale is hopeless without it. The harness:
- Runs instruction snippets on the real host CPU and in beemu, diffs architectural state.
- Full-system diffs vs QEMU once we boot real kernels.
- Every new decoder/instruction form lands with a unit test; the differential harness catches semantic regressions across all `CpuBackend` implementations.

## 10. Fast path: cache blocks, not instructions (measured, 2026-07-27)

A per-instruction decode cache was built and reverted. It was correct — keyed
by guest physical address, entries captured from what the interpreter actually
did, per-page invalidation, and a differential check comparing every replayed
instruction's cached prefixes against the independent length decoder, clean
over 400M instructions — and it reached a **98.3% hit rate**. It still lost:

| workload | with cache | without |
|---|---|---|
| fpu.cpio direct-kernel boot | 61s | 62s |
| Alpine ISO to a root shell (same binary, `BEEMU_NO_DCACHE`) | **455s** | **380s** |

Twenty per cent slower on the workload that matters. The reason is that
decoding was never where the time went. Profiling puts only ~6% of runtime in
the actual parse; the larger share attributed to ModR/M handling is
effective-address computation, which depends on live register values and has to
run on every execution no matter what is cached. So the ceiling was ~6%, while
the cost is a lookup *and* an insert per instruction — a scattered ~56-byte
write into a megabyte-scale table on every first execution. Where the hot code
fits the table this roughly breaks even; on a real boot, which streams through
far more code, the insert traffic dominates.

**The rule this establishes:** a cache whose lookup is paid per instruction
cannot pay for itself, because the work it can save is a fraction of one
instruction. The unit must be the basic block, so one lookup is amortised over
several instructions — which is also the unit a JIT compiles, where the saving
per hit is the interpretation of many instructions rather than one parse.

**Corrected expectations for the interpreter.** `BEEMU_FAST=1`, which strips
most of the per-instruction work in the outer loop, is worth 3%, so profile
attribution to that loop is largely misleading. With the parse at ~6% and the
loop at ~3%, the interpreter has roughly 5–10% left in it in total; `step` is
dispatch plus the arms' real work and is irreducible without emitting code.
Further large gains require the JIT, not more interpreter tuning.
