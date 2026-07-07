# Phase 3 — Long mode / 64-bit

**Goal:** extend beemu to full x86-64 long mode, enabling a real Linux kernel
to boot to a shell. This is the phase where beemu transitions from a "toy
emulator" to a machine that can run a real operating system.

**Milestone:** boot a real Linux kernel + initrd to a shell (`uname -a`, `ls`).

## Scope

This is the largest phase. It's broken into sub-phases, each with its own
milestone, to keep the work tractable and testable.

### Sub-phase 3a — PAE and long-mode infrastructure

- **CR4**: PAE bit (bit 5), already have CR4 storage.
- **EFER MSR**: Extended Feature Enable Register. Bit 8 (LME) = long mode
  enable, bit 10 (LMA) = long mode active, bit 11 (NXE) = no-execute enable.
  Accessed via `RDMSR`/`WRMSR` (0x0F 0x30/0x32).
- **`RDMSR` / `WRMSR`** (0x0F 0x30 / 0x0F 0x32): read/write model-specific
  registers. ECX = MSR address, EDX:EAX = data.
- **Long-mode transition**: CR0.PG=1 + CR4.PAE=1 + EFER.LME=1 → long mode.
  The CPU enters compatibility mode (32-bit) first; a far JMP to a long-mode
  code segment (L bit=1 in the GDT descriptor) activates 64-bit mode.
- **`SWAPGS`** (0x0F 0x01 0xF8): swap GS base with IA32_KERNEL_GS_BASE MSR.
- **Long-mode GDT entries**: L bit (bit 21 of the access+flags word) = 1
  indicates a 64-bit code segment. The D/B bit is ignored when L=1.

**Milestone:** a guest sets up PAE, enables long mode, far-jumps to a 64-bit
code segment, and executes `MOV RAX, imm64` (unit-tested).

### Sub-phase 3b — REX prefixes and 64-bit instructions

- **REX prefixes** (0x40-0x4F): W (64-bit operand), R (extend reg), X (extend
  SIB index), B (extend r/m or base). Applied after all other prefixes.
- **64-bit GPR access**: RAX-R15 (8 new registers via REX.B/REX.R), full
  64-bit read/write. 32-bit writes zero-extend to 64 bits (already implemented).
  8-bit writes with REX preserve no high bits (unlike without REX, where
  AH/CH/DH/BH are accessible).
- **`MOV r64, imm64`** (0x48 0xB8-0xBF): full 64-bit immediate load.
- **64-bit ALU**: all ALU operations in 64-bit mode (REX.W prefix).
- **64-bit `MOV`**, `PUSH`/`POP r64`, `LEA r64, m`, etc.
- **RIP-relative addressing**: mod=00 rm=101 in 64-bit mode → [RIP + disp32].
- **New register encoding**: R8-R15 via REX extension bits.

**Milestone:** a 64-bit guest executes 64-bit ALU, MOV, push/pop, and
RIP-relative addressing correctly (unit-tested).

### Sub-phase 3c — 64-bit paging (four-level)

- **Four-level paging**: CR3 → PML4 → PDP → PD → PT → physical page.
  Each level: 512 entries × 8 bytes = 4KB per table.
- **64-bit `translate()`**: walk 4 levels with 52-bit physical addresses.
  Page-table entry bits: P, R/W, U/S, NX (bit 63).
- **TLB**: extended to handle 64-bit linear addresses.
- **`INVLPG`**: already implemented (flush single TLB entry).
- **CR3 write**: already flushes TLB.

**Milestone:** a 64-bit guest enables four-level paging with identity-mapped
low memory and a higher-mapped kernel region; memory accesses through both
work (unit-tested).

### Sub-phase 3d — syscall/sysret and 64-bit system instructions

- **`SYSCALL`** (0x0F 0x05): fast system call. Saves RIP to RCX, RFLAGS to
  R11, loads RIP from IA32_LSTAR MSR, loads CS from IA32_STAR MSR.
- **`SYSRET`** (0x0F 0x07): return from system call. Restores RIP from RCX,
  RFLAGS from R11.
- **`SWAPGS`**: already added in 3a.
- **`FXSAVE`/`FXRSTOR`**: save/restore FPU/SSE state (stubbed or minimal).
- **`WRMSR`/`RDMSR`**: extended for IA32_LSTAR, IA32_STAR, IA32_CSTAR,
  IA32_FMASK, IA32_KERNEL_GS_BASE, IA32_EFER.

**Milestone:** a 64-bit guest performs a syscall → kernel handler → sysret
round-trip (unit-tested).

### Sub-phase 3e — LAPIC and IOAPIC

- **LAPIC** (Local APIC): MMIO at 0xFEE00000. Timer, LVT, EOI, ICR, ID.
  Replaces the 8259A PIC for modern OSes.
- **IOAPIC**: MMIO at 0xFEC00000. Redirection table, RTE entries.
  Routes device interrupts to LAPICs.
- **APIC timer**: one-shot or periodic, delivers vector via LAPIC.
- **`APIC_BASE` MSR**: IA32_APIC_BASE (MSR 0x1B), enable/disable APIC,
  set base address.

**Milestone:** a guest configures the LAPIC timer and receives periodic
interrupts (unit-tested).

### Sub-phase 3f — HPET

- **HPET** (High-Precision Event Timer): MMIO at a configurable base
  (typically 0xFED00000). General configuration, main counter, timer
  comparators. Replaces the 8253 PIT for modern OSes.

**Milestone:** a guest configures the HPET and receives periodic interrupts
(unit-tested).

### Sub-phase 3g — Boot a real Linux kernel

- Prepare a Linux kernel + initrd (small configuration, built with
  `tinyconfig` + essential options for serial console, VGA, IDE).
- The BIOS stub sets up the real-mode entry state that Linux expects
  (eabi boot protocol, memory map via INT 15h E820, etc.).
- Linux boots in real mode → transitions to protected mode → enables PAE
  → enters long mode → mounts initrd → drops to a shell.

**Milestone:** `uname -a` and `ls` on a real Linux kernel. 🎯

## Definition of done

- [ ] `cargo build` clean, `cargo test` green, `cargo clippy --all-targets` zero warnings.
- [ ] Long-mode transition: real → protected → long mode (unit test).
- [ ] REX prefixes: 64-bit operand/address size, R8-R15 (unit tests).
- [ ] 64-bit paging: four-level walk, TLB, page faults (unit tests).
- [ ] syscall/sysret: round-trip test.
- [ ] LAPIC: timer interrupt test.
- [ ] HPET: periodic interrupt test.
- [ ] Linux boot milestone: real kernel boots to a shell.
- [ ] Commits in logical steps with descriptive messages.

## What Phase 3 does NOT do

- No SMP (single CPU only).
- No ACPI (Phase 4).
- No anti-detection hardening (Phase 4-5).
- No UEFI (Phase 6).
- No 3D GPU (Phase 7).
- No JIT (Phase 8).
