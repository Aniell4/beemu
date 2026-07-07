# Phase 2 — Protected mode / 32-bit

**Goal:** transition beemu from real-mode-only to full 32-bit protected mode
with segmentation, paging, privilege levels, exceptions, PCI config space, and
disk I/O — enough to boot a small 32-bit kernel to a shell.

**Milestone:** boot a small 32-bit kernel (e.g. a custom kernel or KolibriOS)
to a shell that reads from disk and responds to keyboard input.

## Scope

This is the largest phase so far. It's broken into sub-phases, each with its
own milestone, to keep the work tractable and testable.

### Sub-phase 2a — 32-bit addressing and operand size

- **0x66 operand-size prefix**: switches between 16-bit and 32-bit operand
  sizes (default depends on current mode: 16-bit in real mode, 32-bit in
  protected mode).
- **0x67 address-size prefix**: switches between 16-bit and 32-bit addressing.
- **32-bit ModR/M decoding**: SIB byte, 32-bit displacements, all 8 GPRs as
  base/index (with ESP as index = none special case).
- **32-bit GPR access**: `gpr32`/`set_gpr32` on the register file.
- Existing instructions gain 32-bit forms (e.g. `MOV EAX, imm32`, `ADD r/m32,
  r32`). The interpreter dispatches by operand size.

**Milestone:** a real-mode guest using 0x66/0x67 prefixes executes 32-bit
instructions correctly (unit-tested).

### Sub-phase 2b — GDT, IDT, and mode transition

- **GDT (Global Descriptor Table)**: `LGDT`/`SGDT` instructions; segment
  descriptors (code/data/tss/gate) parsed from guest memory; segment
  descriptor cache (base, limit, attr, DPL) loaded on segment register writes.
- **IDT (Interrupt Descriptor Table)**: `LIDT`/`SIDT`; interrupt/trap/task
  gate descriptors; exception/interrupt dispatch through IDT gates in
  protected mode.
- **CR0**: PE bit (protection enable), PG bit (paging enable), WP, etc.
  `MOV CR0, r32` / `MOV r32, CR0`.
- **Mode transition**: real → protected mode via `MOV CR0, r32` with PE=1;
  far jump to flush the prefetch and load CS with a protected-mode selector.
- **`MOV CRx, r` / `MOV r, CRx`**: all control registers (CR0, CR2, CR3, CR4).
- **`LMSW` / `SMSW`**: legacy 286 machine status word (low 16 bits of CR0).
- **`CLTS`**: clear task-switched flag in CR0.

**Milestone:** a guest sets up a GDT, enters protected mode, and executes
32-bit code with a flat memory model (unit-tested + integration test).

### Sub-phase 2c — Segmentation and privilege levels

- **Segment descriptor cache**: every segment register has a cached
  (base, limit, attributes, DPL) loaded from the GDT/LDT when the selector is
  written. Memory accesses use the cached base + limit.
- **Privilege levels (rings 0-3)**: CPL (current privilege level = DPL of CS),
  RPL (requested privilege level in a selector), DPL (descriptor privilege
  level). Privilege checks on segment register loads and memory access.
- **`ARPL`**: adjust RPL.
- **`LAR` / `LSL`**: load access rights / segment limit.
- **`VERR` / `VERW`**: verify read/write access.
- **Far `JMP`/`CALL`/`RET`**: inter-segment control transfer with privilege
  checks and stack switching (SS:ESP loaded from TSS on privilege level
  changes).
- **`LTR`/`STR`**: load/store task register (TSS descriptor).
- **`LLDT`/`SLDT`**: load/store local descriptor table register.
- **`LSL`/`LAR`**: load segment limit / access rights.

**Milestone:** ring 0 → ring 3 → ring 0 transition via system calls (int
gate with DPL=3) works in a unit test.

### Sub-phase 2d — Exceptions and IDT dispatch

- **Exception vectors**: #DE (0), #DB (1), #UD (6), #TS (10), #NP (11), #SS
  (12), #GP (13), #PF (14), #DF (8), #AC (17). Each pushes an error code
  (where applicable) and the faulting instruction address.
- **IDT dispatch in protected mode**: interrupt/trap gates push EFLAGS, CS,
  EIP (and error code for exceptions). Trap gates keep IF=1; interrupt gates
  clear IF=1.
- **`IRET` in protected mode**: pop EIP, CS, EFLAGS (and potentially SS:ESP
  for privilege-level changes).
- **Page fault (#PF)**: CR2 holds the faulting address; error code encodes
  present/write/user bits.

**Milestone:** a guest triggers #GP, #PF, and #UD; the exception handler runs
and returns correctly (unit-tested).

### Sub-phase 2e — 32-bit paging

- **CR3**: page directory base address (physical).
- **Page directory**: 1024 entries, each pointing to a page table (or a 4MB
  page if PSE is enabled — deferred).
- **Page table**: 1024 entries, each mapping a 4KB page.
- **Page table entry bits**: present, read/write, user/supervisor, write-
  through, cache-disable, accessed, dirty, PAT, global, and the physical
  address bits.
- **TLB**: translation lookaside buffer for caching virtual-to-physical
  translations. Flush on CR3 write or INVLPG.
- **`INVLPG`**: invalidate a TLB entry.
- **Virtual-to-physical translation**: the MMU walks the page tables on every
  memory access (or uses the TLB cache), generating #PF on invalid mappings.
- **Linear address → physical address**: in protected mode with paging, all
  memory accesses go through segmentation first (segment base + offset =
  linear address), then paging (linear → physical). Without paging, the
  linear address IS the physical address.

**Milestone:** a guest enables paging with an identity-mapped low 1MB and a
higher-mapped kernel region; memory accesses through both work (unit-tested).

### Sub-phase 2f — PCI config space

- **PCI configuration mechanism 1**: ports 0xCF8 (config address) and 0xCFC
  (config data). 0xCF8 encodes bus/device/function/register.
- **PCI device**: a `PciDevice` trait with vendor/device ID, class code,
  BARs, and config-space read/write. Devices register with the PCI host
  bridge.
- **First PCI device**: the Intel host bridge (00:00.0) with realistic IDs
  from the machine profile.

**Milestone:** a guest reads PCI config space and sees the host bridge with
the correct vendor/device ID (unit-tested).

### Sub-phase 2g — IDE/ATA disk

- **IDE/ATA controller** (ports 0x1F0-0x1F7, 0x3F6): data, error, features,
  sector count, LBA low/mid/high, device, status, command registers.
- **PIO data transfer**: `INSW`/`OUTSW` (rep movsd equivalent) to read/write
  512-byte sectors. Phase 2 supports LBA28 PIO mode.
- **Disk image**: a raw disk image file (or embedded test image) with an MBR
  partition table and a FAT12/16 filesystem (for the boot milestone).
- **`INSW`/`OUTSW`** string instructions: 16-bit and 32-bit port I/O string
  transfers (already have string op infrastructure; add the port variants).

**Milestone:** a guest reads a sector from the disk via ATA PIO and sees the
expected data (unit-tested with a test disk image).

### Sub-phase 2h — Boot a 32-bit kernel

- A custom minimal 32-bit kernel (or a well-known small OS like KolibriOS)
  that:
  1. Sets up a GDT and enters protected mode.
  2. Sets up an IDT with exception handlers.
  3. Enables paging (optional for the simplest kernel).
  4. Reads from disk via ATA PIO.
  5. Prints to the VGA screen.
  6. Reads keyboard input via INT 16h (or direct KBC access).
- The BIOS stub (or SeaBIOS if integrated) handles the real-mode → protected
  mode transition for the kernel, or the kernel does it itself.

**Milestone:** the kernel boots to a shell prompt, reads from disk, and
responds to keyboard input. 🎯

## Definition of done

- [ ] `cargo build` clean, `cargo test` green, `cargo clippy --all-targets` zero warnings.
- [ ] 32-bit addressing and operand size: unit tests for SIB decoding, 32-bit ModR/M, 0x66/0x67 prefixes.
- [ ] GDT/IDT: unit tests for descriptor parsing, LGDT/LIDT, segment register loading.
- [ ] Mode transition: integration test — real → protected mode, 32-bit code execution.
- [ ] Privilege levels: unit test for ring 0 ↔ ring 3 transition.
- [ ] Exceptions: unit tests for #GP, #PF, #UD dispatch and IRET return.
- [ ] Paging: unit test for identity-mapped and higher-mapped regions.
- [ ] PCI: unit test for config space reads.
- [ ] IDE/ATA: unit test for sector read via PIO.
- [ ] Boot milestone: a 32-bit kernel boots to a shell.
- [ ] Commits in logical steps with descriptive messages.

## What Phase 2 does NOT do

- No long mode / 64-bit (Phase 3).
- No APIC/LAPIC (Phase 3 — PIC remains the interrupt controller).
- No HPET (Phase 3 — PIT remains the timer).
- No SMP (out of scope entirely for now).
- No real BIOS firmware (SeaBIOS) — built-in BIOS services suffice.
- No ACPI (Phase 4).
- No anti-detection hardening (Phase 4-5).
