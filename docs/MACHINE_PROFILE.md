# Machine profile: Intel Q370 / Coffee Lake

This is the **single source of truth** for the fake-real machine identity. Every guest-observable fingerprint is derived from this profile so that no detector can find a contradiction (e.g. SMBIOS says "Intel" while PCI says "Bochs"). It is consumed by `platform` (SMBIOS/ACPI/MPTable generation), `cpu` (CPUID/MSR tables), `devices` (PCI device map), `gpu` (VBIOS/PCI IDs), and `firmware`.

> Status: drafted for Phase 4. Refined as we implement each consuming subsystem. Values are placeholders to be validated against real-hardware dumps during Phase 4 hardening.

## Core

| Field | Value |
|---|---|
| CPU | Intel Core i7-8700 (Coffee Lake-S), 6c/12t, 3.20 GHz base / 4.60 GHz turbo |
| Microarch | Coffee Lake (family 6, model 0x9E, stepping 0xA typical) |
| Chipset | Intel Q370 (PCH for Coffee Lake-S, consumer/workstation) |
| Platform | Coffee Lake-S (socket LGA1151) |
| TSC frequency | 3.2 GHz (model the TSC clock, not the host's) |
| RAM | 16 GiB DDR4-2666 (2 × 8 GiB) |

## CPUID leaves (consumed by `cpu`)

- `CPUID.0` max basic leaf = `0x16` (Coffee Lake). Vendor string `GenuineIntel`.
- `CPUID.1.EAX` = family/model/stepping encoded for i7-8700.
- `CPUID.1.EBX` brand index / CLFLUSH line size / max APIC IDs matching 12 threads.
- `CPUID.1.ECX/EDX` feature flags: AVX, SSE4.2, AES-NI, RDTSCP, TSC-deadline, x2APIC, etc. — exact set to match a real dump.
- Hypervisor bit (`CPUID.1.ECX[31]`) = **0**. No hypervisor present leaf (`CPUID.0x40000000` absent).
- `CPUID.7`/`7.1` structured feature flags.
- `CPUID.0x10` / `0x12` / `0x16` (topology, Intel PT, frequency/turbo) present and matching.
- Cache/TLB leaves (`CPUID.2`, `CPUID.4.*`) matching the Coffee Lake cache hierarchy (L1I 32K, L1D 32K, L2 256K, L3 12M).

## MSRs (consumed by `cpu`)

Implement the **whitelist** a real i7-8700 exposes, with values matching a bare-metal dump. Block/deviate on anything not in the whitelist. Notable:
- `IA32_MISC_ENABLE`, `IA32_PLATFORM_INFO`, `IA32_PERF_STATUS`, `IA32_THERM_STATUS`
- `IA32_APIC_BASE`, `IA32_EFER`, `IA32_STAR/LSTAR/CSTAR/SFMASK`, `IA32_FMASK`
- `IA32_TSX_CTRL`, `IA32_ARCH_CAPABILITIES` (post-Spectre quirks)
- TSC-related: `IA32_TSC_ADJUST`, `IA32_TSC_AUX` (for RDTSCP)

## SMBIOS / DMI (consumed by `platform`)

| Type | Field | Value |
|---|---|---|
| Type 0 BIOS | Vendor | "American Megatrends Inc." |
| Type 0 BIOS | Version | e.g. "Q370M-Plus.2401" (ASUS-style; finalize vendor choice) |
| Type 1 System | Manufacturer / Product / Serial | coherent set, e.g. ASUS PRIME Q370M |
| Type 2 Baseboard | Manufacturer / Product | matches Type 1 |
| Type 4 CPU | Socket "LGA1151", version "Intel Core i7-8700", voltage, max speed | from profile |
| Type 17 Memory | DDR4-2666, manufacturer (Micron/Samsung/Hynix), part number | realistic |
| Type 127 | End-of-table | — |

## ACPI (consumed by `platform`)

- RSDP → XSDT → FADT / DSDT / MADT / HPET / MCFG / FACS.
- OEM IDs (`RSDP.OEM` / table OEM) coherent with the SMBIOS vendor.
- MADT: 1 LAPIC + 12 LAPIC NMI entries (12 threads) + IOAPIC.
- HPET: 1 block, min tick period matching real PCH.
- MCFG: ECAM base for the PCIe config space of the Q370 root complex.
- FADT: `PM1a_EVT/CNT` blocks, `X_FIRMWARE_WAKE` etc. matching ICH/PCH PM regs.
- DSDT: device scope (`\_SB.PCI0`, `\_SB.PCI0.LPCB`, `\_SB.PCI0.GP2` etc.) modeling the Q370 topology.

## PCI device map (consumed by `devices` + `platform`)

| BDF | Device | Vendor:Device ID | Notes |
|---|---|---|---|
| 00:00.0 | Host bridge | 8086:3EC2 | Coffee Lake 6-core desktop DRAM ctrl (3EC6 is the workstation Xeon's). **Implemented.** |
| 00:02.0 | iGPU (future) | 8086:3E98 | UHD 630 (CFL); framebuffer-only first. Today this slot holds a Tseng ET6000 (100C:3208), a card no driver claims. |
| 00:14.0 | USB xHCI | 8086:A36D | Cannon Lake PCH xHCI. **Implemented.** |
| 00:16.0 | MEI | 8086:A360 | Intel ME (not fitted) |
| 00:17.0 | SATA AHCI | 8086:A352 | Q370 SATA; the 300 series has it at device 17, not 1F.2. **Implemented.** |
| 00:1F.0 | ISA bridge / LPC | 8086:A306 | Q370 LPC (A30D is HM370). **Implemented.** |
| 00:1F.3 | HD Audio | 8086:A348 | Cannon Lake PCH cAVS. **Implemented.** |
| 00:1F.4 | SMBus | 8086:A323 | not fitted |

Chipset functions carry the board's subsystem identity, 1043:8694.

**Under KVM this table is a fallback.** The guest's processor is the host's
there, so the chipset and board that go with it are the host's too: when the
host has an Intel chipset with these five functions at these addresses, the
machine takes their device, revision and subsystem numbers and the board's
name from the host (`crates/vmm/src/identity.rs`). Serial numbers are never
copied. `BEEMU_IDENTITY=profile` keeps the table above regardless.

The two cards are in slots, behind root ports, and not on the root bus:

| BDF | Device | Notes |
|---|---|---|
| 00:01.0 | Graphics port (8086:1901) | bridge to bus 01 |
| 01:00.0 | Display (100C:3208) | the VGA card |
| 00:1C.0 | Chipset root port (8086:A338) | bridge to bus 02 |
| 02:00.0 | Network card (8086:10D3) | 82574L, subsystem 8086:A01F (Gigabit CT Desktop Adapter) |

There is no IDE controller. Every drive is on the SATA controller: the boot
disk on port 0, the optical drive on port 1, and the firmware boots from
either through AHCI.

| 00:1B.0 | Chipset root port (8086:A340) | bridge to bus 04, fitted when a host device is passed through |
| 04:00.0 | The host's device, through VFIO | in use: the host's GeForce GTX 1050 Ti |

> Class codes, revision IDs, subsystem IDs, and capability lists all populated to match a real `lspci -nnvv` dump.

## Network (consumed by `devices`)

- **Implemented:** an Intel 82574L (8086:10D3) behind a root port, which
  Windows and Linux both have in-box drivers for: both transmit queues and
  TCP segmentation offload, descriptor rings in guest memory.
- MAC OUI = Intel's real OUI (first 3 octets a real Intel range) to pass OUI-based detection.
- EEPROM/flash contents modeled so the guest driver finds plausible NVM data.

## Disk (consumed by `devices`)

- AHCI controller (00:17.0) presenting one SATA SSD.
- Identify Device data: model string ("Samsung SSD 860" or similar), serial, firmware rev — all plausible and coherent.
- No "QEMU HARDDISK" / "VBOX HARDDISK" / virtio strings anywhere.

## TPM (consumed by `devices::tpm`)

**Implemented.** The chipset's firmware TPM (Intel PTT), as a 500-series
board has it:

- CRB interface at 0xFED40000 (locality 0), `INTF_ID` 0x00084311, vendor
  8086 device A13A; ACPI `\_SB.TPM` with `_HID` "MSFT0101" and a `_DSM`
  offering Physical Presence 1.3 (no operations) and memory clear.
- TPM2 ACPI table revision 4, carrying the event log: 32 KiB at 0xE8000
  under the BIOS, and 64 KiB (EDK2's least) in the UEFI firmware's tables
  block. Secure Boot's databases are measured whole into PCR 7, and at 32 KiB
  the dbx event did not fit, so PCR 7 no longer replayed from the log.
- Only the SHA-256 PCR bank allocated.
- Fixed properties: manufacturer "INTC", vendor string "TGL", spec 1.38
  (2019), firmware 600.7 — the host's own TPM's when it can be read.
- Before the guest runs, PCR 0 gets the firmware's version and image, and
  PCRs 0–7 a separator each, all logged.

The cryptography is `swtpm` (libtpms). Its answer to `TPM_CAP_ALGS` is
replaced by an Intel PTT's algorithm list, as its fixed properties are. What
still tells: there is no EK certificate (Intel's are issued by Intel and
cannot be made here), and under
legacy BIOS Windows reads no event log — it takes the log from the firmware's
TCG BIOS service, which this firmware does not provide, and Microsoft supports
TPM 2.0 measured boot under UEFI only.

## GPU / VBIOS (consumed by `gpu`)

- PCI IDs 8086:3E98 (UHD 630, Coffee Lake).
- VBIOS shadow at 0xC0000 with a plausible Intel VBIOS image header (real iGPU VBIOS is signed; we model a plausible-looking structure for the parts the guest inspects).
- Framebuffer-only rendering first; i915-class command parsing in Phase 7.

## Timing model (consumed by `timing`)

- TSC advances by **retired-instruction count × modeled CPI + memory-access latency**, calibrated so the apparent frequency is 3.2 GHz.
- Cache hierarchy modeled enough for plausible Flush+Reload timing patterns.
- APIC-timer / HPET / PIT frequencies derived from the same virtual clock so all timing is internally consistent (a major anti-detection lever).

Under KVM none of this applies: the guest runs on the host's processor and
clocks. What remains measurable there is the cost of instructions that leave
the guest. On Intel, `CPUID` always does; its round trip is taken out of the
guest's own clock by `scripts/host-kvm/cpuid-timing.patch`, and a cross-thread
clock still finds the exit (see the README's *Detection*).

The KVM machine also carries the chipset's DMA remapping unit: a DMAR names
it, its device scopes cover the cards that DMA, and their accesses translate
through the guest's second-level tables by requester identifier. A
passed-through card is out of the scopes, its DMA having been resolved by the
host. The power, thermal, RAPL, performance-counter and branch-record
registers are answered by the machine from the live processor (or a table of
its values), and reserved registers fault as they do on silicon.
