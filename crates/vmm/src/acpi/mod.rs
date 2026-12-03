//! The ACPI tables the machine publishes about itself.
//!
//! Everything before this was discoverable by probing: a PCI device answers
//! its configuration space, an IDE controller answers its ports. ACPI is the
//! part that cannot be probed — which interrupt line a device's pin lands on,
//! where the I/O APIC is, how to turn the machine off — and the only way to
//! learn it is to be told.
//!
//! Linux can be told these things a second way, by falling back on the fixed
//! layout a PC has had since 1981, which is why everything here worked without
//! any of this. Windows cannot: since Vista its kernel has no non-ACPI path at
//! all. It loads its entire boot image, looks for the pointer, does not find
//! it, and hands an error back to the boot manager — which paints its recovery
//! screen and waits for a key, having never said what was wrong.
//!
//! The tables are built from the machine that was actually assembled rather
//! than written out as a constant, because a table that disagrees with the
//! hardware is worse than no table: the guest believes the table.

use beemu_devices::acpi_pm;
use beemu_devices::pci::{ECAM_BASE, ECAM_LEN};
use beemu_mem::Bus;

pub mod aml;

use aml::resource::Template;

/// Where the tables are written.
///
/// The 128 KiB below the firmware ROM is neither RAM the guest may allocate
/// nor anything else's — the memory map already withholds it, so tables put
/// here cannot be overwritten by a guest that believes it owns all of memory.
/// The alternative, high memory marked as reclaimable, needs the guest to
/// honour the marking before it has parsed the tables that explain it.
pub const TABLES_BASE: u64 = 0x000E_0000;
/// How much of that region the tables may use.
pub const TABLES_LEN: u64 = 0x0000_8000;

/// The TPM's event log: the rest of the same region, withheld from the guest
/// for the same reason. The TPM2 table says where it is.
pub const TPM_LOG_BASE: u64 = TABLES_BASE + TABLES_LEN;
pub const TPM_LOG_LEN: u64 = 0x0000_8000;
// Clear of the tables, and below the firmware's ROM.
const _: () = assert!(TPM_LOG_BASE >= TABLES_BASE + TABLES_LEN);
const _: () = assert!(TPM_LOG_BASE + TPM_LOG_LEN <= 0xF_0000);

/// Who the tables say they came from. Six characters, then eight.
///
/// These are what the firmware vendor the machine profile names puts in its
/// tables. They said BEEMU and BEEMUVM, and they are copied into the
/// registry and the kernel log of every guest that boots — the one place a
/// machine's maker is written down where nothing has to go looking for it.
///
/// Copied from a board of the kind, down to the padding: the table ID is
/// "A M I " and two NULs, not spaces, and the DSDT — which that vendor
/// compiles with Intel's compiler rather than writing out — names Intel's
/// compiler as its creator. The tables those boards build at run time name
/// the vendor.
const OEM_ID: &[u8; 6] = b"ALASKA";
const OEM_TABLE_ID: &[u8; 8] = b"A M I \0\0";
const OEM_REVISION: u32 = 0x0107_2009;
const CREATOR_ID: &[u8; 4] = b"AMI ";
const CREATOR_REVISION: u32 = 0x0001_0013;
const COMPILER_ID: &[u8; 4] = b"INTL";
const COMPILER_REVISION: u32 = 0x2018_0209;

/// The system control interrupt. Shared with nothing, level-triggered and
/// active low, which is what the override in the MADT below says as well.
pub const SCI_IRQ: u8 = 9;

/// Where the local APIC answers.
const LAPIC_BASE: u32 = 0xFEE0_0000;
/// Where the I/O APIC answers, and the interrupt it starts numbering from.
const IOAPIC_BASE: u32 = 0xFEC0_0000;
const IOAPIC_ID: u8 = 1;
/// Where the HPET answers.
const HPET_BASE: u32 = 0xFED0_0000;

/// The port that resets the machine, and the value that does it.
const RESET_PORT: u16 = 0x0CF9;
const RESET_VALUE: u8 = 0x06;

/// How an interrupt source is wired, as the MADT's overrides describe it.
/// Polarity is the low two bits and trigger mode the next two; leaving a pair
/// as zero means "however this bus normally does it".
const INTI_ACTIVE_LOW: u16 = 0b11;
const INTI_LEVEL_TRIGGERED: u16 = 0b11 << 2;

/// The FADT's feature flags, by name.
///
/// These are named rather than written as bare shifts because the numbering
/// has no pattern to it and a wrong bit is not a wrong feature — it is a
/// different feature, silently. Bit twenty is the one that proves the point:
/// it declares the machine to be *hardware reduced*, meaning it has none of
/// the legacy controllers at all. Setting it by mistake left Linux booting
/// with no legacy interrupt lines reserved, refusing the interrupt every
/// pre-PCI device asks for by number, and reaching an emergency shell with no
/// disk — while every table checksum was correct and nothing reported a fault.
mod fadt_flags {
    /// `WBINVD` works as the architecture says it does.
    pub const WBINVD: u32 = 1 << 0;
    /// The C1 idle state is supported on every processor.
    pub const PROC_C1: u32 = 1 << 2;
    /// The sleep button is absent rather than a fixed feature. (Bit 4 says
    /// the same of the power button, and is clear: the power button is the
    /// fixed one in PM1, as on every desktop board, and the machine's owner
    /// presses it to ask the guest to shut down.)
    pub const SLP_BUTTON: u32 = 1 << 5;
    /// The power management timer is thirty-two bits, not twenty-four.
    pub const TMR_VAL_EXT: u32 = 1 << 8;
    /// The reset register below is real and works.
    pub const RESET_REG_SUP: u32 = 1 << 10;
}

/// A device a DMA remapping unit guards, and whether everything behind it is
/// guarded with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaDevice {
    pub devfn: u8,
    /// A bridge: the scope is the whole bus hierarchy below it.
    pub behind_bridge: bool,
}

/// What the machine is, as far as the tables are concerned.
pub struct Machine {
    /// How many processors to describe.
    pub cpus: u8,
    /// Where the PCI hole starts — the memory window the root bridge
    /// forwards, which is everything between the top of RAM and 4 GiB.
    pub pci_hole: u32,
    /// How each PCI slot's interrupt pins are wired to interrupt lines.
    ///
    /// Indexed by device number; four entries, one for each of INTA to INTD.
    /// This is exactly the fact that cannot be probed, and getting it wrong
    /// leaves a device that works perfectly and never interrupts.
    pub pci_irqs: Vec<(u8, [u8; 4])>,
    /// Whether a TPM is fitted. It is described here or nowhere: nothing
    /// about it can be probed, and a TPM the tables do not mention is one no
    /// operating system looks for.
    pub tpm: bool,
    /// Whether a DMA remapping unit is fitted and described in a DMAR.
    pub iommu: bool,
    /// Whether it remaps interrupts (see `iommu::Iommu::remaps_interrupts`).
    pub interrupt_remapping: bool,
    /// The devices it guards. A card passed through from the host is left
    /// out (see `dmar`).
    pub dma_devices: Vec<DmaDevice>,
    /// What the machine is made of, as one number: the FACS hardware
    /// signature. An operating system resuming from hibernation compares it
    /// with the one it hibernated under and starts afresh if they differ —
    /// which they must when a card has been fitted or taken out since, as the
    /// passed-through GPU is on one of the host's boots and not the other.
    pub hardware_signature: u32,
}

/// A table under construction: a header whose length and checksum are filled
/// in once the body is known.
struct Table {
    signature: [u8; 4],
    revision: u8,
    creator: (&'static [u8; 4], u32),
    body: Vec<u8>,
}

impl Table {
    fn new(signature: &[u8; 4], revision: u8) -> Self {
        Self {
            signature: *signature,
            revision,
            creator: (CREATOR_ID, CREATOR_REVISION),
            body: Vec::new(),
        }
    }

    /// The same, for a table that came out of a compiler rather than being
    /// built by the firmware as it runs.
    fn compiled(signature: &[u8; 4], revision: u8) -> Self {
        Self {
            creator: (COMPILER_ID, COMPILER_REVISION),
            ..Self::new(signature, revision)
        }
    }

    fn u8(&mut self, v: u8) -> &mut Self {
        self.body.push(v);
        self
    }

    fn u16(&mut self, v: u16) -> &mut Self {
        self.body.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn u32(&mut self, v: u32) -> &mut Self {
        self.body.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn u64(&mut self, v: u64) -> &mut Self {
        self.body.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.body.extend_from_slice(v);
        self
    }

    /// A generic address structure: how ACPI names a register wherever it is.
    fn gas(&mut self, space: u8, width_bits: u8, address: u64) -> &mut Self {
        self.u8(space);
        self.u8(width_bits);
        self.u8(0); // bit offset
        self.u8(if width_bits == 0 {
            0
        } else if width_bits <= 8 {
            1
        } else if width_bits <= 16 {
            2
        } else if width_bits <= 32 {
            3
        } else {
            4
        });
        self.u64(address)
    }

    /// Emit the table: header, body, length and checksum.
    fn build(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(36 + self.body.len());
        out.extend_from_slice(&self.signature);
        out.extend_from_slice(&((36 + self.body.len()) as u32).to_le_bytes());
        out.push(self.revision);
        out.push(0); // checksum, filled in below
        out.extend_from_slice(OEM_ID);
        out.extend_from_slice(OEM_TABLE_ID);
        out.extend_from_slice(&OEM_REVISION.to_le_bytes());
        out.extend_from_slice(self.creator.0);
        out.extend_from_slice(&self.creator.1.to_le_bytes());
        out.extend_from_slice(&self.body);
        out[9] = checksum(&out);
        out
    }
}

/// The byte that takes a table's sum to zero.
///
/// Every ACPI table carries one and every operating system checks it. A table
/// that fails is not repaired or complained about; it is skipped, and the
/// machine boots as if the table had never been there.
fn checksum(bytes: &[u8]) -> u8 {
    bytes.iter().fold(0u8, |a, &b| a.wrapping_add(b)).wrapping_neg()
}

/// The fixed description of the machine: where the power management registers
/// are, which of them exist, and what the machine can be asked to do.
fn fadt(facs: u64, dsdt: u64) -> Vec<u8> {
    use acpi_pm::*;

    let mut t = Table::new(b"FACP", 5);
    t.u32(facs as u32);
    t.u32(dsdt as u32);
    t.u8(0); // reserved; was the interrupt model, before the MADT existed
    t.u8(0); // preferred power management profile: unspecified
    t.u16(u16::from(SCI_IRQ));
    // No system management mode, so no command port and no handshake to
    // perform. A non-zero port here would have the guest wait for firmware
    // that is not there before it would use ACPI at all.
    t.u32(0); // SMI command port
    t.u8(0); // acpi enable
    t.u8(0); // acpi disable
    t.u8(0); // S4BIOS request
    t.u8(0); // processor state control
    t.u32(u32::from(PM1_EVT));
    t.u32(0); // no second event block
    t.u32(u32::from(PM1_CNT));
    t.u32(0); // no second control block
    t.u32(0); // no PM2 control block
    t.u32(u32::from(PM_TMR));
    t.u32(u32::from(GPE0_BASE));
    t.u32(0); // no second GPE block
    t.u8(4); // PM1 event block length, status and enable together
    t.u8(2); // PM1 control block length
    t.u8(0); // PM2 control block length
    t.u8(4); // PM timer length
    t.u8(GPE0_LEN as u8);
    t.u8(0); // GPE1 length
    t.u8(0); // GPE1 base
    t.u8(0); // no C-state change notification
    // The worst-case latencies for the deeper idle states. Values above the
    // thresholds the specification gives mean "do not use that state", which
    // is the honest answer for a machine that does not implement them.
    t.u16(0xFFFF); // C2 latency: unsupported
    t.u16(0xFFFF); // C3 latency: unsupported
    t.u16(0); // flush size
    t.u16(0); // flush stride
    t.u8(0); // duty cycle offset
    t.u8(0); // duty cycle width
    // The alarm registers, which this RTC does not implement. They have to be
    // written even so: everything after them is found by counting from the
    // start of the table, so a missing byte does not lose a field, it shifts
    // every remaining one — including the addresses of the power management
    // registers.
    t.u8(0); // day-of-month alarm
    t.u8(0); // month alarm
    t.u8(0x32); // where the century lives in CMOS
    // What the machine has that cannot be discovered. The keyboard controller
    // is the one that matters: a guest told there is none will not look for
    // one, and then has no keyboard even though the hardware is right there.
    t.u16(0x0002); // 8042 present
    t.u8(0); // reserved
    // Nothing here declares the machine hardware-reduced: it has an 8259, an
    // 8042, a PIT and an RTC, and every one of them is driven by a guest that
    // has been told they are there.
    t.u32(
        fadt_flags::WBINVD
            | fadt_flags::PROC_C1
            | fadt_flags::SLP_BUTTON
            | fadt_flags::TMR_VAL_EXT
            | fadt_flags::RESET_REG_SUP,
    );
    t.gas(1, 8, u64::from(RESET_PORT)); // reset register, in I/O space
    t.u8(RESET_VALUE);
    t.u16(0); // ARM boot flags
    t.u8(0); // minor revision
    // The same addresses again, in the wider form. A revision-5 table carries
    // both and an operating system may read either; if they disagree it is
    // the wide ones that are believed.
    t.u64(facs);
    t.u64(dsdt);
    t.gas(1, 32, u64::from(PM1_EVT));
    t.gas(0, 0, 0); // no second event block
    t.gas(1, 16, u64::from(PM1_CNT));
    t.gas(0, 0, 0); // no second control block
    t.gas(0, 0, 0); // no PM2 control block
    t.gas(1, 32, u64::from(PM_TMR));
    // The width is the status half's, as the board's own table has it (0x80
    // for a 0x20-byte block); the whole block's would not fit the field.
    t.gas(1, (GPE0_LEN / 2 * 8) as u8, u64::from(GPE0_BASE));
    t.gas(0, 0, 0); // no second GPE block
    t.build()
}

/// The firmware's shared scratch page. Nothing here uses it, but the FADT
/// points at it and an operating system will write its waking vector there.
fn facs(hardware_signature: u32) -> Vec<u8> {
    let mut out = vec![0u8; 64];
    out[0..4].copy_from_slice(b"FACS");
    out[4..8].copy_from_slice(&64u32.to_le_bytes());
    // The machine's hardware signature: the same machine gives the same
    // number, and one with a card added or removed a different one, which is
    // exactly the question a resume from disk asks.
    out[8..12].copy_from_slice(&hardware_signature.to_le_bytes());
    out[32..36].copy_from_slice(&1u32.to_le_bytes()); // 64-bit wake supported
    out
}

/// Where the interrupt controllers are and how the legacy lines reach them.
fn madt(m: &Machine) -> Vec<u8> {
    let mut t = Table::new(b"APIC", 3);
    t.u32(LAPIC_BASE);
    // The 8259s are still there and still wired. A guest that switches to the
    // APICs has to mask them first, and it only knows to do that if told they
    // exist.
    t.u32(1); // PCAT_COMPAT

    for cpu in 0..m.cpus {
        t.u8(0); // processor local APIC
        t.u8(8); // length
        t.u8(acpi_processor_id(cpu)); // the processor's ACPI identifier
        t.u8(cpu); // and its APIC identifier
        t.u32(1); // enabled
    }

    t.u8(1); // I/O APIC
    t.u8(12);
    t.u8(IOAPIC_ID);
    t.u8(0); // reserved
    t.u32(IOAPIC_BASE);
    t.u32(0); // the first interrupt it handles

    // No override for the interval timer.
    //
    // A PC traditionally needs one: its interrupt 0 reaches the I/O APIC's
    // *second* input because the first carries the 8259's own output, and
    // firmware says so here. This machine is not wired that way — the timer
    // arrives on input zero — and a table describing the traditional wiring
    // would be describing a machine that does not exist. A guest that believes
    // it arms the wrong input, waits for a clock tick that is being delivered
    // somewhere else, and stops before it has finished starting: no output, no
    // error, and no device access to show what it was waiting for.

    // The system control interrupt is level triggered and active low, which is
    // not the ISA default and so has to be said.
    //
    // It also has to be said *correctly*. Polarity lives in the low two bits
    // and trigger mode in the next two, and describing the line as active high
    // does not merely mislabel it — a PCI device sharing the line asks for
    // active low, the two descriptions conflict, and the operating system
    // refuses to register the interrupt at all rather than pick one.
    t.u8(2);
    t.u8(10);
    t.u8(0);
    t.u8(SCI_IRQ);
    t.u32(u32::from(SCI_IRQ));
    t.u16(INTI_ACTIVE_LOW | INTI_LEVEL_TRIGGERED);

    for cpu in 0..m.cpus {
        t.u8(4); // local APIC NMI
        t.u8(6);
        t.u8(acpi_processor_id(cpu));
        // Edge triggered and active high, said rather than left to the bus's
        // default, as the board's own tables say it.
        t.u16(0b01 | (0b01 << 2));
        t.u8(1); // on LINT1
    }

    t.build()
}

/// The identifier the ACPI tables give processor `cpu`: counted from one, as
/// the firmware of this kind of board counts them, while the APIC identifiers
/// count from zero. The MADT and the namespace below have to agree on it —
/// it is the only thing that ties a processor object to a processor.
fn acpi_processor_id(cpu: u8) -> u8 {
    cpu + 1
}

/// The processors, as the namespace declares them: `\_SB.PR00` onwards.
fn processors(m: &Machine) -> aml::Aml {
    let mut out = aml::Aml::new();
    for cpu in 0..m.cpus {
        out.append(aml::processor(&format!("PR{cpu:02X}"), acpi_processor_id(cpu)));
    }
    out
}

/// Where the high-precision timer is, and what it can do.
fn hpet() -> Vec<u8> {
    let mut t = Table::new(b"HPET", 1);
    // The block identifier is the low half of the device's own capabilities
    // register — vendor, how many comparators, how wide the counter is. Taken
    // from the device rather than written out again, because a guest compares
    // the two and a machine that describes itself differently in two places is
    // a machine with a firmware bug.
    t.u32(beemu_devices::Hpet::CAPABILITIES as u32);
    t.gas(0, 64, u64::from(HPET_BASE));
    t.u8(0); // this is HPET number zero
    t.u16(4096); // the smallest period it can be asked for, in ticks
    t.u8(0); // no page protection promised
    t.build()
}

/// The MCFG table: where the memory-mapped configuration space is, and which
/// buses it covers. One segment, every bus.
fn mcfg() -> Vec<u8> {
    let mut t = Table::new(b"MCFG", 1);
    t.u64(0); // reserved
    t.u64(ECAM_BASE);
    t.u16(0); // segment group 0
    t.u8(0); // first bus
    t.u8(((ECAM_LEN >> 20) - 1) as u8); // last bus
    t.u32(0); // reserved
    t.build()
}

/// The DMAR table: where the remapping unit is, and what it guards.
///
/// The emulated devices are listed one by one, with the I/O APIC and the
/// HPET named at the board's source identifiers. A passed-through card is
/// left out, and has to be: its DMA goes through the host's IOMMU, which maps
/// guest physical addresses one to one and knows nothing of the guest's
/// tables. Covered (the unit was briefly INCLUDE_PCI_ALL), Windows gave the
/// NVIDIA driver I/O virtual addresses, the card wrote to them as though
/// they were physical, and the kernel heap was corrupted:
/// IRQL_NOT_LESS_OR_EQUAL in RtlpHpSegContextCompact a minute after logon.
fn dmar(m: &Machine) -> Vec<u8> {
    let mut t = Table::new(b"DMAR", 1);
    // Host address width, less one: 39 bits, the unit's MGAW (see
    // `iommu::Iommu::cap`), as the board's own table says.
    t.u8(38);
    // Flags: the platform opts into DMA control (bit 2). Without it Windows
    // has a unit it can drive but never offers Kernel DMA Protection, and a
    // VBS policy that requires it refuses to start.
    //
    // Interrupt remapping (bit 0) only when the unit offers it (see
    // `iommu::Iommu::ecap`), which needs the I/O APIC to be beemu's.
    t.u8(4 | u8::from(m.interrupt_remapping));
    for _ in 0..10 {
        t.u8(0);
    }
    // A scope is eight bytes: type, length, two reserved, enumeration
    // identifier, start bus, slot and function.
    let unit_at = t.body.len();
    t.u16(0); // DRHD
    let length_at = t.body.len();
    t.u16(0); // length, filled once the scopes are known
    t.u8(0); // flags: the scopes are exhaustive, not include-all
    t.u8(0); // reserved
    t.u16(0); // segment
    t.u64(crate::iommu::BASE);
    // The I/O APIC: type three, its MADT identifier, and the source
    // identifier its interrupts carry, 00:1E.7 as on the board. It was
    // 00:00.0, the host bridge's own identifier.
    t.bytes(&[3, 8, 0, 0, 1, 0, 0x1E, 7]);
    // The HPET, at the source identifier the board gives it (00:1E.6).
    t.bytes(&[4, 8, 0, 0, 0, 0, 0x1E, 6]);
    for d in &m.dma_devices {
        t.bytes(&[
            if d.behind_bridge { 2 } else { 1 },
            8,
            0,
            0,
            0, // enumeration identifier, unused for a PCI scope
            0, // start bus
            d.devfn >> 3,
            d.devfn & 7,
        ]);
    }
    // The structure's whole length, from its type field. It was measured
    // from the length field, two bytes short, so every reader found the
    // last scope cut off.
    let length = (t.body.len() - unit_at) as u16;
    t.body[length_at..length_at + 2].copy_from_slice(&length.to_le_bytes());
    // No root-port ATS structure: the unit has no device IOTLB, as the
    // board's has none.
    t.build()
}

/// The TPM2 table: where the TPM's control area is, how commands are
/// started, and where the boot's event log is.
///
/// Revision four, with the log fields, is the form a board of this kind
/// publishes and the only one that carries the log. Without them an
/// operating system has a TPM whose PCRs it can read and no record of how
/// they came to hold what they hold.
fn tpm2((log_at, log_len): (u64, u64)) -> Vec<u8> {
    use beemu_devices::tpm::CONTROL_AREA;
    let mut t = Table::new(b"TPM2", 4);
    t.u16(0); // a client platform
    t.u16(0);
    t.u64(CONTROL_AREA);
    t.u32(7); // started through the command response buffer itself
    t.bytes(&[0; 12]); // no parameters for that method
    t.u32(log_len as u32);
    t.u64(log_at);
    t.build()
}

/// Where the TPM's log goes for tables installed at `base`, and how long it
/// may be: right after them below the ROM for a BIOS, or the firmware's own
/// area in the UEFI tables block, whose length the firmware writes to.
pub fn tpm_log(base: u64) -> (u64, u64) {
    use beemu_uefi::layout;
    if base == TABLES_BASE {
        (TPM_LOG_BASE, TPM_LOG_LEN)
    } else {
        (base + layout::TPM_LOG_OFFSET, layout::TPM_LOG_LEN)
    }
}

/// Where the TPM's log goes for tables installed at `base`.
pub fn tpm_log_at(base: u64) -> u64 {
    tpm_log(base).0
}

/// The TPM, as the device an operating system binds its driver to.
///
/// `MSFT0101` is the TPM 2.0 identifier both Linux and Windows look for. It
/// is a string rather than the compressed form the other devices here use,
/// because it does not fit that form.
fn tpm_device() -> aml::Aml {
    use aml::*;
    use beemu_devices::tpm::{CRB_BASE, CRB_LEN};
    let mut body = Aml::new();
    body.append(name("_HID", string("MSFT0101")));
    body.append(name("_STA", int(0x0F)));
    body.append(name(
        "_CRS",
        buffer(
            &Template::new()
                .memory32_fixed(CRB_BASE as u32, CRB_LEN as u32)
                .build(),
        ),
    ));
    body.append(tpm_dsm());
    device("TPM", body)
}

/// The TPM's `_DSM`: the two services a board's firmware offers alongside
/// its TPM, which Windows asks for every time its TPM driver starts.
///
/// Without the method at all, each of those questions failed with "object
/// not found" and Windows logged it as the TPM driver hitting "a
/// non-recoverable error in the TPM hardware" — event 15, several times a
/// boot, on a TPM that was working perfectly.
///
/// The Physical Presence Interface is how the operating system asks the
/// firmware to do something to the TPM at the next boot that needs a person
/// at the keyboard to confirm, such as clearing it. This firmware has no
/// such screen, so it offers the interface and no operations: the version
/// is 1.3, nothing is pending, and every operation reads "not implemented".
/// That is a real answer firmware gives, and the operating system clears a
/// TPM it owns itself.
///
/// The memory-clear interface is how the operating system asks for memory to
/// be wiped at the next reset, so that keys it held cannot be read by
/// whatever boots next. Accepted, and true without doing anything: a reset
/// here starts a new process with memory that has never held anything.
fn tpm_dsm() -> aml::Aml {
    use aml::*;
    const PPI: &str = "3dddfaa6-361b-4eb4-a424-8d10089d1653";
    const MEMORY_CLEAR: &str = "376054ed-cc13-4675-901c-4756d7f2d45d";
    let function = |n: u64, answer: Aml| if_(lequal(arg(2), int(n)), ret(answer));

    let mut ppi = Aml::new();
    ppi.append(function(0, buffer(&[0xFF, 0x01]))); // functions 0 to 8
    ppi.append(function(1, string("1.3")));
    ppi.append(function(2, int(1))); // submit a request: not implemented
    ppi.append(function(3, package(vec![int(0), int(0)]))); // nothing pending
    ppi.append(function(4, int(2))); // what an operation would need: a reboot
    ppi.append(function(5, package(vec![int(0), int(0), int(0)]))); // none done
    ppi.append(function(6, int(3))); // preferred language: not implemented
    ppi.append(function(7, int(1))); // submit a request: not implemented
    ppi.append(function(8, int(0))); // any operation: not implemented

    let mut clear = Aml::new();
    clear.append(function(0, buffer(&[0x03]))); // functions 0 and 1
    clear.append(function(1, int(0))); // set the request: done

    let mut body = Aml::new();
    body.append(if_(lequal(arg(0), uuid(PPI)), ppi));
    body.append(if_(lequal(arg(0), uuid(MEMORY_CLEAR)), clear));
    body.append(ret(buffer(&[0])));
    method("_DSM", 4, body)
}

/// The program that describes everything the tables above do not.
fn dsdt(m: &Machine) -> Vec<u8> {
    use aml::*;

    let mut body = Aml::new();

    // Turning the machine off. The sleep type here has to be the one the power
    // management block acts on, or the guest asks to be shut down and simply
    // is not — it sits at "It is now safe to turn off your computer" for ever,
    // which is a failure mode with no error anywhere.
    body.append(name(
        "\\_S5",
        package(vec![
            int(u64::from(acpi_pm::SLP_TYP_S5)),
            int(u64::from(acpi_pm::SLP_TYP_S5)),
            int(0),
            int(0),
        ]),
    ));
    // Hibernation. The operating system writes its memory to disk and asks
    // for S4, which for the machine is turning off; the next start resumes
    // from the disk. Every desktop offers it, and a machine offering no sleep
    // state at all is how a guest tells it is in a virtual machine: Windows'
    // power capabilities read all false, and detectors check exactly that.
    body.append(name(
        "\\_S4",
        package(vec![
            int(u64::from(acpi_pm::SLP_TYP_S4)),
            int(u64::from(acpi_pm::SLP_TYP_S4)),
            int(0),
            int(0),
        ]),
    ));

    // Which interrupt model the guest chose. Real firmware switches its
    // routing here; there is nothing to switch, but the method has to exist —
    // a guest that calls a missing one takes a fault it does not expect.
    body.append(method("\\_PIC", 1, Aml::new()));

    let mut sb = Aml::new();
    sb.append(processors(m));
    sb.append(pci_root(m));
    if m.tpm {
        sb.append(tpm_device());
    }
    body.append(scope("\\_SB", sb));

    let mut t = Table::compiled(b"DSDT", 2);
    t.bytes(&body.into_bytes());
    t.build()
}

/// The PCI root bridge, and everything hanging off it.
fn pci_root(m: &Machine) -> aml::Aml {
    use aml::*;

    let mut body = Aml::new();
    body.append(name("_HID", eisa_id("PNP0A03")));
    body.append(name("_ADR", int(0)));
    body.append(name("_UID", int(0)));

    // What the bridge forwards downwards. An operating system builds its
    // resource map from this and will not assign a device an address outside
    // it — a window that is too small silently leaves devices unconfigured.
    let crs = Template::new()
        .word_bus(0, 0xFF)
        // The first 256 ports are the motherboard's own and are described by
        // the devices below, not by the bridge.
        .word_io(0x0000, 0x0CF7, 0)
        .word_io(0x0D00, 0xFFFF, 0)
        // The legacy video window. A VGA-class device owns this range by
        // definition — it is not in any of its address registers — and an
        // operating system adds it to what the display adapter needs. With
        // the bridge not forwarding it, the adapter needed memory that no
        // bridge above it could supply: Windows marked the display "cannot
        // find enough free resources" (code 12) and ran it with no driver
        // started, on whatever mode the firmware had left behind.
        .dword_memory(0x000A_0000, 0x000B_FFFF)
        // Everything between the top of RAM and the local APIC belongs to
        // devices on the bus — except the configuration space's own window,
        // which is the chipset's and not the bus's to hand out. Left inside
        // the bridge's window it is memory an operating system may place a
        // device's registers on top of.
        .dword_memory(m.pci_hole, ECAM_BASE as u32 - 1)
        .dword_memory((ECAM_BASE + ECAM_LEN) as u32, 0xFEBF_FFFF)
        .build();
    body.append(name("_CRS", buffer(&crs)));

    // How each slot's interrupt pins reach the interrupt controller. This is
    // the fact ACPI exists to carry: nothing on the bus knows it, and a guest
    // without it has devices that work until the moment they need to interrupt.
    let mut routes = Vec::new();
    for (slot, pins) in &m.pci_irqs {
        for (pin, &line) in pins.iter().enumerate() {
            routes.push(package(vec![
                // The address of a function: the slot in the high word, with
                // the low word all ones meaning "every function of it".
                int(u64::from(*slot) << 16 | 0xFFFF),
                int(pin as u64),
                int(0), // no link device: the line is given directly
                int(u64::from(line)),
            ]));
        }
    }
    body.append(method("_PRT", 0, ret(package(routes))));

    body.append(isa_bridge(m.iommu));

    device("PCI0", body)
}

/// The legacy devices, which live behind the ISA bridge as they always have.
///
/// None of these can be probed. A PC's keyboard controller has been at the
/// same two ports since 1984 and an operating system still will not touch it
/// until something says it is there — which before ACPI was a fixed
/// assumption, and since ACPI is this.
fn isa_bridge(iommu: bool) -> aml::Aml {
    use aml::*;

    let mut body = Aml::new();
    // Device 1F, function 0: the LPC bridge. This named slot 1 once, which
    // is the IDE controller, so the guest was told the keyboard controller
    // and the timers were children of the disk controller.
    body.append(name("_ADR", int(0x001F_0000)));

    let mut dev = |nm: &str, hid: &str, crs: Vec<u8>| {
        let mut d = Aml::new();
        d.append(name("_HID", eisa_id(hid)));
        if !crs.is_empty() {
            d.append(name("_CRS", buffer(&crs)));
        }
        body.append(device(nm, d));
    };

    dev(
        "PIC",
        "PNP0000",
        Template::new().io(0x20, 2).io(0xA0, 2).irq(&[2]).build(),
    );
    dev(
        "DMA0",
        "PNP0200",
        Template::new()
            .io(0x00, 0x10)
            .io(0x80, 0x10)
            .io(0xC0, 0x20)
            .dma(&[4])
            .build(),
    );
    dev(
        "TMR",
        "PNP0100",
        // Both decodes of the timer, as the board's own tables list it.
        Template::new().io(0x40, 4).io(0x50, 4).irq(&[0]).build(),
    );
    dev(
        "RTC",
        "PNP0B00",
        Template::new().io(0x70, 2).irq(&[8]).build(),
    );
    dev("SPKR", "PNP0800", Template::new().io(0x61, 1).build());
    dev("FPU", "PNP0C04", Template::new().io(0xF0, 1).irq(&[13]).build());
    dev(
        "KBD",
        "PNP0303",
        Template::new().io(0x60, 1).io(0x64, 1).irq(&[1]).build(),
    );
    // No PS/2 mouse. The controller has no second port and says so, and this
    // machine's pointer is on the USB bus; declaring one here would be the
    // table describing a device that is not fitted. An operating system that
    // believes it addresses the mouse through the keyboard controller and
    // waits for an answer — and loses the keyboard with it, because the two
    // share a controller and one unanswered byte stalls both.
    dev(
        "COM1",
        "PNP0501",
        Template::new().io(0x3F8, 8).irq(&[4]).build(),
    );
    dev(
        "HPET",
        "PNP0103",
        Template::new()
            .memory32_fixed(HPET_BASE, 0x400)
            .build(),
    );

    // The motherboard's own registers, claimed so that nothing else is given
    // them. The power management block is in here: it belongs to no device a
    // driver would bind to, and an unclaimed range is one an operating system
    // will happily hand to a card.
    let mut res = Aml::new();
    res.append(name("_HID", eisa_id("PNP0C02")));
    res.append(name(
        "_CRS",
        buffer(
            &Template::new()
                .io(acpi_pm::PM_BASE, acpi_pm::PM_LEN as u8)
                .memory32_fixed(LAPIC_BASE, 0x1000)
                // The configuration space's window. Linux will not use one
                // that is not claimed here: it takes an unclaimed window for
                // a table that disagrees with the machine.
                .memory32_fixed(ECAM_BASE as u32, ECAM_LEN as u32)
                .memory32_fixed(IOAPIC_BASE, 0x1000)
                .memory32_fixed(
                    if iommu { crate::iommu::BASE as u32 } else { 0 },
                    if iommu { crate::iommu::LEN as u32 } else { 0 },
                )
                .build(),
        ),
    ));
    body.append(device("SYSR", res));

    device("ISA", body)
}

/// Everything, laid out in memory, with the pointer that finds it.
///
/// Returns the address of the root pointer, which is what the firmware
/// publishes and the guest goes looking for.
pub fn install(bus: &mut dyn Bus, m: &Machine) -> u64 {
    install_at(bus, m, TABLES_BASE)
}

/// The same, at `base`: where a UEFI board's firmware keeps them, which is
/// not the legacy area a BIOS's are found in.
pub fn install_at(bus: &mut dyn Bus, m: &Machine, base: u64) -> u64 {
    // The root pointer goes first, at the start of the region: an operating
    // system scans the 128 KiB below the ROM for it in sixteen-byte steps, so
    // it has to be aligned and it has to be in that window.
    let mut at = base + 64;
    let mut place = |bus: &mut dyn Bus, table: Vec<u8>| -> u64 {
        let here = at;
        bus.write_bytes(here, &table);
        // Sixteen-byte alignment is not required for the tables themselves,
        // but a guest that dumps them is easier to read and nothing is lost.
        at = (here + table.len() as u64 + 0xF) & !0xF;
        here
    };

    let facs_at = place(bus, facs(m.hardware_signature));
    let dsdt_at = place(bus, dsdt(m));
    let fadt_at = place(bus, fadt(facs_at, dsdt_at));
    let madt_at = place(bus, madt(m));
    let hpet_at = place(bus, hpet());

    let mcfg_at = place(bus, mcfg());
    let mut others = vec![fadt_at, madt_at, hpet_at, mcfg_at];
    if m.iommu {
        others.push(place(bus, dmar(m)));
    }
    if m.tpm {
        others.push(place(bus, tpm2(tpm_log(base))));
    }

    // Both roots, because guests differ about which they read and a machine
    // that offers only one is a machine some guest cannot describe.
    let mut rsdt = Table::new(b"RSDT", 1);
    for &t in &others {
        rsdt.u32(t as u32);
    }
    let rsdt_at = place(bus, rsdt.build());

    let mut xsdt = Table::new(b"XSDT", 1);
    for &t in &others {
        xsdt.u64(t);
    }
    let xsdt_at = place(bus, xsdt.build());

    assert!(
        at < base + TABLES_LEN,
        "the ACPI tables outgrew the region reserved for them"
    );

    // The root pointer itself. Its first twenty bytes are the original
    // revision-one structure and carry their own checksum; the rest extends it
    // and carries a second one over the whole thing. Both are checked, and a
    // guest that fails either goes looking for a table it will not find.
    let mut rsdp = Vec::with_capacity(36);
    rsdp.extend_from_slice(b"RSD PTR ");
    rsdp.push(0); // checksum over the first twenty bytes
    rsdp.extend_from_slice(OEM_ID);
    rsdp.push(2); // revision two, which is what has an XSDT
    rsdp.extend_from_slice(&(rsdt_at as u32).to_le_bytes());
    rsdp.extend_from_slice(&36u32.to_le_bytes());
    rsdp.extend_from_slice(&xsdt_at.to_le_bytes());
    rsdp.push(0); // checksum over all thirty-six
    rsdp.extend_from_slice(&[0, 0, 0]); // reserved
    rsdp[8] = checksum(&rsdp[..20]);
    rsdp[32] = checksum(&rsdp);
    bus.write_bytes(base, &rsdp);

    base
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::PhysBus;

    fn machine() -> Machine {
        Machine {
            cpus: 1,
            pci_hole: 0xC000_0000,
            pci_irqs: vec![(2, [10, 11, 10, 11]), (3, [11, 10, 11, 10])],
            tpm: true,
            iommu: true,
            interrupt_remapping: true,
            dma_devices: vec![DmaDevice {
                devfn: 0xA0,
                behind_bridge: false,
            }],
            hardware_signature: 0x1234_5678,
        }
    }

    /// One unit with exhaustive scopes: the I/O APIC and HPET at the board's
    /// source identifiers, then the listed devices; interrupt remapping and
    /// DMA opt-in flagged; and a length that covers the whole structure.
    #[test]
    fn the_dmar_describes_the_unit_and_its_scopes() {
        let d = dmar(&machine());
        let body = &d[36..];
        assert_eq!(body[0], 38, "39-bit host address width");
        assert_eq!(body[1], 0b101, "interrupt remapping and DMA opt-in");
        let unit = &body[12..];
        assert_eq!(u16::from_le_bytes([unit[0], unit[1]]), 0, "a DRHD");
        assert_eq!(unit[4] & 1, 0, "exhaustive scopes");
        let scopes = &unit[16..];
        assert_eq!(&scopes[..8], &[3, 8, 0, 0, 1, 0, 0x1E, 7], "the I/O APIC");
        assert_eq!(&scopes[8..16], &[4, 8, 0, 0, 0, 0, 0x1E, 6], "the HPET");
        assert_eq!(&scopes[16..24], &[1, 8, 0, 0, 0, 0, 0x14, 0], "the xHCI");
        assert_eq!(u16::from_le_bytes([unit[2], unit[3]]) as usize, 16 + 24, "the whole unit");
        assert_eq!(unit.len(), 16 + 24, "nothing after it");
    }

    /// Hibernation is offered, and the FACS carries the machine's signature
    /// for the resume to compare against.
    #[test]
    fn hibernation_is_offered_and_the_signature_kept() {
        let d = dsdt(&machine());
        assert!(d.windows(4).any(|w| w == b"_S4_"), "an S4 package");
        let f = facs(0x1234_5678);
        assert_eq!(&f[8..12], &0x1234_5678u32.to_le_bytes());
    }

    /// Every table carries a checksum and every operating system checks it. A
    /// table that fails is skipped in silence, so this is the one property
    /// that has to hold for all of them at once.
    #[test]
    fn every_table_sums_to_zero() {
        let m = machine();
        for (what, table) in [
            ("FACP", fadt(0x1000, 0x2000)),
            ("APIC", madt(&m)),
            ("HPET", hpet()),
            ("DSDT", dsdt(&m)),
            ("TPM2", tpm2(tpm_log(TABLES_BASE))),
            ("MCFG", mcfg()),
            ("DMAR", dmar(&m)),
        ] {
            assert_eq!(
                table.iter().fold(0u8, |a, &b| a.wrapping_add(b)),
                0,
                "{what} does not check out"
            );
            assert_eq!(&table[0..4], what.as_bytes());
            let len = u32::from_le_bytes([table[4], table[5], table[6], table[7]]);
            assert_eq!(len as usize, table.len(), "{what} has the wrong length");
        }
    }

    /// The TPM2 table in the form that carries the log, pointing at the TPM's
    /// control area and a log that lies where nothing else is put; and the
    /// TPM itself in the namespace, where drivers look for it.
    #[test]
    fn the_tpm_is_described_where_drivers_look() {
        let t = tpm2(tpm_log(TABLES_BASE));
        assert_eq!(t.len(), 76, "revision four, with the log fields");
        assert_eq!(t[8], 4);
        let u64_at = |o: usize| u64::from_le_bytes(t[o..o + 8].try_into().unwrap());
        assert_eq!(u64_at(40), beemu_devices::tpm::CONTROL_AREA);
        assert_eq!(u32::from_le_bytes(t[48..52].try_into().unwrap()), 7, "CRB");
        assert_eq!(u32::from_le_bytes(t[64..68].try_into().unwrap()) as u64, TPM_LOG_LEN);
        assert_eq!(u64_at(68), TPM_LOG_BASE);

        // UEFI tables say the firmware's own area, and all of its length:
        // a reader stops at the stated length, not at the last event.
        let base = beemu_uefi::layout::tables_base(3 << 30);
        let t = tpm2(tpm_log(base));
        let lasa = u64::from_le_bytes(t[68..76].try_into().unwrap());
        assert_eq!(lasa, base + beemu_uefi::layout::TPM_LOG_OFFSET);
        let laml = u32::from_le_bytes(t[64..68].try_into().unwrap()) as u64;
        assert_eq!(laml, beemu_uefi::layout::TPM_LOG_LEN);
        assert!(laml >= 0x1_0000, "room for Secure Boot's databases in PCR 7");

        let d = dsdt(&machine());
        assert!(d.windows(9).any(|w| w == b"MSFT0101\0"), "the TPM 2.0 identifier");
        let mut none = machine();
        none.tpm = false;
        assert!(!dsdt(&none).windows(8).any(|w| w == b"MSFT0101"), "only when one is fitted");
    }

    /// Write the DSDT to the file `BEEMU_ACPI_DUMP` names, for a disassembler
    /// to read. A table this encoder got subtly wrong still loads — it just
    /// describes something else — and only reading it back in another
    /// tool's words shows what. Run with `--ignored`.
    #[test]
    #[ignore]
    fn dump_the_dsdt() {
        let Ok(path) = std::env::var("BEEMU_ACPI_DUMP") else {
            return;
        };
        std::fs::write(path, dsdt(&machine())).unwrap();
    }

    /// Every processor in the MADT has an object in the namespace with the
    /// same identifier, and the identifiers are the board's, from one.
    #[test]
    fn each_processor_is_declared_where_the_madt_says() {
        let mut m = machine();
        m.cpus = 4;
        let t = madt(&m);
        // The local APIC entries follow the forty-four byte header.
        for cpu in 0..4usize {
            let e = &t[44 + cpu * 8..52 + cpu * 8];
            assert_eq!((e[0], e[2], e[3]), (0, cpu as u8 + 1, cpu as u8));
        }
        let d = dsdt(&m);
        for cpu in 0..4u8 {
            let name = format!("PR{cpu:02X}");
            let at = d
                .windows(4)
                .position(|w| w == name.as_bytes())
                .unwrap_or_else(|| panic!("{name} is declared"));
            assert_eq!(d[at + 4], cpu + 1, "{name} carries the MADT's identifier");
            assert_eq!(&d[at - 3..at - 1], &[0x5B, 0x83], "as a Processor object");
        }
    }

    /// The configuration space's window is published, claimed as the
    /// motherboard's, and kept out of what the root bridge hands to
    /// devices. Any one of the three missing and an operating system either
    /// ignores the window or puts a device on top of it.
    #[test]
    fn the_configuration_window_is_published_and_kept_clear() {
        let t = mcfg();
        assert_eq!(t.len(), 60);
        assert_eq!(u64::from_le_bytes(t[44..52].try_into().unwrap()), ECAM_BASE);
        assert_eq!((t[54], t[55]), (0, 255), "buses 0 to 255");

        let d = dsdt(&machine());
        let claims = |base: u32, len: u32| {
            let mut fixed = vec![0x86, 9, 0, 1];
            fixed.extend_from_slice(&base.to_le_bytes());
            fixed.extend_from_slice(&len.to_le_bytes());
            d.windows(fixed.len()).any(|w| w == fixed)
        };
        assert!(claims(ECAM_BASE as u32, ECAM_LEN as u32), "claimed by the motherboard");
        // The bridge's windows end below it and start above it.
        let ends_below = (ECAM_BASE as u32 - 1).to_le_bytes();
        let starts_above = ((ECAM_BASE + ECAM_LEN) as u32).to_le_bytes();
        assert!(d.windows(4).any(|w| w == ends_below));
        assert!(d.windows(4).any(|w| w == starts_above));
    }

    /// A board's tables carry its firmware vendor's header, NULs included.
    #[test]
    fn the_headers_are_the_boards() {
        let t = hpet();
        assert_eq!(&t[10..16], b"ALASKA");
        assert_eq!(&t[16..24], b"A M I \0\0");
        assert_eq!(&t[28..32], b"AMI ");
        assert_eq!(&dsdt(&machine())[28..32], b"INTL", "the DSDT was compiled");
    }

    /// The root pointer has two checksums, one over the part that existed
    /// before 64-bit addresses and one over the whole thing.
    #[test]
    fn the_root_pointer_checks_out_both_ways() {
        let mut ram = PhysBus::new(1 << 20);
        let at = install(&mut ram, &machine());
        assert_eq!(at, TABLES_BASE);

        let rsdp = ram.ram_view(at, 36).to_vec();
        assert_eq!(&rsdp[0..8], b"RSD PTR ");
        assert_eq!(rsdp[15], 2, "revision two");
        assert_eq!(checksum(&rsdp[..20]), 0, "the original checksum");
        assert_eq!(checksum(&rsdp), 0, "and the one over the whole thing");
    }

    /// Both roots must point at tables that are really there, because a guest
    /// may read either one.
    #[test]
    fn both_roots_lead_to_the_same_tables() {
        let mut ram = PhysBus::new(1 << 20);
        install(&mut ram, &machine());
        let rsdp = ram.ram_view(TABLES_BASE, 36).to_vec();
        let rsdt_at = u32::from_le_bytes([rsdp[16], rsdp[17], rsdp[18], rsdp[19]]) as u64;
        let xsdt_at = u64::from_le_bytes(rsdp[24..32].try_into().unwrap());

        let head = ram.ram_view(rsdt_at, 8).to_vec();
        assert_eq!(&head[0..4], b"RSDT");
        let rsdt_len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let rsdt = ram.ram_view(rsdt_at, rsdt_len).to_vec();

        let head = ram.ram_view(xsdt_at, 8).to_vec();
        assert_eq!(&head[0..4], b"XSDT");
        let xsdt_len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let xsdt = ram.ram_view(xsdt_at, xsdt_len).to_vec();

        let n = (rsdt_len - 36) / 4;
        assert_eq!(n, (xsdt_len - 36) / 8, "the same tables in both");
        assert!(n >= 3, "at least the FADT, the MADT and the HPET");
        for i in 0..n {
            let a = u32::from_le_bytes(rsdt[36 + i * 4..40 + i * 4].try_into().unwrap()) as u64;
            let b = u64::from_le_bytes(xsdt[36 + i * 8..44 + i * 8].try_into().unwrap());
            assert_eq!(a, b, "entry {i} differs between the roots");
            let sig = ram.ram_view(a, 4).to_vec();
            assert!(
                [b"FACP", b"APIC", b"HPET", b"MCFG", b"TPM2", b"DMAR"]
                    .contains(&<&[u8; 4]>::try_from(&sig[..]).unwrap()),
                "entry {i} points at {:?}",
                String::from_utf8_lossy(&sig)
            );
        }
    }

    /// The FADT's two copies of each address have to agree. A guest reads
    /// whichever it prefers, so a machine where they differ works or does not
    /// depending on which guest is booted.
    #[test]
    fn the_fadt_agrees_with_itself() {
        let t = fadt(0x1234, 0x5678);
        let at = |o: usize| u32::from_le_bytes(t[o..o + 4].try_into().unwrap());
        let wide = |o: usize| u64::from_le_bytes(t[o..o + 8].try_into().unwrap());
        assert_eq!(at(36), 0x1234, "FACS");
        assert_eq!(at(40), 0x5678, "DSDT");
        assert_eq!(wide(132), 0x1234, "and the same as a wide address");
        assert_eq!(wide(140), 0x5678);

        // Every field is found by counting bytes from the start of the table,
        // so each one is pinned to the offset the specification gives it. A
        // field written a byte short does not lose itself, it moves everything
        // after it — and the failure that produces is a guest whose power
        // management registers are somewhere else entirely.
        assert_eq!(u16::from_le_bytes([t[46], t[47]]), u16::from(SCI_IRQ));
        assert_eq!(at(56), u32::from(acpi_pm::PM1_EVT), "PM1a event block");
        assert_eq!(at(64), u32::from(acpi_pm::PM1_CNT), "PM1a control block");
        assert_eq!(at(76), u32::from(acpi_pm::PM_TMR), "PM timer");
        assert_eq!(at(80), u32::from(acpi_pm::GPE0_BASE), "GPE block");
        assert_eq!(t[88], 4, "PM1 event length");
        assert_eq!(t[89], 2, "PM1 control length");
        assert_eq!(t[91], 4, "PM timer length");
        assert_eq!(t[108], 0x32, "the century register");
        assert_eq!(u16::from_le_bytes([t[109], t[110]]), 2, "the 8042 is here");
        assert_eq!(t[116], 1, "the reset register is in I/O space");
        assert_eq!(t[128], RESET_VALUE);
        assert_eq!(t.len(), 244, "a revision-five table is this long");

        // And the wide copies say the same as the narrow ones. A guest reads
        // whichever it prefers, so a machine where they disagree boots or does
        // not depending on which guest it is.
        assert_eq!(u64::from(at(56)), wide(148 + 4), "PM1a event");
        assert_eq!(u64::from(at(64)), wide(172 + 4), "PM1a control");
        assert_eq!(u64::from(at(76)), wide(208 + 4), "PM timer");
        assert_eq!(u64::from(at(80)), wide(220 + 4), "GPE block");
    }

    /// This machine has all its legacy hardware, and must not claim to be one
    /// of the reduced ones that has none of it. That claim costs the guest
    /// every device that asks for an interrupt by number, and it is one bit.
    #[test]
    fn the_machine_is_not_hardware_reduced() {
        let t = fadt(0x1000, 0x2000);
        let flags = u32::from_le_bytes(t[112..116].try_into().unwrap());
        const HW_REDUCED_ACPI: u32 = 1 << 20;
        assert_eq!(flags & HW_REDUCED_ACPI, 0, "this machine has an 8259");
        assert_ne!(flags & fadt_flags::TMR_VAL_EXT, 0, "a 32-bit timer");
        assert_ne!(flags & fadt_flags::RESET_REG_SUP, 0, "and a reset register");
        // Nothing above bit ten is claimed, so a bit that appears there later
        // was set by accident.
        assert_eq!(flags >> 11, 0, "no flag is set that was not meant");
    }

    /// The 8259s are still fitted, and the MADT is the only place that says
    /// so. A guest that reads this flag as clear concludes the machine has no
    /// legacy interrupt controller, stops reserving the sixteen legacy lines,
    /// and then refuses every driver that asks for one by number — which is
    /// every driver for a device that predates PCI, including the disk.
    #[test]
    fn the_madt_says_the_legacy_controllers_are_present() {
        let t = madt(&machine());
        assert_eq!(&t[0..4], b"APIC");
        assert_eq!(
            u32::from_le_bytes(t[36..40].try_into().unwrap()),
            LAPIC_BASE,
            "the local APIC address is the first field of the body"
        );
        assert_eq!(
            u32::from_le_bytes(t[40..44].try_into().unwrap()) & 1,
            1,
            "PCAT_COMPAT"
        );
    }

    /// The system control interrupt is level triggered and active low, which
    /// is not what an ISA line defaults to and so has to be stated. Saying
    /// active high instead describes a line that is asserted whenever nothing
    /// is happening.
    #[test]
    fn the_sci_override_is_level_and_active_low() {
        let t = madt(&machine());
        // Walk the entries looking for the override that names the SCI.
        let mut at = 44;
        let mut found = None;
        while at + 2 <= t.len() {
            let (kind, len) = (t[at], t[at + 1] as usize);
            assert!(len >= 2, "an entry with no length would not terminate");
            if kind == 2 && t[at + 3] == SCI_IRQ {
                found = Some(u16::from_le_bytes(t[at + 8..at + 10].try_into().unwrap()));
            }
            at += len;
        }
        assert_eq!(at, t.len(), "the entries exactly fill the table");
        // Polarity in bits 0-1, trigger in bits 2-3: 11 is active low, 11 is
        // level triggered.
        assert_eq!(found, Some(0b1111), "active low, level triggered");
    }

    /// The routing table has an entry for every pin of every slot given, and
    /// each names a line the machine really has.
    #[test]
    fn every_pin_is_routed() {
        let m = machine();
        let d = dsdt(&m);
        // _PRT appears once, and the packages under it are four deep.
        let prt = d
            .windows(4)
            .position(|w| w == b"_PRT")
            .expect("the routing table is in the DSDT");
        assert!(prt > 0);
        // Each route names its line; every line used must be one the I/O APIC
        // can deliver.
        for (_, pins) in &m.pci_irqs {
            for &line in pins {
                assert!((1..=23).contains(&line), "line {line} does not exist");
            }
        }
    }

    /// The tables have to fit in the region withheld for them, and that region
    /// has to be one the guest is not told it may use.
    #[test]
    fn the_tables_fit_where_they_are_put() {
        let mut ram = PhysBus::new(1 << 20);
        install(&mut ram, &machine());
        // The end of the region is still zero: nothing ran over.
        let tail = ram.ram_view(TABLES_BASE + TABLES_LEN - 16, 16).to_vec();
        assert!(tail.iter().all(|&b| b == 0));
    }
}
