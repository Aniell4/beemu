//! beemu library: re-exports the BIOS services module for integration tests.

/// What a machine is made of, as a value rather than a pile of environment
/// variables — the definition a manager edits.
pub mod config;

/// Joining the guest's sound card to the host's speakers.
pub mod audio;

/// Machines as files, and the window that lists and launches them.
pub mod manager;

pub mod control;

pub mod passthrough;

pub mod dashboard;

pub mod bios;

/// The guest's firmware: real 16-bit x86 code the guest executes, and the
/// machine description the VMM hands it.
pub mod firmware;

/// The UEFI firmware's flash part: the image `crates/uefi` builds, and the
/// page describing the machine it is put in.
pub mod uefi;

/// The chipset's DMA remapping unit and the ACPI table that describes it.
pub mod iommu;
/// The chipset's I/O APIC, for a machine with interrupt remapping.
pub mod ioapic;

/// The tables that describe the parts of the machine nothing can be asked
/// about: interrupt routing, the power controls, where the APICs are.
pub mod acpi;

/// The tables that say what the machine is: who made the board, what the
/// firmware is, what processor and memory are fitted.
pub mod smbios;

/// Which machine that is: the board and chipset that go with the processor
/// the guest will find.
pub mod identity;

/// The window, on a thread of its own, so that drawing and executing do not
/// wait on each other.
pub mod screen;

/// A monitor's EDID chip, as it answers on a card's two data-channel wires.
pub mod ddc;

/// Frames a program in the guest hands the window itself, found in guest
/// memory by the tags on their pages.
pub mod stream;

/// A keyboard or mouse of the host's, read for the machine's to be taken
/// for.
pub mod usblike;

/// The picture a passed-through NVIDIA card is showing, copied off the card
/// by a channel of our own beside its driver's.
pub mod nvscan;

/// Optional developer bring-up harness: load a Linux `bzImage` directly via the
/// x86 boot protocol (our own loader). This is a convenience for CPU validation,
/// analogous to QEMU's `-kernel`; it is NOT the machine's boot architecture. The
/// OS-agnostic path (our firmware booting whatever is on the disk) is unaffected.
pub mod linux_boot;
