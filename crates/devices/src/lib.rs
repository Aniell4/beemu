//! Device traits and chipset devices.
//!
//! [`Device`] provides identity and lifecycle (name, reset). It is intentionally
//! *not* coupled to [`beemu_mem::Mmio`] or [`beemu_mem::Pio`] — a device may be
//! memory-mapped, port-mapped, or both. The bus registration traits handle the
//! access path. Concrete devices live in submodules.

/// A guest-visible device. Provides identity and lifecycle. A device
/// additionally implements [`beemu_mem::Mmio`] and/or [`beemu_mem::Pio`] for
/// bus access, depending on how it is mapped.
pub trait Device {
    /// Human-readable name, for diagnostics.
    fn name(&self) -> &str {
        "unnamed"
    }
    /// Reset to power-on state.
    fn reset(&mut self) {}
}

/// Interrupt controller interface. The run loop calls [`ack_interrupt`] between
/// guest instructions; if an interrupt is pending (and IF=1), the run loop
/// delivers it to the CPU via `cpu.interrupt(vec, ...)`.
///
/// `ack_interrupt` both checks *and* acknowledges (consumes) the highest-
/// priority pending IRQ, mirroring the CPU's INTA cycle.
pub trait IrqController {
    fn ack_interrupt(&mut self) -> Option<u8>;
}

pub mod pic;
pub mod pit;
pub mod uart;
pub mod kbc;
pub mod pci;
pub mod ide;
pub mod lapic;
pub mod ioapic;
pub mod hpet;
pub mod port61;
pub mod rtc;

/// The host side of the guest's network: a TAP interface, which puts the
/// guest on the real network as a layer-two peer of its own.
pub mod tap;

/// The one service that link is missing: something to hand the guest an
/// address when it asks for one.
pub mod dhcp;

/// The card the guest sees: an Intel 82574L, whose driver is in the box on
/// both Linux and Windows.
pub mod e1000;

/// The storage behind a disk: an image that grows as the guest writes it.
pub mod disk;

/// The SATA controller, which is what a machine of this decade actually has.
pub mod ahci;
/// An NVMe solid-state drive, which is where a machine of this decade keeps
/// its system.
pub mod nvme;

/// The TPM: the chipset's firmware TPM behind its CRB interface, with a
/// software engine answering, and the measurements a board makes at boot.
pub mod tpm;

/// SHA-256, for those measurements.
pub mod sha256;

/// The chipset's SMBus controller and shared SRAM function: present on
/// every board of the family, and so present here.
pub mod smbus;
pub mod spi;

/// An optical drive: the commands a CD or DVD drive answers, whatever
/// controller it hangs off.
pub mod optical;

/// The sound card: an Intel HD Audio controller with one codec on its link.
pub mod hda;

/// The registers ACPI's tables name: the timer, the fixed events and the
/// control that turns the machine off.
pub mod acpi_pm;

pub use acpi_pm::{AcpiPm, PowerRequest};
pub use pic::Pic;
pub use pit::Pit;
pub use uart::Uart16550;
pub use kbc::Kbc8042;
pub use pci::{IntelHostBridge, LpcBridge, PciDevice, PciHostBridge, PiixIdeController};
pub use ide::IdeController;
pub use lapic::Lapic;
pub use ioapic::IoApic;
pub use hpet::Hpet;
pub use port61::Port61;
pub use rtc::Rtc;

/// The USB host controller, and the devices on it.
pub mod xhci;
