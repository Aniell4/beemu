//! `MachineProfile`: the single source of truth for the fake-real machine
//! identity.
//!
//! Every guest-observable fingerprint (CPUID leaves, MSR whitelist, SMBIOS/DMI,
//! ACPI OEM IDs, PCI device map, MAC OUI, disk model strings, VBIOS, timing
//! calibration) is derived from this profile so no detector can find a
//! contradiction. The full profile is documented in
//! `docs/MACHINE_PROFILE.md`; it is populated across Phases 4-5. Phase 0 ships
//! a placeholder so the seam exists.

/// The target machine identity. Fields are added as the consuming subsystems
/// come online.
pub struct MachineProfile {
    /// Human-readable name, for diagnostics.
    pub name: &'static str,
}

impl MachineProfile {
    /// The Intel Q370 / Coffee Lake target (placeholder; see
    /// `docs/MACHINE_PROFILE.md`).
    pub fn intel_q370_coffee_lake() -> Self {
        Self {
            name: "Intel Q370 / Coffee Lake (placeholder)",
        }
    }
}
