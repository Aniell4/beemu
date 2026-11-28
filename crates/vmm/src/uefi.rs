//! The UEFI firmware's flash part.
//!
//! The firmware itself is built from `crates/uefi` by the build script. What
//! is assembled here, at start-up, is the part as a board carries it: the
//! variable store at the bottom, a page describing this machine, the glyphs
//! the console draws with, the firmware image, and the reset stub in the last
//! page, where the processor's first fetch lands.

use beemu_uefi::layout::*;

/// The firmware image the build produced.
pub fn image() -> &'static [u8] {
    include_bytes!(concat!(env!("OUT_DIR"), "/uefi.img"))
}

/// The reset stub.
pub fn reset_stub() -> &'static [u8] {
    include_bytes!(concat!(env!("OUT_DIR"), "/uefi-reset.bin"))
}

/// What the firmware is told about the machine.
pub struct Machine {
    pub ram_bytes: u64,
    pub rsdp: u64,
    pub smbios: u64,
    /// The block the tables are in: see `layout::tables_base`.
    pub tables: u64,
    pub cpus: u32,
    pub debug: bool,
}

pub fn handoff(m: &Machine) -> Handoff {
    let mut h = Handoff::empty();
    let low = m.ram_bytes.min(crate::firmware::PCI_HOLE);
    h.ram_below_4g = low;
    h.ram_above_4g = m.ram_bytes - low;
    h.rsdp = m.rsdp;
    h.smbios = m.smbios;
    h.cpus = m.cpus;
    h.debug = if m.debug { DEBUG_SERIAL } else { 0 };
    let mut map: Vec<MapEntry> = crate::firmware::memory_map(m.ram_bytes)
        .iter()
        .map(|e| MapEntry {
            base: e.base,
            length: e.length,
            kind: e.kind,
            _pad: 0,
        })
        .collect();
    // The tables' block, carved out of the memory it sits in: these come
    // after the ranges they overlap, and the firmware applies them in order.
    let t = m.tables;
    for (base, length, kind) in [
        (t, ACPI_KEPT_LEN, MAP_ACPI_NVS),
        (t + ACPI_KEPT_LEN, ACPI_LEN - ACPI_KEPT_LEN, MAP_ACPI_RECLAIM),
        (t + TPM_LOG_OFFSET, TPM_LOG_LEN, MAP_ACPI_NVS),
        (t + SMBIOS_OFFSET, TABLES_LEN - SMBIOS_OFFSET, MAP_RESERVED),
    ] {
        map.push(MapEntry {
            base,
            length,
            kind,
            _pad: 0,
        });
    }
    assert!(map.len() <= MAP_MAX, "the memory map is larger than the handoff's");
    h.map[..map.len()].copy_from_slice(&map);
    h.map_count = map.len() as u32;
    h
}

/// The whole part, sixteen megabytes of it. What is not written is erased
/// flash, which reads as all ones.
pub fn flash(h: &Handoff, font: Option<&[u8]>, nvram: Option<&[u8]>) -> Vec<u8> {
    let mut part = vec![0xFFu8; FLASH_LEN as usize];
    let put = |part: &mut Vec<u8>, at: u64, bytes: &[u8]| {
        part[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
    };
    if let Some(v) = nvram {
        put(&mut part, NVRAM_OFFSET, &v[..v.len().min(NVRAM_LEN as usize)]);
    }
    put(&mut part, HANDOFF_OFFSET, &h.to_bytes());
    if let Some(f) = font {
        put(&mut part, FONT_OFFSET, &f[..f.len().min(FONT_LEN as usize)]);
    }
    put(&mut part, IMAGE_OFFSET, image());
    put(&mut part, RESET_OFFSET, reset_stub());
    part
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_part_ends_with_a_reset_vector() {
        let h = handoff(&Machine {
            ram_bytes: 4 << 30,
            rsdp: tables_base(crate::firmware::PCI_HOLE),
            smbios: tables_base(crate::firmware::PCI_HOLE) + SMBIOS_OFFSET,
            tables: tables_base(crate::firmware::PCI_HOLE),
            cpus: 4,
            debug: false,
        });
        let part = flash(&h, None, None);
        assert_eq!(part.len() as u64, FLASH_LEN);
        // A near jump, sixteen bytes from the end.
        assert_eq!(part[part.len() - 16], 0xE9);
        // The handoff where the stub reads the top of memory.
        let at = HANDOFF_OFFSET as usize + 8;
        assert_eq!(
            u64::from_le_bytes(part[at..at + 8].try_into().unwrap()),
            crate::firmware::PCI_HOLE
        );
        // The image where the stub copies it from.
        let at = IMAGE_OFFSET as usize;
        assert!(beemu_uefi::pack::Header::parse(&part[at..at + 64]).is_some());
    }

    #[test]
    fn the_stub_and_the_layout_agree() {
        // The stub's constants are written out in assembly; these are the
        // ones it would get wrong silently.
        let src = include_str!("../../uefi/reset.asm");
        assert!(src.contains(&format!("FLASH_BASE      equ 0x{FLASH_BASE:X}")));
        assert!(src.contains(&format!("REGION_LEN      equ {REGION_LEN:#x}")));
        assert!(src.contains(&format!("REGION_IMAGE    equ {REGION_IMAGE:#x}")));
        assert!(src.contains(&format!("REGION_STACK    equ {REGION_STACK_TOP:#x}")));
        assert!(src.contains(&format!("HANDOFF         equ FLASH_BASE + {HANDOFF_OFFSET:#x}")));
        assert!(src.contains(&format!("IMAGE           equ FLASH_BASE + {IMAGE_OFFSET:#x}")));
    }
}
