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
    /// Secure Boot switched on in the firmware's settings.
    pub secure_boot: bool,
    /// The attached monitor's preferred mode, which the firmware starts the
    /// display in. See `monitor_mode`.
    pub monitor: Option<(u32, u32)>,
}

/// The monitor this machine's display is attached to: its preferred mode.
///
/// `BEEMU_RESOLUTION=WxH` says what it is. Otherwise it is the host's own
/// monitor — the machine is shown on it, and its board already comes from
/// the host — as the first connected display reports its preferred mode in
/// `/sys/class/drm`. A host with none (a server, or a session without a
/// display) gives none, and the firmware keeps its default.
pub fn monitor_mode() -> Option<(u32, u32)> {
    if let Ok(v) = std::env::var("BEEMU_RESOLUTION") {
        return parse_mode(&v);
    }
    let mut connectors: Vec<_> = std::fs::read_dir("/sys/class/drm").ok()?.flatten().map(|e| e.path()).collect();
    connectors.sort();
    connectors.iter().find_map(|c| {
        let status = std::fs::read_to_string(c.join("status")).ok()?;
        if status.trim() != "connected" {
            return None;
        }
        // The first mode listed is the one the monitor prefers.
        parse_mode(std::fs::read_to_string(c.join("modes")).ok()?.lines().next()?)
    })
}

/// `1920x1080`, as the kernel and a person both write it.
pub fn parse_mode(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.trim().split_once('x')?;
    // The kernel sometimes appends an "i" for interlaced.
    let h = h.trim_end_matches(|c: char| !c.is_ascii_digit());
    Some((w.parse().ok()?, h.parse().ok()?)).filter(|&(w, h)| w > 0 && h > 0)
}

pub fn handoff(m: &Machine) -> Handoff {
    let mut h = Handoff::empty();
    let low = m.ram_bytes.min(crate::firmware::PCI_HOLE);
    h.ram_below_4g = low;
    h.ram_above_4g = m.ram_bytes - low;
    h.rsdp = m.rsdp;
    h.smbios = m.smbios;
    h.tables = m.tables;
    h.cpus = m.cpus;
    if let Some((w, hh)) = m.monitor {
        h.display_width = w;
        h.display_height = hh;
    }
    h.debug = if m.debug { DEBUG_SERIAL } else { 0 } | if m.secure_boot { SECURE_BOOT } else { 0 };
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
        (t + SMBIOS_OFFSET, SMBIOS_LEN, MAP_RESERVED),
        (t + FINAL_EVENTS_OFFSET, FINAL_EVENTS_LEN, MAP_ACPI_NVS),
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

/// The flash descriptor: a sixteen-megabyte part, a descriptor region in its
/// first page and a BIOS region that is all the rest. No management engine
/// region; nothing on this machine would run one.
pub fn descriptor() -> Vec<u8> {
    let mut d = vec![0xFFu8; DESCRIPTOR_LEN as usize];
    let mut put = |at: usize, v: u32| d[at..at + 4].copy_from_slice(&v.to_le_bytes());
    put(0x10, 0x0FF0_A55A); // the signature
    // FLMAP0: the component section at 0x30, one component; the region
    // section at 0x40, five regions.
    put(0x14, 5 << 24 | 0x04 << 16 | 0x03);
    put(0x18, 0x0010_0008); // masters at 0x80, straps at 0x100
    put(0x1C, 0);
    put(0x30, 0x5); // FLCOMP: sixteen megabytes
    put(0x40, 0x0000_0000); // descriptor: the first page
    put(0x44, 0x0FFF_0001); // BIOS: the rest
    for r in 2..8 {
        put(0x40 + r * 4, 0x0000_7FFF); // unused
    }
    // The host processor may read the descriptor and read and write the
    // BIOS region.
    put(0x80, 0x0020_0300);
    d
}

/// The Secure Boot keys this board ships with: the host board's own, as its
/// firmware has them — the platform key, the key exchange keys, db and dbx —
/// read from the variables it publishes. The machine already takes its board
/// from the host; these are the keys that board came with. None when the
/// host has no platform key to give (a host that is not UEFI, or whose keys
/// were cleared), and the machine is a board in setup mode.
pub fn host_keys() -> Option<Vec<u8>> {
    const GLOBAL: &str = "8be4df61-93ca-11d2-aa0d-00e098032b8c";
    const SECURITY: &str = "d719b2cb-3d3a-4596-a3bc-dad00e67656f";
    let read = |name: &str, owner: &str| -> Option<Vec<u8>> {
        let raw = std::fs::read(format!("/sys/firmware/efi/efivars/{name}-{owner}")).ok()?;
        // The first four bytes are the variable's attributes.
        (raw.len() > 4).then(|| raw[4..].to_vec())
    };
    let pk = read("PK", GLOBAL)?;
    let kek = read("KEK", GLOBAL).unwrap_or_default();
    let db = read("db", SECURITY).unwrap_or_default();
    let dbx = read("dbx", SECURITY).unwrap_or_default();
    let keys = encode_keys(&[("PK", &pk), ("KEK", &kek), ("db", &db), ("dbx", &dbx)]);
    (keys.len() as u64 <= KEYS_LEN).then_some(keys)
}

/// The whole part, sixteen megabytes of it. What is not written is erased
/// flash, which reads as all ones.
pub fn flash(h: &Handoff, font: Option<&[u8]>, nvram: Option<&[u8]>, keys: Option<&[u8]>) -> Vec<u8> {
    let mut part = vec![0xFFu8; FLASH_LEN as usize];
    let put = |part: &mut Vec<u8>, at: u64, bytes: &[u8]| {
        part[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
    };
    put(&mut part, 0, &descriptor());
    if let Some(v) = nvram {
        put(&mut part, NVRAM_OFFSET, &v[..v.len().min(NVRAM_LEN as usize)]);
    }
    put(&mut part, HANDOFF_OFFSET, &h.to_bytes());
    if let Some(k) = keys {
        put(&mut part, KEYS_OFFSET, &k[..k.len().min(KEYS_LEN as usize)]);
    }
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
            secure_boot: false,
            monitor: Some((1920, 1080)),
        });
        // The monitor's mode, where the firmware reads it.
        let b = h.to_bytes();
        let at = 8 + 5 * 8 + 4 * 4 + MAP_MAX * 24;
        assert_eq!(&b[at..at + 8], &[0x80, 0x07, 0, 0, 0x38, 0x04, 0, 0]);
        assert_eq!(parse_mode("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_mode("1920x1080i\n"), Some((1920, 1080)));
        assert_eq!(parse_mode("wide"), None);
        let part = flash(&h, None, None, Some(&encode_keys(&[("PK", b"key")])));
        // The keys where the firmware enrolls them from.
        let at = KEYS_OFFSET as usize;
        assert_eq!(decode_keys(&part[at..at + 64]), [("PK", &b"key"[..])]);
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
        // And the descriptor's signature where a driver reads it.
        assert_eq!(&part[0x10..0x14], &0x0FF0_A55Au32.to_le_bytes());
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
