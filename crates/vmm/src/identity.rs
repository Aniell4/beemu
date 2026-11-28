//! Which machine this one says it is.
//!
//! The processor decides. A board is built for one socket and its chipset
//! for a couple of processor generations, so a machine's firmware tables,
//! its chipset functions and its processor have to tell one story — and
//! under hardware virtualisation the processor is not ours to choose. The
//! guest runs on the host's and CPUID says so.
//!
//! The first identity this machine had was the profile's: a 300-series board
//! for an i7-8700. Run on a tenth-generation host it described an LGA1151
//! board carrying a processor that only fits LGA1200. Nothing an operating
//! system does depends on that, and anything comparing the pieces against
//! each other has it in three lookups.
//!
//! So when the guest's processor is the host's, the rest of the identity is
//! the host's as well: the same chipset functions and the same board, read
//! from what the host publishes about itself. That is by construction a
//! combination that exists. Only what names a *model* is taken — the part
//! numbers and the board's name. Serial numbers are not read (and mostly
//! cannot be, without privilege); the machine's are its own, see
//! [`crate::smbios`].
//!
//! Where that does not apply — the software backends, which model the
//! profile's processor, or a host laid out differently — the profile stands.

use beemu_devices::pci::Identity;
use std::path::Path;

/// The chipset functions this machine fits, by where they sit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chipset {
    pub host_bridge: Identity,
    pub xhci: Identity,
    pub sata: Identity,
    pub lpc: Identity,
    pub audio: Identity,
    /// The ports cards go in: the processor's graphics port and one of the
    /// chipset's. Optional, because a board with nothing in a slot hides
    /// the slot's port, and the absence says nothing about the chipset.
    pub graphics_port: Option<Identity>,
    pub root_port: Option<Identity>,
    /// The small functions every board has and nothing depends on.
    pub smbus: Option<Identity>,
    pub shared_sram: Option<Identity>,
    /// The SPI controller the firmware writes its flash through.
    pub spi: Option<Identity>,
}

/// What the firmware tables say about the board and its firmware.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Board {
    pub bios_vendor: String,
    pub bios_version: String,
    /// MM/DD/YYYY, as the tables carry it.
    pub bios_date: String,
    /// The firmware's release, major and minor.
    pub bios_release: (u8, u8),
    pub vendor: String,
    pub name: String,
    pub version: String,
    pub system_vendor: String,
    pub system_name: String,
    pub system_version: String,
    pub system_sku: String,
    pub system_family: String,
    /// What the board calls its processor socket.
    pub socket: String,
}

impl Board {
    /// The board in `docs/MACHINE_PROFILE.md`.
    pub fn profile() -> Self {
        Self {
            bios_vendor: "American Megatrends Inc.".into(),
            bios_version: "2401".into(),
            bios_date: "07/12/2019".into(),
            bios_release: (5, 12),
            vendor: "ASUSTeK COMPUTER INC.".into(),
            name: "PRIME Q370M-C".into(),
            version: "Rev X.0x".into(),
            // A retail board is sold without a system around it and its
            // maker leaves these as the placeholders they are; that is what
            // one of these boards really reports.
            system_vendor: "System manufacturer".into(),
            system_name: "System Product Name".into(),
            system_version: "System Version".into(),
            system_sku: "SKU".into(),
            system_family: "To be filled by O.E.M.".into(),
            socket: "LGA1151".into(),
        }
    }
}

/// The socket a processor fits, from its family and model. The firmware
/// tables name it, and it is not published anywhere unprivileged, but it
/// follows from the processor.
pub fn socket_for(signature: u32) -> &'static str {
    let family = (signature >> 8) & 0xF;
    let model = ((signature >> 4) & 0xF) | ((signature >> 12) & 0xF0);
    if family != 6 {
        return "AM4";
    }
    match model {
        0xA5 | 0xA7 => "LGA1200",
        0x97 | 0xB7 | 0xBF => "LGA1700",
        0x3C | 0x3D | 0x46 | 0x47 => "LGA1150",
        0x2A | 0x3A => "LGA1155",
        _ => "LGA1151",
    }
}

/// Read one of the host's published values, trimmed.
fn read(path: &Path) -> Option<String> {
    let s = std::fs::read_to_string(path).ok()?;
    let s = s.trim();
    (!s.is_empty()).then(|| s.to_string())
}

fn read_hex(path: &Path) -> Option<u32> {
    let s = read(path)?;
    u32::from_str_radix(s.trim_start_matches("0x"), 16).ok()
}

/// One of the host's functions, if it is the kind of device expected there.
///
/// The class has to match. A host whose SATA controller is in RAID mode, or
/// whose audio is routed through a DSP, has a different class at the same
/// address, and taking its number would have the guest's operating system
/// loading that mode's driver for a controller that is not in that mode.
fn host_function(root: &Path, address: &str, class: u32) -> Option<Identity> {
    let dir = root.join(address);
    if read_hex(&dir.join("vendor"))? != 0x8086 {
        return None;
    }
    if read_hex(&dir.join("class"))? >> 8 != class {
        return None;
    }
    let sub_vendor = read_hex(&dir.join("subsystem_vendor"))?;
    let sub_device = read_hex(&dir.join("subsystem_device"))?;
    Some(Identity {
        device: read_hex(&dir.join("device"))? as u16,
        revision: read_hex(&dir.join("revision"))? as u8,
        subsystem: (sub_device << 16) | (sub_vendor & 0xFFFF),
    })
}

/// The host's chipset, if it is laid out as this machine is: every function
/// this machine fits, present at the same address with the same class.
/// All or nothing — half of one chipset and half of another is the mixture
/// this exists to avoid.
pub fn host_chipset_at(root: &Path) -> Option<Chipset> {
    Some(Chipset {
        host_bridge: host_function(root, "0000:00:00.0", 0x0600)?,
        xhci: host_function(root, "0000:00:14.0", 0x0C03)?,
        sata: host_function(root, "0000:00:17.0", 0x0106)?,
        lpc: host_function(root, "0000:00:1f.0", 0x0601)?,
        audio: host_function(root, "0000:00:1f.3", 0x0403)?,
        graphics_port: host_function(root, "0000:00:01.0", 0x0604),
        // Whichever of the chipset's ports the host has in use; they are
        // the same part under consecutive numbers.
        root_port: ["0000:00:1c.0", "0000:00:1d.0", "0000:00:1b.0"]
            .iter()
            .find_map(|at| host_function(root, at, 0x0604)),
        smbus: host_function(root, "0000:00:1f.4", 0x0C05),
        shared_sram: host_function(root, "0000:00:14.2", 0x0500),
        spi: host_function(root, "0000:00:1f.5", 0x0C80),
    })
}

/// The host's board, as it describes itself.
pub fn host_board_at(root: &Path, signature: u32) -> Option<Board> {
    let get = |name: &str| read(&root.join(name));
    let profile = Board::profile();

    // The release is the firmware's own two-part number and is always a
    // plain "major.minor".
    let bios_release = get("bios_release")
        .and_then(|r| {
            let (major, minor) = r.split_once('.')?;
            Some((major.parse().ok()?, minor.parse().ok()?))
        })
        .unwrap_or(profile.bios_release);

    // A vendor that is not a name, and a version that is not one of this
    // maker's short numbers, are a firmware that has been modified — and are
    // particular to the one machine they came from, which is exactly what
    // should not be copied. The vendor falls back to the one every such
    // board ships with, and the version to the release it was built as.
    let bios_vendor = get("bios_vendor")
        .filter(|v| v.chars().any(|c| c.is_ascii_alphabetic()))
        .unwrap_or(profile.bios_vendor);
    let bios_version = get("bios_version")
        .filter(|v| v.len() <= 6 || v.chars().any(|c| c.is_ascii_alphabetic()))
        .unwrap_or_else(|| format!("{:02}{:02}", bios_release.0, bios_release.1));

    Some(Board {
        bios_vendor,
        bios_version,
        bios_date: get("bios_date").unwrap_or(profile.bios_date),
        bios_release,
        vendor: get("board_vendor")?,
        name: get("board_name")?,
        version: get("board_version").unwrap_or(profile.version),
        system_vendor: get("sys_vendor").unwrap_or(profile.system_vendor),
        system_name: get("product_name").unwrap_or(profile.system_name),
        system_version: get("product_version").unwrap_or(profile.system_version),
        system_sku: get("product_sku").unwrap_or(profile.system_sku),
        system_family: get("product_family").unwrap_or(profile.system_family),
        socket: socket_for(signature).into(),
    })
}

/// The host's identity, when the whole of it can be had: its chipset laid
/// out as ours is, and a board that names itself. `BEEMU_IDENTITY=profile`
/// declines it, for a machine that should be the same wherever it is run.
pub fn host(signature: u32) -> Option<(Chipset, Board)> {
    if std::env::var("BEEMU_IDENTITY").is_ok_and(|v| v == "profile") {
        return None;
    }
    let chipset = host_chipset_at(Path::new("/sys/bus/pci/devices"))?;
    let board = host_board_at(Path::new("/sys/class/dmi/id"), signature)?;
    Some((chipset, board))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// A host's device directory, as sysfs lays one out.
    fn function(root: &Path, address: &str, device: u32, class: u32) {
        let dir = root.join(address);
        fs::create_dir_all(&dir).unwrap();
        for (file, value) in [
            ("vendor", 0x8086),
            ("device", device),
            ("class", class),
            ("subsystem_vendor", 0x1043),
            ("subsystem_device", 0x8694),
            ("revision", 0x11),
        ] {
            fs::write(dir.join(file), format!("0x{value:04x}\n")).unwrap();
        }
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("beemu-identity-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn a_whole_chipset(root: &Path) {
        function(root, "0000:00:00.0", 0x9B33, 0x060000);
        function(root, "0000:00:14.0", 0x43ED, 0x0C0330);
        function(root, "0000:00:17.0", 0x43D2, 0x010601);
        function(root, "0000:00:1f.0", 0x4387, 0x060100);
        function(root, "0000:00:1f.3", 0xF0C8, 0x040300);
    }

    #[test]
    fn a_host_laid_out_like_this_machine_lends_its_chipset() {
        let root = scratch("whole");
        a_whole_chipset(&root);
        let c = host_chipset_at(&root).expect("every function is where it should be");
        assert_eq!(c.host_bridge.device, 0x9B33);
        assert_eq!(c.sata.device, 0x43D2);
        assert_eq!(c.audio.revision, 0x11);
        assert_eq!(c.lpc.subsystem, 0x8694_1043, "device high, vendor low");
        let _ = fs::remove_dir_all(&root);
    }

    /// A SATA controller in RAID mode is a different class at the same
    /// address. Its number must not be borrowed, and neither must the rest:
    /// four functions of one generation and one of another is the mixture
    /// this is here to prevent.
    #[test]
    fn a_host_that_differs_in_one_function_lends_nothing() {
        let root = scratch("raid");
        a_whole_chipset(&root);
        function(&root, "0000:00:17.0", 0x43D6, 0x010400);
        assert!(host_chipset_at(&root).is_none());
        let _ = fs::remove_dir_all(&root);

        let root = scratch("missing");
        a_whole_chipset(&root);
        fs::remove_dir_all(root.join("0000:00:1f.3")).unwrap();
        assert!(host_chipset_at(&root).is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_board_is_named_and_a_modified_firmware_is_not_copied() {
        let root = scratch("dmi");
        for (file, value) in [
            ("bios_vendor", "186163307"),
            ("bios_version", "186163307"),
            ("bios_date", "01/27/2022"),
            ("bios_release", "14.10"),
            ("board_vendor", "ASUSTeK COMPUTER INC."),
            ("board_name", "TUF GAMING B560-PLUS WIFI"),
            ("board_version", "Rev 1.xx"),
        ] {
            fs::write(root.join(file), format!("{value}\n")).unwrap();
        }
        let b = host_board_at(&root, 0x000A_0655).unwrap();
        assert_eq!(b.name, "TUF GAMING B560-PLUS WIFI");
        assert_eq!(b.bios_date, "01/27/2022");
        assert_eq!(b.bios_release, (14, 10));
        assert_eq!(b.bios_vendor, "American Megatrends Inc.", "not a number");
        assert_eq!(b.bios_version, "1410", "the release it was built as");
        assert_eq!(b.socket, "LGA1200");
        assert_eq!(b.system_name, "System Product Name", "absent, so the usual placeholder");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_socket_follows_the_processor() {
        assert_eq!(socket_for(0x0009_06EA), "LGA1151", "Coffee Lake");
        assert_eq!(socket_for(0x000A_0655), "LGA1200", "Comet Lake");
        assert_eq!(socket_for(0x000B_0671), "LGA1700", "Raptor Lake");
    }
}
