//! What a keyboard or mouse plugged into this host says of itself, read
//! from the host's own record of it, for the machine's to be taken for:
//! see `beemu_devices::xhci::likeness`.
//!
//! Read at each start from the device as it is plugged in then, not kept in
//! the machine's file: the descriptors of somebody's own keyboard, serial
//! number and all, are theirs, and a machine file is a thing that gets
//! copied about.

use beemu_devices::xhci::likeness::Likeness;
use std::path::{Path, PathBuf};

/// The device with this vendor and product number (`046d:c53f`), as the
/// host's `/sys/bus/usb/devices` has it.
pub fn from_host(id: &str) -> Result<Likeness, String> {
    from_tree(Path::new("/sys/bus/usb/devices"), id)
}

fn from_tree(tree: &Path, id: &str) -> Result<Likeness, String> {
    let (vendor, product) = id
        .trim()
        .split_once(':')
        .map(|(v, p)| (v.to_ascii_lowercase(), p.to_ascii_lowercase()))
        .ok_or_else(|| format!("{id} is not a vendor and product number like 046d:c53f"))?;
    let said = |dir: &Path, name: &str| std::fs::read_to_string(dir.join(name)).ok().map(|s| s.trim_end().to_string());
    let dir: PathBuf = std::fs::read_dir(tree)
        .map_err(|e| format!("cannot list the host's USB devices ({e})"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|d| said(d, "idVendor").as_deref() == Some(&vendor) && said(d, "idProduct").as_deref() == Some(&product))
        .ok_or_else(|| format!("no USB device {id} is plugged into this computer"))?;

    // The device descriptor, then each configuration with all that hangs
    // off it, as the device gave them.
    let all = std::fs::read(dir.join("descriptors")).map_err(|e| format!("cannot read {id}'s descriptors ({e})"))?;
    if all.len() < 18 + 9 {
        return Err(format!("{id}'s descriptors are cut short"));
    }
    let total = usize::from(u16::from_le_bytes([all[20], all[21]]));
    let configuration = all.get(18..18 + total).ok_or_else(|| format!("{id}'s configuration is cut short"))?.to_vec();
    let device = all[..18].to_vec();

    let mut strings = Vec::new();
    for (index, name) in [(device[14], "manufacturer"), (device[15], "product"), (device[16], "serial")] {
        if let Some(text) = said(&dir, name).filter(|_| index != 0) {
            strings.push((index, text));
        }
    }
    // Each interface's report descriptor, which the host's HID driver
    // keeps beside the interface, and the interface's name if it has one.
    let stem = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
    let mut reports = Vec::new();
    for n in 0..configuration[4] {
        let interface = tree.join(format!("{stem}:{}.{n}", configuration[5]));
        let report = std::fs::read_dir(&interface)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path().join("report_descriptor")))
            .find_map(|p| std::fs::read(p).ok())
            .unwrap_or_default();
        reports.push(report);
        if let Some(text) = said(&interface, "interface") {
            // Its index is in the interface descriptor, which the name
            // alone does not give: found by walking the configuration.
            if let Some(index) = interface_string_index(&configuration, n).filter(|&i| i != 0) {
                strings.push((index, text));
            }
        }
    }
    Ok(Likeness { device, configuration, reports, strings })
}

/// The string index interface `number` names itself by.
fn interface_string_index(configuration: &[u8], number: u8) -> Option<u8> {
    let mut at = 0;
    while at + 2 <= configuration.len() {
        let len = configuration[at] as usize;
        if len < 2 || at + len > configuration.len() {
            break;
        }
        if configuration[at + 1] == 4 && len >= 9 && configuration[at + 2] == number {
            return Some(configuration[at + 8]);
        }
        at += len;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device laid out as the host lays one out, read back whole: the
    /// descriptors split where the configuration begins, the strings put
    /// at the indices the device descriptor gives, and each interface's
    /// report descriptor found under its own directory.
    #[test]
    fn a_device_is_read_as_the_host_records_it() {
        let tree = std::env::temp_dir().join(format!("beemu-usblike-{}", std::process::id()));
        let dev = tree.join("1-4.3");
        let hid = tree.join("1-4.3:1.0").join("0003:1234:5678.0001");
        std::fs::create_dir_all(&dev).unwrap();
        std::fs::create_dir_all(&hid).unwrap();
        let mut all = vec![18, 1, 0, 2, 0, 0, 0, 32, 0x34, 0x12, 0x78, 0x56, 0, 1, 1, 2, 0, 1];
        let configuration = [9, 2, 25, 0, 1, 1, 0, 0xA0, 50, 9, 4, 0, 0, 1, 3, 1, 2, 0, 7, 5, 0x81, 3, 8, 0, 1];
        all.extend_from_slice(&configuration);
        all.extend_from_slice(&[9, 2, 9, 0, 0, 2, 0, 0, 0]); // a second configuration, not wanted
        std::fs::write(dev.join("descriptors"), &all).unwrap();
        std::fs::write(dev.join("idVendor"), "1234\n").unwrap();
        std::fs::write(dev.join("idProduct"), "5678\n").unwrap();
        std::fs::write(dev.join("manufacturer"), "Somebody\n").unwrap();
        std::fs::write(dev.join("product"), "A Mouse\n").unwrap();
        std::fs::write(hid.join("report_descriptor"), [5, 1, 9, 2]).unwrap();

        let l = from_tree(&tree, "1234:5678").unwrap();
        let _ = std::fs::remove_dir_all(&tree);
        assert_eq!(l.device, all[..18]);
        assert_eq!(l.configuration, configuration);
        assert_eq!(l.reports, vec![vec![5, 1, 9, 2]]);
        assert_eq!(l.strings, vec![(1, "Somebody".to_string()), (2, "A Mouse".to_string())]);
        assert!(from_tree(&tree, "1234:9999").is_err());
    }
}
