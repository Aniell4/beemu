//! The boot manager: what the firmware does once everything is in place.
//!
//! Boot options the operating system has written come first, in the order
//! it wrote them; after those, every file system that carries the removable
//! media path, `\EFI\BOOT\BOOTX64.EFI` — discs before disks, as a board
//! with a disc in the drive boots it.

use crate::devpath::{self, Builder};
use crate::efi::*;
use crate::{block, events, handles, image, runtime};
use alloc::vec::Vec;
use beemu_uefi::guid;

fn utf16(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// A Boot#### option's device path, if it is one this firmware can follow.
fn option_path(data: &[u8]) -> Option<Vec<u8>> {
    // Attributes, path length, a description ending in a null character,
    // the path.
    let path_len = u16::from_le_bytes([*data.get(4)?, *data.get(5)?]) as usize;
    let mut at = 6;
    while u16::from_le_bytes([*data.get(at)?, *data.get(at + 1)?]) != 0 {
        at += 2;
    }
    at += 2;
    let active = u32::from_le_bytes(data.get(..4)?.try_into().ok()?) & 1 != 0;
    if !active {
        return None;
    }
    data.get(at..at + path_len).map(|p| p.to_vec())
}

/// Expand a path that starts at a partition — `HD(...)\File` — to the full
/// path of the partition it names, as boot options written by an operating
/// system usually are.
fn expand(short: &[u8]) -> Option<Vec<u8>> {
    if short.len() < 4 || short[0] != devpath::MEDIA || short[1] != devpath::MEDIA_HARD_DRIVE {
        return Some(short.to_vec());
    }
    let node_len = u16::from_le_bytes([short[2], short[3]]) as usize;
    let sig = short.get(24..40)?;
    for &d in block::DEVICES.get().iter() {
        // SAFETY: devices in the list are live.
        let full = unsafe { devpath::bytes((*d).path, false) };
        // The last node of a partition's path is its HD node.
        let mut at = 0;
        let mut last = None;
        while at + 4 <= full.len() {
            let len = u16::from_le_bytes([full[at + 2], full[at + 3]]) as usize;
            if len < 4 {
                break;
            }
            last = Some(at);
            at += len;
        }
        let Some(l) = last else { continue };
        let node = &full[l..];
        if node.len() >= 42 && node[0] == devpath::MEDIA && node[1] == devpath::MEDIA_HARD_DRIVE && &node[24..40] == sig {
            let mut out = full.to_vec();
            out.extend_from_slice(&short[node_len..]);
            return Some(out);
        }
    }
    None
}

fn try_boot(path: *mut DevicePath, number: Option<u16>) -> bool {
    let fw = crate::firmware_handle();
    let mut img: Handle = core::ptr::null_mut();
    // SAFETY: a valid device path.
    let s = unsafe { image::load_image(1, fw, path, core::ptr::null_mut(), 0, &mut img) };
    if s != SUCCESS {
        log!("boot: nothing to load there ({s:#x})");
        return false;
    }
    if let Some(n) = number {
        runtime::set(
            "BootCurrent",
            &guid::GLOBAL_VARIABLE,
            VARIABLE_BOOTSERVICE_ACCESS | VARIABLE_RUNTIME_ACCESS,
            &n.to_le_bytes(),
        );
    }
    // SAFETY: an image just loaded.
    let s = unsafe { image::start_image(img, core::ptr::null_mut(), core::ptr::null_mut()) };
    log!("boot: the loader returned {s:#x}");
    true
}

pub fn run() -> ! {
    events::signal_group(&guid::EVENT_GROUP_READY_TO_BOOT);
    crate::tpm::measure_ready_to_boot();
    loop {
        // What the operating system asked for.
        let order = runtime::get("BootOrder", &guid::GLOBAL_VARIABLE).unwrap_or_default();
        for n in order.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])) {
            let name = alloc::format!("Boot{n:04X}");
            let Some(option) = runtime::get(&name, &guid::GLOBAL_VARIABLE) else {
                continue;
            };
            let Some(full) = option_path(&option).and_then(|p| expand(&p)) else {
                continue;
            };
            log!("boot: {name}");
            let mut b = Builder::new();
            b.0 = full;
            try_boot(b.finish(), Some(n));
        }

        // Then the removable media path on everything.
        let mut volumes = handles::with(&guid::SIMPLE_FILE_SYSTEM);
        volumes.sort_by_key(|&h| !block::from_handle(h).is_some_and(|d| d.optical));
        let file = utf16("\\EFI\\BOOT\\BOOTX64.EFI");
        for h in volumes {
            let Some(dp) = handles::get(h, &guid::DEVICE_PATH) else {
                continue;
            };
            let path = Builder::from_path(dp.cast()).file(&file).finish();
            log!("boot: trying the removable media path");
            try_boot(path, None);
        }

        crate::console::print("\nNo bootable device was found. Press any key to try again.\n");
        let mut key = InputKey::default();
        let mut index = 0usize;
        // SAFETY: the firmware's own console.
        unsafe {
            let con = crate::keyboard::IN.get();
            let e = con.wait_for_key;
            events::wait_for_event(1, &e, &mut index);
            (con.read_key_stroke)(crate::keyboard::IN.ptr(), &mut key);
        }
    }
}
