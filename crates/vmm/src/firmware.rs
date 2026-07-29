//! Loading the guest's firmware, and telling it about the machine.
//!
//! The firmware is real 16-bit x86 code (`firmware/bios.asm`), assembled at
//! build time and loaded where a PC's ROM lives. It is executed by the guest
//! under every backend — interpreter, JIT, KVM — because that is what firmware
//! is. The alternative, which this replaces, was Rust that inspected `INT n`
//! before the guest's IVT saw it: an interpreter-only trick that hardware
//! cannot honour, and which reached the disk image directly instead of
//! through the controller the guest is talking to.
//!
//! What the VMM still owes the firmware is the two things firmware cannot
//! work out for itself: the memory map, and where the boot image lives.

use beemu_mem::Bus;

/// Guest physical address of the firmware ROM. The last sixteen bytes of it
/// are the reset vector.
pub const ROM_BASE: u64 = 0xF_0000;
pub const ROM_LEN: u64 = 0x1_0000;

/// Fixed offsets within the ROM that the VMM writes. These are pinned in the
/// assembly for exactly this reason — the code above them may move freely,
/// these may not.
const OFF_E820_COUNT: u64 = 0xF000;
const OFF_E820_TABLE: u64 = 0xF002;
const E820_MAX: usize = 64;
const OFF_BOOT_LBA: u64 = 0xFF00;
const OFF_BOOT_SECTORS: u64 = 0xFF04;
const OFF_BOOT_DRIVE: u64 = 0xFF06;
const OFF_BOOT_CATALOG: u64 = 0xFF08;
const OFF_BOOT_VIRT_SECTORS: u64 = 0xFF0C;

/// The assembled firmware.
pub fn image() -> &'static [u8] {
    include_bytes!(concat!(env!("OUT_DIR"), "/bios.bin"))
}

/// One entry of the memory map, in the layout `INT 15h AX=E820` returns.
#[derive(Clone, Copy, Debug)]
pub struct E820Entry {
    pub base: u64,
    pub length: u64,
    /// 1 usable, 2 reserved.
    pub kind: u32,
}

pub const E820_USABLE: u32 = 1;
pub const E820_RESERVED: u32 = 2;

/// Where the 32-bit hole for memory-mapped devices begins.
///
/// RAM stops here and resumes above 4 GiB, which is what a real machine does
/// with more than about three gigabytes fitted. Every device window lives
/// between here and 4 GiB — the framebuffer, the network card, the local
/// APIC, the structures KVM keeps for itself — so nothing may be mapped as
/// RAM across it. The memory map handed to the guest and the mapping actually
/// installed have to agree about this, which is why the constant is shared
/// rather than written down twice.
pub const PCI_HOLE: u64 = 0xC000_0000;

/// Describe a machine with `ram_bytes` of RAM.
///
/// The VMM authors this rather than the firmware deriving it, because the VMM
/// is what knows the layout. It is also the only way to describe a machine
/// with more than 4 GiB: the CMOS registers firmware would otherwise read
/// report memory above 16 MiB in 16 bits of 64 KiB units, which stops just
/// short of 4 GiB however much is really fitted.
pub fn memory_map(ram_bytes: u64) -> Vec<E820Entry> {
    let mut map = vec![
        // Conventional memory, up to the video window.
        E820Entry {
            base: 0,
            length: 0xA_0000,
            kind: E820_USABLE,
        },
        // The video window, option ROMs and the firmware itself.
        E820Entry {
            base: 0xA_0000,
            length: 0x6_0000,
            kind: E820_RESERVED,
        },
    ];

    // Extended memory, stopping below the 32-bit PCI hole. Anything that does
    // not fit reappears above 4 GiB, which is what a real machine does with
    // more than about 3 GiB fitted.
    let low_len = ram_bytes.saturating_sub(0x10_0000).min(PCI_HOLE - 0x10_0000);
    if low_len > 0 {
        map.push(E820Entry {
            base: 0x10_0000,
            length: low_len,
            kind: E820_USABLE,
        });
    }
    let above = ram_bytes.saturating_sub(0x10_0000).saturating_sub(low_len);
    if above > 0 {
        map.push(E820Entry {
            base: 0x1_0000_0000,
            length: above,
            kind: E820_USABLE,
        });
    }

    // The local APIC window, which is never RAM.
    map.push(E820Entry {
        base: 0xFEE0_0000,
        length: 0x10_0000,
        kind: E820_RESERVED,
    });
    map
}

/// Put the firmware in the guest's ROM and fill in what it needs to know.
pub fn install(bus: &mut dyn Bus, ram_bytes: u64, boot: Option<BootImage>) {
    let rom = image();
    debug_assert_eq!(rom.len() as u64, ROM_LEN);
    bus.write_bytes(ROM_BASE, rom);

    let map = memory_map(ram_bytes);
    assert!(map.len() <= E820_MAX, "memory map is larger than the ROM's table");
    bus.write8(ROM_BASE + OFF_E820_COUNT, map.len() as u8);
    for (i, e) in map.iter().enumerate() {
        let at = ROM_BASE + OFF_E820_TABLE + (i * 20) as u64;
        for (k, b) in e.base.to_le_bytes().iter().enumerate() {
            bus.write8(at + k as u64, *b);
        }
        for (k, b) in e.length.to_le_bytes().iter().enumerate() {
            bus.write8(at + 8 + k as u64, *b);
        }
        for (k, b) in e.kind.to_le_bytes().iter().enumerate() {
            bus.write8(at + 16 + k as u64, *b);
        }
    }

    if let Some(b) = boot {
        for (k, byte) in b.lba.to_le_bytes().iter().enumerate() {
            bus.write8(ROM_BASE + OFF_BOOT_LBA + k as u64, *byte);
        }
        for (k, byte) in b.sectors.to_le_bytes().iter().enumerate() {
            bus.write8(ROM_BASE + OFF_BOOT_SECTORS + k as u64, *byte);
        }
        bus.write8(ROM_BASE + OFF_BOOT_DRIVE, b.drive);
        for (k, byte) in b.catalog_sector.to_le_bytes().iter().enumerate() {
            bus.write8(ROM_BASE + OFF_BOOT_CATALOG + k as u64, *byte);
        }
        for (k, byte) in b.virt_sectors.to_le_bytes().iter().enumerate() {
            bus.write8(ROM_BASE + OFF_BOOT_VIRT_SECTORS + k as u64, *byte);
        }
    }
}

/// Where the boot image lives on the medium, which the VMM resolves by
/// reading the partition table or the El Torito boot catalogue.
#[derive(Clone, Copy, Debug)]
pub struct BootImage {
    /// Sector number, in the medium's own units.
    pub lba: u32,
    /// How many sectors to load.
    pub sectors: u16,
    /// The drive number to report to whatever is loaded: 0x80 for a disk,
    /// 0xE0 for a CD.
    pub drive: u8,
    /// Which sector the El Torito boot catalogue is at.
    ///
    /// A CD loader asks the firmware which disc it came from — INT 13h
    /// AH=4Bh, the specification packet — and identifies its own device by
    /// the answer. Without it, it probes every drive number in turn and
    /// never settles, because a firmware that answers for all of them has
    /// told it nothing.
    pub catalog_sector: u32,
    /// The image's length in 512-byte virtual sectors, which is the unit the
    /// specification packet reports (the firmware reads in 2048-byte ones).
    pub virt_sectors: u16,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reset vector is the last sixteen bytes of the ROM and must be a
    /// far jump — if this is wrong the machine does not start at all.
    #[test]
    fn the_rom_ends_with_a_reset_vector() {
        let rom = image();
        assert_eq!(rom.len(), 0x1_0000);
        assert_eq!(rom[0xFFF0], 0xEA, "a far jump");
        let ip = u16::from_le_bytes([rom[0xFFF1], rom[0xFFF2]]);
        let cs = u16::from_le_bytes([rom[0xFFF3], rom[0xFFF4]]);
        assert_eq!(cs, 0xF000);
        assert_eq!(ip, 0x0000, "into the firmware's entry point");
    }

    /// Small machines put all their RAM below the PCI hole.
    #[test]
    fn a_small_machine_has_one_usable_extended_region() {
        let map = memory_map(256 * 1024 * 1024);
        let usable: Vec<_> = map.iter().filter(|e| e.kind == E820_USABLE).collect();
        assert_eq!(usable.len(), 2, "conventional and extended");
        assert_eq!(usable[1].base, 0x10_0000);
        assert_eq!(usable[1].length, 256 * 1024 * 1024 - 0x10_0000);
    }

    /// A machine with more than fits below 4 GiB has the rest above it —
    /// which the CMOS interface firmware would otherwise read cannot express
    /// at all, and is the reason the VMM authors this map.
    #[test]
    fn a_large_machine_wraps_above_four_gigabytes() {
        let map = memory_map(8 * 1024 * 1024 * 1024);
        let usable: Vec<_> = map.iter().filter(|e| e.kind == E820_USABLE).collect();
        assert_eq!(usable.len(), 3);
        assert_eq!(usable[1].base, 0x10_0000);
        assert_eq!(usable[2].base, 0x1_0000_0000, "the rest, above 4 GiB");
        // Everything fitted is described except the 384 KiB between the top
        // of conventional memory and 1 MiB, which is the video and ROM
        // window on any PC and is not RAM on a real machine either.
        let total: u64 = usable.iter().map(|e| e.length).sum();
        assert_eq!(total, 8 * 1024 * 1024 * 1024 - 0x6_0000);
    }

    /// Nothing may overlap: an overlapping map makes a kernel allocate over
    /// its own devices.
    #[test]
    fn the_map_never_overlaps() {
        for ram in [64 << 20, 256 << 20, 3 << 30, 8u64 << 30] {
            let mut map = memory_map(ram);
            map.sort_by_key(|e| e.base);
            for w in map.windows(2) {
                assert!(
                    w[0].base + w[0].length <= w[1].base,
                    "{:#x}+{:#x} overlaps {:#x} at {ram:#x} of RAM",
                    w[0].base,
                    w[0].length,
                    w[1].base
                );
            }
        }
    }
}
