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
/// Whether a hard disk is fitted, which the firmware discovers for itself.
///
/// Nothing on this side writes it — that is the point of it being here. It
/// marks where the firmware's own field sits so the tests can check that the
/// size written next door does not land on top of it.
#[allow(dead_code)]
const OFF_HD_PRESENT: u64 = 0xFF0E;
/// How many sectors it has, which the firmware is told.
const OFF_HD_SECTORS: u64 = 0xFF10;
/// And how many 2048-byte blocks the disc has.
const OFF_CD_BLOCKS: u64 = 0xFF18;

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

/// Where the extended BIOS data area starts. Must match `EBDA_SEG` in the
/// firmware, which puts its disk structures there.
pub const EBDA_BASE: u64 = 0x9_F000;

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

/// The memory-type registers as firmware leaves them on every processor:
/// write-back by default, the video window and the device hole
/// uncacheable.
///
/// Nothing used to program them, so every processor started with
/// MTRRdefType zero: MTRRs off, all memory uncacheable, which no board
/// ships. Windows' hypervisor loader read that, gave up without logging
/// anything, and VBS reported "the hypervisor being unavailable".
///
/// `phys_bits` is the guest's MAXPHYADDR: a variable range's mask covers
/// every address bit, and a mask cut short matches aliases above it.
pub fn mtrrs(phys_bits: u8) -> Vec<(u32, u64)> {
    const UC: u64 = 0;
    const WB: u64 = 6;
    const VALID: u64 = 1 << 11;
    const DEF_TYPE_ENABLED: u64 = 1 << 11;
    const DEF_TYPE_FIXED_ENABLED: u64 = 1 << 10;
    // Eight types in a register, one per fixed range.
    let all = |kind: u64| (0..8).fold(0, |v, i| v | (kind << (i * 8)));
    let address_mask = (1u64 << phys_bits) - 1;
    let hole_size = (1u64 << 32) - PCI_HOLE;
    let mut regs = vec![
        // 0 to 512 KiB in 64 KiB pieces, then to 640 KiB in 16 KiB pieces.
        (0x250, all(WB)),
        (0x258, all(WB)),
        // The legacy video window, 640 KiB to 768 KiB.
        (0x259, all(UC)),
    ];
    // The option ROM and firmware area, 768 KiB to 1 MiB in 4 KiB pieces.
    regs.extend((0x268..=0x26F).map(|index| (index, all(WB))));
    regs.extend([
        // The 32-bit device hole, up to 4 GiB. One range: it is 1 GiB,
        // aligned to its size.
        (0x200, PCI_HOLE | UC),
        (0x201, (address_mask & !(hole_size - 1)) | VALID),
        (0x2FF, DEF_TYPE_ENABLED | DEF_TYPE_FIXED_ENABLED | WB),
    ]);
    regs
}

/// Describe a machine with `ram_bytes` of RAM.
///
/// The VMM authors this rather than the firmware deriving it, because the VMM
/// is what knows the layout. It is also the only way to describe a machine
/// with more than 4 GiB: the CMOS registers firmware would otherwise read
/// report memory above 16 MiB in 16 bits of 64 KiB units, which stops just
/// short of 4 GiB however much is really fitted.
pub fn memory_map(ram_bytes: u64) -> Vec<E820Entry> {
    let mut map = vec![
        // Conventional memory, up to the extended BIOS data area.
        E820Entry {
            base: 0,
            length: EBDA_BASE,
            kind: E820_USABLE,
        },
        // The extended BIOS data area. The firmware keeps the disk
        // controller's command list here and reads it long after a loader has
        // taken the machine over; described as usable, it is memory the
        // loader puts its own code in and the firmware then writes over.
        E820Entry {
            base: EBDA_BASE,
            length: 0xA_0000 - EBDA_BASE,
            kind: E820_RESERVED,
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

    // The PCI Express configuration space's window, which belongs to the
    // chipset. Real firmware reserves it here as well as in ACPI, and an
    // operating system that checks one against the other wants both.
    map.push(E820Entry {
        base: beemu_devices::pci::ECAM_BASE,
        length: beemu_devices::pci::ECAM_LEN,
        kind: E820_RESERVED,
    });

    // The local APIC window, which is never RAM.
    map.push(E820Entry {
        base: 0xFEE0_0000,
        length: 0x10_0000,
        kind: E820_RESERVED,
    });
    map
}

/// Put the firmware in the guest's ROM and fill in what it needs to know.
/// Where the ROM keeps its glyphs, and how big they are.
const OFF_FONT: u64 = 0xE000;
const FONT_HEIGHT: usize = 16;
const FONT_BYTES: usize = 256 * FONT_HEIGHT;

/// Put a character generator in the ROM.
///
/// A video BIOS has carried one since text modes were the only modes, and
/// anything that draws text onto a *graphics* mode asks for it — Windows'
/// boot manager asks six times and, finding none, puts the graphics mode back
/// and sits at a blank screen with a cursor on it.
///
/// The glyphs come from the host at run time rather than living in this
/// repository. The obvious source is a console font, and those are carried
/// under licences this project is not under; borrowing one for the machine
/// that is running is a different thing from shipping it. A machine with no
/// such font still boots — text on a graphics mode is simply invisible, which
/// is the same as today.
fn install_font(bus: &mut dyn Bus) {
    let Some((from, font)) = host_font() else {
        eprintln!("beemu: no 8x16 console font on the host — text over graphics will be blank");
        return;
    };
    eprintln!("beemu: character generator from {}", from.display());
    bus.write_bytes(ROM_BASE + OFF_FONT, &font);
}

/// Find an 8x16 console font on the host and unpack its glyphs.
///
/// PSF version one: a four-byte header, then two hundred and fifty-six
/// characters of `charsize` bytes each. Version two has a longer header and
/// says so in its own magic, and is read the same way once past it.
pub fn host_font() -> Option<(std::path::PathBuf, Vec<u8>)> {
    const DIRS: &[&str] = &[
        "/usr/share/consolefonts",
        "/usr/share/kbd/consolefonts",
        "/usr/lib/kbd/consolefonts",
    ];
    // Latin, sixteen pixels tall, in the VGA shape — the closest thing to the
    // font this call is expected to answer with. Distributions disagree about
    // which of these they ship and whether they compress it, so these are a
    // preference and not a requirement: anything sixteen pixels tall will do,
    // and the scan below finds it.
    const PREFERRED: &[&str] = &[
        "Lat15-VGA16",
        "Lat2-VGA16",
        "default8x16",
        "Uni1-VGA16",
        "Uni2-VGA16",
    ];

    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    for dir in DIRS {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.contains(".psf") {
                continue;
            }
            // Sort the likely ones to the front rather than filtering on the
            // name, because the height in the header is the only thing that
            // actually decides whether a font is usable.
            let rank = PREFERRED.iter().position(|p| name.starts_with(p));
            match rank {
                Some(0) => candidates.insert(0, path),
                Some(_) => {
                    let at = candidates.len().min(PREFERRED.len());
                    candidates.insert(at, path);
                }
                None => candidates.push(path),
            }
        }
    }

    for path in candidates {
        // These are usually kept compressed. Unpacking them through the tool
        // the host already has avoids taking a dependency on a decompressor to
        // read one four-kilobyte table once at start-up.
        let raw = if path.extension().and_then(|e| e.to_str()) == Some("gz") {
            std::process::Command::new("gzip")
                .arg("-dc")
                .arg(&path)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| o.stdout)
        } else {
            std::fs::read(&path).ok()
        };
        if let Some(glyphs) = raw.as_deref().and_then(psf_glyphs) {
            return Some((path, glyphs));
        }
    }
    None
}

/// The glyph bitmaps out of a PSF file, if it is one this can use.
fn psf_glyphs(raw: &[u8]) -> Option<Vec<u8>> {
    // Version one: magic 0x36 0x04, mode, then the height of a character.
    if raw.len() > 4 && raw[0] == 0x36 && raw[1] == 0x04 {
        let height = raw[3] as usize;
        if height != FONT_HEIGHT {
            return None;
        }
        return raw.get(4..4 + FONT_BYTES).map(|g| g.to_vec());
    }
    // Version two: a longer header that says where the glyphs start and how
    // large each is.
    if raw.len() > 32 && raw[0..4] == [0x72, 0xB5, 0x4A, 0x86] {
        let at = u32::from_le_bytes(raw[8..12].try_into().ok()?) as usize;
        let height = u32::from_le_bytes(raw[24..28].try_into().ok()?) as usize;
        if height != FONT_HEIGHT {
            return None;
        }
        return raw.get(at..at + FONT_BYTES).map(|g| g.to_vec());
    }
    None
}

pub fn install(bus: &mut dyn Bus, ram_bytes: u64, boot: Option<BootImage>) {
    let rom = image();
    debug_assert_eq!(rom.len() as u64, ROM_LEN);
    bus.write_bytes(ROM_BASE, rom);
    install_font(bus);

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

/// Tell the firmware how large the hard disk is.
///
/// The firmware finds the disk for itself — it probes the controller — but
/// asking the disk its size means an IDENTIFY through that controller, and
/// this side already knows. It has to be told, because an installer asks the
/// firmware how big its boot disk is and checks that against what its own
/// driver found. A disk the firmware cannot describe is one the installer
/// decides the machine cannot boot from, however well the driver reads it.
pub fn set_hard_disk_size(bus: &mut dyn Bus, sectors: u64) {
    for (k, byte) in sectors.to_le_bytes().iter().enumerate() {
        bus.write8(ROM_BASE + OFF_HD_SECTORS + k as u64, *byte);
    }
}

/// Tell the firmware how large the disc is, in its own 2048-byte blocks.
///
/// A drive the firmware describes with the hard disk's numbers is a drive an
/// operating system cannot place. Windows resolves its own boot device to an
/// optical one, looks for something the firmware described that matches, and
/// finding a forty-gigabyte fixed disk instead concludes the machine has no
/// boot device at all — and then refuses to install to any disk, because none
/// of them is the one it booted from.
pub fn set_optical_size(bus: &mut dyn Bus, blocks: u64) {
    for (k, byte) in blocks.to_le_bytes().iter().enumerate() {
        bus.write8(ROM_BASE + OFF_CD_BLOCKS + k as u64, *byte);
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
    use beemu_mem::PhysBus;

    /// A PSF1 file is a four-byte header and then the glyphs, and the height
    /// in it has to be believed: a font of the wrong height would be written
    /// into the ROM and drawn as noise.
    #[test]
    fn psf_version_one_is_read_and_checked() {
        let mut file = vec![0x36, 0x04, 0x00, FONT_HEIGHT as u8];
        file.extend((0..FONT_BYTES).map(|i| i as u8));
        let glyphs = psf_glyphs(&file).expect("a well-formed font");
        assert_eq!(glyphs.len(), FONT_BYTES);
        assert_eq!(glyphs[0], 0, "the first glyph starts right after the header");

        file[3] = 8;
        assert!(psf_glyphs(&file).is_none(), "eight tall is not what we asked");

        file[3] = FONT_HEIGHT as u8;
        file.truncate(4 + FONT_BYTES - 1);
        assert!(psf_glyphs(&file).is_none(), "a truncated file is not a font");
    }

    /// Version two says where its glyphs begin, so a header of any length is
    /// fine as long as the offset is honoured rather than assumed.
    #[test]
    fn psf_version_two_is_read_from_its_stated_offset() {
        const AT: usize = 32;
        let mut file = vec![0u8; AT];
        file[0..4].copy_from_slice(&[0x72, 0xB5, 0x4A, 0x86]);
        file[8..12].copy_from_slice(&(AT as u32).to_le_bytes());
        file[24..28].copy_from_slice(&(FONT_HEIGHT as u32).to_le_bytes());
        file.extend((0..FONT_BYTES).map(|_| 0xABu8));
        let glyphs = psf_glyphs(&file).expect("a well-formed font");
        assert_eq!(glyphs.len(), FONT_BYTES);
        assert!(glyphs.iter().all(|&b| b == 0xAB), "the header was skipped");

        assert!(psf_glyphs(&file[..8]).is_none(), "no header, no font");
    }

    /// The font sits at a fixed offset the firmware jumps to, and the space
    /// reserved for it has to be the space that gets written.
    #[test]
    fn the_rom_reserves_room_for_the_font() {
        let rom = image();
        let font = OFF_FONT as usize;
        assert!(
            rom[font..font + FONT_BYTES].iter().all(|&b| b == 0),
            "the assembler leaves it blank; the VMM fills it in"
        );
    }

    /// The parameter block is addressed by offset from both sides — the
    /// assembler lays it out, this file writes into it — and neither can see
    /// the other's arithmetic. A field written at the wrong offset lands on
    /// its neighbour, and both are believed.
    #[test]
    fn the_parameter_block_offsets_agree_with_the_rom() {
        let rom = image();
        // The drive byte is the one field with a non-zero value in the
        // assembled image, so it is the one that can be found by looking.
        assert_eq!(
            rom[OFF_BOOT_DRIVE as usize], 0xE0,
            "the boot drive defaults to the optical one and is where it is expected"
        );
        // Everything else in the block starts blank, and the block has to
        // reach far enough to hold both drive sizes.
        let end = (OFF_CD_BLOCKS + 8) as usize;
        assert!(end <= 0xFFF0, "the block stops short of the reset vector");
        assert!(
            rom[OFF_HD_PRESENT as usize..end].iter().all(|&b| b == 0),
            "the VMM fills these in; the assembler leaves them blank"
        );
    }

    /// A disk size written by this side has to be readable at the offset the
    /// firmware reads it from, all eight bytes of it.
    #[test]
    fn the_hard_disk_size_lands_where_the_firmware_looks() {
        let mut ram = PhysBus::new(2 << 20);
        ram.write_bytes(ROM_BASE, image());
        // Forty gigabytes, which is what a disk of that size really counts.
        let sectors = 40u64 * 1024 * 1024 * 1024 / 512;
        set_hard_disk_size(&mut ram, sectors);
        let at = ROM_BASE + OFF_HD_SECTORS;
        let got = u64::from_le_bytes(ram.ram_view(at, 8).try_into().unwrap());
        assert_eq!(got, sectors);
        assert_eq!(
            ram.ram_view(ROM_BASE + OFF_HD_PRESENT, 1)[0],
            0,
            "and does not run backwards over the flag beside it"
        );

        // The disc's size sits beside it and the two must not overlap: one
        // written over the other describes a disc as a fixed disk, which is
        // the whole failure this pair exists to avoid.
        let blocks = 2_368_979u64;
        set_optical_size(&mut ram, blocks);
        let cd = ROM_BASE + OFF_CD_BLOCKS;
        assert_eq!(
            u64::from_le_bytes(ram.ram_view(cd, 8).try_into().unwrap()),
            blocks
        );
        assert_eq!(
            u64::from_le_bytes(ram.ram_view(at, 8).try_into().unwrap()),
            sectors,
            "the disk's size survived the disc's being written"
        );
    }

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
        // of conventional memory and 1 MiB — the video and ROM window on any
        // PC, and not RAM on a real machine either — and the four kilobytes
        // below it the firmware keeps for itself.
        let total: u64 = usable.iter().map(|e| e.length).sum();
        assert_eq!(
            total,
            8 * 1024 * 1024 * 1024 - 0x6_0000 - (0xA_0000 - EBDA_BASE)
        );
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

    /// MTRRs on, write-back by default, and exactly the device hole
    /// uncacheable: an address matches a variable range when its bits under
    /// the mask equal the base's.
    #[test]
    fn memory_types_are_on_and_the_hole_is_uncacheable() {
        let regs = mtrrs(39);
        let get = |i: u32| regs.iter().find(|r| r.0 == i).unwrap().1;
        assert_eq!(get(0x2FF), 0xC06, "enabled, fixed ranges on, default WB");
        assert_eq!(get(0x259), 0, "the video window is uncacheable");
        let (base, mask) = (get(0x200), get(0x201));
        assert_ne!(mask & (1 << 11), 0, "the range is valid");
        let matches = |a: u64| a & mask & !0xFFF == base & mask & !0xFFF;
        assert!(matches(PCI_HOLE) && matches(0xFFFF_FFFF));
        assert!(!matches(PCI_HOLE - 1) && !matches(1 << 32) && !matches(PCI_HOLE + (1 << 32)));
        assert_eq!(base & 0xFF, 0, "uncacheable");
    }
}
