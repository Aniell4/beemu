//! Where things are, as both sides of the machine have to agree on it.
//!
//! The firmware lives in flash at the top of the 32-bit address space, as a
//! board's does: the processor's first fetch is sixteen bytes below 4 GiB, and
//! that is the last sixteen bytes of this region. The VMM builds the flash
//! image at start-up — the firmware the build produced, the glyphs a console
//! draws with, and a page describing the machine — and maps it read-only, so
//! the guest reads it at full speed and a write to it is a write to a chip
//! that ignores it.

/// The flash part: sixteen megabytes, ending at 4 GiB, which is the size of
/// the SPI flash on the boards this machine claims to be.
pub const FLASH_BASE: u64 = 0xFF00_0000;
pub const FLASH_LEN: u64 = 0x0100_0000;

/// The flash descriptor: the first page of every part an Intel chipset
/// boots from, saying how big the part is and where its regions are. The
/// chipset's SPI controller, and every driver for it, reads it first, and a
/// part without one is one Linux's driver declines.
pub const DESCRIPTOR_LEN: u64 = 0x1000;

/// The variable store, at the bottom of the BIOS region, where firmware
/// keeps it.
pub const NVRAM_OFFSET: u64 = 0x1_0000;
pub const NVRAM_LEN: u64 = 0x4_0000;

/// The page describing the machine: see [`Handoff`].
pub const HANDOFF_OFFSET: u64 = 0x5_0000;
/// 256 glyphs, eight pixels wide and sixteen tall, a byte per row.
pub const FONT_OFFSET: u64 = 0x5_1000;
pub const FONT_LEN: u64 = 0x1000;

/// The Secure Boot keys the board ships with — PK, KEK, db, dbx — as signature
/// lists: what the firmware enrolls when its variable store is new, and keeps
/// as the defaults a reset to factory keys goes back to.
pub const KEYS_OFFSET: u64 = 0x5_2000;
pub const KEYS_LEN: u64 = 0x2_E000;

const _: () = assert!(NVRAM_OFFSET >= DESCRIPTOR_LEN);
const _: () = assert!(HANDOFF_OFFSET >= NVRAM_OFFSET + NVRAM_LEN);
const _: () = assert!(KEYS_OFFSET >= FONT_OFFSET + FONT_LEN);
const _: () = assert!(KEYS_OFFSET + KEYS_LEN <= IMAGE_OFFSET);

/// The firmware's code and data, packed by [`crate::pack`].
pub const IMAGE_OFFSET: u64 = 0x10_0000;
/// The reset stub: the last page of the part, with the reset vector at its
/// end. It is real-mode code that takes the processor to long mode, copies
/// the image into memory and jumps into it.
pub const RESET_OFFSET: u64 = FLASH_LEN - 0x1000;
pub const RESET_LEN: u64 = 0x1000;

/// The memory the firmware keeps for itself, at the top of the memory below
/// 4 GiB: the stub's page tables, the stack, and the image. Eight megabytes,
/// aligned to two so the stub can map it with large pages.
pub const REGION_LEN: u64 = 0x80_0000;
/// Offsets within it. The page tables are the stub's: they map the first
/// four gigabytes and are replaced once the firmware has its own.
pub const REGION_TABLES: u64 = 0;
pub const REGION_STACK_TOP: u64 = 0x20_0000;
pub const REGION_IMAGE: u64 = 0x20_0000;

/// Which of the region's addresses the firmware ends up at, for a machine
/// with `low_ram` bytes of memory below 4 GiB. The stub computes the same
/// thing in assembly; the tests hold the two together.
pub const fn region_base(low_ram: u64) -> u64 {
    (low_ram - REGION_LEN) & !0x1F_FFFF
}

/// The platform's tables — ACPI, the TPM's event log, SMBIOS — in the block
/// just below the firmware's region, where a UEFI board's firmware puts them.
/// The legacy area below 1 MiB is where a BIOS puts them, and finding them
/// there on a machine that booted through UEFI is a machine whose tables
/// were written by something other than its firmware.
pub const TABLES_LEN: u64 = 0x4_0000;
pub const fn tables_base(low_ram: u64) -> u64 {
    region_base(low_ram) - TABLES_LEN
}
/// Within it: the first page holds the root pointer and the FACS, which the
/// operating system writes to, so it is kept; the rest of the ACPI tables
/// may be reclaimed once read; then the TPM's log; then SMBIOS.
pub const ACPI_KEPT_LEN: u64 = 0x1000;
pub const ACPI_LEN: u64 = 0x8000;
pub const TPM_LOG_OFFSET: u64 = 0x8000;
/// 64 KiB, EDK2's least and so what boards ship. Secure Boot's databases
/// are measured whole into PCR 7, and dbx alone grows past 20 KiB as Windows
/// Update revokes things. At 32 KiB the dbx event did not fit: the PCR was
/// extended and the event left out, so PCR 7 no longer replayed from the
/// log — which is how a detector (VMAware) told the TPM for a virtual one.
pub const TPM_LOG_LEN: u64 = 0x1_0000;
/// SMBIOS takes a few KiB of this.
pub const SMBIOS_OFFSET: u64 = 0x1_8000;
pub const SMBIOS_LEN: u64 = 0x1_8000;
/// The TCG2 final events table: the measurements made after an operating
/// system's loader took the log, which it reads once it owns the machine.
pub const FINAL_EVENTS_OFFSET: u64 = 0x3_0000;
pub const FINAL_EVENTS_LEN: u64 = 0x1_0000;
const _: () = assert!(TPM_LOG_OFFSET >= ACPI_LEN);
const _: () = assert!(SMBIOS_OFFSET >= TPM_LOG_OFFSET + TPM_LOG_LEN);
const _: () = assert!(FINAL_EVENTS_OFFSET >= SMBIOS_OFFSET + SMBIOS_LEN);
const _: () = assert!(FINAL_EVENTS_OFFSET + FINAL_EVENTS_LEN <= TABLES_LEN);

/// The page the VMM writes describing the machine.
///
/// It stands for what a board's firmware learns by training its memory and
/// walking its buses before any of this code would run. The memory map is the
/// part it cannot work out by asking hardware this machine has; the tables'
/// addresses are where the VMM, which authored them, put them.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Handoff {
    /// [`HANDOFF_MAGIC`].
    pub magic: [u8; 8],
    /// The top of the memory below 4 GiB. Read by the stub at this offset, so
    /// it stays the second field.
    pub ram_below_4g: u64,
    /// How much memory there is above 4 GiB.
    pub ram_above_4g: u64,
    /// The ACPI root pointer, already written into memory.
    pub rsdp: u64,
    /// The SMBIOS entry point, already written into memory.
    pub smbios: u64,
    /// The platform tables' block (see [`tables_base`]), where the TPM's
    /// event log goes.
    pub tables: u64,
    /// Bit 0: write what the firmware does to the first serial port. Bit 1:
    /// Secure Boot is enabled in the firmware's settings.
    pub debug: u32,
    /// How many processors the tables describe.
    pub cpus: u32,
    /// How many of `map` are filled in.
    pub map_count: u32,
    pub _pad: u32,
    pub map: [MapEntry; MAP_MAX],
    /// The monitor's preferred mode, as a board reads it from the monitor's
    /// EDID: the firmware starts the display in it. Zero for none.
    ///
    /// It matters past the firmware. An operating system with no driver for
    /// the adapter — Windows, with its Basic Display driver — keeps the mode
    /// the firmware left and can offer no other, so a board that started in
    /// 1024x768 left a desktop locked at 1024x768 on a 1920x1080 monitor.
    pub display_width: u32,
    pub display_height: u32,
}

pub const HANDOFF_MAGIC: [u8; 8] = *b"BEEMUHO1";
pub const MAP_MAX: usize = 32;
/// Write the firmware's own account of itself to COM1.
pub const DEBUG_SERIAL: u32 = 1;
/// Secure Boot is switched on in the firmware's settings: with a platform
/// key enrolled, images are checked against db and dbx before they run.
pub const SECURE_BOOT: u32 = 2;

/// The factory keys' format in flash: "BEEMUKEY", a count, then for each a
/// name of eight bytes (NUL-padded ASCII), a length, and the signature
/// lists themselves.
pub const KEYS_MAGIC: [u8; 8] = *b"BEEMUKEY";

pub fn encode_keys(keys: &[(&str, &[u8])]) -> alloc::vec::Vec<u8> {
    let mut out = alloc::vec::Vec::new();
    out.extend_from_slice(&KEYS_MAGIC);
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    for (name, data) in keys {
        let mut n = [0u8; 8];
        n[..name.len().min(8)].copy_from_slice(&name.as_bytes()[..name.len().min(8)]);
        out.extend_from_slice(&n);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

/// The keys back out: names and lists.
pub fn decode_keys(b: &[u8]) -> alloc::vec::Vec<(&str, &[u8])> {
    let mut out = alloc::vec::Vec::new();
    if b.len() < 12 || b[..8] != KEYS_MAGIC {
        return out;
    }
    let n = u32::from_le_bytes(b[8..12].try_into().unwrap());
    let mut at = 12;
    for _ in 0..n {
        let Some(head) = b.get(at..at + 12) else { break };
        let end = head[..8].iter().position(|&c| c == 0).unwrap_or(8);
        let Ok(name) = core::str::from_utf8(&b[at..at + end]) else { break };
        let len = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
        let Some(data) = b.get(at + 12..at + 12 + len) else { break };
        out.push((name, data));
        at += 12 + len;
    }
    out
}

/// One range of the physical address space, in the terms an E820 table
/// uses: 1 is memory, 2 is not.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MapEntry {
    pub base: u64,
    pub length: u64,
    pub kind: u32,
    pub _pad: u32,
}

pub const MAP_USABLE: u32 = 1;
pub const MAP_RESERVED: u32 = 2;
/// ACPI tables, which the operating system may take back once it has read
/// them.
pub const MAP_ACPI_RECLAIM: u32 = 3;
/// Memory the firmware and the operating system share for good.
pub const MAP_ACPI_NVS: u32 = 4;

impl Handoff {
    pub const fn empty() -> Self {
        Handoff {
            magic: HANDOFF_MAGIC,
            ram_below_4g: 0,
            ram_above_4g: 0,
            rsdp: 0,
            smbios: 0,
            tables: 0,
            debug: 0,
            cpus: 1,
            map_count: 0,
            _pad: 0,
            map: [MapEntry {
                base: 0,
                length: 0,
                kind: 0,
                _pad: 0,
            }; MAP_MAX],
            display_width: 0,
            display_height: 0,
        }
    }

    /// The bytes the VMM puts in flash.
    pub fn to_bytes(&self) -> alloc::vec::Vec<u8> {
        let mut out = alloc::vec::Vec::with_capacity(core::mem::size_of::<Self>());
        out.extend_from_slice(&self.magic);
        for v in [self.ram_below_4g, self.ram_above_4g, self.rsdp, self.smbios, self.tables] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in [self.debug, self.cpus, self.map_count, 0] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for e in &self.map {
            out.extend_from_slice(&e.base.to_le_bytes());
            out.extend_from_slice(&e.length.to_le_bytes());
            out.extend_from_slice(&e.kind.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.extend_from_slice(&self.display_width.to_le_bytes());
        out.extend_from_slice(&self.display_height.to_le_bytes());
        out
    }
}

const _: () = assert!(core::mem::size_of::<Handoff>() <= 0x1000);
// The firmware reads the structure in place; `to_bytes` writes it field by
// field. Where they put the monitor's mode has to be the same place.
const _: () = assert!(core::mem::offset_of!(Handoff, display_width) == 8 + 5 * 8 + 4 * 4 + MAP_MAX * 24);
const _: () = assert!(core::mem::size_of::<MapEntry>() == 24);
const _: () = assert!(IMAGE_OFFSET >= FONT_OFFSET + FONT_LEN);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bytes_are_the_struct() {
        let mut h = Handoff::empty();
        h.ram_below_4g = 0xC000_0000;
        h.map_count = 1;
        h.map[0] = MapEntry {
            base: 0x10_0000,
            length: 0x1000,
            kind: MAP_USABLE,
            _pad: 0,
        };
        let b = h.to_bytes();
        assert_eq!(b.len(), core::mem::size_of::<Handoff>());
        // SAFETY: Handoff is plain old data and `b` is exactly its size.
        let back: Handoff = unsafe { core::ptr::read_unaligned(b.as_ptr().cast()) };
        assert_eq!(back.ram_below_4g, 0xC000_0000);
        assert_eq!(back.map[0].base, 0x10_0000);
        assert_eq!(back.map_count, 1);
        // The stub reads the top of memory at offset 8.
        assert_eq!(&b[8..16], &0xC000_0000u64.to_le_bytes());
    }

    #[test]
    fn keys_go_in_and_come_out() {
        let b = encode_keys(&[("PK", b"one"), ("dbx", b"three bytes and more")]);
        let k = decode_keys(&b);
        assert_eq!(k, [("PK", &b"one"[..]), ("dbx", &b"three bytes and more"[..])]);
        // Erased flash is no keys.
        assert!(decode_keys(&[0xFF; 64]).is_empty());
    }

    #[test]
    fn the_region_is_below_the_top_and_aligned() {
        let b = region_base(0xC000_0000);
        assert_eq!(b, 0xBF80_0000);
        assert_eq!(b % 0x20_0000, 0);
        assert!(b + REGION_LEN <= 0xC000_0000);
        // A top that is not a multiple of two megabytes rounds down.
        let b = region_base(0x7FFF_0000);
        assert!(b + REGION_LEN <= 0x7FFF_0000);
        assert_eq!(b % 0x20_0000, 0);
    }
}
