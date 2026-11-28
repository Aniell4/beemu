//! SMBIOS: the machine's description of itself.
//!
//! A set of small tables in the firmware's memory saying who made the board,
//! what the firmware is, what processor is fitted and what memory is in which
//! slot. Nothing needs them to boot. Everything reads them anyway: it is
//! where `dmidecode`, `systeminfo`, the "System Information" window and every
//! installer's hardware report get the name of the machine, and it is the
//! first place anything looks that wants to know whether it is on a real one.
//!
//! This machine had none, which is its own kind of answer. A PC built this
//! century without these tables does not exist, so a guest asking who made
//! the board and hearing nothing has learned what it wanted to know —
//! Windows showed a BIOS version consisting of the ACPI vendor string and a
//! blank where the manufacturer goes.
//!
//! Which board they name is decided in [`crate::identity`], because it has to
//! go with the processor. The processor is described as whatever the guest
//! will actually find when it asks the processor, since a table naming one
//! chip above a CPUID naming another is a contradiction nobody has to look
//! hard for. And the memory is whatever was really given to the machine.

use beemu_mem::Bus;

/// Where the entry point goes: inside the firmware's ROM segment, which is
/// the only place software looks for it, on the sixteen-byte boundary the
/// search steps by. The tables follow straight after. This stretch of the ROM
/// image is empty — it lies between the memory map and the boot parameters.
pub const ENTRY_AT: u64 = 0xF_F600;
const TABLE_AT: u64 = ENTRY_AT + 0x20;
/// The first byte past the room there is, where the boot parameters start.
const LIMIT: u64 = 0xF_FF00;

/// The processor, as the tables will describe it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Processor {
    /// `CPUID.1:EAX` and `:EDX`, which the processor table carries verbatim.
    pub signature: u32,
    pub features: u32,
    /// The brand string, as CPUID spells it.
    pub brand: String,
}

impl Processor {
    /// The processor this program is running on, which under hardware
    /// virtualisation is the one the guest sees.
    #[cfg(target_arch = "x86_64")]
    pub fn host() -> Self {
        use core::arch::x86_64::__cpuid;
        let one = __cpuid(1);
        let mut brand = Vec::new();
        for leaf in 0x8000_0002u32..=0x8000_0004 {
            let r = __cpuid(leaf);
            for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                brand.extend_from_slice(&reg.to_le_bytes());
            }
        }
        let brand = String::from_utf8_lossy(&brand)
            .trim_matches(|c: char| c == '\0' || c == ' ')
            .to_string();
        Self {
            signature: one.eax,
            features: one.edx,
            brand,
        }
    }

    /// The processor the machine profile names, for the backends that model
    /// a processor rather than borrow one.
    pub fn profile() -> Self {
        Self {
            signature: 0x0009_06EA,
            features: 0xBFEB_FBFF,
            brand: "Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz".into(),
        }
    }

    /// The rated speed in megahertz, read out of the brand string — the one
    /// place a processor states it in a form meant to be shown to people.
    fn mhz(&self) -> u16 {
        let Some(at) = self.brand.rfind("GHz") else {
            return 3200;
        };
        let digits: String = self.brand[..at]
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        digits
            .parse::<f32>()
            .map(|ghz| (ghz * 1000.0).round() as u16)
            .unwrap_or(3200)
    }

    /// The family code the specification assigns to each product line.
    fn family(&self) -> u8 {
        let b = &self.brand;
        if b.contains("Core(TM) i9") {
            0xCF
        } else if b.contains("Core(TM) i7") {
            0xC6
        } else if b.contains("Core(TM) i5") {
            0xCD
        } else if b.contains("Core(TM) i3") {
            0xCE
        } else if b.contains("Xeon") {
            0xB3
        } else if b.contains("Ryzen 7") {
            0x69
        } else if b.contains("Ryzen 5") {
            0x6A
        } else if b.contains("Ryzen") {
            0x6B
        } else {
            0x02 // unknown
        }
    }

    fn maker(&self) -> &'static str {
        if self.brand.contains("AMD") {
            "Advanced Micro Devices, Inc."
        } else {
            "Intel(R) Corporation"
        }
    }
}

/// What differs from one machine to the next.
#[derive(Clone, Debug)]
pub struct Machine {
    pub ram_bytes: u64,
    pub cpu: Processor,
    /// The board and its firmware. See [`crate::identity`] for where this
    /// comes from and why it follows the processor.
    pub board: crate::identity::Board,
    /// How many cores are active: the machine's processors, one thread each.
    pub cores: u8,
    /// Something particular to this machine — its disk, say — from which its
    /// serial numbers are drawn. Every machine carrying the same serials
    /// would be as recognisable as carrying none.
    pub seed: u64,
}

/// One structure: a formatted area, then its strings.
struct Structure {
    bytes: Vec<u8>,
    strings: Vec<String>,
}

impl Structure {
    fn new(kind: u8, handle: u16) -> Self {
        let mut bytes = vec![kind, 0];
        bytes.extend_from_slice(&handle.to_le_bytes());
        Self {
            bytes,
            strings: Vec::new(),
        }
    }

    fn u8(mut self, v: u8) -> Self {
        self.bytes.push(v);
        self
    }

    fn u16(mut self, v: u16) -> Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn u32(mut self, v: u32) -> Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn u64(mut self, v: u64) -> Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn raw(mut self, v: &[u8]) -> Self {
        self.bytes.extend_from_slice(v);
        self
    }

    /// A string field: the text goes after the formatted area and the field
    /// holds its one-based position there.
    fn string(mut self, text: &str) -> Self {
        self.strings.push(text.to_string());
        self.bytes.push(self.strings.len() as u8);
        self
    }

    /// The structure as it sits in the table: the formatted area with its
    /// length filled in, each string with its terminator, and one more
    /// terminator to end the set — or two, where there are no strings at all.
    fn finish(mut self) -> Vec<u8> {
        self.bytes[1] = self.bytes.len() as u8;
        for s in &self.strings {
            self.bytes.extend_from_slice(s.as_bytes());
            self.bytes.push(0);
        }
        if self.strings.is_empty() {
            self.bytes.push(0);
        }
        self.bytes.push(0);
        self.bytes
    }
}

/// A small generator, so serials differ between machines and are the same
/// every time one machine boots.
fn mix(seed: u64, salt: u64) -> u64 {
    let mut x = seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const HANDLE_BIOS: u16 = 0x0000;
const HANDLE_SYSTEM: u16 = 0x0001;
const HANDLE_BOARD: u16 = 0x0002;
const HANDLE_CHASSIS: u16 = 0x0003;
const HANDLE_CPU: u16 = 0x0004;
const HANDLE_ARRAY: u16 = 0x0005;
const HANDLE_DIMM: u16 = 0x0006; // and the three after it
const HANDLE_MAPPED: u16 = 0x000A;
const HANDLE_BOOT: u16 = 0x000B;
const HANDLE_END: u16 = 0x000C;
/// "Not provided", for a reference to a structure this table leaves out.
const NONE: u16 = 0xFFFF;
/// "No error information", for the fields that would point at an error log.
const NO_ERROR_INFO: u16 = 0xFFFE;

const SLOTS: [(&str, &str); 4] = [
    ("DIMM_A1", "BANK 0"),
    ("DIMM_A2", "BANK 1"),
    ("DIMM_B1", "BANK 2"),
    ("DIMM_B2", "BANK 3"),
];

/// The structures, in order, each already in its table form.
fn structures(m: &Machine) -> Vec<Vec<u8>> {
    let ram_mb = (m.ram_bytes >> 20).max(1);
    let mut out = Vec::new();

    // Type 0: the firmware.
    out.push(
        Structure::new(0, HANDLE_BIOS)
            .string(&m.board.bios_vendor)
            .string(&m.board.bios_version)
            .u16(0xF000) // where the firmware's code segment starts
            .string(&m.board.bios_date)
            .u8(0xFF) // a sixteen-megabyte flash part
            // What the firmware can do: PCI, upgradeable, shadowed, boots
            // from CD, selectable boot, enhanced disk services.
            .u64((1 << 7) | (1 << 11) | (1 << 12) | (1 << 15) | (1 << 16) | (1 << 19))
            .u8(0x03) // ACPI, USB legacy
            .u8(0x05) // boot specification, targeted content distribution
            .u8(m.board.bios_release.0)
            .u8(m.board.bios_release.1)
            .u8(0xFF) // no embedded controller firmware to report
            .u8(0xFF)
            .finish(),
    );

    // Type 1: the system.
    let mut uuid = [0u8; 16];
    uuid[..8].copy_from_slice(&mix(m.seed, 1).to_le_bytes());
    uuid[8..].copy_from_slice(&mix(m.seed, 2).to_le_bytes());
    out.push(
        Structure::new(1, HANDLE_SYSTEM)
            .string(&m.board.system_vendor)
            .string(&m.board.system_name)
            .string(&m.board.system_version)
            .string("System Serial Number")
            .raw(&uuid)
            .u8(0x06) // woken by the power switch
            .string(&m.board.system_sku)
            .string(&m.board.system_family)
            .finish(),
    );

    // Type 2: the board, which is where the real name is.
    out.push(
        Structure::new(2, HANDLE_BOARD)
            .string(&m.board.vendor)
            .string(&m.board.name)
            .string(&m.board.version)
            .string(&format!("{:015}", mix(m.seed, 3) % 1_000_000_000_000_000))
            .string("Default string")
            .u8(0x09) // a hosting board, and replaceable
            .string("Default string")
            .u16(HANDLE_CHASSIS)
            .u8(0x0A) // motherboard
            .u8(0) // no contained objects
            .finish(),
    );

    // Type 3: the case.
    out.push(
        Structure::new(3, HANDLE_CHASSIS)
            .string("Default string")
            .u8(0x03) // desktop
            .string("Default string")
            .string("Default string")
            .string("Default string")
            .u8(0x03) // boot-up state: safe
            .u8(0x03) // power supply: safe
            .u8(0x03) // thermal: safe
            .u8(0x03) // security: none
            .u32(0) // OEM-defined
            .u8(0) // height unspecified
            .u8(1) // one power cord
            .u8(0) // no contained elements
            .u8(0)
            .string("Default string")
            .finish(),
    );

    // Type 4: the processor.
    let mhz = m.cpu.mhz();
    out.push(
        Structure::new(4, HANDLE_CPU)
            .string(&m.board.socket)
            .u8(0x03) // central processor
            .u8(m.cpu.family())
            .string(m.cpu.maker())
            .u32(m.cpu.signature)
            .u32(m.cpu.features)
            .string(&m.cpu.brand)
            .u8(0x8A) // 1.0 V
            .u16(100) // external clock
            .u16(8300) // the fastest part the socket's firmware admits to
            .u16(mhz)
            .u8(0x41) // socket populated, processor enabled
            .u8(0x01) // upgrade: other
            .u16(NONE) // cache structures are not provided
            .u16(NONE)
            .u16(NONE)
            .string("To Be Filled By O.E.M.")
            .string("To Be Filled By O.E.M.")
            .string("To Be Filled By O.E.M.")
            // The cores, all enabled, one thread each: what the guest is
            // given, which is what it will count for itself.
            .u8(m.cores)
            .u8(m.cores)
            .u8(m.cores)
            .u16(0x04) // 64-bit capable
            .u16(u16::from(m.cpu.family()))
            .finish(),
    );

    // Type 16: the memory slots, as a group.
    out.push(
        Structure::new(16, HANDLE_ARRAY)
            .u8(0x03) // on the system board
            .u8(0x03) // system memory
            .u8(0x03) // no error correction
            .u32(64 * 1024 * 1024) // takes sixty-four gigabytes, in kilobytes
            .u16(NO_ERROR_INFO)
            .u16(SLOTS.len() as u16)
            .u64(0)
            .finish(),
    );

    // Type 17: each slot. All the memory is one module in the first; the
    // others are empty, and say so.
    let (part, size_ok) = match ram_mb {
        4096 => ("M378A5244CB0-CTD", true),
        8192 => ("M378A1K43CB2-CTD", true),
        16384 => ("M378A2K43CB1-CTD", true),
        32768 => ("M378A4G43MB1-CTD", true),
        _ => ("Unknown", false),
    };
    for (i, (locator, bank)) in SLOTS.iter().enumerate() {
        let fitted = i == 0;
        let s = Structure::new(17, HANDLE_DIMM + i as u16)
            .u16(HANDLE_ARRAY)
            .u16(NO_ERROR_INFO);
        let s = if fitted {
            s.u16(64).u16(64).u16(if ram_mb < 0x7FFF { ram_mb as u16 } else { 0x7FFF })
        } else {
            s.u16(0xFFFF).u16(0xFFFF).u16(0)
        };
        let s = s
            .u8(0x09) // DIMM
            .u8(0)
            .string(locator)
            .string(bank)
            .u8(if fitted { 0x1A } else { 0x02 }) // DDR4, or unknown
            .u16(if fitted { 0x4080 } else { 0x0004 }); // synchronous unbuffered
        let s = if fitted {
            s.u16(2666)
                .string(if size_ok { "Samsung" } else { "Unknown" })
                .string(&format!("{:08X}", mix(m.seed, 4) as u32))
                .string("9876543210")
                .string(part)
                .u8(1) // single rank
                .u32(if ram_mb < 0x7FFF { 0 } else { ram_mb as u32 })
                .u16(2666)
                .u16(1200)
                .u16(1200)
                .u16(1200)
        } else {
            s.u16(0)
                .string("NO DIMM")
                .string("NO DIMM")
                .string("NO DIMM")
                .string("NO DIMM")
                .u8(0)
                .u32(0)
                .u16(0)
                .u16(0)
                .u16(0)
                .u16(0)
        };
        out.push(s.finish());
    }

    // Type 19: where that memory sits in the address space.
    let ram_kb = m.ram_bytes >> 10;
    out.push(
        Structure::new(19, HANDLE_MAPPED)
            .u32(0)
            .u32(ram_kb.saturating_sub(1).min(u64::from(u32::MAX - 1)) as u32)
            .u16(HANDLE_ARRAY)
            .u8(1)
            .u64(0)
            .u64(0)
            .finish(),
    );

    // Type 32: how the last boot went. Nothing to report.
    out.push(
        Structure::new(32, HANDLE_BOOT)
            .raw(&[0; 6])
            .u8(0)
            .finish(),
    );

    // Type 127: the end.
    out.push(Structure::new(127, HANDLE_END).finish());
    out
}

/// The entry point and the table it points at.
pub fn build(m: &Machine) -> (Vec<u8>, Vec<u8>) {
    build_at(m, TABLE_AT)
}

fn build_at(m: &Machine, table_at: u64) -> (Vec<u8>, Vec<u8>) {
    let structures = structures(m);
    let largest = structures.iter().map(Vec::len).max().unwrap_or(0);
    let table: Vec<u8> = structures.concat();

    let mut entry = vec![0u8; 0x1F];
    entry[0..4].copy_from_slice(b"_SM_");
    entry[5] = 0x1F;
    entry[6] = 2; // version 2.8
    entry[7] = 8;
    entry[8..10].copy_from_slice(&(largest as u16).to_le_bytes());
    entry[16..21].copy_from_slice(b"_DMI_");
    entry[22..24].copy_from_slice(&(table.len() as u16).to_le_bytes());
    entry[24..28].copy_from_slice(&(table_at as u32).to_le_bytes());
    entry[28..30].copy_from_slice(&(structures.len() as u16).to_le_bytes());
    entry[30] = 0x28;
    // Two checksums: the second half on its own, then the whole. Software
    // checks both and treats a failure of either as there being no tables.
    let sum = |b: &[u8]| b.iter().fold(0u8, |a, &x| a.wrapping_add(x));
    entry[21] = sum(&entry[16..]).wrapping_neg();
    entry[4] = sum(&entry).wrapping_neg();
    (entry, table)
}

/// Put the tables where a guest will look for them.
pub fn install(bus: &mut dyn Bus, m: &Machine) {
    let (entry, table) = build(m);
    assert!(
        TABLE_AT + table.len() as u64 <= LIMIT,
        "the SMBIOS tables no longer fit in the room the ROM leaves them"
    );
    bus.write_bytes(ENTRY_AT, &entry);
    bus.write_bytes(TABLE_AT, &table);
}

/// The same, with the entry point at `entry_at` and the table after it:
/// where a UEFI board's firmware keeps them, which an operating system finds
/// through the firmware rather than by scanning the legacy area.
pub fn install_at(bus: &mut dyn Bus, m: &Machine, entry_at: u64) {
    let table_at = entry_at + 0x20;
    let (entry, table) = build_at(m, table_at);
    bus.write_bytes(entry_at, &entry);
    bus.write_bytes(table_at, &table);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> Machine {
        Machine {
            ram_bytes: 4 << 30,
            cpu: Processor::profile(),
            board: crate::identity::Board::profile(),
            cores: 4,
            seed: 7,
        }
    }

    /// Walk the table as a guest does: formatted area, then strings up to a
    /// double terminator. Returns each structure's type and its strings.
    fn walk(table: &[u8]) -> Vec<(u8, Vec<String>)> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < table.len() {
            let kind = table[at];
            let len = table[at + 1] as usize;
            let mut s = at + len;
            let mut strings = Vec::new();
            while table[s] != 0 {
                let end = s + table[s..].iter().position(|&b| b == 0).unwrap();
                strings.push(String::from_utf8(table[s..end].to_vec()).unwrap());
                s = end + 1;
            }
            // No strings at all is two terminators, not one.
            at = if strings.is_empty() { s + 2 } else { s + 1 };
            out.push((kind, strings));
        }
        out
    }

    /// Both checksums, both anchors, and where a guest searches: a failure
    /// of any one of these and the tables do not exist as far as it can see.
    #[test]
    fn the_entry_point_is_one_a_guest_will_accept() {
        let (entry, table) = build(&machine());
        assert_eq!(&entry[0..4], b"_SM_");
        assert_eq!(&entry[16..21], b"_DMI_");
        assert_eq!(entry.iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);
        assert_eq!(entry[16..].iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);
        assert_eq!(usize::from(u16::from_le_bytes([entry[22], entry[23]])), table.len());
        assert_eq!(ENTRY_AT % 16, 0, "the search steps sixteen bytes at a time");
        assert!((0xF_0000..0x10_0000).contains(&ENTRY_AT), "and covers only this segment");
    }

    /// The count in the entry point, the terminators, and the end marker all
    /// have to agree, or a walker runs off the end of the table.
    #[test]
    fn the_table_walks_cleanly_to_its_end() {
        let (entry, table) = build(&machine());
        let found = walk(&table);
        assert_eq!(found.len(), usize::from(u16::from_le_bytes([entry[28], entry[29]])));
        assert_eq!(found.last().unwrap().0, 127);
        let kinds: Vec<u8> = found.iter().map(|f| f.0).collect();
        assert_eq!(kinds, [0, 1, 2, 3, 4, 16, 17, 17, 17, 17, 19, 32, 127]);
    }

    #[test]
    fn it_names_the_board_and_firmware_the_profile_does() {
        let (_, table) = build(&machine());
        let found = walk(&table);
        assert_eq!(found[0].1[0], "American Megatrends Inc.");
        assert_eq!(found[2].1[0], "ASUSTeK COMPUTER INC.");
        assert_eq!(found[2].1[1], "PRIME Q370M-C");
        let text = String::from_utf8_lossy(&table).to_lowercase();
        for tell in ["beemu", "qemu", "bochs", "virtual", "kvm"] {
            assert!(!text.contains(tell), "the tables say {tell:?}");
        }
    }

    /// The processor table repeats what CPUID says, and a guest can compare.
    #[test]
    fn the_processor_is_the_one_cpuid_reports() {
        let mut m = machine();
        m.cpu = Processor {
            signature: 0x000A_0655,
            features: 0xBFEB_FBFF,
            brand: "Intel(R) Core(TM) i9-10850K CPU @ 3.60GHz".into(),
        };
        let (_, table) = build(&m);
        let found = walk(&table);
        assert_eq!(found[4].1[2], "Intel(R) Core(TM) i9-10850K CPU @ 3.60GHz");
        assert_eq!(m.cpu.mhz(), 3600);
        assert_eq!(m.cpu.family(), 0xCF, "Core i9");
        let cpu_at = table
            .windows(4)
            .position(|w| w == [4, 0x2A, HANDLE_CPU as u8, 0])
            .expect("a processor structure of the 2.6 length");
        assert_eq!(table[cpu_at + 8..cpu_at + 12], 0x000A_0655u32.to_le_bytes());
    }

    /// The memory described is the memory fitted: one module holding all of
    /// it, and a mapped range that ends where the memory does.
    #[test]
    fn the_memory_is_what_the_machine_was_given() {
        let (_, table) = build(&machine());
        let dimm = table
            .windows(4)
            .position(|w| w == [17, 0x28, HANDLE_DIMM as u8, 0])
            .expect("a memory device structure");
        assert_eq!(u16::from_le_bytes([table[dimm + 12], table[dimm + 13]]), 4096);
        let found = walk(&table);
        assert_eq!(found[6].1[0], "DIMM_A1");
        assert_eq!(found[7].1[2], "NO DIMM", "the other slots are empty");
    }

    /// Two machines must not share serial numbers, and one machine must
    /// keep its own from boot to boot.
    #[test]
    fn serials_follow_the_machine() {
        let a = build(&machine()).1;
        let again = build(&machine()).1;
        let mut other = machine();
        other.seed = 8;
        assert_eq!(a, again);
        assert_ne!(a, build(&other).1);
    }

    #[test]
    fn it_fits_in_the_room_the_rom_leaves() {
        let mut m = machine();
        m.cpu.brand = "x".repeat(48);
        let (_, table) = build(&m);
        assert!(TABLE_AT + table.len() as u64 <= LIMIT);
    }
}
