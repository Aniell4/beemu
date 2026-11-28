//! Partition tables: GPT, the MBR before it, and the El Torito boot catalogue
//! that makes a disc bootable.

use crate::guid::Guid;
use alloc::vec::Vec;

/// Blocks of a device.
pub trait Blocks {
    fn block_size(&self) -> u32;
    /// How many blocks there are.
    fn blocks(&self) -> u64;
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), crate::IoError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// The disk's 32-bit signature.
    Mbr { kind: u8, signature: u32 },
    Gpt { kind: Guid, unique: Guid },
    /// A boot image on a disc: its entry in the catalogue, counted from one
    /// as the device path counts it, and the platform it is for.
    ElTorito { entry: u32, platform: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Partition {
    /// Counted from one.
    pub number: u32,
    /// In the parent's blocks.
    pub start: u64,
    pub blocks: u64,
    pub scheme: Scheme,
}

impl Partition {
    /// Whether this is where a boot loader is looked for.
    pub fn is_esp(&self) -> bool {
        match self.scheme {
            Scheme::Mbr { kind, .. } => kind == 0xEF,
            Scheme::Gpt { kind, .. } => kind == crate::guid::PARTITION_ESP,
            Scheme::ElTorito { platform, .. } => platform == PLATFORM_EFI,
        }
    }
}

pub const PLATFORM_EFI: u8 = 0xEF;

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
fn le64(b: &[u8], at: usize) -> u64 {
    le32(b, at) as u64 | (le32(b, at + 4) as u64) << 32
}

/// The partitions of a disk: its GPT if it has a valid one, else its MBR.
pub fn partitions(dev: &mut dyn Blocks) -> Vec<Partition> {
    let bs = dev.block_size() as usize;
    if bs < 512 {
        return Vec::new();
    }
    let mut lba0 = alloc::vec![0u8; bs];
    if dev.read_blocks(0, &mut lba0).is_err() || lba0[510] != 0x55 || lba0[511] != 0xAA {
        return Vec::new();
    }
    let protective = (0..4).any(|i| lba0[0x1BE + i * 16 + 4] == 0xEE);
    if protective {
        if let Some(p) = gpt(dev) {
            return p;
        }
    }
    mbr(&lba0)
}

fn mbr(lba0: &[u8]) -> Vec<Partition> {
    let signature = le32(lba0, 0x1B8);
    let mut out = Vec::new();
    for i in 0..4 {
        let e = &lba0[0x1BE + i * 16..0x1BE + (i + 1) * 16];
        let kind = e[4];
        let start = le32(e, 8) as u64;
        let blocks = le32(e, 12) as u64;
        // Extended partitions hold more partitions rather than a file
        // system; nothing boots from inside one on a UEFI machine.
        if kind == 0 || blocks == 0 || matches!(kind, 0x05 | 0x0F | 0x85 | 0xEE) {
            continue;
        }
        out.push(Partition {
            number: i as u32 + 1,
            start,
            blocks,
            scheme: Scheme::Mbr { kind, signature },
        });
    }
    out
}

fn gpt(dev: &mut dyn Blocks) -> Option<Vec<Partition>> {
    let bs = dev.block_size() as usize;
    let mut h = alloc::vec![0u8; bs];
    dev.read_blocks(1, &mut h).ok()?;
    if &h[..8] != b"EFI PART" {
        return None;
    }
    let size = le32(&h, 12) as usize;
    if !(92..=bs).contains(&size) {
        return None;
    }
    let mut check = h[..size].to_vec();
    check[16..20].fill(0);
    if crate::crc32::crc32(&check) != le32(&h, 16) {
        return None;
    }
    let entries_at = le64(&h, 72);
    let count = le32(&h, 80) as usize;
    let entry_size = le32(&h, 84) as usize;
    if entry_size < 128 || count > 1024 {
        return None;
    }
    let bytes = (count * entry_size).div_ceil(bs) * bs;
    let mut table = alloc::vec![0u8; bytes];
    dev.read_blocks(entries_at, &mut table).ok()?;
    if crate::crc32::crc32(&table[..count * entry_size]) != le32(&h, 88) {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..count {
        let e = &table[i * entry_size..(i + 1) * entry_size];
        let kind = Guid::from_bytes(&e[..16]);
        if kind == Guid::default() {
            continue;
        }
        let first = le64(e, 32);
        let last = le64(e, 40);
        if last < first {
            continue;
        }
        out.push(Partition {
            number: i as u32 + 1,
            start: first,
            blocks: last - first + 1,
            scheme: Scheme::Gpt {
                kind,
                unique: Guid::from_bytes(&e[16..32]),
            },
        });
    }
    Some(out)
}

/// The boot images a disc carries.
///
/// Every entry is offered, whatever platform it is for: which of them holds
/// a file system is for the file system to decide, as it is on any other
/// partition.
pub fn el_torito(dev: &mut dyn Blocks) -> Vec<Partition> {
    let mut out = Vec::new();
    if dev.block_size() != 2048 {
        return out;
    }
    let mut brvd = [0u8; 2048];
    if dev.read_blocks(17, &mut brvd).is_err()
        || brvd[0] != 0
        || &brvd[1..6] != b"CD001"
        || &brvd[7..30] != b"EL TORITO SPECIFICATION"
    {
        return out;
    }
    let catalog = le32(&brvd, 0x47) as u64;
    let mut cat = [0u8; 2048];
    if dev.read_blocks(catalog, &mut cat).is_err() || cat[0] != 1 || cat[30] != 0x55 || cat[31] != 0xAA {
        return out;
    }
    let disc = dev.blocks();
    let push = |entry: &[u8], platform: u8, out: &mut Vec<Partition>| {
        if entry[0] != 0x88 {
            return;
        }
        let count = u16::from_le_bytes([entry[6], entry[7]]) as u64;
        let start = le32(entry, 8) as u64;
        if start >= disc {
            return;
        }
        // The count is in 512-byte units and is sixteen bits wide, so an
        // image of more than 32 MiB cannot say how big it is; those, and
        // the ones that say one or nothing, run to the end of the disc and
        // leave it to the file system inside to know its own size.
        let blocks = if count < 2 || count == 0xFFFF {
            disc - start
        } else {
            (count * 512).div_ceil(2048).min(disc - start)
        };
        let number = out.len() as u32 + 1;
        out.push(Partition {
            number,
            start,
            blocks,
            scheme: Scheme::ElTorito { entry: number, platform },
        });
    };
    push(&cat[32..64], cat[1], &mut out);
    let mut at = 64;
    while at + 32 <= cat.len() {
        let header = cat[at];
        if header != 0x90 && header != 0x91 {
            break;
        }
        let platform = cat[at + 1];
        let n = u16::from_le_bytes([cat[at + 2], cat[at + 3]]) as usize;
        at += 32;
        for _ in 0..n {
            if at + 32 > cat.len() {
                break;
            }
            push(&cat[at..at + 32], platform, &mut out);
            at += 32;
        }
        if header == 0x91 {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem {
        block: u32,
        data: Vec<u8>,
    }
    impl Blocks for Mem {
        fn block_size(&self) -> u32 {
            self.block
        }
        fn blocks(&self) -> u64 {
            (self.data.len() / self.block as usize) as u64
        }
        fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), crate::IoError> {
            let at = lba as usize * self.block as usize;
            buf.copy_from_slice(self.data.get(at..at + buf.len()).ok_or(crate::IoError)?);
            Ok(())
        }
    }

    fn tool(cmd: &str, args: &[&str]) -> bool {
        std::process::Command::new(cmd)
            .args(args)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    #[test]
    fn a_gpt_disk_made_by_sgdisk() {
        let path = std::env::temp_dir().join(std::format!("beemu-gpt-{}.img", std::process::id()));
        let p = path.to_str().unwrap();
        std::fs::write(&path, alloc::vec![0u8; 8 << 20]).unwrap();
        if !tool("sgdisk", &["-n", "1:2048:+2M", "-t", "1:ef00", "-n", "2:0:0", "-t", "2:0700", p]) {
            std::eprintln!("skipping: no sgdisk");
            let _ = std::fs::remove_file(&path);
            return;
        }
        let mut d = Mem {
            block: 512,
            data: std::fs::read(&path).unwrap(),
        };
        let _ = std::fs::remove_file(&path);
        let parts = partitions(&mut d);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].start, 2048);
        assert_eq!(parts[0].blocks, 4096);
        assert!(parts[0].is_esp());
        assert!(!parts[1].is_esp());
        assert_eq!(parts[1].number, 2);

        // A damaged header is not believed; what is left is the protective
        // entry, which is not a partition.
        d.data[512 + 20] ^= 1;
        assert!(partitions(&mut d).is_empty());
    }

    #[test]
    fn an_mbr_disk() {
        let mut data = alloc::vec![0u8; 1 << 20];
        data[0x1B8..0x1BC].copy_from_slice(&0xDEADBEEFu32.to_le_bytes());
        let e = 0x1BE;
        data[e + 4] = 0x07;
        data[e + 8..e + 12].copy_from_slice(&2048u32.to_le_bytes());
        data[e + 12..e + 16].copy_from_slice(&100u32.to_le_bytes());
        data[e + 16 + 4] = 0xEF;
        data[e + 16 + 8..e + 16 + 12].copy_from_slice(&4096u32.to_le_bytes());
        data[e + 16 + 12..e + 16 + 16].copy_from_slice(&8u32.to_le_bytes());
        data[510] = 0x55;
        data[511] = 0xAA;
        let mut d = Mem { block: 512, data };
        let p = partitions(&mut d);
        assert_eq!(p.len(), 2);
        assert_eq!(
            p[0].scheme,
            Scheme::Mbr {
                kind: 7,
                signature: 0xDEADBEEF
            }
        );
        assert!(p[1].is_esp());
    }

    #[test]
    fn a_disc_made_by_xorriso() {
        let dir = std::env::temp_dir().join(std::format!("beemu-iso-{}", std::process::id()));
        let tree = dir.join("tree");
        std::fs::create_dir_all(&tree).unwrap();
        std::fs::write(tree.join("bios.bin"), alloc::vec![0x90u8; 2048]).unwrap();
        std::fs::write(tree.join("efi.img"), alloc::vec![0u8; 1440 * 1024]).unwrap();
        let iso = dir.join("x.iso");
        let made = tool(
            "xorriso",
            &[
                "-as",
                "mkisofs",
                "-quiet",
                "-o",
                iso.to_str().unwrap(),
                "-b",
                "bios.bin",
                "-no-emul-boot",
                "-boot-load-size",
                "4",
                "-eltorito-alt-boot",
                "-e",
                "efi.img",
                "-no-emul-boot",
                tree.to_str().unwrap(),
            ],
        );
        if !made {
            std::eprintln!("skipping: no xorriso");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let mut d = Mem {
            block: 2048,
            data: std::fs::read(&iso).unwrap(),
        };
        let _ = std::fs::remove_dir_all(&dir);
        let p = el_torito(&mut d);
        assert_eq!(p.len(), 2, "{p:?}");
        assert!(!p[0].is_esp());
        assert!(p[1].is_esp());
        // 1440 KiB is 2880 sectors of 512 bytes, 720 of the disc's.
        assert_eq!(p[1].blocks, 720);
        assert_eq!(p[1].scheme, Scheme::ElTorito { entry: 2, platform: PLATFORM_EFI });
    }
}
