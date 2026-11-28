//! FAT12, FAT16 and FAT32: the file system of the EFI system partition, and
//! of the boot image on every bootable disc.
//!
//! Read-only. What the firmware itself reads from one is a boot loader; what
//! writes to one is an operating system, through its own driver. A loader
//! that asks to write through the firmware is told the volume is protected,
//! which every loader worth booting copes with.

use alloc::vec::Vec;

/// Bytes at an offset into the volume.
pub trait Volume {
    fn read(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), IoError>;
}

use crate::IoError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fat12,
    Fat16,
    Fat32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FatError {
    NotFat,
    Io,
    NotFound,
    Corrupt,
}

impl From<IoError> for FatError {
    fn from(_: IoError) -> Self {
        FatError::Io
    }
}

pub const ATTR_READ_ONLY: u8 = 0x01;
pub const ATTR_HIDDEN: u8 = 0x02;
pub const ATTR_SYSTEM: u8 = 0x04;
pub const ATTR_VOLUME_ID: u8 = 0x08;
pub const ATTR_DIRECTORY: u8 = 0x10;
pub const ATTR_ARCHIVE: u8 = 0x20;
const ATTR_LONG_NAME: u8 = 0x0F;

#[derive(Clone, Debug)]
pub struct Fat {
    pub kind: Kind,
    pub sector: u32,
    pub cluster_bytes: u32,
    fat_at: u64,
    root_at: u64,
    root_entries: u32,
    data_at: u64,
    pub clusters: u32,
    root_cluster: u32,
    pub total_bytes: u64,
    pub label: [u8; 11],
}

/// A directory: the fixed root of FAT12 and FAT16, or a cluster chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Root,
    Cluster(u32),
}

/// What a directory entry says, with its long name if it has one.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: Vec<u16>,
    pub attr: u8,
    pub cluster: u32,
    pub size: u32,
    /// Date and time words: created, accessed (date only), written.
    pub created: (u16, u16),
    pub accessed: u16,
    pub written: (u16, u16),
}

impl Entry {
    pub fn is_dir(&self) -> bool {
        self.attr & ATTR_DIRECTORY != 0
    }
}

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

impl Fat {
    /// Read the boot sector and decide whether this is a FAT volume.
    pub fn mount(v: &mut dyn Volume) -> Result<Fat, FatError> {
        let mut bs = [0u8; 512];
        v.read(0, &mut bs)?;
        if bs[510] != 0x55 || bs[511] != 0xAA {
            return Err(FatError::NotFat);
        }
        // A jump instruction first, as every formatter writes.
        if !(bs[0] == 0xEB && bs[2] == 0x90 || bs[0] == 0xE9) {
            return Err(FatError::NotFat);
        }
        let sector = le16(&bs, 11) as u32;
        let per_cluster = bs[13] as u32;
        let reserved = le16(&bs, 14) as u32;
        let fats = bs[16] as u32;
        let root_entries = le16(&bs, 17) as u32;
        let total16 = le16(&bs, 19) as u32;
        let fat16_size = le16(&bs, 22) as u32;
        let total32 = le32(&bs, 32);
        if !matches!(sector, 512 | 1024 | 2048 | 4096)
            || per_cluster == 0
            || !per_cluster.is_power_of_two()
            || fats == 0
            || reserved == 0
        {
            return Err(FatError::NotFat);
        }
        let fat_size = if fat16_size != 0 { fat16_size } else { le32(&bs, 36) };
        let total = if total16 != 0 { total16 } else { total32 };
        let root_sectors = (root_entries * 32).div_ceil(sector);
        let data_sector = reserved + fats * fat_size + root_sectors;
        if total <= data_sector {
            return Err(FatError::NotFat);
        }
        let clusters = (total - data_sector) / per_cluster;
        // The count of clusters decides the type, and nothing else does —
        // the label in the boot sector is a comment.
        let kind = if clusters < 4085 {
            Kind::Fat12
        } else if clusters < 65525 {
            Kind::Fat16
        } else {
            Kind::Fat32
        };
        let mut label = [b' '; 11];
        let at = if kind == Kind::Fat32 { 71 } else { 43 };
        label.copy_from_slice(&bs[at..at + 11]);
        Ok(Fat {
            kind,
            sector,
            cluster_bytes: sector * per_cluster,
            fat_at: reserved as u64 * sector as u64,
            root_at: (reserved + fats * fat_size) as u64 * sector as u64,
            root_entries,
            data_at: data_sector as u64 * sector as u64,
            clusters,
            root_cluster: if kind == Kind::Fat32 { le32(&bs, 44) } else { 0 },
            total_bytes: total as u64 * sector as u64,
            label,
        })
    }

    pub fn root(&self) -> Dir {
        match self.kind {
            Kind::Fat32 => Dir::Cluster(self.root_cluster),
            _ => Dir::Root,
        }
    }

    fn cluster_at(&self, c: u32) -> u64 {
        self.data_at + (c as u64 - 2) * self.cluster_bytes as u64
    }

    fn is_end(&self, c: u32) -> bool {
        c < 2
            || match self.kind {
                Kind::Fat12 => c >= 0xFF8,
                Kind::Fat16 => c >= 0xFFF8,
                Kind::Fat32 => c >= 0x0FFF_FFF8,
            }
            || c >= self.clusters + 2
    }

    /// The cluster after `c` in its chain.
    pub fn next(&self, v: &mut dyn Volume, c: u32) -> Result<u32, FatError> {
        match self.kind {
            Kind::Fat12 => {
                let at = self.fat_at + (c + c / 2) as u64;
                let mut b = [0u8; 2];
                v.read(at, &mut b)?;
                let w = u16::from_le_bytes(b) as u32;
                Ok(if c & 1 != 0 { w >> 4 } else { w & 0xFFF })
            }
            Kind::Fat16 => {
                let mut b = [0u8; 2];
                v.read(self.fat_at + c as u64 * 2, &mut b)?;
                Ok(u16::from_le_bytes(b) as u32)
            }
            Kind::Fat32 => {
                let mut b = [0u8; 4];
                v.read(self.fat_at + c as u64 * 4, &mut b)?;
                Ok(u32::from_le_bytes(b) & 0x0FFF_FFFF)
            }
        }
    }

    /// The chain starting at `first`, as runs of consecutive clusters. Reading
    /// a run is one request to the disk however long it is, which is the
    /// difference between loading a kernel in one read and in thousands.
    pub fn runs(&self, v: &mut dyn Volume, first: u32) -> Result<Vec<(u32, u32)>, FatError> {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let mut c = first;
        let mut steps = 0u32;
        while !self.is_end(c) {
            match runs.last_mut() {
                Some((start, len)) if *start + *len == c => *len += 1,
                _ => runs.push((c, 1)),
            }
            c = self.next(v, c)?;
            steps += 1;
            if steps > self.clusters {
                return Err(FatError::Corrupt);
            }
        }
        Ok(runs)
    }

    /// Read up to `buf.len()` bytes of a chain starting at byte `pos`.
    pub fn read_chain(
        &self,
        v: &mut dyn Volume,
        runs: &[(u32, u32)],
        pos: u64,
        buf: &mut [u8],
    ) -> Result<usize, FatError> {
        let cb = self.cluster_bytes as u64;
        let mut done = 0usize;
        let mut run_start = 0u64;
        for &(first, len) in runs {
            let run_len = len as u64 * cb;
            let here = pos + done as u64;
            if done == buf.len() {
                break;
            }
            if here < run_start + run_len && here >= run_start {
                let into = here - run_start;
                let n = ((run_len - into) as usize).min(buf.len() - done);
                v.read(self.cluster_at(first) + into, &mut buf[done..done + n])?;
                done += n;
            }
            run_start += run_len;
        }
        Ok(done)
    }

    /// Every entry of a directory, long names assembled.
    pub fn list(&self, v: &mut dyn Volume, dir: Dir) -> Result<Vec<Entry>, FatError> {
        let raw = match dir {
            Dir::Root => {
                let mut raw = alloc::vec![0u8; self.root_entries as usize * 32];
                v.read(self.root_at, &mut raw)?;
                raw
            }
            Dir::Cluster(c) => {
                let runs = self.runs(v, c)?;
                let len: u64 = runs.iter().map(|r| r.1 as u64).sum::<u64>() * self.cluster_bytes as u64;
                let mut raw = alloc::vec![0u8; len as usize];
                self.read_chain(v, &runs, 0, &mut raw)?;
                raw
            }
        };
        let mut out = Vec::new();
        let mut long: Vec<u16> = Vec::new();
        let mut long_sum: Option<u8> = None;
        for e in raw.chunks_exact(32) {
            match e[0] {
                0x00 => break,
                0xE5 => {
                    long.clear();
                    long_sum = None;
                    continue;
                }
                _ => {}
            }
            let attr = e[11];
            if attr & 0x3F == ATTR_LONG_NAME {
                let seq = e[0];
                if seq & 0x40 != 0 {
                    long.clear();
                    long_sum = Some(e[13]);
                }
                // Thirteen characters a slot, last slot first: each one goes
                // in front of what has been gathered so far.
                let mut part: Vec<u16> = Vec::with_capacity(13);
                for at in [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30] {
                    part.push(le16(e, at));
                }
                if let Some(end) = part.iter().position(|&c| c == 0) {
                    part.truncate(end);
                }
                part.extend_from_slice(&long);
                long = part;
                continue;
            }
            if attr & ATTR_VOLUME_ID != 0 {
                long.clear();
                long_sum = None;
                continue;
            }
            let short = &e[..11];
            let name = match long_sum {
                Some(sum) if sum == checksum(short) && !long.is_empty() => core::mem::take(&mut long),
                _ => short_name(short, e[12]),
            };
            long.clear();
            long_sum = None;
            let hi = if self.kind == Kind::Fat32 { le16(e, 20) as u32 } else { 0 };
            out.push(Entry {
                name,
                attr,
                cluster: hi << 16 | le16(e, 26) as u32,
                size: le32(e, 28),
                created: (le16(e, 16), le16(e, 14)),
                accessed: le16(e, 18),
                written: (le16(e, 24), le16(e, 22)),
            });
        }
        Ok(out)
    }

    /// Find a path, components separated by backslashes, from `dir`.
    pub fn lookup(&self, v: &mut dyn Volume, dir: Dir, path: &[u16]) -> Result<Option<Entry>, FatError> {
        let mut here = dir;
        let mut found: Option<Entry> = None;
        for part in path.split(|&c| c == b'\\' as u16 || c == b'/' as u16) {
            if part.is_empty() || part == [b'.' as u16] {
                continue;
            }
            let entries = self.list(v, here)?;
            let Some(e) = entries.into_iter().find(|e| same_name(&e.name, part)) else {
                return Ok(None);
            };
            here = if e.cluster == 0 { self.root() } else { Dir::Cluster(e.cluster) };
            found = Some(e);
        }
        Ok(found)
    }
}

/// The checksum of a short name that its long name's slots carry.
fn checksum(short: &[u8]) -> u8 {
    short
        .iter()
        .fold(0u8, |s, &c| s.rotate_right(1).wrapping_add(c))
}

/// "README  TXT" as "README.TXT", lowered where Windows' flags say to.
fn short_name(n: &[u8], case: u8) -> Vec<u16> {
    let lower_base = case & 0x08 != 0;
    let lower_ext = case & 0x10 != 0;
    let mut out = Vec::new();
    let first = if n[0] == 0x05 { 0xE5 } else { n[0] };
    let base = core::iter::once(first).chain(n[1..8].iter().copied());
    for c in base {
        out.push(if lower_base { c.to_ascii_lowercase() } else { c } as u16);
    }
    while out.last() == Some(&(b' ' as u16)) {
        out.pop();
    }
    let ext: Vec<u8> = n[8..11].iter().copied().filter(|&c| c != b' ').collect();
    if !ext.is_empty() {
        out.push(b'.' as u16);
        for c in ext {
            out.push(if lower_ext { c.to_ascii_lowercase() } else { c } as u16);
        }
    }
    out
}

/// FAT names compare without regard to case.
pub fn same_name(a: &[u16], b: &[u16]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| upper(x) == upper(y))
}

fn upper(c: u16) -> u16 {
    match c {
        0x61..=0x7A => c - 0x20,
        0xE0..=0xFE if c != 0xF7 => c - 0x20,
        _ => c,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct Mem(pub Vec<u8>);
    impl Volume for Mem {
        fn read(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            let at = offset as usize;
            buf.copy_from_slice(self.0.get(at..at + buf.len()).ok_or(IoError)?);
            Ok(())
        }
    }

    fn utf16(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    /// Format a volume with `mkfs.fat` and fill it with `mcopy`, when the
    /// host has them, so the reader is tested against the formatter
    /// everyone's EFI partitions come from rather than one written here.
    fn formatted(fat: &str, files: &[(&str, &[u8])]) -> Option<Vec<u8>> {
        use std::process::Command;
        let dir = std::env::temp_dir().join(std::format!(
            "beemu-fat-{}-{fat}-{}",
            std::process::id(),
            files.len()
        ));
        std::fs::create_dir_all(&dir).ok()?;
        let img = dir.join("v.img");
        let size_k = if fat == "32" { "40000" } else { "4096" };
        let _ = std::fs::remove_file(&img);
        let ok = Command::new("mkfs.fat")
            .args(["-C", "-F", fat, "-n", "BEEMUTEST"])
            .arg(&img)
            .arg(size_k)
            .output()
            .ok()?
            .status
            .success();
        if !ok {
            return None;
        }
        for (name, data) in files {
            let src = dir.join("src");
            std::fs::write(&src, data).ok()?;
            if let Some((parent, _)) = name.rsplit_once('/') {
                let mut so_far = std::string::String::new();
                for p in parent.split('/') {
                    so_far.push('/');
                    so_far.push_str(p);
                    let _ = Command::new("mmd")
                        .arg("-i")
                        .arg(&img)
                        .arg(std::format!("::{so_far}"))
                        .output();
                }
            }
            let ok = Command::new("mcopy")
                .arg("-i")
                .arg(&img)
                .arg(&src)
                .arg(std::format!("::/{name}"))
                .output()
                .ok()?
                .status
                .success();
            if !ok {
                return None;
            }
        }
        let bytes = std::fs::read(&img).ok();
        let _ = std::fs::remove_dir_all(&dir);
        bytes
    }

    fn check(fat: &str, kind: Kind) {
        let big: Vec<u8> = (0..200_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let Some(img) = formatted(
            fat,
            &[
                ("EFI/BOOT/BOOTX64.EFI", b"MZ boot loader"),
                ("EFI/BOOT/A rather long name.txt", &big),
            ],
        ) else {
            std::eprintln!("skipping: mkfs.fat or mtools missing");
            return;
        };
        let mut v = Mem(img);
        let f = Fat::mount(&mut v).unwrap();
        assert_eq!(f.kind, kind);
        assert_eq!(&f.label, b"BEEMUTEST  ");
        let e = f
            .lookup(&mut v, f.root(), &utf16("\\efi\\boot\\bootx64.efi"))
            .unwrap()
            .expect("found without regard to case");
        assert_eq!(e.size, 14);
        let runs = f.runs(&mut v, e.cluster).unwrap();
        let mut buf = [0u8; 14];
        assert_eq!(f.read_chain(&mut v, &runs, 0, &mut buf).unwrap(), 14);
        assert_eq!(&buf, b"MZ boot loader");

        let e = f
            .lookup(&mut v, f.root(), &utf16("EFI/BOOT/A rather long name.txt"))
            .unwrap()
            .expect("long name");
        assert_eq!(e.name, utf16("A rather long name.txt"));
        assert_eq!(e.size as usize, big.len());
        let runs = f.runs(&mut v, e.cluster).unwrap();
        let mut back = alloc::vec![0u8; big.len()];
        f.read_chain(&mut v, &runs, 0, &mut back).unwrap();
        assert!(back == big);
        // From the middle, across clusters.
        let mut part = alloc::vec![0u8; 5000];
        f.read_chain(&mut v, &runs, 100_001, &mut part).unwrap();
        assert!(part[..] == big[100_001..105_001]);

        assert!(f
            .lookup(&mut v, f.root(), &utf16("EFI\\nothing"))
            .unwrap()
            .is_none());
    }

    #[test]
    fn fat12_volumes_are_read() {
        check("12", Kind::Fat12);
    }

    #[test]
    fn fat16_volumes_are_read() {
        check("16", Kind::Fat16);
    }

    #[test]
    fn fat32_volumes_are_read() {
        check("32", Kind::Fat32);
    }

    #[test]
    fn something_else_is_not_fat() {
        let mut v = Mem(alloc::vec![0u8; 4096]);
        assert_eq!(Fat::mount(&mut v).unwrap_err(), FatError::NotFat);
    }

    #[test]
    fn short_names_are_spelled_out() {
        assert_eq!(short_name(b"README  TXT", 0), utf16("README.TXT"));
        assert_eq!(short_name(b"EFI        ", 0), utf16("EFI"));
        assert_eq!(short_name(b"BOOTX64 EFI", 0x18), utf16("bootx64.efi"));
    }
}
