//! The storage behind a disk: an image on the host that grows as it is used.
//!
//! # Why sparse rather than a container format
//!
//! A disk the guest believes is a hundred gigabytes should not cost a hundred
//! gigabytes on the host before anything has been installed on it. The usual
//! answer is a container format — qcow2 and its relatives — which keeps a
//! table of which clusters have been written and allocates them on demand.
//!
//! A file on any filesystem worth using already does exactly that. Set the
//! length and write only what the guest writes, and the parts never written
//! occupy nothing: they are holes, and reading one gives zeroes without
//! touching a disk. That is the same trick qcow2 plays, done by the layer that
//! is already there and already correct.
//!
//! What a container format buys on top is snapshots, internal compression, and
//! a file that carries its own geometry. Those are worth having and are not
//! here yet — [`Disk`] is the seam they would arrive behind, so the controller
//! above never learns which it is talking to.
//!
//! The guest cannot tell the difference either way: a disk reports its size,
//! and where the host keeps the bytes is not a question SATA can ask.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// How big a sector is, everywhere. Modern drives have larger physical
/// sectors and still present this, because everything above assumes it.
pub const SECTOR: u64 = 512;

/// A block device the machine can read and write.
///
/// The unit is the sector, because that is the unit the controller above
/// speaks in and the one the guest's own requests arrive in.
///
/// `Send`, because the SATA controller does its reading and writing on a
/// thread of the disk's own: see `ahci::DiskWorker`.
pub trait Disk: Send {
    /// How many sectors the guest sees.
    fn sectors(&self) -> u64;

    /// Read `buf.len()` bytes starting at `lba`. Reading past the end gives
    /// zeroes rather than failing: a disk has no memory of never having been
    /// written, and neither should this.
    fn read(&mut self, lba: u64, buf: &mut [u8]) -> io::Result<()>;

    /// Write `data` starting at `lba`.
    fn write(&mut self, lba: u64, data: &[u8]) -> io::Result<()>;

    /// Push everything as far as the host will take it.
    ///
    /// A guest that asks for this is about to rely on the answer — a journal
    /// commit, or an installer saying it has finished. Returning without doing
    /// it turns a power cut into a corrupted filesystem.
    fn flush(&mut self) -> io::Result<()>;

    /// Whether writes are refused.
    fn read_only(&self) -> bool {
        false
    }
}

/// A disk kept in a file on the host, allocated as it is written.
pub struct SparseImage {
    file: File,
    sectors: u64,
    read_only: bool,
}

impl SparseImage {
    /// Open an image, creating it at `sectors` long if it is not there.
    ///
    /// An existing image keeps the size it already has: the guest has a
    /// filesystem on it that was made for that size, and quietly presenting a
    /// different one is how a partition table comes to describe a disk that no
    /// longer matches it.
    pub fn open(path: &Path, sectors: u64) -> io::Result<Self> {
        let existed = path.exists();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        let sectors = if existed {
            let len = file.metadata()?.len();
            if len == 0 {
                // Created but never sized — treat it as new.
                file.set_len(sectors * SECTOR)?;
                sectors
            } else {
                len / SECTOR
            }
        } else {
            // Setting the length does not allocate anything. The file is all
            // hole until the guest writes into it.
            file.set_len(sectors * SECTOR)?;
            sectors
        };

        Ok(Self {
            file,
            sectors,
            read_only: false,
        })
    }

    /// Open an existing image without writing to it.
    pub fn open_read_only(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let sectors = file.metadata()?.len() / SECTOR;
        Ok(Self {
            file,
            sectors,
            read_only: true,
        })
    }

    /// How much of the host's disk this is actually using, as opposed to how
    /// large the guest thinks it is. The difference is the point of the thing.
    pub fn allocated_bytes(&self) -> io::Result<u64> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            // Blocks are counted in units of 512 bytes by definition here,
            // whatever the filesystem's own block size is.
            Ok(self.file.metadata()?.blocks() * 512)
        }
        #[cfg(not(unix))]
        Ok(self.file.metadata()?.len())
    }
}

impl Disk for SparseImage {
    fn sectors(&self) -> u64 {
        self.sectors
    }

    fn read(&mut self, lba: u64, buf: &mut [u8]) -> io::Result<()> {
        buf.fill(0);
        let at = lba * SECTOR;
        let end = self.sectors * SECTOR;
        if at >= end {
            return Ok(()); // entirely past the end: zeroes
        }
        // A read that runs off the end is served as far as the disk goes and
        // zero-filled after, rather than refused. The controller has already
        // told the guest how large the disk is; a request past it is the
        // guest's error to notice, not a reason to fail the ones before it.
        let n = buf.len().min((end - at) as usize);
        self.file.seek(SeekFrom::Start(at))?;
        self.file.read_exact(&mut buf[..n])
    }

    fn write(&mut self, lba: u64, data: &[u8]) -> io::Result<()> {
        if self.read_only {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the disk is read-only",
            ));
        }
        let at = lba * SECTOR;
        let end = self.sectors * SECTOR;
        if at >= end {
            return Ok(());
        }
        let n = data.len().min((end - at) as usize);
        self.file.seek(SeekFrom::Start(at))?;
        self.file.write_all(&data[..n])
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.read_only {
            return Ok(());
        }
        // Not `flush`: that empties this process's buffers and says nothing
        // about the host's. A guest asking to flush is about to depend on the
        // answer.
        self.file.sync_data()
    }

    fn read_only(&self) -> bool {
        self.read_only
    }
}

/// A disk held entirely in memory, for tests and for a machine that should
/// leave nothing behind.
pub struct MemoryDisk {
    bytes: Vec<u8>,
}

impl MemoryDisk {
    pub fn new(sectors: u64) -> Self {
        Self {
            bytes: vec![0; (sectors * SECTOR) as usize],
        }
    }

    /// Wrap bytes that are already in hand — an optical image read from a
    /// file, which is read in its entirety anyway and never written.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    /// The bytes themselves, for a caller that has to look at the image
    /// rather than read it a sector at a time — parsing a boot record, say.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Disk for MemoryDisk {
    fn sectors(&self) -> u64 {
        self.bytes.len() as u64 / SECTOR
    }

    fn read(&mut self, lba: u64, buf: &mut [u8]) -> io::Result<()> {
        buf.fill(0);
        let at = (lba * SECTOR) as usize;
        if at >= self.bytes.len() {
            return Ok(());
        }
        let n = buf.len().min(self.bytes.len() - at);
        buf[..n].copy_from_slice(&self.bytes[at..at + n]);
        Ok(())
    }

    fn write(&mut self, lba: u64, data: &[u8]) -> io::Result<()> {
        let at = (lba * SECTOR) as usize;
        if at >= self.bytes.len() {
            return Ok(());
        }
        let n = data.len().min(self.bytes.len() - at);
        self.bytes[at..at + n].copy_from_slice(&data[..n]);
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("beemu-disk-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        p
    }

    /// What the guest sees written is what it reads back.
    #[test]
    fn what_is_written_comes_back() {
        let path = temp("roundtrip");
        let mut d = SparseImage::open(&path, 2048).unwrap();
        let payload: Vec<u8> = (0..SECTOR as usize).map(|i| (i % 251) as u8).collect();
        d.write(100, &payload).unwrap();

        let mut got = vec![0u8; SECTOR as usize];
        d.read(100, &mut got).unwrap();
        assert_eq!(got, payload);
        let _ = std::fs::remove_file(&path);
    }

    /// A sector never written reads as zeroes. A disk has no memory of never
    /// having been used, and a filesystem being laid down on it depends on
    /// that.
    #[test]
    fn unwritten_sectors_are_zero() {
        let path = temp("holes");
        let mut d = SparseImage::open(&path, 2048).unwrap();
        let mut got = vec![0xAAu8; SECTOR as usize];
        d.read(500, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 0), "a hole reads as zeroes");
        let _ = std::fs::remove_file(&path);
    }

    /// The whole point: a large disk costs almost nothing until it is used.
    #[test]
    fn a_large_disk_costs_little_until_written() {
        let path = temp("sparse");
        // Four gigabytes, as the guest sees it.
        let mut d = SparseImage::open(&path, 8 * 1024 * 1024).unwrap();
        assert_eq!(d.sectors(), 8 * 1024 * 1024);

        let before = d.allocated_bytes().unwrap();
        assert!(
            before < 1024 * 1024,
            "an untouched disk takes almost nothing, took {before}"
        );

        d.write(0, &[1u8; SECTOR as usize]).unwrap();
        d.flush().unwrap();
        let after = d.allocated_bytes().unwrap();
        assert!(after >= before, "and grows as it is written");
        assert!(
            after < 1024 * 1024,
            "but only by what was written, took {after}"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// Reopening keeps the size the image already has. Presenting a different
    /// one is how a partition table comes to describe a disk it no longer
    /// matches.
    #[test]
    fn reopening_keeps_the_size_it_had() {
        let path = temp("resize");
        {
            let d = SparseImage::open(&path, 4096).unwrap();
            assert_eq!(d.sectors(), 4096);
        }
        let d = SparseImage::open(&path, 999_999).unwrap();
        assert_eq!(d.sectors(), 4096, "the size on disk wins");
        let _ = std::fs::remove_file(&path);
    }

    /// Data survives the image being closed and opened again — which is the
    /// entire difference between this and a machine with no disk.
    #[test]
    fn data_survives_reopening() {
        let path = temp("persist");
        {
            let mut d = SparseImage::open(&path, 2048).unwrap();
            d.write(7, &[0x5Au8; SECTOR as usize]).unwrap();
            d.flush().unwrap();
        }
        let mut d = SparseImage::open(&path, 2048).unwrap();
        let mut got = vec![0u8; SECTOR as usize];
        d.read(7, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 0x5A));
        let _ = std::fs::remove_file(&path);
    }

    /// A request past the end is served as far as the disk goes rather than
    /// failing outright, and reads zeroes beyond it.
    #[test]
    fn access_past_the_end_is_bounded_not_fatal() {
        let path = temp("bounds");
        let mut d = SparseImage::open(&path, 16).unwrap();
        // Straddling the end.
        let mut got = vec![0xFFu8; (SECTOR * 4) as usize];
        d.read(14, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 0), "past the end reads as zero");
        // Entirely past it.
        d.write(100, &[1u8; SECTOR as usize]).unwrap();
        d.read(100, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 0));
        let _ = std::fs::remove_file(&path);
    }

    /// A read-only image refuses writes rather than pretending to take them.
    #[test]
    fn a_read_only_image_refuses_writes() {
        let path = temp("ro");
        {
            let mut d = SparseImage::open(&path, 64).unwrap();
            d.write(0, &[9u8; SECTOR as usize]).unwrap();
            d.flush().unwrap();
        }
        let mut d = SparseImage::open_read_only(&path).unwrap();
        assert!(d.read_only());
        assert!(d.write(0, &[0u8; SECTOR as usize]).is_err(), "refused");
        let mut got = vec![0u8; SECTOR as usize];
        d.read(0, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 9), "and the data is untouched");
        let _ = std::fs::remove_file(&path);
    }

    /// The in-memory disk behaves the same way, since the controller above
    /// cannot tell them apart.
    #[test]
    fn the_memory_disk_behaves_the_same() {
        let mut d = MemoryDisk::new(64);
        assert_eq!(d.sectors(), 64);
        d.write(3, &[0x11u8; SECTOR as usize]).unwrap();
        let mut got = vec![0u8; SECTOR as usize];
        d.read(3, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 0x11));
        d.read(60, &mut got).unwrap();
        assert!(got.iter().all(|&b| b == 0), "unwritten is zero");
    }
}
