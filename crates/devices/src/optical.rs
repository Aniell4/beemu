//! An optical drive: the commands a CD or DVD drive answers, whatever it is
//! wired to.
//!
//! A drive like this is addressed in SCSI command blocks carried inside ATA
//! "packet" commands, and the same blocks mean the same thing on a parallel
//! cable and on a SATA link. This is that common part — what the drive *is*.
//! How a command block reaches it and how the answer gets back belongs to
//! the controller ([`crate::ahci`]).
//!
//! The drive holds a read-only disc of one data track, which is what an
//! installation image is.

use crate::disk::{Disk, SECTOR};

/// An optical block. Four disk sectors, and the unit every address in a
/// command block counts in.
pub const BLOCK: usize = 2048;

mod op {
    pub const TEST_UNIT_READY: u8 = 0x00;
    pub const REQUEST_SENSE: u8 = 0x03;
    pub const INQUIRY: u8 = 0x12;
    pub const MODE_SENSE_6: u8 = 0x1A;
    pub const START_STOP_UNIT: u8 = 0x1B;
    pub const PREVENT_ALLOW_REMOVAL: u8 = 0x1E;
    pub const READ_CAPACITY: u8 = 0x25;
    pub const READ_10: u8 = 0x28;
    pub const SEEK_10: u8 = 0x2B;
    pub const READ_TOC: u8 = 0x43;
    pub const GET_CONFIGURATION: u8 = 0x46;
    pub const GET_EVENT_STATUS: u8 = 0x4A;
    pub const READ_DISC_INFORMATION: u8 = 0x51;
    pub const READ_TRACK_INFORMATION: u8 = 0x52;
    pub const MODE_SENSE_10: u8 = 0x5A;
    pub const READ_12: u8 = 0xA8;
    pub const SET_CD_SPEED: u8 = 0xBB;
    pub const MECHANISM_STATUS: u8 = 0xBD;
}

/// Sense keys, and the additional codes that go with them.
pub const SENSE_NONE: u8 = 0x00;
pub const SENSE_MEDIUM_ERROR: u8 = 0x03;
pub const SENSE_ILLEGAL_REQUEST: u8 = 0x05;
const ASC_UNRECOVERED_READ: u8 = 0x11;
const ASC_INVALID_COMMAND: u8 = 0x20;
const ASC_LBA_OUT_OF_RANGE: u8 = 0x21;
const ASC_INVALID_FIELD_IN_CDB: u8 = 0x24;

const MODE_PAGE_CD_CAPABILITIES: u8 = 0x2A;
const MODE_PAGE_ALL: u8 = 0x3F;
const CAPABILITIES_PAGE_LEN: usize = 0x1C;
/// Sixteen-speed, in the kilobytes a second the capabilities page counts in.
const READ_SPEED_KBPS: u16 = 176 * 16;

/// The most one command may be asked to read. A driver asks for far less.
const MAX_READ: usize = 8 * 1024 * 1024;

/// Why a command was refused: the sense key and the code that qualifies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub key: u8,
    pub asc: u8,
}

pub struct Optical {
    disc: Box<dyn Disk>,
    /// What went wrong with the last command, held until asked for. A drive
    /// reports failure in one bit and explains it only when the host sends
    /// REQUEST SENSE, so the explanation has to be kept.
    sense: (u8, u8),
}

impl Optical {
    pub fn new(disc: Box<dyn Disk>) -> Self {
        Self {
            disc,
            sense: (SENSE_NONE, 0),
        }
    }

    /// How many blocks the disc has.
    ///
    /// An optical block is four times a disk sector, and the backing store
    /// counts in sectors — so this is a conversion, not a rename. Getting it
    /// wrong reports a disc four times its real length, and a filesystem
    /// driver reading the end of it finds nothing there.
    pub fn blocks(&self) -> u32 {
        (self.disc.sectors() / (BLOCK as u64 / SECTOR)) as u32
    }

    /// Run a command block. `Ok` carries what the drive sends back, already
    /// cut to the length the host said it would accept, and is empty for a
    /// command that only does something.
    pub fn execute(&mut self, cdb: &[u8]) -> Result<Vec<u8>, Refusal> {
        let mut block = [0u8; 16];
        let n = cdb.len().min(16);
        block[..n].copy_from_slice(&cdb[..n]);
        // The explanation of the last failure survives exactly one command:
        // the one that asks for it.
        let asked_why = block[0] == op::REQUEST_SENSE;
        let result = self.run(&block);
        match result {
            Ok(_) if !asked_why => self.sense = (SENSE_NONE, 0),
            Ok(_) => {}
            Err(r) => self.sense = (r.key, r.asc),
        }
        result
    }

    fn run(&mut self, cdb: &[u8; 16]) -> Result<Vec<u8>, Refusal> {
        let be16 = |i: usize| usize::from(cdb[i]) << 8 | usize::from(cdb[i + 1]);
        let refuse = |key, asc| Err(Refusal { key, asc });
        let cut = |mut d: Vec<u8>, allocation: usize| {
            d.truncate(allocation);
            Ok(d)
        };

        match cdb[0] {
            op::TEST_UNIT_READY
            | op::START_STOP_UNIT
            | op::PREVENT_ALLOW_REMOVAL
            | op::SEEK_10
            | op::SET_CD_SPEED => Ok(Vec::new()),
            op::REQUEST_SENSE => {
                let (key, asc) = self.sense;
                let mut d = vec![0u8; 18];
                d[0] = 0x70; // current error, fixed format
                d[2] = key;
                d[7] = 10; // additional sense length
                d[12] = asc;
                self.sense = (SENSE_NONE, 0);
                cut(d, usize::from(cdb[4]))
            }
            op::INQUIRY => {
                let mut d = vec![0u8; 36];
                d[0] = 0x05; // peripheral device type: CD/DVD
                d[1] = 0x80; // removable medium
                d[2] = 0x00;
                d[3] = 0x21; // response data format 1, HiSup
                d[4] = 31; // additional length
                // The same drive the IDENTIFY data names.
                d[8..16].copy_from_slice(b"HL-DT-ST");
                d[16..32].copy_from_slice(b"DVDRAM GH24NSD1 ");
                d[32..36].copy_from_slice(b"LG00");
                cut(d, usize::from(cdb[4]))
            }
            op::READ_CAPACITY => {
                let last = self.blocks().saturating_sub(1);
                let mut d = vec![0u8; 8];
                d[0..4].copy_from_slice(&last.to_be_bytes());
                d[4..8].copy_from_slice(&(BLOCK as u32).to_be_bytes());
                Ok(d)
            }
            op::READ_10 | op::READ_12 => {
                let lba = u32::from_be_bytes([cdb[2], cdb[3], cdb[4], cdb[5]]) as usize;
                let count = if cdb[0] == op::READ_10 {
                    be16(7)
                } else {
                    u32::from_be_bytes([cdb[6], cdb[7], cdb[8], cdb[9]]) as usize
                };
                if lba.saturating_add(count) > self.blocks() as usize {
                    // Worth saying out loud rather than only in the sense
                    // data: a guest that asks past the end has been told a
                    // wrong size somewhere, and it will report the refusal as
                    // a missing file rather than as the bad geometry it is.
                    eprintln!(
                        "beemu: optical read past the end — lba {lba} + {count} of {}",
                        self.blocks()
                    );
                    return refuse(SENSE_ILLEGAL_REQUEST, ASC_LBA_OUT_OF_RANGE);
                }
                let len = count * BLOCK;
                if len > MAX_READ {
                    return refuse(SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD_IN_CDB);
                }
                let mut data = vec![0u8; len];
                // A read the host could not serve must not be handed over as
                // the zeroes the buffer already holds: a guest cannot tell
                // that from a file full of zeroes, and goes looking for the
                // fault everywhere except here.
                if let Err(e) = self.disc.read(lba as u64 * (BLOCK as u64 / SECTOR), &mut data) {
                    eprintln!("beemu: optical read of lba {lba} +{count} failed: {e}");
                    return refuse(SENSE_MEDIUM_ERROR, ASC_UNRECOVERED_READ);
                }
                Ok(data)
            }
            op::READ_TOC => {
                // A single-session disc with one data track and a lead-out.
                let msf = cdb[1] & 0x02 != 0;
                let lead_out = self.blocks();
                let addr = |lba: u32| -> [u8; 4] {
                    if msf {
                        // Minute/second/frame, offset by the 2-second lead-in.
                        let f = lba + 150;
                        [0, (f / (60 * 75)) as u8, ((f / 75) % 60) as u8, (f % 75) as u8]
                    } else {
                        lba.to_be_bytes()
                    }
                };
                let mut d = vec![0u8; 4];
                match cdb[2] & 0x0F {
                    // Formatted TOC: the track descriptors.
                    0 => {
                        d[2] = 1; // first track
                        d[3] = 1; // last track
                        for (track, lba) in [(1u8, 0u32), (0xAA, lead_out)] {
                            d.extend_from_slice(&[0, 0x14, track, 0]);
                            d.extend_from_slice(&addr(lba));
                        }
                    }
                    // Session information: where the last session starts.
                    1 => {
                        d[2] = 1;
                        d[3] = 1;
                        d.extend_from_slice(&[0, 0x14, 1, 0]);
                        d.extend_from_slice(&addr(0));
                    }
                    // Full TOC: the lead-in's raw Q sub-channel.
                    2 => {
                        d[2] = 1;
                        d[3] = 1;
                        let msf_of = |lba: u32| -> [u8; 3] {
                            let f = lba + 150;
                            [(f / (60 * 75)) as u8, ((f / 75) % 60) as u8, (f % 75) as u8]
                        };
                        // POINT A0/A1/A2 describe the track range and lead-out.
                        for (point, p) in [
                            (0xA0u8, [1, 0x00, 0]),
                            (0xA1, [1, 0, 0]),
                            (0xA2, msf_of(lead_out)),
                        ] {
                            d.extend_from_slice(&[1, 0x14, 0, point, 0, 0, 0, 0]);
                            d.extend_from_slice(&p);
                        }
                        // The track itself.
                        d.extend_from_slice(&[1, 0x14, 0, 1, 0, 0, 0, 0]);
                        d.extend_from_slice(&msf_of(0));
                    }
                    _ => return refuse(SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD_IN_CDB),
                }
                let len = (d.len() - 2) as u16;
                d[0..2].copy_from_slice(&len.to_be_bytes());
                cut(d, be16(7))
            }
            op::READ_TRACK_INFORMATION => {
                // Only track 1 exists, and it covers the whole disc.
                let mut d = vec![0u8; 36];
                d[0..2].copy_from_slice(&34u16.to_be_bytes());
                d[2] = 1; // track number
                d[3] = 1; // session number
                d[5] = 0x04; // data mode 1, track is not blank
                d[6] = 0x01; // next writable address invalid; track is complete
                d[24..28].copy_from_slice(&self.blocks().to_be_bytes()); // track size
                cut(d, be16(7))
            }
            op::READ_DISC_INFORMATION => {
                let mut d = vec![0u8; 34];
                d[1] = 32; // length
                d[2] = 0x0E; // disc status: complete, last session complete
                d[3] = 1; // first track
                d[4] = 1; // sessions
                d[5] = 1; // first track in last session
                d[6] = 1; // last track in last session
                cut(d, be16(7))
            }
            op::GET_EVENT_STATUS => {
                // No event pending.
                let mut d = vec![0u8; 8];
                d[1] = 6; // event data length
                d[3] = cdb[4]; // supported event classes = those requested
                cut(d, be16(7))
            }
            op::MODE_SENSE_6 | op::MODE_SENSE_10 => {
                let page = cdb[2] & 0x3F;
                let body = match page {
                    // 0x2A: capabilities and mechanical status. Without it a
                    // driver has no speed or loading mechanism to report and
                    // says so ("0x/0x caddy"), which no real drive does.
                    MODE_PAGE_CD_CAPABILITIES | MODE_PAGE_ALL => capabilities_page(),
                    _ => return refuse(SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD_IN_CDB),
                };
                let mut d = Vec::new();
                if cdb[0] == op::MODE_SENSE_6 {
                    d.extend_from_slice(&[0, 0x01, 0, 0]);
                    d.extend_from_slice(&body);
                    d[0] = (d.len() - 1) as u8;
                    cut(d, usize::from(cdb[4]))
                } else {
                    d.extend_from_slice(&[0, 0, 0x01, 0, 0, 0, 0, 0]);
                    d.extend_from_slice(&body);
                    let len = (d.len() - 2) as u16;
                    d[0..2].copy_from_slice(&len.to_be_bytes());
                    cut(d, be16(7))
                }
            }
            op::GET_CONFIGURATION => {
                // Feature header only: current profile CD-ROM (0x0008).
                let mut d = vec![0u8; 8];
                d[6..8].copy_from_slice(&0x0008u16.to_be_bytes());
                let len = (d.len() - 4) as u32;
                d[0..4].copy_from_slice(&len.to_be_bytes());
                cut(d, be16(7))
            }
            op::MECHANISM_STATUS => cut(vec![0u8; 8], be16(8)),
            _ => refuse(SENSE_ILLEGAL_REQUEST, ASC_INVALID_COMMAND),
        }
    }

    /// IDENTIFY PACKET DEVICE: what the drive is, in the ATA form a
    /// controller's driver asks for before it sends any command block.
    pub fn identify(&self) -> Vec<u8> {
        let mut w = [0u16; 256];
        // Word 0: a packet device, CD-ROM class, removable, 12-byte packets.
        w[0] = 0x85C0;
        put_text(&mut w[10..20], "K9QF4L12947");
        put_text(&mut w[23..27], "LG00");
        put_text(&mut w[27..47], "HL-DT-ST DVDRAM GH24NSD1");
        w[49] = 0x0F00; // LBA, DMA, IORDY
        w[53] = 0x0006; // words 64-70 and 88 are valid
        w[63] = 0x0007; // multiword DMA modes
        w[64] = 0x0003; // PIO modes 3 and 4
        w[65] = 120;
        w[66] = 120;
        w[67] = 120;
        w[68] = 120;
        w[76] = 0x0006; // SATA: 1.5 and 3 gigabits a second
        w[80] = 0x01F0; // ATA-4 through ATA-8
        w[82] = 0x4010; // the packet command set
        w[83] = 0x4000;
        w[84] = 0x4000;
        w[85] = 0x4010;
        w[86] = 0x0000;
        w[87] = 0x4000;
        w[88] = 0x203F; // ultra DMA modes
        let mut out = Vec::with_capacity(512);
        for x in w {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }
}

/// Mode page 0x2A: what this drive can do. A driver reads its speed and
/// loading mechanism from here and prints them at probe time.
fn capabilities_page() -> Vec<u8> {
    let mut p = vec![0u8; 2 + CAPABILITIES_PAGE_LEN];
    p[0] = MODE_PAGE_CD_CAPABILITIES;
    p[1] = CAPABILITIES_PAGE_LEN as u8;
    p[2] = 0x03; // reads CD-R and CD-RW
    p[3] = 0x00; // writes nothing
    p[4] = 0x31; // multi-session, mode 2 form 1 and form 2
    p[5] = 0x03; // CD-DA and accurate stream reads
    p[6] = 0x28; // tray loading mechanism, can eject
    p[8..10].copy_from_slice(&READ_SPEED_KBPS.to_be_bytes()); // max speed
    p[10..12].copy_from_slice(&256u16.to_be_bytes()); // volume levels
    p[12..14].copy_from_slice(&256u16.to_be_bytes()); // buffer, KB
    p[14..16].copy_from_slice(&READ_SPEED_KBPS.to_be_bytes()); // current speed
    p
}

/// ATA text: space-padded, and byte-swapped within each word.
fn put_text(words: &mut [u16], text: &str) {
    let mut bytes = vec![b' '; words.len() * 2];
    let n = text.len().min(bytes.len());
    bytes[..n].copy_from_slice(&text.as_bytes()[..n]);
    for (i, w) in words.iter_mut().enumerate() {
        *w = u16::from_be_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    /// A disc whose every block is filled with its own number.
    struct Disc(u64);

    impl Disk for Disc {
        fn sectors(&self) -> u64 {
            self.0 * 4
        }
        fn read(&mut self, lba: u64, buf: &mut [u8]) -> io::Result<()> {
            for (i, chunk) in buf.chunks_mut(BLOCK).enumerate() {
                chunk.fill((lba / 4 + i as u64) as u8);
            }
            Ok(())
        }
        fn write(&mut self, _lba: u64, _data: &[u8]) -> io::Result<()> {
            Err(io::Error::other("read-only"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn drive() -> Optical {
        Optical::new(Box::new(Disc(1000)))
    }

    /// The size is reported in blocks, last block first. Four times too many
    /// is what counting sectors gives, and a driver reads off the end.
    #[test]
    fn the_capacity_is_in_optical_blocks() {
        let mut d = drive();
        let r = d.execute(&[op::READ_CAPACITY, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(u32::from_be_bytes([r[0], r[1], r[2], r[3]]), 999, "the last block");
        assert_eq!(u32::from_be_bytes([r[4], r[5], r[6], r[7]]), 2048);
    }

    #[test]
    fn a_read_returns_the_blocks_asked_for() {
        let mut d = drive();
        let r = d.execute(&[op::READ_10, 0, 0, 0, 0, 7, 0, 0, 2, 0]).unwrap();
        assert_eq!(r.len(), 2 * BLOCK);
        assert_eq!(r[0], 7);
        assert_eq!(r[BLOCK], 8, "the second block is the next one");

        let r = d.execute(&[op::READ_12, 0, 0, 0, 0, 9, 0, 0, 0, 1, 0, 0]).unwrap();
        assert_eq!((r.len(), r[0]), (BLOCK, 9));
    }

    /// A refusal is one bit to the host; the reason waits for REQUEST SENSE,
    /// is given once, and is gone.
    #[test]
    fn a_refusal_is_explained_when_asked_and_only_once() {
        let mut d = drive();
        let past = [op::READ_10, 0, 0, 0, 0x03, 0xE8, 0, 0, 1, 0];
        assert_eq!(
            d.execute(&past),
            Err(Refusal { key: SENSE_ILLEGAL_REQUEST, asc: ASC_LBA_OUT_OF_RANGE })
        );
        let why = d.execute(&[op::REQUEST_SENSE, 0, 0, 0, 18, 0]).unwrap();
        assert_eq!((why[2], why[12]), (SENSE_ILLEGAL_REQUEST, ASC_LBA_OUT_OF_RANGE));
        let again = d.execute(&[op::REQUEST_SENSE, 0, 0, 0, 18, 0]).unwrap();
        assert_eq!((again[2], again[12]), (SENSE_NONE, 0));

        assert!(d.execute(&[0xFF, 0, 0, 0, 0, 0]).is_err(), "an unknown command");
    }

    /// The host says how much it will take, and never gets more.
    #[test]
    fn answers_are_cut_to_the_length_the_host_allows() {
        let mut d = drive();
        let r = d.execute(&[op::INQUIRY, 0, 0, 0, 5, 0]).unwrap();
        assert_eq!(r.len(), 5);
        let r = d.execute(&[op::INQUIRY, 0, 0, 0, 96, 0]).unwrap();
        assert_eq!(r.len(), 36);
        assert_eq!(r[0] & 0x1F, 0x05, "a CD/DVD device");
        assert_eq!(&r[8..16], b"HL-DT-ST");
    }

    #[test]
    fn the_table_of_contents_is_one_data_track_and_a_lead_out() {
        let mut d = drive();
        let r = d.execute(&[op::READ_TOC, 0, 0, 0, 0, 0, 0, 0, 20, 0]).unwrap();
        assert_eq!((r[2], r[3]), (1, 1));
        assert_eq!(r[6], 1, "track one");
        assert_eq!(r[14], 0xAA, "then the lead-out");
        assert_eq!(u32::from_be_bytes([r[16], r[17], r[18], r[19]]), 1000);
    }

    /// The drive says it is a packet device, and names itself as its
    /// INQUIRY data does.
    #[test]
    fn it_identifies_as_a_packet_device() {
        let id = drive().identify();
        assert_eq!(id.len(), 512);
        assert_eq!(u16::from_le_bytes([id[0], id[1]]) >> 14, 0b10, "ATAPI");
        // Text is byte-swapped within each word: "HL" is stored "LH".
        assert_eq!(&id[54..58], b"LHD-");
    }
}
