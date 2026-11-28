//! Measured boot's data: the TPM commands the firmware sends and the event
//! log it keeps, in the TCG PC Client Platform Firmware Profile's formats.
//!
//! The log is crypto-agile and has one bank, SHA-256, which is the bank the
//! machine's TPM is manufactured with.

use crate::guid::Guid;
use crate::sha256::sha256;
use alloc::vec::Vec;

pub const EV_POST_CODE: u32 = 0x0000_0001;
pub const EV_NO_ACTION: u32 = 0x0000_0003;
pub const EV_SEPARATOR: u32 = 0x0000_0004;
pub const EV_ACTION: u32 = 0x0000_0005;
pub const EV_S_CRTM_VERSION: u32 = 0x0000_0008;
pub const EV_EFI_VARIABLE_DRIVER_CONFIG: u32 = 0x8000_0001;
pub const EV_EFI_VARIABLE_BOOT: u32 = 0x8000_0002;
pub const EV_EFI_BOOT_SERVICES_APPLICATION: u32 = 0x8000_0003;
pub const EV_EFI_BOOT_SERVICES_DRIVER: u32 = 0x8000_0004;
pub const EV_EFI_RUNTIME_SERVICES_DRIVER: u32 = 0x8000_0005;
pub const EV_EFI_GPT_EVENT: u32 = 0x8000_0006;
pub const EV_EFI_ACTION: u32 = 0x8000_0007;
pub const EV_EFI_PLATFORM_FIRMWARE_BLOB: u32 = 0x8000_0008;
pub const EV_EFI_HANDOFF_TABLES: u32 = 0x8000_0009;
pub const EV_EFI_VARIABLE_AUTHORITY: u32 = 0x8000_00E0;

pub const TPM_ALG_SHA256: u16 = 0x000B;
/// The TCG2 protocol's bit for SHA-256.
pub const HASH_ALG_SHA256: u32 = 0x0000_0002;
/// The crypto-agile log format.
pub const LOG_FORMAT_TCG_2: u32 = 0x0000_0002;

/// The log's first entry: in the old SHA-1 layout, an EV_NO_ACTION whose
/// data says the rest of the log is crypto-agile and which digests it has.
pub fn spec_id_event() -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(b"Spec ID Event03\0");
    data.extend_from_slice(&0u32.to_le_bytes()); // platform class: client
    data.push(0); // spec version minor
    data.push(2); // major
    data.push(0); // errata
    data.push(2); // UINTN is eight bytes
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&TPM_ALG_SHA256.to_le_bytes());
    data.extend_from_slice(&32u16.to_le_bytes());
    data.push(0); // no vendor information
    let mut e = Vec::new();
    e.extend_from_slice(&0u32.to_le_bytes());
    e.extend_from_slice(&EV_NO_ACTION.to_le_bytes());
    e.extend_from_slice(&[0u8; 20]);
    e.extend_from_slice(&(data.len() as u32).to_le_bytes());
    e.extend_from_slice(&data);
    e
}

/// An entry in the crypto-agile layout.
pub fn event2(pcr: u32, kind: u32, digest: &[u8; 32], data: &[u8]) -> Vec<u8> {
    let mut e = Vec::with_capacity(46 + data.len());
    e.extend_from_slice(&pcr.to_le_bytes());
    e.extend_from_slice(&kind.to_le_bytes());
    e.extend_from_slice(&1u32.to_le_bytes());
    e.extend_from_slice(&TPM_ALG_SHA256.to_le_bytes());
    e.extend_from_slice(digest);
    e.extend_from_slice(&(data.len() as u32).to_le_bytes());
    e.extend_from_slice(data);
    e
}

/// TPM2_PCR_Extend of one SHA-256 digest, with the empty password
/// authorisation a platform PCR takes.
pub fn extend_command(pcr: u32, digest: &[u8; 32]) -> Vec<u8> {
    let mut c = Vec::with_capacity(65);
    c.extend_from_slice(&0x8002u16.to_be_bytes()); // with sessions
    c.extend_from_slice(&0u32.to_be_bytes()); // size, below
    c.extend_from_slice(&0x0000_0182u32.to_be_bytes());
    c.extend_from_slice(&pcr.to_be_bytes());
    c.extend_from_slice(&9u32.to_be_bytes()); // the authorisation area
    c.extend_from_slice(&0x4000_0009u32.to_be_bytes()); // TPM_RS_PW
    c.extend_from_slice(&0u16.to_be_bytes()); // no nonce
    c.push(0); // attributes
    c.extend_from_slice(&0u16.to_be_bytes()); // empty password
    c.extend_from_slice(&1u32.to_be_bytes()); // one digest
    c.extend_from_slice(&TPM_ALG_SHA256.to_be_bytes());
    c.extend_from_slice(digest);
    let len = c.len() as u32;
    c[2..6].copy_from_slice(&len.to_be_bytes());
    c
}

/// TPM2_Startup(TPM_SU_CLEAR).
pub fn startup_command() -> [u8; 12] {
    [0x80, 0x01, 0, 0, 0, 12, 0, 0, 0x01, 0x44, 0, 0]
}

/// The response code of a response.
pub fn response_code(r: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(r.get(6..10)?.try_into().ok()?))
}

/// UEFI_VARIABLE_DATA: which variable, and what it held.
pub fn variable_data(g: &Guid, name: &str, data: &[u8]) -> Vec<u8> {
    let name: Vec<u16> = name.encode_utf16().collect();
    let mut v = Vec::new();
    v.extend_from_slice(&g.to_bytes());
    v.extend_from_slice(&(name.len() as u64).to_le_bytes());
    v.extend_from_slice(&(data.len() as u64).to_le_bytes());
    for c in name {
        v.extend_from_slice(&c.to_le_bytes());
    }
    v.extend_from_slice(data);
    v
}

/// UEFI_IMAGE_LOAD_EVENT: where an image was loaded, and from where.
pub fn image_load_event(base: u64, len: u64, link: u64, path: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&base.to_le_bytes());
    v.extend_from_slice(&len.to_le_bytes());
    v.extend_from_slice(&link.to_le_bytes());
    v.extend_from_slice(&(path.len() as u64).to_le_bytes());
    v.extend_from_slice(path);
    v
}

/// The separator between the pre-boot measurements and what follows them.
pub fn separator() -> ([u8; 32], [u8; 4]) {
    let data = [0u8; 4];
    (sha256(&data), data)
}

/// The event log, written into a fixed buffer: where it goes in memory is
/// the firmware's to say.
pub struct Log<'a> {
    buf: &'a mut [u8],
    pub len: usize,
    /// Where the last entry starts, which the protocol reports.
    pub last: usize,
    pub truncated: bool,
}

impl<'a> Log<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        buf.fill(0);
        let mut log = Log {
            buf,
            len: 0,
            last: 0,
            truncated: false,
        };
        log.append(&spec_id_event());
        log
    }

    /// A log already in `buf`, `len` bytes of it.
    pub fn resume(buf: &'a mut [u8], len: usize, last: usize) -> Self {
        Log {
            buf,
            len,
            last,
            truncated: false,
        }
    }

    pub fn append(&mut self, entry: &[u8]) -> bool {
        if self.len + entry.len() > self.buf.len() {
            self.truncated = true;
            return false;
        }
        self.buf[self.len..self.len + entry.len()].copy_from_slice(entry);
        self.last = self.len;
        self.len += entry.len();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_entry_says_the_log_is_crypto_agile() {
        let e = spec_id_event();
        assert_eq!(&e[32..47], b"Spec ID Event03");
        // One algorithm, SHA-256, 32 bytes.
        assert_eq!(u32::from_le_bytes(e[56..60].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(e[60..62].try_into().unwrap()), TPM_ALG_SHA256);
        assert_eq!(u16::from_le_bytes(e[62..64].try_into().unwrap()), 32);
        assert_eq!(e.len(), 32 + 33);
    }

    #[test]
    fn an_extend_is_sized_and_addressed() {
        let c = extend_command(7, &[0xAB; 32]);
        assert_eq!(u32::from_be_bytes(c[2..6].try_into().unwrap()) as usize, c.len());
        assert_eq!(u32::from_be_bytes(c[10..14].try_into().unwrap()), 7);
        assert_eq!(&c[c.len() - 32..], &[0xAB; 32]);
    }

    #[test]
    fn the_log_fills_and_says_when_it_is_full() {
        let mut buf = [0u8; 200];
        let mut log = Log::new(&mut buf);
        let first = log.len;
        assert!(log.append(&event2(0, EV_POST_CODE, &[1; 32], b"abc")));
        assert_eq!(log.last, first);
        assert!(!log.append(&[0u8; 200]));
        assert!(log.truncated);
    }
}
