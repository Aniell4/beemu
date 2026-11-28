//! Measured boot: what the platform hashes into the TPM before anything
//! runs, and the log that says what each hash was of.
//!
//! On a real board the first code to run measures the firmware into PCR 0
//! before the firmware runs, and the firmware closes the pre-boot PCRs with
//! a separator before it hands over to a loader. Every operating system that
//! uses the TPM reads the result two ways — the PCR values themselves, and a
//! log in memory it replays to check them — and a TPM whose PCRs are all
//! zero with no log behind them is a TPM on a machine that never measured
//! its boot, which no shipping board is.
//!
//! The log is in the crypto-agile format: one header event in the old
//! SHA-1 layout announcing which banks follow, then an event per
//! measurement. Its structures are little-endian, as firmware structures
//! are; the TPM commands are big-endian, as TPM commands are.

use super::{response_code, Backend};
use crate::sha256::sha256;
use std::io;

pub const EV_POST_CODE: u32 = 0x1;
pub const EV_NO_ACTION: u32 = 0x3;
pub const EV_SEPARATOR: u32 = 0x4;
pub const EV_S_CRTM_VERSION: u32 = 0x8;

/// TPM_ALG_SHA256: the one bank allocated.
const SHA256: u16 = 0x000B;
const DIGEST_LEN: usize = 32;

/// TPM_RS_PW: a password session, with the empty password the platform
/// hierarchy has before anything sets one.
const PASSWORD_SESSION: u32 = 0x4000_0009;
const CC_PCR_EXTEND: u32 = 0x182;

pub struct EventLog {
    bytes: Vec<u8>,
}

impl Default for EventLog {
    fn default() -> Self {
        Self::new()
    }
}

impl EventLog {
    /// A log with its header: which digests each event will carry.
    pub fn new() -> Self {
        let mut spec = Vec::new();
        spec.extend_from_slice(b"Spec ID Event03\0");
        spec.extend_from_slice(&0u32.to_le_bytes()); // platform class: client
        spec.push(0); // specification 2.0, errata 0
        spec.push(2);
        spec.push(0);
        spec.push(2); // a firmware whose native word is 64 bits wide
        spec.extend_from_slice(&1u32.to_le_bytes()); // one bank
        spec.extend_from_slice(&SHA256.to_le_bytes());
        spec.extend_from_slice(&(DIGEST_LEN as u16).to_le_bytes());
        spec.push(0); // no vendor information

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0u32.to_le_bytes()); // PCR 0
        bytes.extend_from_slice(&EV_NO_ACTION.to_le_bytes());
        bytes.extend_from_slice(&[0; 20]); // the old layout's SHA-1 digest
        bytes.extend_from_slice(&(spec.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&spec);
        Self { bytes }
    }

    /// Record that `data` was measured into `pcr` with `digest`.
    pub fn record(&mut self, pcr: u32, event_type: u32, digest: &[u8; DIGEST_LEN], data: &[u8]) {
        self.bytes.extend_from_slice(&pcr.to_le_bytes());
        self.bytes.extend_from_slice(&event_type.to_le_bytes());
        self.bytes.extend_from_slice(&1u32.to_le_bytes()); // one digest
        self.bytes.extend_from_slice(&SHA256.to_le_bytes());
        self.bytes.extend_from_slice(digest);
        self.bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        self.bytes.extend_from_slice(data);
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// TPM2_PCR_Extend of the SHA-256 bank of `pcr`.
pub fn extend_command(pcr: u32, digest: &[u8; DIGEST_LEN]) -> Vec<u8> {
    let mut c = Vec::with_capacity(65);
    c.extend_from_slice(&0x8002u16.to_be_bytes()); // with sessions
    c.extend_from_slice(&0u32.to_be_bytes()); // size, below
    c.extend_from_slice(&CC_PCR_EXTEND.to_be_bytes());
    c.extend_from_slice(&pcr.to_be_bytes());
    // The authorisation area: one password session, empty.
    c.extend_from_slice(&9u32.to_be_bytes());
    c.extend_from_slice(&PASSWORD_SESSION.to_be_bytes());
    c.extend_from_slice(&0u16.to_be_bytes()); // nonce
    c.push(0); // attributes
    c.extend_from_slice(&0u16.to_be_bytes()); // password
    c.extend_from_slice(&1u32.to_be_bytes()); // one digest
    c.extend_from_slice(&SHA256.to_be_bytes());
    c.extend_from_slice(digest);
    let len = c.len() as u32;
    c[2..6].copy_from_slice(&len.to_be_bytes());
    c
}

fn measure(
    tpm: &mut dyn Backend,
    log: &mut EventLog,
    pcr: u32,
    event_type: u32,
    digest: [u8; DIGEST_LEN],
    data: &[u8],
) -> io::Result<()> {
    let response = tpm.execute(&extend_command(pcr, &digest))?;
    match response_code(&response) {
        0 => {
            log.record(pcr, event_type, &digest, data);
            Ok(())
        }
        rc => Err(io::Error::other(format!("the TPM refused to extend PCR {pcr}: {rc:#x}"))),
    }
}

/// Measure the platform the way its first code does: the firmware's
/// version and the firmware itself into PCR 0, then a separator into each of
/// PCRs 0 to 7, which closes them — nothing measured later belongs to the
/// platform.
pub fn measure_boot(
    tpm: &mut dyn Backend,
    firmware: &[u8],
    firmware_version: &str,
) -> io::Result<EventLog> {
    let mut log = EventLog::new();
    // The version as firmware writes strings: UTF-16, terminated.
    let version: Vec<u8> = firmware_version
        .encode_utf16()
        .chain([0])
        .flat_map(u16::to_le_bytes)
        .collect();
    measure(tpm, &mut log, 0, EV_S_CRTM_VERSION, sha256(&version), &version)?;
    measure(tpm, &mut log, 0, EV_POST_CODE, sha256(firmware), b"POST CODE")?;
    for pcr in 0..8 {
        measure(tpm, &mut log, pcr, EV_SEPARATOR, sha256(&[0; 4]), &[0; 4])?;
    }
    Ok(log)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A TPM that keeps PCRs the way one does: each extend replaces the
    /// value with the hash of the old value and the new digest.
    struct Pcrs([[u8; 32]; 24]);

    impl Backend for Pcrs {
        fn execute(&mut self, c: &[u8]) -> io::Result<Vec<u8>> {
            assert_eq!(u32::from_be_bytes(c[6..10].try_into().unwrap()), CC_PCR_EXTEND);
            assert_eq!(u32::from_be_bytes(c[2..6].try_into().unwrap()) as usize, c.len());
            let pcr = u32::from_be_bytes(c[10..14].try_into().unwrap()) as usize;
            assert_eq!(u16::from_be_bytes(c[31..33].try_into().unwrap()), SHA256);
            let mut joined = self.0[pcr].to_vec();
            joined.extend_from_slice(&c[33..65]);
            self.0[pcr] = sha256(&joined);
            Ok(vec![0x80, 0x02, 0, 0, 0, 19, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
        }
    }

    /// Replay the log as a verifier does, starting every PCR at zero.
    fn replay(log: &[u8]) -> [[u8; 32]; 24] {
        let mut pcrs = [[0u8; 32]; 24];
        // The header event, in the old layout.
        let header_len = u32::from_le_bytes(log[28..32].try_into().unwrap()) as usize;
        assert_eq!(&log[32..47], b"Spec ID Event03");
        let mut at = 32 + header_len;
        while at < log.len() {
            let word = |o: usize| u32::from_le_bytes(log[at + o..at + o + 4].try_into().unwrap());
            let pcr = word(0) as usize;
            assert_eq!(word(8), 1, "one digest per event");
            let digest = &log[at + 14..at + 46];
            let mut joined = pcrs[pcr].to_vec();
            joined.extend_from_slice(digest);
            pcrs[pcr] = sha256(&joined);
            at += 46 + 4 + word(46) as usize;
        }
        assert_eq!(at, log.len(), "the events fill the log exactly");
        pcrs
    }

    /// What the log says was measured is what the TPM holds — which is the
    /// whole of what a verifier checks, and the one thing a log that was
    /// merely plausible would get wrong.
    #[test]
    fn the_log_replays_to_the_pcrs() {
        let mut tpm = Pcrs([[0; 32]; 24]);
        let log = measure_boot(&mut tpm, &[0x90; 4096], "1410").unwrap();
        let replayed = replay(log.bytes());
        assert_eq!(replayed, tpm.0);
        for pcr in 0..8 {
            assert_ne!(tpm.0[pcr], [0; 32], "PCR {pcr} is closed");
        }
        assert_eq!(tpm.0[8], [0; 32], "and the operating system's are untouched");
    }

    /// The header announces exactly the bank the events carry.
    #[test]
    fn the_header_announces_one_sha256_bank() {
        let log = EventLog::new();
        let b = log.bytes();
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), EV_NO_ACTION);
        let spec = &b[32..];
        assert_eq!(&spec[..16], b"Spec ID Event03\0");
        assert_eq!(u32::from_le_bytes(spec[24..28].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(spec[28..30].try_into().unwrap()), SHA256);
        assert_eq!(u16::from_le_bytes(spec[30..32].try_into().unwrap()), 32);
    }

    #[test]
    fn a_refused_extend_is_an_error_and_is_not_logged() {
        struct Refuses;
        impl Backend for Refuses {
            fn execute(&mut self, _: &[u8]) -> io::Result<Vec<u8>> {
                Ok(vec![0x80, 0x01, 0, 0, 0, 10, 0, 0, 0x09, 0x8E])
            }
        }
        assert!(measure_boot(&mut Refuses, &[0; 16], "1").is_err());
    }
}
