//! Secure Boot: the signature databases, and checking an image against them
//! before it runs.
//!
//! The machine ships in setup mode — no platform key enrolled — which is
//! how boards leave the factory before a vendor's keys are put on them, and
//! in setup mode nothing is checked. Enrolling keys and verifying
//! Authenticode signatures is what this module grows into.

use crate::efi::*;
use beemu_uefi::guid::Guid;
use beemu_uefi::pe;

pub const CERT_SHA256: Guid = Guid::new(0xC1C41626, 0x504C, 0x4092, [0xAC, 0xA9, 0x41, 0xF9, 0x36, 0x93, 0x43, 0x28]);
pub const CERT_RSA2048: Guid = Guid::new(0x3C5766E8, 0x269C, 0x4E34, [0xAA, 0x14, 0xED, 0x77, 0x6E, 0x85, 0xB3, 0xB6]);
pub const CERT_X509: Guid = Guid::new(0xA5C059A1, 0x94E4, 0x4AA7, [0x87, 0xB5, 0xAB, 0x15, 0x5C, 0x2B, 0xF0, 0x72]);

/// Whether an image may run.
pub fn verify(_file: &[u8], _img: &pe::Image) -> Result<(), Status> {
    Ok(())
}

/// The data of a time-based authenticated write, without the
/// `EFI_VARIABLE_AUTHENTICATION_2` in front of it: a sixteen-byte time stamp
/// and a `WIN_CERTIFICATE_UEFI_GUID` whose length is its first word.
pub fn strip_authentication(data: &[u8]) -> Option<&[u8]> {
    let cert_len = u32::from_le_bytes(data.get(16..20)?.try_into().ok()?) as usize;
    if cert_len < 24 {
        return None;
    }
    data.get(16 + cert_len..)
}
