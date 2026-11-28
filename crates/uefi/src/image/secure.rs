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

use crate::global::Global;
use beemu_uefi::guid;
use beemu_uefi::layout::{decode_keys, FLASH_BASE, KEYS_LEN, KEYS_OFFSET};

/// Whether images are being checked.
static ENFORCING: Global<bool> = Global::new(false);

const AUTHENTICATED: u32 = VARIABLE_NON_VOLATILE
    | VARIABLE_BOOTSERVICE_ACCESS
    | VARIABLE_RUNTIME_ACCESS
    | VARIABLE_TIME_BASED_AUTHENTICATED_WRITE_ACCESS;

/// The keys the board ships with, enrolled into a variable store that has
/// none — a new board, or one whose keys were cleared — and kept as the
/// defaults. Then the state the rest of the boot is told: setup mode with no
/// platform key, user mode with one, and Secure Boot on when it is enabled
/// in the settings and a platform key is there to enforce it with.
pub fn enroll(enabled: bool) {
    // SAFETY: the keys' place in flash, mapped during boot services.
    let area = unsafe {
        core::slice::from_raw_parts((FLASH_BASE + KEYS_OFFSET) as *const u8, KEYS_LEN as usize)
    };
    let keys = decode_keys(area);
    let bs_rt = VARIABLE_BOOTSERVICE_ACCESS | VARIABLE_RUNTIME_ACCESS;
    let owner = |name: &str| {
        if name == "db" || name == "dbx" {
            guid::IMAGE_SECURITY_DATABASE
        } else {
            guid::GLOBAL_VARIABLE
        }
    };
    let fresh = crate::runtime::get("PK", &guid::GLOBAL_VARIABLE).is_none();
    for (name, data) in &keys {
        crate::runtime::set(
            &alloc::format!("{name}Default"),
            &guid::GLOBAL_VARIABLE,
            bs_rt,
            data,
        );
        if fresh {
            crate::runtime::set(name, &owner(name), AUTHENTICATED, data);
        }
    }
    let has_pk = crate::runtime::get("PK", &guid::GLOBAL_VARIABLE).is_some();
    let on = enabled && has_pk;
    *ENFORCING.get() = on;
    crate::runtime::set("SetupMode", &guid::GLOBAL_VARIABLE, bs_rt, &[(!has_pk) as u8]);
    crate::runtime::set("SecureBoot", &guid::GLOBAL_VARIABLE, bs_rt, &[on as u8]);
    log!(
        "secure boot: {} keys from flash, {}, {}",
        keys.len(),
        if has_pk { "user mode" } else { "setup mode" },
        if on { "enforcing" } else { "off" }
    );
}

/// The db entries that have allowed an image this boot: each is recorded in
/// PCR 7 once, the first time it vouches for something.
static AUTHORITIES: Global<alloc::vec::Vec<alloc::vec::Vec<u8>>> = Global::new(alloc::vec::Vec::new());

/// Whether an image may run: with Secure Boot on, only one db trusts and dbx
/// does not forbid. An image that is refused is never loaded — `ACCESS_DENIED`
/// when dbx names it, `SECURITY_VIOLATION` when nothing in db vouches for it.
pub fn verify(file: &[u8], img: &pe::Image) -> Result<(), Status> {
    use beemu_uefi::authenticode::{check_with_authority, Verdict};
    if !*ENFORCING.get() {
        return Ok(());
    }
    let db = crate::runtime::get("db", &guid::IMAGE_SECURITY_DATABASE).unwrap_or_default();
    let dbx = crate::runtime::get("dbx", &guid::IMAGE_SECURITY_DATABASE).unwrap_or_default();
    match check_with_authority(file, img, &db, &dbx) {
        (Verdict::Allowed, authority) => {
            if let Some(a) = authority {
                let seen = AUTHORITIES.get();
                if !seen.iter().any(|s| s[..] == a[..]) {
                    seen.push(a.to_vec());
                    crate::tpm::measure(
                        7,
                        beemu_uefi::tcg::EV_EFI_VARIABLE_AUTHORITY,
                        &beemu_uefi::tcg::variable_data(&guid::IMAGE_SECURITY_DATABASE, "db", a),
                    );
                }
            }
            Ok(())
        }
        (Verdict::Forbidden, _) => {
            log!("secure boot: an image dbx forbids was refused");
            Err(ACCESS_DENIED)
        }
        (Verdict::Untrusted, _) => {
            log!("secure boot: an image nothing in db trusts was refused");
            Err(SECURITY_VIOLATION)
        }
    }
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
