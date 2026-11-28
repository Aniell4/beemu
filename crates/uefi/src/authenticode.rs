//! Authenticode: whether an image's signature is one the signature databases
//! trust. What Secure Boot does before every image it runs.
//!
//! The image carries a PKCS #7 SignedData in its certificate table. Its
//! content names the image's Authenticode digest; its signer signed a hash
//! of that content, through the authenticated attributes; and the signer's
//! certificate leads, through any certificates the signature carries, to a
//! certificate in db. Anything in dbx — the image's digest, or a certificate
//! on the way — refuses it whatever db says. Validity periods are not
//! looked at, which is what UEFI says: firmware has no trustworthy clock.

use crate::asn1::{self, oid, Der};
use crate::guid::Guid;
use crate::pe;
use crate::rsa;
use crate::sha256::sha256;
use alloc::vec::Vec;

pub const CERT_SHA256: Guid = Guid::new(0xC1C41626, 0x504C, 0x4092, [0xAC, 0xA9, 0x41, 0xF9, 0x36, 0x93, 0x43, 0x28]);
pub const CERT_X509: Guid = Guid::new(0xA5C059A1, 0x94E4, 0x4AA7, [0x87, 0xB5, 0xAB, 0x15, 0x5C, 0x2B, 0xF0, 0x72]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Signed by something db trusts, or its digest is in db.
    Allowed,
    /// In dbx, or signed by something in dbx.
    Forbidden,
    /// No signature db trusts.
    Untrusted,
}

/// The entries of a set of EFI_SIGNATURE_LISTs of one type, without their
/// owners.
pub fn entries<'a>(lists: &'a [u8], kind: &Guid) -> Vec<&'a [u8]> {
    signature_data(lists, kind).into_iter().map(|s| &s[16..]).collect()
}

/// The EFI_SIGNATURE_DATAs of one type: owner GUID, then the signature.
pub fn signature_data<'a>(lists: &'a [u8], kind: &Guid) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    let mut at = 0;
    while at + 28 <= lists.len() {
        let t = Guid::from_bytes(&lists[at..at + 16]);
        let rd = |o: usize| u32::from_le_bytes(lists[at + o..at + o + 4].try_into().unwrap()) as usize;
        let (list, header, size) = (rd(16), rd(20), rd(24));
        if list < 28 || at + list > lists.len() || size <= 16 {
            break;
        }
        if t == *kind {
            let mut s = at + 28 + header;
            while s + size <= at + list {
                out.push(&lists[s..s + size]);
                s += size;
            }
        }
        at += list;
    }
    out
}

/// The parts of an X.509 certificate a chain is checked with.
pub struct Cert<'a> {
    pub whole: &'a [u8],
    tbs: &'a [u8],
    serial: &'a [u8],
    issuer: &'a [u8],
    subject: &'a [u8],
    n: &'a [u8],
    e: &'a [u8],
    sig_alg: &'a [u8],
    sig: &'a [u8],
}

pub fn parse_cert(b: &[u8]) -> Option<Cert<'_>> {
    let (c, _) = Der::expect(b, asn1::SEQUENCE)?;
    let mut parts = c.children();
    let tbs = parts.next()?;
    let alg = parts.next()?;
    let sig = parts.next()?;
    if sig.tag != asn1::BIT_STRING || sig.body.first() != Some(&0) {
        return None;
    }
    let sig_alg = alg.children().next()?.body;
    let mut t = tbs.children().peekable();
    if t.peek()?.tag == 0xA0 {
        t.next();
    }
    let serial = t.next()?;
    let _signature = t.next()?;
    let issuer = t.next()?;
    let _validity = t.next()?;
    let subject = t.next()?;
    let spki = t.next()?;
    let mut k = spki.children();
    let _alg = k.next()?;
    let bits = k.next()?;
    let (key, _) = Der::expect(bits.body.get(1..)?, asn1::SEQUENCE)?;
    let mut ne = key.children();
    let n = ne.next()?;
    let e = ne.next()?;
    Some(Cert {
        whole: c.whole,
        tbs: tbs.whole,
        serial: serial.body,
        issuer: issuer.whole,
        subject: subject.whole,
        n: n.unsigned(),
        e: e.unsigned(),
        sig_alg,
        sig: &sig.body[1..],
    })
}

/// Whether `issuer`'s key signed `c`.
fn signed_by(c: &Cert, issuer: &Cert) -> bool {
    c.issuer == issuer.subject
        && c.sig_alg == oid::SHA256_WITH_RSA
        && rsa::verify_sha256(issuer.n, issuer.e, c.sig, &sha256(c.tbs))
}

/// Which certificate in db a certificate leads to, not passing through dbx.
fn trusted(c: &Cert, carried: &[Cert], db: &[Cert], dbx: &[&[u8]], depth: u32) -> Option<usize> {
    if dbx.contains(&c.whole) {
        return None;
    }
    if let Some(i) = db.iter().position(|d| d.whole == c.whole) {
        return Some(i);
    }
    if let Some(i) = db.iter().position(|anchor| signed_by(c, anchor)) {
        return Some(i);
    }
    if depth == 0 {
        return None;
    }
    carried
        .iter()
        .filter(|i| i.whole != c.whole)
        .find_map(|i| signed_by(c, i).then(|| trusted(i, carried, db, dbx, depth - 1)).flatten())
}

/// One PKCS #7 signature over an image with Authenticode digest `digest`:
/// which of db's certificates it leads to, if it holds.
fn signature_ok(p7: &[u8], digest: &[u8; 32], db: &[Cert], dbx: &[&[u8]]) -> Option<usize> {
    let (ci, _) = Der::expect(p7, asn1::SEQUENCE)?;
    let mut ci = ci.children();
    if ci.next()?.body != oid::SIGNED_DATA {
        return None;
    }
    let (sd, _) = Der::expect(ci.next()?.body, asn1::SEQUENCE)?;
    let mut sd = sd.children().peekable();
    let _version = sd.next()?;
    let _algorithms = sd.next()?;
    let content = sd.next()?;
    let mut carried_der: Vec<&[u8]> = Vec::new();
    let mut signers = None;
    for part in sd {
        match part.tag {
            0xA0 => carried_der.extend(part.children().map(|c| c.whole)),
            asn1::SET => signers = Some(part),
            _ => {}
        }
    }
    // The content: SpcIndirectDataContent, whose digest must be this
    // image's.
    let mut cc = content.children();
    if cc.next()?.body != oid::SPC_INDIRECT_DATA {
        return None;
    }
    let (spc, _) = Der::expect(cc.next()?.body, asn1::SEQUENCE)?;
    let mut spc_parts = spc.children();
    let _data = spc_parts.next()?;
    let md = spc_parts.next()?;
    let mut md = md.children();
    let alg = md.next()?;
    if alg.children().next()?.body != oid::SHA256 || md.next()?.body != digest {
        return None;
    }
    let carried: Vec<Cert> = carried_der.iter().filter_map(|c| parse_cert(c)).collect();
    // The signer: who it says it is, the attributes it signed, and the
    // signature.
    let si = signers?.children().next()?;
    let mut s = si.children();
    let _version = s.next()?;
    let ias = s.next()?;
    let mut ias = ias.children();
    let issuer = ias.next()?.whole;
    let serial = ias.next()?.body;
    let _digest_alg = s.next()?;
    let attrs = s.next()?;
    if attrs.tag != 0xA0 {
        return None;
    }
    let _enc_alg = s.next()?;
    let encrypted = s.next()?;
    let message_digest = attrs.children().find_map(|a| {
        let mut a = a.children();
        (a.next()?.body == oid::MESSAGE_DIGEST)
            .then(|| a.next()?.children().next())
            .flatten()
            .map(|v| v.body)
    })?;
    if message_digest != sha256(spc.body) {
        return None;
    }
    // What was signed is the attributes as a SET, not as the implicitly
    // tagged field they are carried in.
    let mut as_set = attrs.whole.to_vec();
    as_set[0] = asn1::SET;
    let signed = sha256(&as_set);
    let signer = carried.iter().find(|c| c.issuer == issuer && c.serial == serial)?;
    if !rsa::verify_sha256(signer.n, signer.e, encrypted.body, &signed) {
        return None;
    }
    trusted(signer, &carried, db, dbx, 4)
}

/// The certificate table's PKCS #7 signatures.
fn signatures<'a>(file: &'a [u8], img: &pe::Image) -> Vec<&'a [u8]> {
    let (at, len) = (img.security.0 as usize, img.security.1 as usize);
    let mut out = Vec::new();
    let Some(table) = file.get(at..at + len) else {
        return out;
    };
    let mut p = 0;
    while p + 8 <= table.len() {
        let size = u32::from_le_bytes(table[p..p + 4].try_into().unwrap()) as usize;
        let kind = u16::from_le_bytes(table[p + 6..p + 8].try_into().unwrap());
        if size < 8 || p + size > table.len() {
            break;
        }
        // WIN_CERT_TYPE_PKCS_SIGNED_DATA.
        if kind == 0x0002 {
            out.push(&table[p + 8..p + size]);
        }
        p += size.next_multiple_of(8);
    }
    out
}

/// Whether db and dbx let the image run.
pub fn check(file: &[u8], img: &pe::Image, db: &[u8], dbx: &[u8]) -> Verdict {
    check_with_authority(file, img, db, dbx).0
}

/// The same, with the db entry that allowed it — owner GUID and signature,
/// as EFI_SIGNATURE_DATA — which measured boot records in PCR 7.
pub fn check_with_authority<'a>(
    file: &[u8],
    img: &pe::Image,
    db: &'a [u8],
    dbx: &[u8],
) -> (Verdict, Option<&'a [u8]>) {
    let Some(digest) = img.authenticode(file) else {
        return (Verdict::Untrusted, None);
    };
    if entries(dbx, &CERT_SHA256).contains(&&digest[..]) {
        return (Verdict::Forbidden, None);
    }
    let (anchors, data): (Vec<Cert>, Vec<&[u8]>) = signature_data(db, &CERT_X509)
        .into_iter()
        .filter_map(|s| parse_cert(&s[16..]).map(|c| (c, s)))
        .unzip();
    let revoked = entries(dbx, &CERT_X509);
    for p7 in signatures(file, img) {
        if let Some(i) = signature_ok(p7, &digest, &anchors, &revoked) {
            return (Verdict::Allowed, Some(data[i]));
        }
    }
    if let Some(s) = signature_data(db, &CERT_SHA256)
        .into_iter()
        .find(|s| s[16..] == digest[..])
    {
        return (Verdict::Allowed, Some(s));
    }
    (Verdict::Untrusted, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Windows installation disc's boot loader, and this host's db: a
    /// real image checked against real keys, when both are here to be had.
    fn real() -> Option<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let iso = "/media/lain/games2/Windows 10 IoT Enterprise LTSC 2021 x64.iso";
        if !std::path::Path::new(iso).exists() {
            return None;
        }
        // The disc's files are in UDF, which nothing here reads; its EFI
        // boot image is a FAT floppy, which the crate does. Found the way
        // the firmware finds it: the boot catalogue's EFI entry.
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(iso).ok()?;
        let mut sector = |lba: u64| -> Option<Vec<u8>> {
            let mut b = alloc::vec![0u8; 2048];
            f.seek(SeekFrom::Start(lba * 2048)).ok()?;
            f.read_exact(&mut b).ok()?;
            Some(b)
        };
        let brvd = sector(17)?;
        let catalog = sector(u32::from_le_bytes(brvd[0x47..0x4B].try_into().ok()?) as u64)?;
        // The section after the default entry is the EFI one.
        let efi = &catalog[96..128];
        let start = u32::from_le_bytes(efi[8..12].try_into().ok()?) as u64;
        let mut floppy = alloc::vec![0u8; 1440 * 1024];
        let mut f = std::fs::File::open(iso).ok()?;
        f.seek(SeekFrom::Start(start * 2048)).ok()?;
        f.read_exact(&mut floppy).ok()?;
        let mut v = crate::fat::tests::Mem(floppy);
        let fat = crate::fat::Fat::mount(&mut v).ok()?;
        let path: Vec<u16> = "EFI\\BOOT\\BOOTX64.EFI".encode_utf16().collect();
        let e = fat.lookup(&mut v, fat.root(), &path).ok()??;
        let runs = fat.runs(&mut v, e.cluster).ok()?;
        let mut image = alloc::vec![0u8; e.size as usize];
        fat.read_chain(&mut v, &runs, 0, &mut image).ok()?;
        let var = |name: &str| -> Option<Vec<u8>> {
            let dir = std::fs::read_dir("/sys/firmware/efi/efivars").ok()?;
            for e in dir.flatten() {
                let n = e.file_name().into_string().ok()?;
                if n.starts_with(&std::format!("{name}-d719b2cb")) {
                    return std::fs::read(e.path()).ok().map(|v| v[4..].to_vec());
                }
            }
            None
        };
        Some((image, var("db")?, var("dbx")?))
    }

    #[test]
    fn windows_boot_manager_is_trusted_by_this_boards_db() {
        let Some((image, db, dbx)) = real() else {
            std::eprintln!("skipping: no Windows disc or no host db");
            return;
        };
        let img = pe::parse(&image).unwrap();
        assert!(!signatures(&image, &img).is_empty(), "it is signed");
        assert_eq!(check(&image, &img, &db, &dbx), Verdict::Allowed);
        // What allowed it is a certificate in db: Microsoft's production CA.
        let (_, authority) = check_with_authority(&image, &img, &db, &dbx);
        let cert = &authority.expect("an authority")[16..];
        assert!(cert.windows(36).any(|w| w == b"Microsoft Windows Production PCA 2011"[..36].as_ref()));
        // Without the certificates that trust it, it is not.
        assert_eq!(check(&image, &img, &[], &dbx), Verdict::Untrusted);
        // Changed by a byte, its signature no longer covers it.
        let mut tampered = image.clone();
        let s = &img.sections[0];
        tampered[s.raw_ptr as usize + 100] ^= 1;
        let t = pe::parse(&tampered).unwrap();
        assert_eq!(check(&tampered, &t, &db, &dbx), Verdict::Untrusted);
        // And an image whose digest is in dbx is refused outright.
        let digest = img.authenticode(&image).unwrap();
        let mut list = Vec::new();
        list.extend_from_slice(&CERT_SHA256.to_bytes());
        list.extend_from_slice(&(28u32 + 48).to_le_bytes());
        list.extend_from_slice(&0u32.to_le_bytes());
        list.extend_from_slice(&48u32.to_le_bytes());
        list.extend_from_slice(&[0u8; 16]);
        list.extend_from_slice(&digest);
        assert_eq!(check(&image, &img, &db, &list), Verdict::Forbidden);
    }

    #[test]
    fn signature_lists_are_walked() {
        let mut l = Vec::new();
        l.extend_from_slice(&CERT_SHA256.to_bytes());
        l.extend_from_slice(&(28u32 + 2 * 48).to_le_bytes());
        l.extend_from_slice(&0u32.to_le_bytes());
        l.extend_from_slice(&48u32.to_le_bytes());
        for i in 0..2u8 {
            l.extend_from_slice(&[0xEE; 16]);
            l.extend_from_slice(&[i; 32]);
        }
        let e = entries(&l, &CERT_SHA256);
        assert_eq!(e.len(), 2);
        assert_eq!(e[1], &[1u8; 32][..]);
        assert!(entries(&l, &CERT_X509).is_empty());
    }
}
