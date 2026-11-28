//! PE32+ images: what every UEFI application, driver and boot loader is.

use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeError {
    NotPe,
    /// Not for this processor: a 32-bit or ARM image on the wrong firmware.
    Machine(u16),
    Truncated,
    /// Has to be moved and carries no relocations to move it with.
    NotRelocatable,
    BadRelocation,
}

#[derive(Clone, Debug)]
pub struct Section {
    pub name: [u8; 8],
    pub vaddr: u32,
    pub vsize: u32,
    pub raw_ptr: u32,
    pub raw_size: u32,
}

#[derive(Clone, Debug)]
pub struct Image {
    pub machine: u16,
    pub subsystem: u16,
    pub image_base: u64,
    pub image_size: u32,
    pub headers_size: u32,
    pub entry: u32,
    pub sections: Vec<Section>,
    /// The base relocation directory: RVA and size.
    pub relocs: (u32, u32),
    /// Where the optional header's checksum and the security directory
    /// entry are, which an Authenticode digest has to skip.
    pub checksum_at: usize,
    pub security_dir_at: usize,
    /// The certificate table: file offset and size.
    pub security: (u32, u32),
    pub optional_header_end: usize,
    /// The COFF header's characteristics.
    pub characteristics: u16,
}

/// COFF characteristics: the image has no relocations and cannot move.
pub const RELOCS_STRIPPED: u16 = 0x0001;

pub const MACHINE_X64: u16 = 0x8664;
pub const SUBSYSTEM_APPLICATION: u16 = 10;
pub const SUBSYSTEM_BOOT_DRIVER: u16 = 11;
pub const SUBSYSTEM_RUNTIME_DRIVER: u16 = 12;

fn u16_at(b: &[u8], at: usize) -> Result<u16, PeError> {
    b.get(at..at + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or(PeError::Truncated)
}
fn u32_at(b: &[u8], at: usize) -> Result<u32, PeError> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(PeError::Truncated)
}
fn u64_at(b: &[u8], at: usize) -> Result<u64, PeError> {
    Ok(u32_at(b, at)? as u64 | (u32_at(b, at + 4)? as u64) << 32)
}

pub fn parse(file: &[u8]) -> Result<Image, PeError> {
    if file.len() < 0x40 || &file[..2] != b"MZ" {
        return Err(PeError::NotPe);
    }
    let pe = u32_at(file, 0x3C)? as usize;
    if file.get(pe..pe + 4) != Some(b"PE\0\0") {
        return Err(PeError::NotPe);
    }
    let machine = u16_at(file, pe + 4)?;
    let sections_n = u16_at(file, pe + 6)? as usize;
    let opt_size = u16_at(file, pe + 20)? as usize;
    let opt = pe + 24;
    if u16_at(file, opt)? != 0x20B {
        return Err(PeError::Machine(machine));
    }
    if machine != MACHINE_X64 {
        return Err(PeError::Machine(machine));
    }
    let entry = u32_at(file, opt + 16)?;
    let image_base = u64_at(file, opt + 24)?;
    let image_size = u32_at(file, opt + 56)?;
    let headers_size = u32_at(file, opt + 60)?;
    let subsystem = u16_at(file, opt + 68)?;
    let dirs = u32_at(file, opt + 108)? as usize;
    let dir = |i: usize| -> Result<(u32, u32), PeError> {
        if i < dirs {
            Ok((u32_at(file, opt + 112 + i * 8)?, u32_at(file, opt + 116 + i * 8)?))
        } else {
            Ok((0, 0))
        }
    };
    let relocs = dir(5)?;
    let security = dir(4)?;

    let mut sections = Vec::with_capacity(sections_n);
    let table = opt + opt_size;
    for i in 0..sections_n {
        let at = table + i * 40;
        let mut name = [0u8; 8];
        name.copy_from_slice(file.get(at..at + 8).ok_or(PeError::Truncated)?);
        sections.push(Section {
            name,
            vsize: u32_at(file, at + 8)?,
            vaddr: u32_at(file, at + 12)?,
            raw_size: u32_at(file, at + 16)?,
            raw_ptr: u32_at(file, at + 20)?,
        });
    }
    Ok(Image {
        machine,
        subsystem,
        image_base,
        image_size,
        headers_size,
        entry,
        sections,
        relocs,
        checksum_at: opt + 64,
        security_dir_at: opt + 112 + 4 * 8,
        security,
        optional_header_end: table,
        characteristics: u16_at(file, pe + 22)?,
    })
}

impl Image {
    /// The Authenticode digest of the file: what a signature over the image
    /// signs, and what measured boot extends into the TPM for it.
    ///
    /// The headers without the checksum and the certificate table's entry,
    /// then each section's raw data in file order, then anything after the
    /// sections that is not the certificate table itself.
    pub fn authenticode(&self, file: &[u8]) -> Option<[u8; 32]> {
        let mut h = crate::sha256::Sha256::new();
        let headers = self.headers_size as usize;
        if headers > file.len() || self.security_dir_at + 8 > headers {
            return None;
        }
        h.update(&file[..self.checksum_at]);
        h.update(&file[self.checksum_at + 4..self.security_dir_at]);
        h.update(&file[self.security_dir_at + 8..headers]);
        let mut sections: Vec<&Section> = self.sections.iter().filter(|s| s.raw_size > 0).collect();
        sections.sort_by_key(|s| s.raw_ptr);
        let mut hashed = headers;
        for s in sections {
            let from = s.raw_ptr as usize;
            let to = from + s.raw_size as usize;
            h.update(file.get(from..to)?);
            hashed += s.raw_size as usize;
        }
        let cert = self.security.1 as usize;
        let end = file.len().saturating_sub(cert);
        if end > hashed {
            h.update(&file[hashed..end]);
        }
        Some(h.finish())
    }

    /// Lay the image out in `dest`, which is `image_size` bytes at address
    /// `at`, and fix it up for that address.
    pub fn load(&self, file: &[u8], dest: &mut [u8], at: u64) -> Result<(), PeError> {
        if dest.len() < self.image_size as usize {
            return Err(PeError::Truncated);
        }
        dest.fill(0);
        let h = (self.headers_size as usize).min(file.len()).min(dest.len());
        dest[..h].copy_from_slice(&file[..h]);
        for s in &self.sections {
            let len = if s.vsize == 0 {
                s.raw_size
            } else {
                s.raw_size.min(s.vsize)
            } as usize;
            if len == 0 {
                continue;
            }
            let from = file
                .get(s.raw_ptr as usize..s.raw_ptr as usize + len)
                .ok_or(PeError::Truncated)?;
            let to = dest
                .get_mut(s.vaddr as usize..s.vaddr as usize + len)
                .ok_or(PeError::Truncated)?;
            to.copy_from_slice(from);
        }
        let delta = at.wrapping_sub(self.image_base);
        if delta != 0 {
            self.relocate(dest, delta)?;
        }
        Ok(())
    }

    fn relocate(&self, dest: &mut [u8], delta: u64) -> Result<(), PeError> {
        let (rva, size) = self.relocs;
        if size == 0 {
            // Nothing to fix up is fine for an image that holds no absolute
            // addresses — Linux's EFI stub is one, and relocates itself. Only
            // an image that says its relocations were stripped cannot move.
            return if self.characteristics & RELOCS_STRIPPED != 0 {
                Err(PeError::NotRelocatable)
            } else {
                Ok(())
            };
        }
        let mut at = rva as usize;
        let end = at + size as usize;
        while at + 8 <= end {
            let page = u32_at(dest, at)? as usize;
            let block = u32_at(dest, at + 4)? as usize;
            if block < 8 {
                break;
            }
            for i in 0..(block - 8) / 2 {
                let e = u16_at(dest, at + 8 + i * 2)?;
                let place = page + (e & 0xFFF) as usize;
                match e >> 12 {
                    0 => {}
                    // HIGHLOW
                    3 => {
                        let v = u32_at(dest, place)?.wrapping_add(delta as u32);
                        dest.get_mut(place..place + 4)
                            .ok_or(PeError::BadRelocation)?
                            .copy_from_slice(&v.to_le_bytes());
                    }
                    // DIR64
                    10 => {
                        let v = u64_at(dest, place)?.wrapping_add(delta);
                        dest.get_mut(place..place + 8)
                            .ok_or(PeError::BadRelocation)?
                            .copy_from_slice(&v.to_le_bytes());
                    }
                    _ => return Err(PeError::BadRelocation),
                }
            }
            at += block;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A PE32+ image with one section and one DIR64 relocation, built by
    /// hand: the shape of every EFI application, minus the code.
    pub(crate) fn tiny_pe() -> Vec<u8> {
        let mut f = alloc::vec![0u8; 0x600];
        f[..2].copy_from_slice(b"MZ");
        f[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        f[0x80..0x84].copy_from_slice(b"PE\0\0");
        f[0x84..0x86].copy_from_slice(&MACHINE_X64.to_le_bytes());
        f[0x86..0x88].copy_from_slice(&2u16.to_le_bytes());
        f[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        let opt = 0x98;
        f[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes());
        f[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        f[opt + 24..opt + 32].copy_from_slice(&0x4000_0000u64.to_le_bytes());
        f[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes());
        f[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
        f[opt + 68..opt + 70].copy_from_slice(&SUBSYSTEM_APPLICATION.to_le_bytes());
        f[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        // Base relocations: the .reloc section at RVA 0x2000, 12 bytes.
        f[opt + 112 + 40..opt + 116 + 40].copy_from_slice(&0x2000u32.to_le_bytes());
        f[opt + 116 + 40..opt + 120 + 40].copy_from_slice(&12u32.to_le_bytes());
        let sec = opt + 240;
        let s = |f: &mut Vec<u8>, at: usize, name: &[u8], va: u32, vs: u32, raw: u32, rs: u32| {
            f[at..at + name.len()].copy_from_slice(name);
            f[at + 8..at + 12].copy_from_slice(&vs.to_le_bytes());
            f[at + 12..at + 16].copy_from_slice(&va.to_le_bytes());
            f[at + 16..at + 20].copy_from_slice(&rs.to_le_bytes());
            f[at + 20..at + 24].copy_from_slice(&raw.to_le_bytes());
        };
        s(&mut f, sec, b".text", 0x1000, 0x10, 0x200, 0x200);
        s(&mut f, sec + 40, b".reloc", 0x2000, 12, 0x400, 0x200);
        // .text: a pointer to its own entry point, as linked.
        f[0x208..0x210].copy_from_slice(&0x4000_1000u64.to_le_bytes());
        // .reloc: page 0x1000, block of 12 bytes, DIR64 at offset 8, padding.
        f[0x400..0x404].copy_from_slice(&0x1000u32.to_le_bytes());
        f[0x404..0x408].copy_from_slice(&12u32.to_le_bytes());
        f[0x408..0x40A].copy_from_slice(&(0xA000u16 | 8).to_le_bytes());
        f
    }

    #[test]
    fn an_image_is_parsed() {
        let i = parse(&tiny_pe()).unwrap();
        assert_eq!(i.entry, 0x1000);
        assert_eq!(i.image_size, 0x3000);
        assert_eq!(i.sections.len(), 2);
        assert_eq!(i.relocs, (0x2000, 12));
        assert_eq!(i.subsystem, SUBSYSTEM_APPLICATION);
    }

    #[test]
    fn an_image_is_moved() {
        let f = tiny_pe();
        let i = parse(&f).unwrap();
        let mut mem = alloc::vec![0xAAu8; 0x3000];
        i.load(&f, &mut mem, 0x7000_0000).unwrap();
        let p = u64::from_le_bytes(mem[0x1008..0x1010].try_into().unwrap());
        assert_eq!(p, 0x7000_1000);
        // The section's slack is zero, not whatever was there.
        assert_eq!(mem[0x1010], 0);
        assert_eq!(&mem[..2], b"MZ");
    }

    #[test]
    fn an_image_without_relocations_moves_unless_it_says_it_cannot() {
        let mut f = tiny_pe();
        // No base relocation directory.
        let dir = 0x98 + 112 + 40;
        f[dir..dir + 8].fill(0);
        let i = parse(&f).unwrap();
        let mut mem = alloc::vec![0u8; 0x3000];
        assert!(i.load(&f, &mut mem, 0x7000_0000).is_ok());
        // Marked as stripped: refused.
        f[0x96..0x98].copy_from_slice(&RELOCS_STRIPPED.to_le_bytes());
        let i = parse(&f).unwrap();
        assert_eq!(i.load(&f, &mut mem, 0x7000_0000), Err(PeError::NotRelocatable));
        // Unless it is where it was linked.
        assert!(i.load(&f, &mut mem, 0x4000_0000).is_ok());
    }

    #[test]
    fn the_authenticode_digest_skips_what_a_signature_cannot_cover() {
        let mut f = tiny_pe();
        let i = parse(&f).unwrap();
        let d = i.authenticode(&f).unwrap();
        // By hand: the headers less the checksum and the security entry,
        // then the two sections in file order.
        let mut want = alloc::vec::Vec::new();
        want.extend_from_slice(&f[..i.checksum_at]);
        want.extend_from_slice(&f[i.checksum_at + 4..i.security_dir_at]);
        want.extend_from_slice(&f[i.security_dir_at + 8..0x200]);
        want.extend_from_slice(&f[0x200..0x600]);
        assert_eq!(d, crate::sha256::sha256(&want));
        // The checksum is not covered: changing it changes nothing.
        f[i.checksum_at] ^= 0xFF;
        assert_eq!(parse(&f).unwrap().authenticode(&f).unwrap(), d);
        // A section is.
        f[0x210] ^= 1;
        assert_ne!(parse(&f).unwrap().authenticode(&f).unwrap(), d);
    }

    #[test]
    fn a_32_bit_image_is_refused() {
        let mut f = tiny_pe();
        f[0x84..0x86].copy_from_slice(&0x14Cu16.to_le_bytes());
        assert_eq!(parse(&f).unwrap_err(), PeError::Machine(0x14C));
    }
}
