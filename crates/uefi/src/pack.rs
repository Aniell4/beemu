//! Turning the linked firmware into what goes in flash.
//!
//! The linker produces a position-independent ELF executable. The reset stub
//! cannot parse ELF, and should not have to: what it needs is the bytes to
//! copy, how much memory they occupy once the zero-filled part is counted, and
//! the list of places that hold an address. It adds the address it chose to
//! each of those places and jumps in.
//!
//! The same list is what makes runtime services work after the operating
//! system moves them. `SetVirtualAddressMap` gives the firmware a new address
//! for itself; adding the difference to every one of those places is all a
//! relocation is, and the firmware keeps the list in memory for exactly that.

use alloc::vec::Vec;

pub const IMAGE_MAGIC: [u8; 8] = *b"BEEMUIMG";
pub const HEADER_LEN: usize = 64;

/// The header the stub reads. Little-endian, at the start of the image area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// Bytes to copy, starting right after the header.
    pub file_len: u32,
    /// Bytes the image occupies, the zero-filled tail included.
    pub mem_len: u32,
    /// Offset of the entry point.
    pub entry: u32,
    /// How many relocations follow the image.
    pub relocs: u32,
    /// The image's read-only and executable part: everything before this
    /// offset. Runtime code is reported as code and the rest as data.
    pub code_len: u32,
}

impl Header {
    pub fn parse(b: &[u8]) -> Option<Header> {
        if b.len() < HEADER_LEN || b[..8] != IMAGE_MAGIC {
            return None;
        }
        let w = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        Some(Header {
            file_len: w(8),
            mem_len: w(12),
            entry: w(16),
            relocs: w(20),
            code_len: w(24),
        })
    }

    /// Where the relocation list starts, from the start of the header.
    pub fn relocs_at(&self) -> usize {
        HEADER_LEN + (self.file_len as usize).next_multiple_of(8)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum PackError {
    NotElf,
    NoSegments,
    /// A relocation of a kind the stub cannot apply. A static
    /// position-independent executable only has `R_X86_64_RELATIVE`; anything
    /// else means it was linked against something it cannot have.
    Relocation(u32),
    TooLarge,
}

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PF_W: u32 = 2;
const DT_NULL: u64 = 0;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const R_X86_64_NONE: u32 = 0;
const R_X86_64_RELATIVE: u32 = 8;
const PAGE: u64 = 0x1000;

struct Segment {
    kind: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}
fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Pack a linked ELF executable as the stub expects it.
pub fn pack(elf: &[u8]) -> Result<Vec<u8>, PackError> {
    if elf.len() < 64 || elf[..4] != *b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return Err(PackError::NotElf);
    }
    let entry = u64_at(elf, 24).ok_or(PackError::NotElf)?;
    let phoff = u64_at(elf, 32).ok_or(PackError::NotElf)? as usize;
    let phentsize = u16_at(elf, 54).ok_or(PackError::NotElf)? as usize;
    let phnum = u16_at(elf, 56).ok_or(PackError::NotElf)? as usize;

    let mut segments = Vec::new();
    for i in 0..phnum {
        let at = phoff + i * phentsize;
        let s = Segment {
            kind: u32_at(elf, at).ok_or(PackError::NotElf)?,
            flags: u32_at(elf, at + 4).ok_or(PackError::NotElf)?,
            offset: u64_at(elf, at + 8).ok_or(PackError::NotElf)?,
            vaddr: u64_at(elf, at + 16).ok_or(PackError::NotElf)?,
            filesz: u64_at(elf, at + 32).ok_or(PackError::NotElf)?,
            memsz: u64_at(elf, at + 40).ok_or(PackError::NotElf)?,
        };
        segments.push(s);
    }
    let loads: Vec<&Segment> = segments.iter().filter(|s| s.kind == PT_LOAD).collect();
    if loads.is_empty() {
        return Err(PackError::NoSegments);
    }
    let base = loads.iter().map(|s| s.vaddr).min().unwrap() & !(PAGE - 1);
    let mem_end = loads.iter().map(|s| s.vaddr + s.memsz).max().unwrap();
    let mem_len = (mem_end - base).next_multiple_of(PAGE);
    if mem_len > u32::MAX as u64 {
        return Err(PackError::TooLarge);
    }
    let file_end = loads
        .iter()
        .filter(|s| s.filesz > 0)
        .map(|s| s.vaddr + s.filesz)
        .max()
        .unwrap();
    // The read-only part runs up to the first writable segment.
    let code_end = loads
        .iter()
        .filter(|s| s.flags & PF_W != 0)
        .map(|s| s.vaddr)
        .min()
        .unwrap_or(mem_end);

    let mut image = alloc::vec![0u8; (file_end - base) as usize];
    for s in &loads {
        let from = elf
            .get(s.offset as usize..(s.offset + s.filesz) as usize)
            .ok_or(PackError::NotElf)?;
        let to = (s.vaddr - base) as usize;
        image[to..to + from.len()].copy_from_slice(from);
    }

    // The dynamic section says where the relocations are, as an address in
    // the image, which is where they have just been copied to.
    let mut relocs = Vec::new();
    if let Some(dynamic) = segments.iter().find(|s| s.kind == PT_DYNAMIC) {
        let (mut rela, mut relasz) = (0u64, 0u64);
        let mut at = dynamic.offset as usize;
        loop {
            let tag = u64_at(elf, at).ok_or(PackError::NotElf)?;
            let val = u64_at(elf, at + 8).ok_or(PackError::NotElf)?;
            match tag {
                DT_NULL => break,
                DT_RELA => rela = val,
                DT_RELASZ => relasz = val,
                _ => {}
            }
            at += 16;
        }
        let mut at = (rela - base) as usize;
        let end = at + relasz as usize;
        while at < end {
            let offset = u64_at(&image, at).ok_or(PackError::NotElf)?;
            let info = u64_at(&image, at + 8).ok_or(PackError::NotElf)?;
            let addend = u64_at(&image, at + 16).ok_or(PackError::NotElf)?;
            match info as u32 {
                R_X86_64_NONE => {}
                R_X86_64_RELATIVE => {
                    let place = (offset - base) as usize;
                    let value = addend.wrapping_sub(base);
                    image
                        .get_mut(place..place + 8)
                        .ok_or(PackError::NotElf)?
                        .copy_from_slice(&value.to_le_bytes());
                    relocs.push(place as u32);
                }
                other => return Err(PackError::Relocation(other)),
            }
            at += 24;
        }
    }

    let mut out = Vec::with_capacity(HEADER_LEN + image.len() + relocs.len() * 4 + 8);
    out.extend_from_slice(&IMAGE_MAGIC);
    for v in [
        image.len() as u32,
        mem_len as u32,
        (entry - base) as u32,
        relocs.len() as u32,
        (code_end - base).next_multiple_of(PAGE) as u32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.resize(HEADER_LEN, 0);
    out.extend_from_slice(&image);
    out.resize(out.len().next_multiple_of(8), 0);
    for r in relocs {
        out.extend_from_slice(&r.to_le_bytes());
    }
    Ok(out)
}

/// Apply the relocations of a packed image that has been copied to `base`.
/// What the stub does, written down where it can be tested.
pub fn relocate(image: &mut [u8], relocs: &[u32], delta: u64) {
    for &r in relocs {
        let at = r as usize;
        let v = u64::from_le_bytes(image[at..at + 8].try_into().unwrap());
        image[at..at + 8].copy_from_slice(&v.wrapping_add(delta).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal ELF: one read-only segment, one writable one holding a
    /// pointer and a `.bss` tail, a dynamic section and one relocation.
    fn tiny_elf() -> Vec<u8> {
        let mut e = alloc::vec![0u8; 0x3000];
        e[..4].copy_from_slice(b"\x7fELF");
        e[4] = 2;
        e[5] = 1;
        e[24..32].copy_from_slice(&0x10u64.to_le_bytes()); // entry
        e[32..40].copy_from_slice(&64u64.to_le_bytes()); // phoff
        e[54..56].copy_from_slice(&56u16.to_le_bytes());
        e[56..58].copy_from_slice(&3u16.to_le_bytes());
        let ph = |e: &mut Vec<u8>, i: usize, kind: u32, flags: u32, off: u64, va: u64, fs: u64, ms: u64| {
            let at = 64 + i * 56;
            e[at..at + 4].copy_from_slice(&kind.to_le_bytes());
            e[at + 4..at + 8].copy_from_slice(&flags.to_le_bytes());
            e[at + 8..at + 16].copy_from_slice(&off.to_le_bytes());
            e[at + 16..at + 24].copy_from_slice(&va.to_le_bytes());
            e[at + 32..at + 40].copy_from_slice(&fs.to_le_bytes());
            e[at + 40..at + 48].copy_from_slice(&ms.to_le_bytes());
        };
        // Code: the first page.
        ph(&mut e, 0, PT_LOAD, 5, 0, 0, 0x1000, 0x1000);
        // Data: a page of file, then two of zeros.
        ph(&mut e, 1, PT_LOAD, 6, 0x1000, 0x1000, 0x1000, 0x3000);
        // Dynamic, inside the data page at 0x1100.
        ph(&mut e, 2, PT_DYNAMIC, 6, 0x1100, 0x1100, 0x30, 0x30);
        // DT_RELA = 0x1200, DT_RELASZ = 24, DT_NULL.
        e[0x1100..0x1108].copy_from_slice(&DT_RELA.to_le_bytes());
        e[0x1108..0x1110].copy_from_slice(&0x1200u64.to_le_bytes());
        e[0x1110..0x1118].copy_from_slice(&DT_RELASZ.to_le_bytes());
        e[0x1118..0x1120].copy_from_slice(&24u64.to_le_bytes());
        // The relocation: the pointer at 0x1000 holds the address 0x10.
        e[0x1200..0x1208].copy_from_slice(&0x1000u64.to_le_bytes());
        e[0x1208..0x1210].copy_from_slice(&(R_X86_64_RELATIVE as u64).to_le_bytes());
        e[0x1210..0x1218].copy_from_slice(&0x10u64.to_le_bytes());
        e[0x10] = 0xC3;
        e
    }

    #[test]
    fn an_image_packs_and_relocates() {
        let packed = pack(&tiny_elf()).unwrap();
        let h = Header::parse(&packed).unwrap();
        assert_eq!(h.entry, 0x10);
        assert_eq!(h.file_len, 0x2000);
        assert_eq!(h.mem_len, 0x4000);
        assert_eq!(h.code_len, 0x1000);
        assert_eq!(h.relocs, 1);
        let at = h.relocs_at();
        let r = u32::from_le_bytes(packed[at..at + 4].try_into().unwrap());
        assert_eq!(r, 0x1000);

        let mut image = packed[HEADER_LEN..HEADER_LEN + h.file_len as usize].to_vec();
        assert_eq!(image[0x10], 0xC3);
        relocate(&mut image, &[r], 0xBFA0_0000);
        assert_eq!(
            u64::from_le_bytes(image[0x1000..0x1008].try_into().unwrap()),
            0xBFA0_0010
        );
    }

    #[test]
    fn a_foreign_relocation_is_refused() {
        let mut e = tiny_elf();
        e[0x1208..0x1210].copy_from_slice(&6u64.to_le_bytes()); // GLOB_DAT
        assert_eq!(pack(&e), Err(PackError::Relocation(6)));
    }

    #[test]
    fn something_else_is_not_an_image() {
        assert_eq!(pack(b"MZ not this"), Err(PackError::NotElf));
        assert_eq!(Header::parse(&[0u8; 64]), None);
    }
}
