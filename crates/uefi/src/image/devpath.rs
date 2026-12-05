//! Device paths: how UEFI names a device, a partition on it, a file on that.

use crate::efi::DevicePath;
use alloc::vec::Vec;

pub const HARDWARE: u8 = 1;
pub const ACPI: u8 = 2;
pub const MESSAGING: u8 = 3;
pub const MEDIA: u8 = 4;
pub const END: u8 = 0x7F;

pub const HW_PCI: u8 = 1;
pub const ACPI_DP: u8 = 1;
pub const MSG_SATA: u8 = 0x12;
pub const MSG_NVME: u8 = 0x17;
pub const MEDIA_HARD_DRIVE: u8 = 1;
pub const MEDIA_CDROM: u8 = 2;
pub const MEDIA_FILE_PATH: u8 = 4;
pub const END_ENTIRE: u8 = 0xFF;

/// A PNP identifier as ACPI device path nodes carry it: "PNP0A03" is
/// 0x0A0341D0.
pub const fn eisa(id: u16) -> u32 {
    (id as u32) << 16 | 0x41D0
}

/// A device path being built, end node not yet added.
#[derive(Clone, Default)]
pub struct Builder(pub Vec<u8>);

impl Builder {
    pub fn new() -> Self {
        Builder(Vec::new())
    }

    pub fn from_path(p: *const DevicePath) -> Self {
        let mut b = Builder::new();
        // SAFETY: the caller hands a valid, terminated device path.
        unsafe { b.0.extend_from_slice(bytes(p, false)) };
        b
    }

    pub fn node(mut self, kind: u8, sub: u8, data: &[u8]) -> Self {
        let len = (4 + data.len()) as u16;
        self.0.push(kind);
        self.0.push(sub);
        self.0.extend_from_slice(&len.to_le_bytes());
        self.0.extend_from_slice(data);
        self
    }

    pub fn pci_root(self) -> Self {
        let mut d = [0u8; 8];
        d[..4].copy_from_slice(&eisa(0x0A03).to_le_bytes());
        self.node(ACPI, ACPI_DP, &d)
    }

    pub fn pci(self, dev: u8, fun: u8) -> Self {
        self.node(HARDWARE, HW_PCI, &[fun, dev])
    }

    pub fn sata(self, port: u16) -> Self {
        let mut d = [0u8; 6];
        d[..2].copy_from_slice(&port.to_le_bytes());
        d[2..4].copy_from_slice(&0xFFFFu16.to_le_bytes());
        self.node(MESSAGING, MSG_SATA, &d)
    }

    /// A namespace of an NVMe drive: its number, and the identifier the
    /// drive gives it.
    pub fn nvme(self, namespace: u32, eui64: [u8; 8]) -> Self {
        let mut d = [0u8; 12];
        d[..4].copy_from_slice(&namespace.to_le_bytes());
        d[4..].copy_from_slice(&eui64);
        self.node(MESSAGING, MSG_NVME, &d)
    }

    pub fn hard_drive(self, number: u32, start: u64, size: u64, sig: [u8; 16], mbr_type: u8, sig_type: u8) -> Self {
        let mut d = [0u8; 38];
        d[..4].copy_from_slice(&number.to_le_bytes());
        d[4..12].copy_from_slice(&start.to_le_bytes());
        d[12..20].copy_from_slice(&size.to_le_bytes());
        d[20..36].copy_from_slice(&sig);
        d[36] = mbr_type;
        d[37] = sig_type;
        self.node(MEDIA, MEDIA_HARD_DRIVE, &d)
    }

    pub fn cdrom(self, entry: u32, start: u64, size: u64) -> Self {
        let mut d = [0u8; 20];
        d[..4].copy_from_slice(&entry.to_le_bytes());
        d[4..12].copy_from_slice(&start.to_le_bytes());
        d[12..20].copy_from_slice(&size.to_le_bytes());
        self.node(MEDIA, MEDIA_CDROM, &d)
    }

    pub fn file(self, path: &[u16]) -> Self {
        let mut d = Vec::with_capacity(path.len() * 2 + 2);
        for c in path.iter().copied().chain(core::iter::once(0)) {
            d.extend_from_slice(&c.to_le_bytes());
        }
        self.node(MEDIA, MEDIA_FILE_PATH, &d)
    }

    /// The finished path, terminated, in memory that lives for ever.
    pub fn finish(mut self) -> *mut DevicePath {
        self.0.extend_from_slice(&[END, END_ENTIRE, 4, 0]);
        let leaked: &'static mut [u8] = alloc::boxed::Box::leak(self.0.into_boxed_slice());
        leaked.as_mut_ptr().cast()
    }
}

pub fn node_len(p: *const DevicePath) -> usize {
    // SAFETY: a node header is four bytes.
    let (lo, hi) = unsafe { ((*p).len[0], (*p).len[1]) };
    u16::from_le_bytes([lo, hi]) as usize
}

pub fn is_end(p: *const DevicePath) -> bool {
    // SAFETY: as above.
    unsafe { (*p).kind == END && (*p).sub == END_ENTIRE }
}

/// The bytes of a path, with or without its end node.
///
/// # Safety
/// `p` is a valid, terminated device path.
pub unsafe fn bytes<'a>(p: *const DevicePath, with_end: bool) -> &'a [u8] {
    let mut at = p as *const u8;
    let start = at;
    let mut nodes = 0;
    loop {
        let n = at as *const DevicePath;
        let len = node_len(n);
        if is_end(n) || len < 4 || nodes > 512 {
            if with_end && is_end(n) {
                at = at.add(4);
            }
            break;
        }
        at = at.add(len);
        nodes += 1;
    }
    core::slice::from_raw_parts(start, at as usize - start as usize)
}

/// Whether `prefix` is the whole of the start of `path`, node for node; if
/// so, how many bytes of `path` it covers.
///
/// # Safety
/// Both are valid, terminated device paths.
pub unsafe fn prefix_len(prefix: *const DevicePath, path: *const DevicePath) -> Option<usize> {
    let a = bytes(prefix, false);
    let b = bytes(path, false);
    // Instance ends inside the prefix would count as part of it; the
    // devices here never have them.
    (b.len() >= a.len() && &b[..a.len()] == a).then_some(a.len())
}

/// The file path nodes from here to the end, as one path with backslashes
/// between the nodes, as a loader that writes `\EFI` and `\BOOT\X.EFI` as
/// two nodes means it.
///
/// # Safety
/// `p` is a valid, terminated device path.
pub unsafe fn file_path(p: *const DevicePath) -> Option<Vec<u16>> {
    let mut out: Vec<u16> = Vec::new();
    let mut at = p;
    let mut any = false;
    while !is_end(at) {
        if (*at).kind != MEDIA || (*at).sub != MEDIA_FILE_PATH {
            return None;
        }
        let len = node_len(at);
        let chars = (len - 4) / 2;
        let s = (at as *const u8).add(4);
        let mut part: Vec<u16> = (0..chars)
            .map(|i| u16::from_le_bytes([*s.add(i * 2), *s.add(i * 2 + 1)]))
            .take_while(|&c| c != 0)
            .collect();
        if !out.is_empty() && out.last() != Some(&(b'\\' as u16)) && part.first() != Some(&(b'\\' as u16)) {
            out.push(b'\\' as u16);
        }
        out.append(&mut part);
        any = true;
        at = (at as *const u8).add(len) as *const DevicePath;
    }
    any.then_some(out)
}

/// A copy of a path, terminated, in memory that lives for ever.
///
/// # Safety
/// `p` is a valid, terminated device path.
pub unsafe fn duplicate(p: *const DevicePath) -> *mut DevicePath {
    Builder::from_path(p).finish()
}
