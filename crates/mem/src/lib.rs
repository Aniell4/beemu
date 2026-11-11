//! Guest physical address space: flat RAM plus memory-mapped I/O dispatch.
//!
//! This crate owns the guest's physical address space. RAM is a flat byte
//! vector; devices register themselves at physical address ranges and receive
//! reads/writes via the [`Mmio`] trait. The CPU talks to memory through the
//! [`Bus`] trait (implemented by [`PhysBus`]), which keeps the CPU crate
//! decoupled from the concrete bus so future backends and the differential
//! test harness can substitute a mock bus.
//!
//! The [`pio`] module provides the separate 16-bit port I/O address space.

/// Read a `BEEMU_*` debug switch from the environment once and cache it.
///
/// The switches guard tracing that sits in the page-fault, interrupt and
/// string-operation paths. Calling `std::env::var` at each of those allocates
/// a `String` and walks the environment every time, which is real time spent
/// on a switch that cannot change while the machine runs.
#[macro_export]
macro_rules! debug_flag {
    ($name:literal) => {{
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| std::env::var($name).is_ok())
    }};
}

pub mod pio;

pub use pio::{NopPioBus, Pio, PioBus, PioBusImpl};

use std::cell::RefCell;
use std::rc::Rc;

/// Low-level memory-mapped target. Devices implement this and register
/// themselves at a guest physical address range with [`PhysBus::register_mmio`].
///
/// `len` is the access size in bytes (1, 2, 4, or 8). `offset` is relative to
/// the region base. Values are little-endian.
pub trait Mmio {
    fn mmio_read(&self, offset: u64, len: u8) -> u64;
    fn mmio_write(&mut self, offset: u64, len: u8, val: u64);
}

/// The memory bus as the CPU sees it. Implemented by [`PhysBus`]; a mock
/// implementation is used by the differential test harness.
pub trait Bus {
    fn read8(&self, addr: u64) -> u8;
    fn read16(&self, addr: u64) -> u16;
    fn read32(&self, addr: u64) -> u32;
    fn write8(&mut self, addr: u64, v: u8);
    fn write16(&mut self, addr: u64, v: u16);
    fn write32(&mut self, addr: u64, v: u32);
    fn read_bytes(&self, addr: u64, dst: &mut [u8]);
    fn write_bytes(&mut self, addr: u64, src: &[u8]);

    /// Move the device window that starts at `from` so that it starts at
    /// `to`, keeping its length and its device.
    ///
    /// A PCI device's window is wherever software last told it to be, and an
    /// operating system is entitled to tell it: Windows rebalances a bus and
    /// moves cards whose firmware addresses it does not like. A bus with no
    /// windows to move — a test's mock — has nothing to do.
    fn move_mmio(&mut self, _from: u64, _to: u64) {}

    /// The host address of guest physical zero, and the half-open range of
    /// guest physical addresses that may be reached through it directly.
    ///
    /// Compiled code loads and stores inside that range with a plain host
    /// access and no dispatch. Outside it — device registers, the aliased low
    /// megabyte, anything past the end of RAM — there is no such address, and
    /// the default answer says so.
    ///
    /// # Safety
    /// The pointer is only valid while the bus is alive and unmoved, and only
    /// for offsets inside the returned range.
    fn ram_window(&self) -> Option<(*mut u8, u64, u64)> {
        None
    }

    /// How many bytes from `addr`, at most `max`, are plain memory: readable
    /// ahead of time with no device side effects and no aliasing of MMIO.
    ///
    /// The CPU asks before filling its instruction prefetch window. Reading
    /// ahead into a device would turn a fetch into a string of register reads
    /// the guest never asked for, so anything but plain RAM answers zero and
    /// the fetch falls back to one dispatched byte at a time.
    fn prefetch_span(&self, addr: u64, max: u64) -> u64 {
        let _ = (addr, max);
        0
    }
}

struct MmioRegion {
    base: u64,
    len: u64,
    dev: Rc<RefCell<dyn Mmio>>,
}

/// Start of the region above the legacy 1 MiB hole. Below this, low MMIO
/// (VGA text at 0xB8000, option-ROM shadow) may alias RAM, so accesses must go
/// through the MMIO dispatch. At or above it (up to `fast_ram_end`) is pure RAM.
const LOW_MMIO_TOP: u64 = 0x10_0000;

/// Where RAM resumes when there is more of it than fits below the 32-bit
/// device windows.
const HIGH_RAM_BASE: u64 = 0x1_0000_0000;

/// Guest physical address space.
/// Where a bus keeps its RAM.
///
/// Normally its own allocation. Under hardware virtualisation the guest
/// writes RAM directly, with no dispatch through us at all, so the bytes have
/// to live in the mapping handed to the kernel — and firmware, device DMA and
/// debug reads all have to see that same memory. Indexing is identical either
/// way, so nothing else in this file knows the difference.
enum RamBacking {
    Owned(Vec<u8>),
    /// A mapping owned elsewhere, which must outlive this bus.
    External { ptr: *mut u8, len: usize },
}

pub struct Ram(RamBacking);

impl std::ops::Deref for Ram {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match &self.0 {
            RamBacking::Owned(v) => v,
            // SAFETY: the constructor's contract — the mapping is live and at
            // least `len` bytes for as long as this bus exists.
            RamBacking::External { ptr, len } => unsafe {
                std::slice::from_raw_parts(*ptr, *len)
            },
        }
    }
}

impl std::ops::DerefMut for Ram {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        match &mut self.0 {
            RamBacking::Owned(v) => v,
            // SAFETY: as above.
            RamBacking::External { ptr, len } => unsafe {
                std::slice::from_raw_parts_mut(*ptr, *len)
            },
        }
    }
}

pub struct PhysBus {
    ram: Ram,
    mmio: Vec<MmioRegion>,
    /// Upper bound (exclusive) of the contiguous pure-RAM window that starts at
    /// `LOW_MMIO_TOP`. Accesses in `[LOW_MMIO_TOP, fast_ram_end)` skip the MMIO
    /// scan entirely — the hot path for kernel/decompressor code and data.
    fast_ram_end: u64,
    /// How much of the RAM sits below 4 GiB, when not all of it does. The
    /// rest resumes at `HIGH_RAM_BASE`; see [`PhysBus::split_at`].
    split: Option<u64>,
    /// Optional debug watchpoint: logs writes into `[addr, addr+8)`.
    watch: Option<u64>,
    /// Set when the watchpoint fires; the CPU loop reads it to report the RIP of
    /// the responsible instruction (the bus itself cannot see the CPU).
    watch_hit: std::cell::Cell<bool>,
}

impl PhysBus {
    /// Create a bus whose RAM is a mapping owned by the caller.
    ///
    /// # Safety
    /// `ptr` must be readable and writable for `len` bytes and must outlive
    /// the bus. Under KVM the guest writes it concurrently on another thread;
    /// reads here are then only meaningful while the vCPU is stopped.
    pub unsafe fn with_external_ram(ptr: *mut u8, len: usize) -> Self {
        let mut me = Self::new(0);
        me.ram = Ram(RamBacking::External { ptr, len });
        me.fast_ram_end = len as u64;
        me
    }

    /// A window onto guest RAM, for a consumer that reads it directly rather
    /// than through a device — the display reading video memory, which is
    /// memory and not a device register. Returns an empty slice if the window
    /// is not entirely inside RAM.
    pub fn ram_view(&self, addr: u64, len: usize) -> &[u8] {
        match self.ram_offset(addr, len as u64) {
            Some(a) => &self.ram[a..a + len],
            None => &[],
        }
    }

    /// Say that only the first `low_len` bytes of RAM sit below 4 GiB, and
    /// the rest resumes at 4 GiB — the layout of any machine with more memory
    /// than fits under its 32-bit device windows, and the one the firmware's
    /// memory map describes to the guest.
    ///
    /// Without this a physical address is taken as an offset into the
    /// backing, which is wrong twice over once memory is split: an address
    /// above 4 GiB reads as absent, and an address in the device hole reads
    /// RAM that belongs somewhere else. What that looked like from outside
    /// was Windows' USB driver placing its event ring above 4 GiB, the
    /// controller reading the ring's segment table back as all ones, and then
    /// posting an event to address `0xFFFF_FFFF_FFFF_FFF0`.
    pub fn split_at(&mut self, low_len: u64) {
        self.split = ((self.ram.len() as u64) > low_len).then_some(low_len);
        self.recompute_fast_ram();
    }

    /// Where in the backing `[addr, addr + len)` is, if all of it is RAM.
    ///
    /// Written so that nothing can wrap: these addresses come from the guest,
    /// and a device handed `0xFFFF_FFFF_FFFF_FFFC` must find that it is not
    /// memory rather than find that `addr + 4` is zero and therefore in range.
    #[inline]
    fn ram_offset(&self, addr: u64, len: u64) -> Option<usize> {
        let total = self.ram.len() as u64;
        let (off, limit) = match self.split {
            Some(low) if addr >= HIGH_RAM_BASE => ((addr - HIGH_RAM_BASE).checked_add(low)?, total),
            Some(low) => (addr, low),
            None => (addr, total),
        };
        (off < limit && len <= limit - off).then_some(off as usize)
    }

    /// Create a bus with `ram_size` bytes of flat RAM (zero-initialized).
    pub fn new(ram_size: usize) -> Self {
        let watch = std::env::var("BEEMU_WATCH")
            .ok()
            .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
        Self {
            ram: Ram(RamBacking::Owned(vec![0; ram_size])),
            mmio: Vec::new(),
            fast_ram_end: ram_size as u64,
            split: None,
            watch,
            watch_hit: std::cell::Cell::new(false),
        }
    }

    /// Consume the "watchpoint fired since last check" flag.
    pub fn take_watch_hit(&self) -> bool {
        self.watch_hit.replace(false)
    }

    /// True if `[addr, addr+len)` lies wholly in the pure-RAM fast window.
    #[inline(always)]
    fn is_fast_ram(&self, addr: u64, len: u64) -> bool {
        // Compared without adding to `addr`: an address near the top of the
        // space plus a length wraps to a small number, passes, and then
        // panics on the index — taking the machine down on a guest's say-so.
        addr >= LOW_MMIO_TOP && addr < self.fast_ram_end && len <= self.fast_ram_end - addr
    }

    /// Recompute the pure-RAM window after MMIO registration. Any device that
    /// overlaps `[LOW_MMIO_TOP, ram_end)` caps the window at its base.
    fn recompute_fast_ram(&mut self) {
        // The window is one span indexed by address, so it cannot reach past
        // the point where address and offset part company.
        let mut end = (self.ram.len() as u64).min(self.split.unwrap_or(u64::MAX));
        for r in &self.mmio {
            if r.base < end && r.base + r.len > LOW_MMIO_TOP {
                end = end.min(r.base.max(LOW_MMIO_TOP));
            }
        }
        self.fast_ram_end = end;
    }

    #[inline]
    fn note_write(&self, addr: u64, len: u64, v: u64) {
        if let Some(w) = self.watch {
            if addr < w + 8 && addr + len > w {
                eprintln!("WATCH: write {len}B @ {addr:#x} = {v:#x}");
                self.watch_hit.set(true);
            }
        }
    }

    pub fn ram_size(&self) -> usize {
        self.ram.len()
    }

    /// Borrow the whole RAM image (for snapshotting).
    pub fn ram(&self) -> &[u8] {
        &self.ram
    }

    /// Overwrite RAM from a snapshot image (truncated/zero-padded to fit).
    pub fn restore_ram(&mut self, data: &[u8]) {
        let n = data.len().min(self.ram.len());
        self.ram[..n].copy_from_slice(&data[..n]);
    }

    /// Register an MMIO device at `[base, base+len)`. Overlapping regions are
    /// resolved first-match (registration order).
    pub fn register_mmio(&mut self, base: u64, len: u64, dev: Rc<RefCell<dyn Mmio>>) {
        assert!(len > 0, "MMIO region must be non-empty");
        self.mmio.push(MmioRegion { base, len, dev });
        self.recompute_fast_ram();
    }

    fn find_mmio(&self, addr: u64) -> Option<&MmioRegion> {
        self.mmio.iter().find(|r| addr >= r.base && addr < r.base + r.len)
    }

    /// Direct RAM load bypassing MMIO dispatch (for firmware/MBR loading).
    pub fn load_ram(&mut self, addr: u64, data: &[u8]) {
        let a = addr as usize;
        let end = (a + data.len()).min(self.ram.len());
        if a < end {
            self.ram[a..end].copy_from_slice(&data[..end - a]);
        }
    }
}

impl Bus for PhysBus {
    fn read8(&self, addr: u64) -> u8 {
        if self.is_fast_ram(addr, 1) {
            return self.ram[addr as usize];
        }
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow().mmio_read(addr - r.base, 1) as u8
        } else {
            match self.ram_offset(addr, 1) {
                Some(a) => self.ram[a],
                None => 0xFF,
            }
        }
    }

    fn read16(&self, addr: u64) -> u16 {
        if self.is_fast_ram(addr, 2) {
            let a = addr as usize;
            return u16::from_le_bytes([self.ram[a], self.ram[a + 1]]);
        }
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow().mmio_read(addr - r.base, 2) as u16
        } else {
            match self.ram_offset(addr, 2) {
                Some(a) => u16::from_le_bytes([self.ram[a], self.ram[a + 1]]),
                None => 0xFFFF,
            }
        }
    }

    fn read32(&self, addr: u64) -> u32 {
        if self.is_fast_ram(addr, 4) {
            let a = addr as usize;
            return u32::from_le_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]]);
        }
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow().mmio_read(addr - r.base, 4) as u32
        } else {
            match self.ram_offset(addr, 4) {
                Some(a) => u32::from_le_bytes([self.ram[a], self.ram[a + 1], self.ram[a + 2], self.ram[a + 3]]),
                None => 0xFFFFFFFF,
            }
        }
    }

    fn write8(&mut self, addr: u64, v: u8) {
        if self.watch.is_none() && self.is_fast_ram(addr, 1) {
            self.ram[addr as usize] = v;
            return;
        }
        self.note_write(addr, 1, v as u64);
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow_mut().mmio_write(addr - r.base, 1, v as u64);
        } else {
            if let Some(a) = self.ram_offset(addr, 1) {
                self.ram[a] = v;
            }
        }
    }

    fn write16(&mut self, addr: u64, v: u16) {
        if self.watch.is_none() && self.is_fast_ram(addr, 2) {
            let a = addr as usize;
            self.ram[a..a + 2].copy_from_slice(&v.to_le_bytes());
            return;
        }
        self.note_write(addr, 2, v as u64);
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow_mut().mmio_write(addr - r.base, 2, v as u64);
        } else {
            if let Some(a) = self.ram_offset(addr, 2) {
                self.ram[a..a + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn write32(&mut self, addr: u64, v: u32) {
        if self.watch.is_none() && self.is_fast_ram(addr, 4) {
            let a = addr as usize;
            self.ram[a..a + 4].copy_from_slice(&v.to_le_bytes());
            return;
        }
        self.note_write(addr, 4, v as u64);
        if let Some(r) = self.find_mmio(addr) {
            r.dev.borrow_mut().mmio_write(addr - r.base, 4, v as u64);
        } else {
            if let Some(a) = self.ram_offset(addr, 4) {
                self.ram[a..a + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    fn read_bytes(&self, addr: u64, dst: &mut [u8]) {
        // A run wholly inside RAM is one copy. The CPU refills its instruction
        // prefetch through here on every instruction, so doing it a dispatched
        // byte at a time costs more than the page walks the prefetch saves.
        if self.is_fast_ram(addr, dst.len() as u64) {
            let start = addr as usize;
            dst.copy_from_slice(&self.ram[start..start + dst.len()]);
            return;
        }
        // Memory above 4 GiB has no devices in it, so a run there is one copy
        // too. This is where a 64-bit guest puts its disk buffers, and a
        // sector moved a dispatched byte at a time is 512 dispatches.
        if addr >= HIGH_RAM_BASE {
            if let Some(start) = self.ram_offset(addr, dst.len() as u64) {
                dst.copy_from_slice(&self.ram[start..start + dst.len()]);
                return;
            }
        }
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.read8(addr + i as u64);
        }
    }

    fn write_bytes(&mut self, addr: u64, src: &[u8]) {
        if self.is_fast_ram(addr, src.len() as u64) {
            let start = addr as usize;
            self.ram[start..start + src.len()].copy_from_slice(src);
            return;
        }
        if addr >= HIGH_RAM_BASE {
            if let Some(start) = self.ram_offset(addr, src.len() as u64) {
                self.ram[start..start + src.len()].copy_from_slice(src);
                return;
            }
        }
        for (i, b) in src.iter().enumerate() {
            self.write8(addr + i as u64, *b);
        }
    }

    fn move_mmio(&mut self, from: u64, to: u64) {
        if let Some(r) = self.mmio.iter_mut().find(|r| r.base == from) {
            r.base = to;
            // The pure-RAM window is bounded by the lowest device above the
            // first megabyte, which may just have changed.
            self.recompute_fast_ram();
        }
    }

    fn ram_window(&self) -> Option<(*mut u8, u64, u64)> {
        // Only the region above the legacy hole: below it, RAM and devices
        // interleave and an access has to go through the MMIO dispatch.
        if self.fast_ram_end <= LOW_MMIO_TOP {
            return None;
        }
        Some((
            self.ram.as_ptr() as *mut u8,
            LOW_MMIO_TOP,
            self.fast_ram_end,
        ))
    }

    fn prefetch_span(&self, addr: u64, max: u64) -> u64 {
        // Above the legacy hole the fast-RAM window is the whole answer.
        if addr >= LOW_MMIO_TOP {
            return if addr < self.fast_ram_end {
                max.min(self.fast_ram_end - addr)
            } else {
                0
            };
        }
        // Below it, RAM and devices interleave — the VGA aperture, the
        // option-ROM shadow. Real-mode boot code runs down here, so rather
        // than give up on the whole megabyte, read up to whichever device
        // region comes first. This is asked once per window fill, not once
        // per access, so the scan is off the hot path.
        let ram_left = (self.ram.len() as u64).saturating_sub(addr);
        let mut span = max.min(LOW_MMIO_TOP - addr).min(ram_left);
        for r in &self.mmio {
            if r.base + r.len <= addr {
                continue;
            }
            if r.base <= addr {
                return 0; // the fetch itself starts inside a device
            }
            span = span.min(r.base - addr);
        }
        span
    }
}

#[cfg(test)]
mod prefetch_tests {
    use super::*;

    struct DeadDev;
    impl Mmio for DeadDev {
        fn mmio_read(&self, _offset: u64, _len: u8) -> u64 {
            0
        }
        fn mmio_write(&mut self, _offset: u64, _len: u8, _val: u64) {}
    }

    fn bus_with_vga() -> PhysBus {
        let mut bus = PhysBus::new(16 << 20);
        // A stand-in for the VGA aperture, in the middle of the low megabyte.
        bus.register_mmio(0xA_0000, 0x2_0000, Rc::new(RefCell::new(DeadDev)));
        bus
    }

    /// Reading ahead must stop at the first device, not run into it: a
    /// prefetch that crossed into the VGA aperture would issue reads the
    /// guest never asked for.
    #[test]
    fn prefetch_stops_at_a_device_boundary() {
        let bus = bus_with_vga();
        assert_eq!(bus.prefetch_span(0x9_FF80, 128), 0x80);
        assert_eq!(bus.prefetch_span(0x9_FFF0, 128), 0x10);
    }

    /// Inside a device there is nothing safe to read ahead at all.
    #[test]
    fn prefetch_inside_a_device_is_refused() {
        let bus = bus_with_vga();
        assert_eq!(bus.prefetch_span(0xA_8000, 128), 0);
    }

    /// Plain low RAM well clear of any device prefetches in full — real-mode
    /// boot code lives here and would otherwise fetch a byte at a time.
    #[test]
    fn prefetch_in_plain_low_ram_is_the_full_window() {
        let bus = bus_with_vga();
        assert_eq!(bus.prefetch_span(0x7C00, 128), 128);
    }

    /// Above the legacy hole the fast-RAM window answers, and past the end of
    /// RAM there is nothing to prefetch.
    #[test]
    fn prefetch_above_the_legacy_hole_and_past_ram() {
        let bus = bus_with_vga();
        assert_eq!(bus.prefetch_span(0x10_0000, 128), 128);
        assert_eq!(bus.prefetch_span(64 << 20, 128), 0);
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    /// A small machine laid out like a large one: 4 MiB below the line, 4 MiB
    /// resuming at 4 GiB.
    fn split_bus() -> PhysBus {
        let mut bus = PhysBus::new(8 << 20);
        bus.split_at(4 << 20);
        bus
    }

    /// Memory above 4 GiB is the back half of the backing, and the same bytes
    /// whichever accessor reaches them.
    #[test]
    fn memory_above_four_gigabytes_is_reachable() {
        let mut bus = split_bus();
        bus.write32(HIGH_RAM_BASE + 0x1000, 0xDEAD_BEEF);
        assert_eq!(bus.read32(HIGH_RAM_BASE + 0x1000), 0xDEAD_BEEF);
        assert_eq!(bus.ram()[(4 << 20) + 0x1000..][..4], 0xDEAD_BEEFu32.to_le_bytes());

        bus.write_bytes(HIGH_RAM_BASE + 0x2000, b"sector");
        let mut back = [0u8; 6];
        bus.read_bytes(HIGH_RAM_BASE + 0x2000, &mut back);
        assert_eq!(&back, b"sector");
        assert_eq!(bus.ram_view(HIGH_RAM_BASE + 0x2000, 6), b"sector");
    }

    /// The hole between the two halves is not memory: it must not read the
    /// bytes that belong above 4 GiB, which is what an address used as an
    /// offset finds there.
    #[test]
    fn the_hole_is_not_the_memory_above_it() {
        let mut bus = split_bus();
        bus.write32(HIGH_RAM_BASE, 0x1234_5678);
        assert_eq!(bus.read32(4 << 20), 0xFFFF_FFFF);
        bus.write32(4 << 20, 0);
        assert_eq!(bus.read32(HIGH_RAM_BASE), 0x1234_5678);
        assert!(bus.ram_view(4 << 20, 4).is_empty());
        // And the end of the upper half is an end.
        assert_eq!(bus.read32(HIGH_RAM_BASE + (4 << 20)), 0xFFFF_FFFF);
    }

    /// An address at the very top of the space is not memory, and finding
    /// that out must not wrap or panic: a guest can hand a device any pointer
    /// it likes.
    #[test]
    fn the_top_of_the_address_space_does_not_wrap() {
        for mut bus in [split_bus(), PhysBus::new(8 << 20)] {
            bus.write32(u64::MAX - 3, 1);
            bus.write16(u64::MAX - 1, 1);
            bus.write8(u64::MAX, 1);
            assert_eq!(bus.read32(u64::MAX - 3), 0xFFFF_FFFF);
            assert_eq!(bus.read16(u64::MAX - 1), 0xFFFF);
            assert_eq!(bus.read8(u64::MAX), 0xFF);
        }
    }
}
