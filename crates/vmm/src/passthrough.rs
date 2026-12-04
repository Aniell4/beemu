//! A real PCI device in the machine: the host's graphics card, through VFIO.
//!
//! Not an emulated GPU. The guest gets the card itself — its registers, its
//! memory, its ROM, its interrupts — and the card's own driver. That is the
//! only way to give a guest a GPU that is real in every respect: no model of
//! a modern GPU exists that its vendor's driver would accept, and the work a
//! GPU does could only run here on the processor, which is what the guest's
//! software renderer already does.
//!
//! # What is done here and what the kernel does
//!
//! VFIO already virtualizes the card's configuration space: BAR sizing, the
//! interrupt line, the MSI capability's registers. So configuration accesses
//! pass through to it, and what is left here is:
//!
//! * **Placing the BARs** where this machine's bridge windows say they are,
//!   and mapping the card's memory straight into the guest, so its registers
//!   and video memory cost no exit to reach.
//! * **The one page that cannot be mapped.** NVIDIA cards mirror their
//!   configuration space at BAR0 + 0x88000, and the driver writes through the
//!   mirror — its MSI setup among other things. Mapped straight through, those
//!   writes reach the real configuration space and bypass VFIO's, and the
//!   interrupts they set up go nowhere. That page traps, and is answered from
//!   the virtualized space.
//! * **Interrupts.** The card's line interrupt arrives on an eventfd that KVM
//!   turns into the guest's line, held until the guest acknowledges it. When
//!   the driver switches to MSI, the address and data it wrote become a KVM
//!   route. Neither touches this process once set up.
//! * **The ROM**, read through, which the driver posts the card from.
//!
//! Setting up routes and memory slots needs the virtual machine, which only
//! the run loop holds. So the device records what it needs and the loop
//! applies it — as the network card's doorbell records and the loop sends.

use beemu_kvm::vfio::{self, Device, REGION_BAR0, REGION_CONFIG, REGION_ROM};
use beemu_mem::{Mmio, Pio};
use beemu_devices::pci::PciDevice;
use std::os::fd::{AsRawFd, OwnedFd};

/// Where the card's memory goes: from the bottom of the PCI hole, which
/// nothing else of this machine uses. Its I/O registers start at `IO_BASE`.
pub const MEMORY_BASE: u64 = 0xC000_0000;
pub const IO_BASE: u16 = 0xB000;
/// The GSI a message-signalled interrupt is routed to: past the IOAPIC's
/// twenty-four pins.
const MSI_GSI: u32 = 24;
/// The NVIDIA configuration-space mirror in BAR0.
const NVIDIA: u16 = 0x10DE;
const NV_MIRROR: u64 = 0x88000;
const NV_MIRROR_LEN: u64 = 0x1000;
/// The first of an NVIDIA card's thirty-two GPIO line registers in BAR0,
/// four bytes a line.
const NV_GPIO: u64 = 0xD610;
/// The first of its registers for working a port's data-channel wires by
/// hand, 0x20 apart: bit 0 drives the clock and bit 1 the data line, bits
/// 4 and 5 read their levels back.
const NV_I2C_PAD: u64 = 0xD014;

/// A bridge window: first and last byte.
pub type Window = (u32, u32);

/// One of the card's BARs, as placed in this machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bar {
    pub index: u32,
    pub size: u64,
    pub io: bool,
    pub wide: bool,
    pub prefetchable: bool,
    /// Where the guest sees it.
    pub at: u64,
}

/// Lay out BARs as a board's firmware would: memory BARs largest first, each
/// aligned to its size, prefetchable ones together below the others so each
/// kind forms one window for the bridge; I/O BARs from `io_base`.
pub fn place(bars: &[(u32, u64, bool, bool, bool)], mem_base: u64, io_base: u16) -> Vec<Bar> {
    let mut out = Vec::new();
    let mut mem = mem_base;
    for want_pref in [true, false] {
        let mut these: Vec<_> = bars
            .iter()
            .filter(|b| !b.2 && b.4 == want_pref)
            .copied()
            .collect();
        these.sort_by(|a, b| b.1.cmp(&a.1));
        for (index, size, io, wide, prefetchable) in these {
            mem = mem.div_ceil(size) * size;
            out.push(Bar { index, size, io, wide, prefetchable, at: mem });
            mem += size;
        }
    }
    let mut io = u64::from(io_base);
    for &(index, size, is_io, wide, prefetchable) in bars.iter().filter(|b| b.2) {
        io = io.div_ceil(size) * size;
        out.push(Bar { index, size, io: is_io, wide, prefetchable, at: io });
        io += size;
    }
    out.sort_by_key(|b| b.index);
    out
}

/// What the run loop has to do for the device.
#[derive(Debug, PartialEq)]
pub enum Need {
    /// Map BAR memory into the guest: host pointer, guest address, length.
    Map(*mut u8, u64, u64),
    /// Route the card's MSI: address and data, or none to stop.
    Msi(Option<(u64, u32)>),
}

pub struct Passthrough {
    dev: Device,
    bdf: u32,
    vendor: u16,
    pub bars: Vec<Bar>,
    rom: Option<(u64, u64)>,
    msi_cap: Option<u8>,
    msi_on: bool,
    needs: Vec<Need>,
    /// Where each memory BAR is mapped in this process, whole, once the
    /// card has been started: index, address, length.
    host_bars: Vec<(u32, *mut u8, u64)>,
    /// Memory of ours the card can reach by DMA: see `arena`.
    arena: Option<(*mut u8, usize)>,
    /// The card's picture being copied off it ([`crate::nvscan`]), once
    /// that has been started: what a few trapped registers are told of.
    scan: Option<(std::sync::Arc<crate::nvscan::Card>, std::sync::Arc<crate::nvscan::Share>)>,
    /// Trapped pages that are not being watched: nothing is logged or
    /// counted for them. The pointer's register is written at the rate a
    /// mouse reports.
    quiet: Vec<u64>,
    /// The line's eventfds, kept open as long as the device: trigger, and
    /// the one KVM signals when the guest acknowledges.
    pub intx: Option<(OwnedFd, OwnedFd)>,
    msi_fd: Option<OwnedFd>,
    pub line: u8,
    /// Pages of BAR0 trapped so that what the driver does to them can be
    /// seen: `BEEMU_NVWATCH`, a list of page offsets in hexadecimal. Each
    /// access still reaches the card; each distinct one is logged once.
    ///
    /// A card's registers are mapped straight into the guest, which is the
    /// point of passing it through and also means nothing here ever sees
    /// the driver use them. Working out how a closed driver decides that a
    /// monitor is plugged in starts with watching it look.
    watched: Vec<u64>,
    /// GPIO lines whose sensed level is turned over: `BEEMU_NVHPD`.
    flipped: Vec<u8>,
    /// A monitor that is not there, on one of the card's ports: the offset
    /// in BAR0 of the register through which the driver works that port's
    /// two data-channel wires, what it last wrote there, and the monitor's
    /// end of the wires. `BEEMU_NVEDID` names the file with its EDID.
    ///
    /// An experiment, for a card whose ports are dead. The driver is told
    /// a monitor is plugged in and is given its EDID; whether it then
    /// brings a display up on that port is what is being found out.
    monitor: Option<std::cell::RefCell<(u64, u32, crate::ddc::Ddc)>>,
    watch_seen: std::cell::RefCell<std::collections::HashSet<(u64, bool, u64, u8)>>,
    /// Accesses to trapped pages since the last summary, by register.
    tallied: std::cell::RefCell<(std::time::Instant, std::collections::HashMap<u64, u32>)>,
}

impl Passthrough {
    /// Take `name` from VFIO and place it at `bdf`, with guest memory
    /// `memory` mapped for it and its interrupt line on `line`.
    pub fn open(name: &str, bdf: u32, memory: &[(u64, u64, *mut u8)], line: u8) -> std::io::Result<Self> {
        let dev = Device::open(name, memory)?;
        let arena = arena(&dev);
        let cfg32 = |dev: &Device, at: u64| -> u32 {
            let mut b = [0u8; 4];
            let _ = dev.read(REGION_CONFIG, at, &mut b);
            u32::from_le_bytes(b)
        };
        let vendor = cfg32(&dev, 0) as u16;
        // What each BAR is, from the BAR register's low bits; how big, from
        // the region.
        let mut found = Vec::new();
        let mut i = 0;
        while i < 6 {
            let reg = cfg32(&dev, 0x10 + u64::from(i) * 4);
            let size = dev.region(REGION_BAR0 + i).map_or(0, |r| r.size);
            let io = reg & 1 != 0;
            let wide = !io && (reg >> 1) & 3 == 2;
            let prefetchable = !io && reg & 8 != 0;
            if size > 0 {
                found.push((i, size, io, wide, prefetchable));
            }
            i += if wide { 2 } else { 1 };
        }
        let bars = place(&found, MEMORY_BASE, IO_BASE);
        let mut p = Passthrough {
            dev,
            bdf,
            vendor,
            bars,
            rom: None,
            msi_cap: None,
            msi_on: false,
            needs: Vec::new(),
            host_bars: Vec::new(),
            arena,
            scan: None,
            quiet: Vec::new(),
            intx: None,
            msi_fd: None,
            line,
            watched: std::env::var("BEEMU_NVWATCH")
                .map(|v| {
                    let mut pages: Vec<u64> = v
                        .split(',')
                        .filter_map(|p| u64::from_str_radix(p.trim(), 16).ok())
                        .map(|p| p & !0xFFF)
                        .filter(|&p| p != NV_MIRROR)
                        .collect();
                    pages.sort_unstable();
                    pages.dedup();
                    pages
                })
                .unwrap_or_default(),
            flipped: std::env::var("BEEMU_NVHPD")
                .map(|v| v.split(',').filter_map(|l| l.trim().parse().ok()).collect())
                .unwrap_or_default(),
            watch_seen: Default::default(),
            tallied: std::cell::RefCell::new((std::time::Instant::now(), Default::default())),
            monitor: None,
        };
        // The registers `nvscan` has to hear of: trapped, and quietly,
        // unless they were asked to be watched as well.
        if vendor == NVIDIA && p.arena.is_some() && std::env::var_os("BEEMU_NVSCAN").is_some() {
            for page in crate::nvscan::TRAP_PAGES {
                if !p.watched.contains(&page) {
                    p.watched.push(page);
                    p.quiet.push(page);
                }
            }
            p.watched.sort_unstable();
        }
        // The pretended monitor: on the port whose wires are worked through
        // pad `BEEMU_NVDDC` (the HDMI port's, six, on the card this was
        // worked out on), with that port's hot-plug line, twenty-seven
        // there, reading as plugged.
        if let Ok(path) = std::env::var("BEEMU_NVEDID") {
            match std::fs::read(&path) {
                Ok(edid) if !edid.is_empty() && edid.len() % 128 == 0 => {
                    let pad: u64 = std::env::var("BEEMU_NVDDC").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
                    let reg = NV_I2C_PAD + pad * 0x20;
                    eprintln!("beemu: passthrough: a monitor from {path} on the wires at {reg:#x}");
                    p.monitor = Some(std::cell::RefCell::new((reg, 7, crate::ddc::Ddc::new(edid))));
                    if !p.watched.contains(&(reg & !0xFFF)) {
                        p.watched.push(reg & !0xFFF);
                        p.watched.sort_unstable();
                    }
                    if p.flipped.is_empty() {
                        p.flipped.push(27);
                    }
                }
                Ok(_) => eprintln!("beemu: {path} is not an EDID: not whole 128-byte blocks"),
                Err(e) => eprintln!("beemu: cannot read {path}: {e}"),
            }
        }
        // Program the BARs where they were placed, as firmware would.
        for b in p.bars.clone() {
            let reg = 0x10 + b.index as u8 * 4;
            p.config_write(reg, b.at as u32);
            if b.wide {
                p.config_write(reg + 4, (b.at >> 32) as u32);
            }
        }
        // The ROM after the memory BARs, when there is one.
        if let Some(r) = p.dev.region(REGION_ROM) {
            let end = p.bars.iter().filter(|b| !b.io).map(|b| b.at + b.size).max().unwrap_or(MEMORY_BASE);
            let at = end.div_ceil(r.size) * r.size;
            p.rom = Some((at, r.size));
            p.config_write(0x30, at as u32);
            // `BEEMU_ROMDUMP`: the card's ROM to a file. Its tables say
            // which pins and buses each of the card's connectors uses.
            if let Ok(path) = std::env::var("BEEMU_ROMDUMP") {
                let mut rom = vec![0u8; r.size as usize];
                match p.dev.read(REGION_ROM, 0, &mut rom).and_then(|()| std::fs::write(&path, &rom)) {
                    Ok(()) => eprintln!("beemu: passthrough ROM, {} bytes, written to {path}", rom.len()),
                    Err(e) => eprintln!("beemu: passthrough ROM not written to {path}: {e}"),
                }
            }
        }
        // A card the host did not start from offers no ROM that way: VFIO
        // has no region for it and the host's own file for it reads as an
        // error. An NVIDIA card will still show its ROM through its
        // registers, at BAR0 + 0x300000, once the shadowing that hides it
        // there is switched off (bit 0 of configuration register 0x50).
        // Done here, before anything of the guest's has touched the card,
        // and put back.
        if p.rom.is_none() && p.vendor == NVIDIA {
            if let Ok(path) = std::env::var("BEEMU_ROMDUMP") {
                let shadow = p.config_read(0x50);
                p.config_write(0x50, shadow & !1);
                let mut rom = vec![0u8; 0x40000];
                let read = p.dev.read(REGION_BAR0, 0x30_0000, &mut rom);
                p.config_write(0x50, shadow);
                match read.and_then(|()| std::fs::write(&path, &rom)) {
                    Ok(()) => eprintln!("beemu: passthrough ROM, read through the card's registers, written to {path}"),
                    Err(e) => eprintln!("beemu: passthrough ROM not written to {path}: {e}"),
                }
            }
        }
        p.config_write(0x3C, (p.config_read(0x3C) & !0xFF) | u32::from(line));
        p.msi_cap = p.find_capability(0x05);
        Ok(p)
    }

    fn find_capability(&self, id: u8) -> Option<u8> {
        let mut at = (self.config_read(0x34) & 0xFC) as u8;
        for _ in 0..48 {
            if at == 0 {
                return None;
            }
            let head = self.config_read(at);
            if head as u8 == id {
                return Some(at);
            }
            at = ((head >> 8) & 0xFC) as u8;
        }
        None
    }

    /// The memory the bridge in front of the card has to forward: the
    /// prefetchable window and the other one, as (first, last).
    pub fn windows(&self) -> (Option<Window>, Option<Window>) {
        let span = |pref: bool, rom: bool| {
            let mut r: Vec<(u64, u64)> =
                self.bars.iter().filter(|b| !b.io && b.prefetchable == pref).map(|b| (b.at, b.size)).collect();
            if rom {
                r.extend(self.rom);
            }
            let first = r.iter().map(|x| x.0).min()?;
            let last = r.iter().map(|x| x.0 + x.1).max()? - 1;
            // A bridge window is in whole megabytes.
            Some((first as u32 & 0xFFF0_0000, last as u32 | 0x000F_FFFF))
        };
        (span(true, false), span(false, true))
    }

    /// The I/O ports the bridge has to forward.
    pub fn io_window(&self) -> Option<(u16, u16)> {
        let io: Vec<_> = self.bars.iter().filter(|b| b.io).collect();
        let first = io.iter().map(|b| b.at).min()? as u16;
        let last = io.iter().map(|b| b.at + b.size).max()? as u16 - 1;
        Some((first & 0xF000, last | 0x0FFF))
    }

    /// The traps the machine has to install: (guest address, length), for
    /// the ROM and, on an NVIDIA card, the configuration mirror.
    pub fn traps(&self) -> Vec<(u64, u64)> {
        let mut t = Vec::new();
        if let Some(b0) = self.bars.iter().find(|b| b.index == 0 && !b.io) {
            if self.vendor == NVIDIA && b0.size > NV_MIRROR + NV_MIRROR_LEN {
                t.push((b0.at + NV_MIRROR, NV_MIRROR_LEN));
            }
            t.extend(self.watched.iter().filter(|&&p| p + 0x1000 <= b0.size).map(|&p| (b0.at + p, 0x1000)));
        }
        // In order of address: `start` maps what lies between them, walking
        // up the BAR.
        t.sort_unstable();
        t.extend(self.rom);
        t
    }

    /// If `at` is in a watched page of BAR0, its offset in the BAR.
    fn watched_at(&self, at: u64) -> Option<u64> {
        let b0 = self.bars.iter().find(|b| b.index == 0 && !b.io)?;
        let off = at.checked_sub(b0.at)?;
        self.watched.contains(&(off & !0xFFF)).then_some(off)
    }

    /// Count an access to a trapped page, and every five seconds say which
    /// registers were busiest and what the driver has been asking the
    /// pretended monitor. The first-time log says what a driver does; this
    /// says what it keeps doing, which is where a driver that is waiting
    /// for something shows itself.
    fn tally(&self, off: u64) {
        let mut t = self.tallied.borrow_mut();
        *t.1.entry(off).or_insert(0) += 1;
        if t.0.elapsed().as_secs() < 5 {
            return;
        }
        let secs = t.0.elapsed().as_secs_f64();
        let mut busiest: Vec<(u64, u32)> = t.1.drain().collect();
        busiest.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let total: u32 = busiest.iter().map(|b| b.1).sum();
        let top: Vec<String> =
            busiest.iter().take(8).map(|(o, n)| format!("{o:#x}:{:.0}/s", f64::from(*n) / secs)).collect();
        eprintln!("beemu: nv traps {:.0}/s; busiest {}", f64::from(total) / secs, top.join(" "));
        if let Some(m) = &self.monitor {
            if let Ok(m) = m.try_borrow() {
                let called: Vec<String> = m
                    .2
                    .called
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.0 + c.1 > 0)
                    .map(|(a, c)| format!("{a:#04x}: {} answered, {} not", c.0, c.1))
                    .collect();
                eprintln!(
                    "beemu: nv monitor: called {}; {} bytes read; status registers written {:02x?}",
                    called.join("; "),
                    m.2.bytes_read,
                    m.2.scdc_writes
                );
            }
        }
        t.0 = std::time::Instant::now();
    }

    /// Note an access to a watched page, the first time it is seen.
    fn watch(&self, off: u64, write: bool, val: u64, len: u8) {
        if self.quiet.contains(&(off & !0xFFF)) {
            return;
        }
        self.tally(off);
        let mut seen = self.watch_seen.borrow_mut();
        if seen.len() < 20_000 && seen.insert((off, write, val, len)) {
            eprintln!(
                "beemu: nv {} {off:#08x} {} {val:#x} ({len})",
                if write { "write" } else { "read " },
                if write { "<-" } else { "->" },
            );
        }
    }

    /// Map the card's memory BARs, all but the trapped pages, and wire its
    /// line interrupt. Called once, by the run loop, before the guest runs.
    pub fn start(&mut self) -> std::io::Result<()> {
        let traps = self.traps();
        for b in self.bars.clone().into_iter().filter(|b| !b.io) {
            let r = self.dev.region(REGION_BAR0 + b.index).unwrap();
            if !r.mappable() {
                continue; // trapped whole, through `Mmio`
            }
            let host = self.dev.map(REGION_BAR0 + b.index)?;
            self.host_bars.push((b.index, host, b.size));
            // Split around any trapped page inside this BAR.
            let mut from = 0u64;
            for &(t, len) in traps.iter().filter(|(t, _)| *t >= b.at && *t < b.at + b.size) {
                let off = t - b.at;
                if off > from {
                    // SAFETY: within the BAR's mapping.
                    self.needs.push(Need::Map(unsafe { host.add(from as usize) }, b.at + from, off - from));
                }
                from = off + len;
            }
            if from < b.size {
                // SAFETY: within the BAR's mapping.
                self.needs.push(Need::Map(unsafe { host.add(from as usize) }, b.at + from, b.size - from));
            }
        }
        if self.dev.irq_count(vfio::IRQ_INTX) > 0 {
            let trigger = vfio::eventfd()?;
            let resample = vfio::eventfd()?;
            self.dev.set_irq(vfio::IRQ_INTX, trigger.as_raw_fd())?;
            self.dev.set_intx_unmask(resample.as_raw_fd())?;
            self.intx = Some((trigger, resample));
        }
        Ok(())
    }

    /// The card as [`crate::nvscan`] reaches it, when it is an NVIDIA card
    /// that has been started and there is an arena for it.
    pub fn scan_card(&self) -> Option<crate::nvscan::Card> {
        let bar = |i: u32| self.host_bars.iter().find(|b| b.0 == i).map(|b| (b.1, b.2 as usize));
        let (arena, arena_len) = self.arena?;
        let (bar0, len0) = bar(0)?;
        let (bar1, bar1_len) = bar(1)?;
        (self.vendor == 0x10DE && len0 >= 16 << 20).then_some(crate::nvscan::Card {
            bar0,
            bar1,
            bar1_len,
            arena,
            arena_len,
            objects: std::sync::Mutex::new((std::time::Instant::now(), Vec::new())),
        })
    }

    /// The card's picture is being copied off it: tell `nvscan` of what
    /// the guest does to the registers it has trapped.
    pub fn set_scan(&mut self, card: std::sync::Arc<crate::nvscan::Card>, share: std::sync::Arc<crate::nvscan::Share>) {
        self.scan = Some((card, share));
    }

    /// What the run loop has to do now.
    pub fn take_needs(&mut self) -> Vec<Need> {
        std::mem::take(&mut self.needs)
    }

    /// The MSI's eventfd, made when the driver enables it. VFIO has one kind
    /// of interrupt on at a time, so the line goes off first.
    pub fn msi_eventfd(&mut self) -> std::io::Result<i32> {
        if self.msi_fd.is_none() {
            let _ = self.dev.disable_irq(vfio::IRQ_INTX);
            let fd = vfio::eventfd()?;
            self.dev.set_irq(vfio::IRQ_MSI, fd.as_raw_fd())?;
            self.msi_fd = Some(fd);
        }
        Ok(self.msi_fd.as_ref().unwrap().as_raw_fd())
    }

    /// Stop the MSI and go back to the line.
    pub fn msi_off(&mut self) {
        let _ = self.dev.disable_irq(vfio::IRQ_MSI);
        self.msi_fd = None;
        if let Some((t, r)) = &self.intx {
            let _ = self.dev.set_irq(vfio::IRQ_INTX, t.as_raw_fd());
            let _ = self.dev.set_intx_unmask(r.as_raw_fd());
        }
    }

    pub const fn msi_gsi() -> u32 {
        MSI_GSI
    }

    /// A configuration write the MSI capability cares about: when its enable
    /// bit changes, the route has to.
    fn watch_msi(&mut self, offset: u8) {
        let Some(cap) = self.msi_cap else { return };
        if !(cap..cap + 24).contains(&offset) {
            return;
        }
        let control = self.config_read(cap) >> 16;
        let on = control & 1 != 0;
        if on == self.msi_on && !on {
            return;
        }
        if !on {
            self.msi_on = false;
            self.needs.push(Need::Msi(None));
            return;
        }
        let wide = control & (1 << 7) != 0;
        let lo = u64::from(self.config_read(cap + 4));
        let (address, data_at) = if wide {
            (lo | u64::from(self.config_read(cap + 8)) << 32, cap + 12)
        } else {
            (lo, cap + 8)
        };
        let data = self.config_read(data_at) & 0xFFFF;
        self.msi_on = true;
        self.needs.push(Need::Msi(Some((address, data))));
    }

    fn cfg_read(&self, at: u64, len: usize) -> u32 {
        let mut b = [0u8; 4];
        let _ = self.dev.read(REGION_CONFIG, at, &mut b[..len]);
        u32::from_le_bytes(b)
    }

    fn cfg_write(&mut self, at: u64, len: usize, v: u32) {
        let _ = self.dev.write(REGION_CONFIG, at, &v.to_le_bytes()[..len]);
        if at < 256 {
            self.watch_msi(at as u8 & !3);
        }
    }
}

/// Where the card finds the arena below: a bus address far above any guest
/// RAM, and inside the 39 bits the narrowest host IOMMU translates.
pub const ARENA_IOVA: u64 = 0x40_0000_0000;

/// Memory the card can read and write by DMA that is not the guest's: what
/// a frame copied off the card behind its driver's back lands in, and where
/// the structures that tell the card to make that copy live. Neither may be
/// a page Windows owns.
///
/// Made when the card's picture is to be taken that way (`BEEMU_NVSCAN`),
/// sixty-four megabytes of it, or of the size `BEEMU_NVARENA=<MiB>` gives.
/// It is a file in /dev/shm (`beemu-nvarena-<pid>`), so that a tool on the
/// host can share it: that is how the copying was worked out.
fn arena(dev: &Device) -> Option<(*mut u8, usize)> {
    let asked = std::env::var("BEEMU_NVARENA").ok().and_then(|v| v.parse::<u64>().ok());
    let mib = asked.or(std::env::var_os("BEEMU_NVSCAN").map(|_| 64)).filter(|&m| m > 0)?;
    let path = format!("/dev/shm/beemu-nvarena-{}", std::process::id());
    let size = mib << 20;
    let made = (|| -> std::io::Result<*mut u8> {
        let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path)?;
        f.set_len(size)?;
        // SAFETY: a fresh shared mapping of a file just sized to `size`.
        let at = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                f.as_raw_fd(),
                0,
            )
        };
        if at == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: the mapping is never unmapped: it lasts as long as the
        // process, which is as long as the device is open.
        unsafe { dev.map_dma(ARENA_IOVA, size, at.cast())? };
        Ok(at.cast())
    })();
    match made {
        Ok(at) => {
            eprintln!("beemu: passthrough: {mib} MiB for the card at {ARENA_IOVA:#x}, shared as {path}");
            Some((at, size as usize))
        }
        Err(e) => {
            eprintln!("beemu: passthrough: no arena for the card ({e})");
            None
        }
    }
}

impl PciDevice for Passthrough {
    fn config_read(&self, offset: u8) -> u32 {
        self.cfg_read(u64::from(offset & 0xFC), 4)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        self.cfg_write(u64::from(offset & 0xFC), 4, val);
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "passthrough"
    }
}

/// The card as a function on its bus, shared with the run loop.
pub struct PassthroughPci(pub std::rc::Rc<std::cell::RefCell<Passthrough>>);

impl PciDevice for PassthroughPci {
    fn config_read(&self, offset: u8) -> u32 {
        self.0.borrow().config_read(offset)
    }
    fn config_write(&mut self, offset: u8, val: u32) {
        self.0.borrow_mut().config_write(offset, val);
    }
    fn bdf(&self) -> u32 {
        self.0.borrow().bdf
    }
    fn name(&self) -> &str {
        "passthrough"
    }
}

/// The trapped memory: the ROM, read from the card, and the NVIDIA
/// configuration mirror, answered from the virtualized space.
pub struct Traps(pub std::rc::Rc<std::cell::RefCell<Passthrough>>, pub u64);

impl Mmio for Traps {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        let p = self.0.borrow();
        let at = self.1 + offset;
        if let Some((rom, size)) = p.rom {
            if (rom..rom + size).contains(&at) {
                let mut b = [0u8; 8];
                let _ = p.dev.read(REGION_ROM, at - rom, &mut b[..usize::from(len)]);
                return u64::from_le_bytes(b);
            }
        }
        // The wires the pretended monitor is on: their levels are what the
        // driver and the monitor between them make of them, and the card,
        // whose port has nothing on it, is not asked.
        if let (Some(off), Some(m)) = (p.watched_at(at), &p.monitor) {
            let m = m.borrow();
            if off == m.0 {
                let val = u64::from(m.1 & 7) | u64::from(m.2.scl()) << 4 | u64::from(m.2.sda()) << 5;
                p.watch(off, false, val, len);
                return val;
            }
        }
        // A watched page: the card answers, and the answer is noted.
        if let Some(off) = p.watched_at(at) {
            let mut b = [0u8; 8];
            let _ = p.dev.read(REGION_BAR0, off, &mut b[..usize::from(len)]);
            let mut val = u64::from_le_bytes(b);
            // An experiment (`BEEMU_NVHPD`, GPIO line numbers): turn over
            // what a line senses. A connector's hot-plug pin is one of
            // these lines, and its level is bit 14 of the line's register.
            if off & 3 == 0 && (NV_GPIO..NV_GPIO + 32 * 4).contains(&off) {
                let line = ((off - NV_GPIO) / 4) as u8;
                if p.flipped.contains(&line) {
                    val ^= 0x4000;
                }
            }
            if let (Some((_, share)), 4) = (&p.scan, len) {
                val = u64::from(crate::nvscan::read(share, off, val as u32));
            }
            p.watch(off, false, val, len);
            return val;
        }
        // The mirror: its offset is the configuration offset.
        u64::from(p.cfg_read((at & (NV_MIRROR_LEN - 1)) & 0xFFF, usize::from(len.min(4))))
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        let mut p = self.0.borrow_mut();
        let at = self.1 + offset;
        if p.rom.is_some_and(|(rom, size)| (rom..rom + size).contains(&at)) {
            return; // a ROM
        }
        if let (Some(off), Some(m)) = (p.watched_at(at), &p.monitor) {
            let mut m = m.borrow_mut();
            if off == m.0 {
                let before = m.2.bytes_read;
                drop(p.tallied.try_borrow_mut().map(|mut t| *t.1.entry(off).or_insert(0) += 1));
                m.1 = val as u32;
                m.2.drive(val & 1 != 0, val & 2 != 0);
                // Each sixteen bytes the driver takes of the EDID, said
                // once: that it reads at all is the first thing to learn.
                if m.2.bytes_read != before && m.2.bytes_read % 16 == 1 {
                    eprintln!("beemu: passthrough: the driver has read {} bytes from the monitor", m.2.bytes_read);
                }
                return;
            }
        }
        if let Some(off) = p.watched_at(at) {
            p.watch(off, true, val, len);
            let _ = p.dev.write(REGION_BAR0, off, &val.to_le_bytes()[..usize::from(len)]);
            if let (Some((card, share)), 4) = (&p.scan, len) {
                crate::nvscan::wrote(card, share, off, val as u32);
            }
            return;
        }
        p.cfg_write(at & (NV_MIRROR_LEN - 1), usize::from(len.min(4)), val as u32);
    }
}

/// The card's I/O BAR, read and written through.
pub struct IoBar(pub std::rc::Rc<std::cell::RefCell<Passthrough>>, pub u32);

impl Pio for IoBar {
    fn pio_read(&mut self, port: u16, len: u8) -> u64 {
        let mut b = [0u8; 8];
        let _ = self.0.borrow().dev.read(REGION_BAR0 + self.1, u64::from(port), &mut b[..usize::from(len)]);
        u64::from_le_bytes(b)
    }

    fn pio_write(&mut self, port: u16, len: u8, val: u64) {
        let _ = self.0.borrow().dev.write(REGION_BAR0 + self.1, u64::from(port), &val.to_le_bytes()[..usize::from(len)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GTX 1050 Ti's BARs, as its configuration space describes them:
    /// 16 MiB of registers, 256 MiB and 32 MiB of prefetchable 64-bit
    /// memory, and 128 bytes of I/O.
    #[test]
    fn bars_are_placed_like_firmware_would() {
        let bars = place(
            &[
                (0, 16 << 20, false, false, false),
                (1, 256 << 20, false, true, true),
                (3, 32 << 20, false, true, true),
                (5, 128, true, false, false),
            ],
            MEMORY_BASE,
            IO_BASE,
        );
        let at = |i| bars.iter().find(|b| b.index == i).unwrap().at;
        assert_eq!(at(1), 0xC000_0000, "the largest first, aligned");
        assert_eq!(at(3), 0xD000_0000, "prefetchable ones together");
        assert_eq!(at(0), 0xD200_0000, "then the registers");
        assert_eq!(at(5), 0xB000, "I/O from its own base");
        for b in &bars {
            assert_eq!(b.at % b.size, 0, "BAR {} naturally aligned", b.index);
        }
        // All inside the root bridge's window, below its configuration window.
        assert!(bars.iter().filter(|b| !b.io).all(|b| b.at + b.size <= 0xE000_0000));
    }
}
