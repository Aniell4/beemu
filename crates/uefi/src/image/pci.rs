//! PCI configuration space, through the 0xCF8/0xCFC pair every chipset of
//! this family decodes, and a walk of the buses behind the root bridge.

use crate::arch::{inl, outl};
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Function {
    pub bus: u8,
    pub dev: u8,
    pub fun: u8,
    pub vendor: u16,
    pub device: u16,
    /// Class, subclass and programming interface.
    pub class: u32,
    /// The device and function of the bridge on bus 0 this sits behind, for
    /// a function on another bus.
    pub parent: Option<(u8, u8)>,
}

fn address(bus: u8, dev: u8, fun: u8, reg: u8) -> u32 {
    0x8000_0000 | (bus as u32) << 16 | (dev as u32) << 11 | (fun as u32) << 8 | (reg as u32 & 0xFC)
}

pub fn read32(bus: u8, dev: u8, fun: u8, reg: u8) -> u32 {
    outl(0xCF8, address(bus, dev, fun, reg));
    inl(0xCFC)
}

pub fn write32(bus: u8, dev: u8, fun: u8, reg: u8, v: u32) {
    outl(0xCF8, address(bus, dev, fun, reg));
    outl(0xCFC, v);
}

impl Function {
    pub fn read(&self, reg: u8) -> u32 {
        read32(self.bus, self.dev, self.fun, reg)
    }

    pub fn write(&self, reg: u8, v: u32) {
        write32(self.bus, self.dev, self.fun, reg, v)
    }

    /// A memory BAR's address, 64-bit ones included.
    pub fn bar(&self, i: u8) -> u64 {
        let lo = self.read(0x10 + i * 4);
        if lo & 1 != 0 {
            return (lo & !3) as u64;
        }
        let mut at = (lo & !0xF) as u64;
        if lo & 0x6 == 0x4 {
            at |= (self.read(0x14 + i * 4) as u64) << 32;
        }
        at
    }

    /// Let it decode its windows and master the bus.
    pub fn enable(&self) {
        let cmd = self.read(0x04);
        self.write(0x04, (cmd & 0xFFFF) | 0x7);
    }
}

fn probe(bus: u8, dev: u8, fun: u8, parent: Option<(u8, u8)>) -> Option<Function> {
    let id = read32(bus, dev, fun, 0);
    if id & 0xFFFF == 0xFFFF {
        return None;
    }
    Some(Function {
        bus,
        dev,
        fun,
        vendor: id as u16,
        device: (id >> 16) as u16,
        class: read32(bus, dev, fun, 0x08) >> 8,
        parent,
    })
}

/// Every function on bus 0 and on the buses its bridges lead to.
pub fn enumerate() -> Vec<Function> {
    let mut out = Vec::new();
    let scan = |bus: u8, parent: Option<(u8, u8)>, out: &mut Vec<Function>| {
        for dev in 0..32 {
            let Some(f0) = probe(bus, dev, 0, parent) else {
                continue;
            };
            let multi = (read32(bus, dev, 0, 0x0C) >> 16) & 0x80 != 0;
            out.push(f0);
            if multi {
                for fun in 1..8 {
                    if let Some(f) = probe(bus, dev, fun, parent) {
                        out.push(f);
                    }
                }
            }
        }
    };
    scan(0, None, &mut out);
    let bridges: Vec<Function> = out.iter().copied().filter(|f| f.class >> 8 == 0x0604).collect();
    for b in bridges {
        let secondary = (b.read(0x18) >> 8) as u8;
        if secondary != 0 {
            scan(secondary, Some((b.dev, b.fun)), &mut out);
        }
    }
    out
}
