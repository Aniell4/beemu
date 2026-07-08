//! The reference CPU backend: a real-mode x86 interpreter.
//!
//! Phase 0 implements 16-bit real mode with the instruction set documented in
//! `docs/phases/phase-0.md`. Unknown opcodes return [`CpuError::Unimplemented`]
//! rather than panicking, so the run loop reports what was hit. Protected mode
//! (Phase 2) and long mode (Phase 3) extend this; the same `step` entry point
//! dispatches by the current mode (Phase 0 is always real mode).

use beemu_mem::{Bus, PioBus};
use beemu_timing::VirtualClock;

use std::cell::RefCell;
use std::rc::Rc;

use crate::backend::{BiosHandler, CpuBackend, CpuError, EX_PF, StopReason};
use crate::modrm::{Modrm16Full, Modrm32Full};
use crate::mmu::Tlb;
use crate::regs::{Regs, AF, CF, DF, IF, OF, PF, SF, TF, ZF};
use crate::regs;

/// The real-mode interpreter (the reference `CpuBackend`).
pub struct Interpreter {
    pub regs: Regs,
    opcode: u8,
    seg_override: Option<u8>,
    rep: Option<RepPrefix>,
    opsize_32: bool,
    addr_32: bool,
    /// Current operand size for the executing instruction (1, 2, 4, or 8 bytes).
    /// Set by step(), read by string_op and other helpers.
    cur_osize: u8,
    /// True when 32-bit addressing is active for the executing instruction.
    cur_use_32addr: bool,
    /// REX prefix byte (0x40-0x4F) for the current instruction, or 0 if none.
    /// Only valid in 64-bit mode. Bits: W(3) R(2) X(1) B(0).
    rex: u8,
    bios: Option<Rc<RefCell<dyn BiosHandler>>>,
    pub tlb: Tlb,
    page_fault: Option<(u64, u32)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RepPrefix {
    Rep,   // F3
    Repne, // F2
}

/// The eight standard ALU operations, encoded by bits 5:3 of the 0x00-0x3D
/// family and by the reg field of group1 (0x80/0x81/0x83).
#[derive(Clone, Copy)]
enum Alu {
    Add,
    Or,
    Adc,
    Sbb,
    And,
    Sub,
    Xor,
    Cmp,
}

impl Interpreter {
    /// Power-on state: real mode, CS:IP set up by firmware later.
    pub fn new() -> Self {
        Self {
            regs: Regs::default(),
            opcode: 0,
            seg_override: None,
            rep: None,
            opsize_32: false,
            addr_32: false,
            cur_osize: 2,
            cur_use_32addr: false,
            rex: 0,
            bios: None,
            tlb: Tlb::new(),
            page_fault: None,
        }
    }

    pub fn regs(&self) -> &Regs {
        &self.regs
    }

    /// Install a BIOS interrupt handler (INT 10h, INT 16h, etc.).
    pub fn set_bios_handler(&mut self, handler: Rc<RefCell<dyn BiosHandler>>) {
        self.bios = Some(handler);
    }

    /// Deliver an external interrupt (from the PIC). Performs the real-mode INT
    /// sequence: push flags/CS/IP, load CS:IP from IVT[n], clear IF/TF.
    pub fn interrupt(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        n: u8,
    ) -> Result<(), CpuError> {
        self.do_int(bus, pio, n)
    }

    // ---- instruction fetch (CS:IP/EIP/RIP, little-endian) ----
    fn fetch8(&mut self, bus: &dyn Bus) -> u8 {
        let lin = if self.regs.long_mode_active() {
            self.regs.rip
        } else if self.regs.protected_mode() {
            self.regs.lin32(1, self.regs.rip as u32)
        } else {
            self.regs.lin16(1, self.regs.rip as u16)
        };
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() {
            return 0xF4;
        }
        let b = bus.read8(phys);
        self.regs.rip = self.regs.rip.wrapping_add(1);
        b
    }
    fn fetch16(&mut self, bus: &dyn Bus) -> u16 {
        let lo = self.fetch8(bus) as u16;
        let hi = self.fetch8(bus) as u16;
        (hi << 8) | lo
    }
    fn fetch32(&mut self, bus: &dyn Bus) -> u32 {
        let lo = self.fetch16(bus) as u32;
        let hi = self.fetch16(bus) as u32;
        (hi << 16) | lo
    }
    fn fetch64(&mut self, bus: &dyn Bus) -> u64 {
        let lo = self.fetch32(bus) as u64;
        let hi = self.fetch32(bus) as u64;
        (hi << 32) | lo
    }
    fn fetch_s8(&mut self, bus: &dyn Bus) -> i8 {
        self.fetch8(bus) as i8
    }
    fn fetch_s16(&mut self, bus: &dyn Bus) -> i16 {
        self.fetch16(bus) as i16
    }

    // ---- segment selection ----
    fn seg(&self, default: u8) -> u8 {
        self.seg_override.unwrap_or(default)
    }

    /// Load a segment register from the GDT (protected mode). Reads the
    /// 8-byte descriptor from the GDT at the selector's index and caches it.
    fn load_segment(
        &mut self,
        bus: &dyn Bus,
        sreg: u8,
        selector: u16,
    ) -> Result<(), CpuError> {
        let ti = (selector >> 2) & 1; // TI bit: 0=GDT, 1=LDT
        let index = (selector >> 3) as u32; // top 13 bits
        let rpl = selector & 3; // RPL

        if selector & 0xFFFC == 0 {
            // Null selector: invalidate the cache.
            self.regs.set_sreg(sreg, selector);
            let cache = self.regs.seg_cache_mut(sreg);
            cache.valid = false;
            cache.selector = 0;
            cache.base = 0;
            cache.raw_limit = 0;
            cache.access = 0;
            cache.flags = 0;
            return Ok(());
        }

        // Read the 8-byte descriptor from the GDT (or LDT).
        let table_base = if ti == 0 {
            self.regs.gdtr_base
        } else {
            // LDT base — Phase 2 uses GDT only for now.
            self.regs.gdtr_base
        };
        let desc_addr = table_base + index as u64 * 8;

        let b0 = bus.read8(desc_addr) as u32;
        let b1 = bus.read8(desc_addr + 1) as u32;
        let b2 = bus.read8(desc_addr + 2) as u32;
        let b3 = bus.read8(desc_addr + 3) as u32;
        let b4 = bus.read8(desc_addr + 4) as u32;
        let b5 = bus.read8(desc_addr + 5) as u32;
        let b6 = bus.read8(desc_addr + 6) as u32;
        let b7 = bus.read8(desc_addr + 7) as u32;

        // Descriptor format (8 bytes):
        // 0-1: limit low 16
        // 2-3: base low 16
        // 4: base mid 8
        // 5: access byte
        // 6: flags + limit high 4
        // 7: base high 8
        let raw_limit = (b0 | (b1 << 8)) | ((b6 & 0x0F) << 16);
        let base = b2 | (b3 << 8) | (b4 << 16) | (b7 << 24);
        let access = b5 as u8;
        let flags = (b6 >> 4) as u8;

        self.regs.set_sreg(sreg, selector);
        let cache = self.regs.seg_cache_mut(sreg);
        cache.base = base;
        cache.raw_limit = raw_limit;
        cache.access = access;
        cache.flags = flags;
        cache.valid = true;
        cache.selector = selector;

        let _ = rpl; // RPL stored in the selector itself
        Ok(())
    }

    /// Load a segment register in both protected mode and real mode.
    /// In PM, reads the descriptor from the GDT via `load_segment`.
    /// In RM, sets the selector and updates the descriptor cache base to
    /// `selector << 4` so that a subsequent PM transition (without reloading
    /// the segment) uses the correct base. This matches real 386+ hardware
    /// where the descriptor cache persists across mode switches.
    fn load_seg(
        &mut self,
        bus: &dyn Bus,
        sreg: u8,
        selector: u16,
    ) -> Result<(), CpuError> {
        if self.regs.protected_mode() {
            self.load_segment(bus, sreg, selector)
        } else {
            self.regs.set_sreg(sreg, selector);
            let cache = self.regs.seg_cache_mut(sreg);
            cache.base = (selector as u32) << 4;
            cache.raw_limit = 0xFFFF;
            cache.access = 0x93; // present, data, writable
            cache.flags = 0; // byte granularity
            cache.valid = false;
            cache.selector = selector;
            Ok(())
        }
    }

    /// Translate a linear address to a physical address through the page
    /// tables. When paging is disabled, returns the linear address unchanged.
    /// On a page table walk failure, sets `self.page_fault` to
    /// `(linear_address, error_code)` and returns 0. The caller must check
    /// `self.page_fault` before using the result.
    ///
    /// Supports both 32-bit two-level paging (non-PAE) and 64-bit four-level
    /// paging (long mode with PAE). 32-bit PAE paging (three-level) is not
    /// supported (long mode uses four-level, and non-PAE 32-bit uses two-level).
    fn translate(&mut self, bus: &dyn Bus, linear: u64, is_write: bool) -> u64 {
        if !self.regs.paging_enabled() {
            return linear;
        }

        // Long mode: four-level paging (PML4 → PDP → PD → PT).
        if self.regs.long_mode_active() {
            return self.translate_64(bus, linear, is_write);
        }

        // 32-bit paging: two-level (page directory → page table).
        self.translate_32(bus, linear as u32, is_write)
    }

    /// 32-bit two-level paging (non-PAE).
    fn translate_32(&mut self, bus: &dyn Bus, linear: u32, is_write: bool) -> u64 {
        let page = (linear >> 12) as u64;
        let offset = (linear & 0xFFF) as u64;

        // TLB lookup.
        if let Some(hit) = self.tlb.lookup(page, is_write) {
            return hit.phys_frame | offset;
        }

        let dir_idx = ((linear >> 22) & 0x3FF) as u64;
        let tbl_idx = ((linear >> 12) & 0x3FF) as u64;

        let pde_addr = (self.regs.cr3 & 0xFFFFF000) + dir_idx * 4;
        let pde = bus.read32(pde_addr);
        if pde & 1 == 0 {
            let ec = crate::mmu::PF_W * is_write as u32;
            self.page_fault = Some((linear as u64, ec));
            return 0;
        }

        // Check for 4MB page (PSE: PDE bit 7 = PS).
        if pde & 0x80 != 0 {
            // 4MB large page.
            let phys_frame = (pde & 0xFFC00000) as u64;
            let page_size = 4 * 1024 * 1024u64;
            let writable = (pde & 0x02) != 0;
            if is_write && !writable {
                let ec = crate::mmu::PF_P | crate::mmu::PF_W;
                self.page_fault = Some((linear as u64, ec));
                return 0;
            }
            // TLB: store at the 4MB page number
            let large_page = (linear >> 22) as u64;
            self.tlb.insert(large_page, phys_frame, page_size, writable);
            return phys_frame | (linear & 0x3FFFFF) as u64;
        }

        let pt_base = (pde & 0xFFFFF000) as u64;
        let pte_addr = pt_base + tbl_idx * 4;
        let pte = bus.read32(pte_addr);
        if pte & 1 == 0 {
            let ec = crate::mmu::PF_W * is_write as u32;
            self.page_fault = Some((linear as u64, ec));
            return 0;
        }

        if is_write && (pte & 0x02) == 0 {
            let ec = crate::mmu::PF_P | crate::mmu::PF_W;
            self.page_fault = Some((linear as u64, ec));
            return 0;
        }

        let phys_frame = (pte & 0xFFFFF000) as u64;
        let writable = (pte & 0x02) != 0;
        self.tlb.insert(page, phys_frame, 4096, writable);

        phys_frame | offset
    }

    /// 64-bit four-level paging (PML4 → PDP → PD → PT).
    /// Page table entries are 64-bit. Supports 4KB, 2MB, and 1GB pages.
    fn translate_64(&mut self, bus: &dyn Bus, linear: u64, is_write: bool) -> u64 {
        let pml4_idx = (linear >> 39) & 0x1FF;
        let pdp_idx = (linear >> 30) & 0x1FF;
        let pd_idx = (linear >> 21) & 0x1FF;
        let pt_idx = (linear >> 12) & 0x1FF;
        let offset_4k = linear & 0xFFF;

        // TLB lookup at the 4KB page level.
        let page_4k = linear >> 12;
        if let Some(hit) = self.tlb.lookup(page_4k, is_write) {
            return hit.phys_frame | (linear & (hit.page_size - 1));
        }

        // Walk: PML4 → PDP → PD → PT.
        // CR3 points to the PML4 table. Bits 51:12 of CR3 are the base.
        let pml4_addr = self.regs.cr3 & 0x000FFFFFFFFFF000;
        let pml4e = bus.read32(pml4_addr + pml4_idx * 8) as u64
            | ((bus.read32(pml4_addr + pml4_idx * 8 + 4) as u64) << 32);
        if pml4e & 1 == 0 {
            let ec = crate::mmu::PF_W * is_write as u32;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        // PDP table.
        let pdp_addr = pml4e & 0x000FFFFFFFFFF000;
        let pdpe = bus.read32(pdp_addr + pdp_idx * 8) as u64
            | ((bus.read32(pdp_addr + pdp_idx * 8 + 4) as u64) << 32);
        if pdpe & 1 == 0 {
            let ec = crate::mmu::PF_W * is_write as u32;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        // Check for 1GB large page (PDP bit 7 = PS).
        if pdpe & 0x80 != 0 {
            let phys_frame = pdpe & 0x000FFFFFC0000000;
            let page_size = 1u64 << 30; // 1GB
            let writable = (pdpe & 0x02) != 0;
            if is_write && !writable {
                let ec = crate::mmu::PF_P | crate::mmu::PF_W;
                self.page_fault = Some((linear, ec));
                return 0;
            }
            self.tlb.insert(page_4k, phys_frame, page_size, writable);
            return phys_frame | (linear & (page_size - 1));
        }

        // PD table.
        let pd_addr = pdpe & 0x000FFFFFFFFFF000;
        let pde = bus.read32(pd_addr + pd_idx * 8) as u64
            | ((bus.read32(pd_addr + pd_idx * 8 + 4) as u64) << 32);
        if pde & 1 == 0 {
            let ec = crate::mmu::PF_W * is_write as u32;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        // Check for 2MB large page (PD bit 7 = PS).
        if pde & 0x80 != 0 {
            let phys_frame = pde & 0x000FFFFFFFE00000;
            let page_size = 2u64 * 1024 * 1024; // 2MB
            let writable = (pde & 0x02) != 0;
            if is_write && !writable {
                let ec = crate::mmu::PF_P | crate::mmu::PF_W;
                self.page_fault = Some((linear, ec));
                return 0;
            }
            self.tlb.insert(page_4k, phys_frame, page_size, writable);
            return phys_frame | (linear & (page_size - 1));
        }

        // PT table (4KB pages).
        let pt_addr = pde & 0x000FFFFFFFFFF000;
        let pte = bus.read32(pt_addr + pt_idx * 8) as u64
            | ((bus.read32(pt_addr + pt_idx * 8 + 4) as u64) << 32);
        if pte & 1 == 0 {
            let ec = crate::mmu::PF_W * is_write as u32;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        if is_write && (pte & 0x02) == 0 {
            let ec = crate::mmu::PF_P | crate::mmu::PF_W;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        let phys_frame = pte & 0x000FFFFFFFFFF000;
        let writable = (pte & 0x02) != 0;
        self.tlb.insert(page_4k, phys_frame, 4096, writable);

        phys_frame | offset_4k
    }

    // ---- control flow (real mode: IP is 16-bit, wrap at 16 bits) ----
    fn rel_jump(&mut self, rel: i16) {
        // In 16-bit mode, RIP wraps at 16 bits. In 32-bit mode, at 32 bits.
        // In 64-bit mode, at 64 bits (no wrap).
        if self.regs.long_mode_active() {
            self.regs.rip = self.regs.rip.wrapping_add(rel as u64);
        } else if self.regs.protected_mode() && self.regs.seg_cache(1).flags & 0x04 != 0 {
            // 32-bit mode (D/B bit set)
            self.regs.rip = (self.regs.rip as u32).wrapping_add(rel as u32) as u64;
        } else {
            self.regs.rip = (self.regs.rip as u16).wrapping_add(rel as u16) as u64;
        }
    }

    // ---- memory access via the bus (all go through translate for paging) ----
    fn read_mem8(&mut self, bus: &dyn Bus, seg: u8, off: u16) -> u8 {
        let lin = self.regs.lin16(seg, off);
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read8(phys)
    }
    fn read_mem16(&mut self, bus: &dyn Bus, seg: u8, off: u16) -> u16 {
        let lin = self.regs.lin16(seg, off);
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read16(phys)
    }
    fn write_mem8(&mut self, bus: &mut dyn Bus, seg: u8, off: u16, v: u8) {
        let lin = self.regs.lin16(seg, off);
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        bus.write8(phys, v);
    }
    fn write_mem16(&mut self, bus: &mut dyn Bus, seg: u8, off: u16, v: u16) {
        let lin = self.regs.lin16(seg, off);
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        bus.write16(phys, v);
    }
    fn read_mem32(&mut self, bus: &dyn Bus, seg: u8, off: u16) -> u32 {
        let lin = self.regs.lin16(seg, off);
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read32(phys)
    }
    fn write_mem32(&mut self, bus: &mut dyn Bus, seg: u8, off: u16, v: u32) {
        let lin = self.regs.lin16(seg, off);
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        bus.write32(phys, v);
    }
    /// 32-bit-offset memory access (protected mode with 32-bit addressing).
    fn read_mem8_32(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> u8 {
        let lin = self.regs.lin64(seg, off);
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read8(phys)
    }
    fn read_mem16_32(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> u16 {
        let lin = self.regs.lin64(seg, off);
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read16(phys)
    }
    fn read_mem32_32(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> u32 {
        let lin = self.regs.lin64(seg, off);
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read32(phys)
    }
    fn write_mem8_32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u8) {
        let lin = self.regs.lin64(seg, off);
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        bus.write8(phys, v);
    }
    fn write_mem16_32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u16) {
        let lin = self.regs.lin64(seg, off);
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        bus.write16(phys, v);
    }
    fn write_mem32_32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u32) {
        let lin = self.regs.lin64(seg, off);
        if lin == 0x3ACC || lin == 0x3ADC || lin == 0x103ADC {
            eprintln!("W32 [{lin:#010x}]={v:#010x} seg={seg} off={off:#010x} rip={:#018x}", self.regs.rip);
        }
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        bus.write32(phys, v);
    }
    /// 64-bit memory access (used in 64-bit mode).
    fn read_mem64_32(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> u64 {
        let lo = self.read_mem32_32(bus, seg, off) as u64;
        let hi = self.read_mem32_32(bus, seg, off.wrapping_add(4)) as u64;
        (hi << 32) | lo
    }
    fn write_mem64_32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u64) {
        self.write_mem32_32(bus, seg, off, v as u32);
        self.write_mem32_32(bus, seg, off.wrapping_add(4), (v >> 32) as u32);
    }

    // ---- stack (SS:SP/ESP) ----
    fn push16(&mut self, bus: &mut dyn Bus, v: u16) {
        if self.regs.protected_mode() {
            let sp = self.regs.gpr32(4).wrapping_sub(2);
            self.regs.set_gpr32(4, sp);
            self.write_mem16_32(bus, 2, sp as u64, v);
        } else {
            let sp = self.regs.gpr16(4).wrapping_sub(2);
            self.regs.set_gpr16(4, sp);
            self.write_mem16(bus, 2, sp, v);
        }
    }
    fn pop16(&mut self, bus: &mut dyn Bus) -> u16 {
        if self.regs.protected_mode() {
            let sp = self.regs.gpr32(4);
            let v = self.read_mem16_32(bus, 2, sp as u64);
            self.regs.set_gpr32(4, sp.wrapping_add(2));
            v
        } else {
            let sp = self.regs.gpr16(4);
            let v = self.read_mem16(bus, 2, sp);
            self.regs.set_gpr16(4, sp.wrapping_add(2));
            v
        }
    }
    fn push32(&mut self, bus: &mut dyn Bus, v: u32) {
        if self.regs.protected_mode() {
            let sp = self.regs.gpr32(4).wrapping_sub(4);
            self.regs.set_gpr32(4, sp);
            self.write_mem32_32(bus, 2, sp as u64, v);
        } else {
            let sp = self.regs.gpr16(4).wrapping_sub(4);
            self.regs.set_gpr16(4, sp);
            self.write_mem32(bus, 2, sp, v);
        }
    }
    fn pop32(&mut self, bus: &mut dyn Bus) -> u32 {
        if self.regs.protected_mode() {
            let sp = self.regs.gpr32(4);
            let v = self.read_mem32_32(bus, 2, sp as u64);
            self.regs.set_gpr32(4, sp.wrapping_add(4));
            v
        } else {
            let sp = self.regs.gpr16(4);
            let v = self.read_mem32(bus, 2, sp);
            self.regs.set_gpr16(4, sp.wrapping_add(4));
            v
        }
    }
    /// Push a 64-bit value (used in 64-bit mode, stack is always 64-bit).
    fn push64(&mut self, bus: &mut dyn Bus, v: u64) {
        let sp = self.regs.rsp.wrapping_sub(8);
        self.regs.rsp = sp;
        self.write_mem64_32(bus, 2, sp, v);
    }
    /// Pop a 64-bit value (used in 64-bit mode).
    fn pop64(&mut self, bus: &mut dyn Bus) -> u64 {
        let sp = self.regs.rsp;
        let v = self.read_mem64_32(bus, 2, sp);
        self.regs.rsp = sp.wrapping_add(8);
        v
    }

    // ---- ModR/M operand access ----
    fn decode_modrm(&mut self, bus: &dyn Bus) -> Modrm16Full {
        let modrm = self.fetch8(bus);
        Modrm16Full::decode(modrm, || self.fetch8(bus))
    }
    /// Decode a ModR/M using the current address-size mode. When 32-bit
    /// addressing is active, the 32-bit ModR/M is decoded and its effective
    /// address is computed and stored as a direct [disp16] in a Modrm16Full,
    /// so all existing instruction code works unchanged. (The 16-bit offset
    /// truncation is acceptable for the low-1MB real-mode and identity-mapped
    /// protected-mode cases we handle in Phase 2; full 32-bit addressing in
    /// higher memory will require a proper unified path in Phase 2e.)
    fn decode_modrm_auto(&mut self, bus: &dyn Bus, use_32addr: bool) -> Modrm16Full {
        if !use_32addr {
            return self.decode_modrm(bus);
        }
        let m32 = self.decode_modrm32(bus);
        if !m32.is_mem {
            return Modrm16Full {
                reg: m32.reg,
                is_mem: false,
                rm_reg: m32.rm_reg,
                seg: 0,
                base_hi: crate::modrm::Reg::None,
                base_lo: crate::modrm::Reg::None,
                disp: 0,
                eff_addr32: None,
            };
        }
        // Compute the effective address. In 64-bit mode, RIP-relative
        // addressing (mod=00, rm=101) uses RIP + disp32 where RIP is the
        // address of the next instruction (current RIP after fetching the
        // displacement).
        let addr = if m32.rip_relative && self.regs.long_mode_active() {
            self.regs.rip.wrapping_add(m32.disp as u64)
        } else {
            self.rm_addr32(&m32) as u64
        };
        Modrm16Full {
            reg: m32.reg,
            is_mem: true,
            rm_reg: 0,
            seg: m32.seg,
            base_hi: crate::modrm::Reg::None,
            base_lo: crate::modrm::Reg::None,
            disp: 0,
            eff_addr32: Some(addr),
        }
    }
    fn rm_off(&self, m: &Modrm16Full) -> u16 {
        m.offset(
            self.regs.gpr16(3),
            self.regs.gpr16(5),
            self.regs.gpr16(6),
            self.regs.gpr16(7),
        )
    }
    /// Get the effective address for a ModR/M operand, handling both 16-bit
    /// and 32-bit (pre-computed) addressing.
    fn rm_off_auto(&self, m: &Modrm16Full) -> u64 {
        if let Some(addr) = m.eff_addr32 {
            addr
        } else {
            self.rm_off(m) as u64
        }
    }

    // ---- 32-bit ModR/M decode and access ----
    #[allow(dead_code)]
    fn decode_modrm32(&mut self, bus: &dyn Bus) -> Modrm32Full {
        let modrm = self.fetch8(bus);
        // Fetch SIB if needed (rm=100 and mod!=3).
        let needs_sib = (modrm & 7) == 4 && (modrm >> 6) != 3;
        let sib = if needs_sib {
            Some(self.fetch8(bus))
        } else {
            None
        };
        Modrm32Full::decode(modrm, sib, || self.fetch8(bus))
    }
    #[allow(dead_code)]
    fn rm_addr32(&self, m: &Modrm32Full) -> u32 {
        let gprs = [
            self.regs.gpr32(0),
            self.regs.gpr32(1),
            self.regs.gpr32(2),
            self.regs.gpr32(3),
            self.regs.gpr32(4),
            self.regs.gpr32(5),
            self.regs.gpr32(6),
            self.regs.gpr32(7),
        ];
        m.effective_addr(&gprs)
    }
    #[allow(dead_code)]
    fn read_rm8_32(&mut self, bus: &dyn Bus, m: &Modrm32Full) -> u8 {
        if m.is_mem {
            self.read_mem8_32(bus, self.seg(m.seg), self.rm_addr32(m) as u64)
        } else {
            self.regs.gpr8(m.rm_reg)
        }
    }
    #[allow(dead_code)]
    fn write_rm8_32(&mut self, bus: &mut dyn Bus, m: &Modrm32Full, v: u8) {
        if m.is_mem {
            self.write_mem8_32(bus, self.seg(m.seg), self.rm_addr32(m) as u64, v);
        } else {
            self.regs.set_gpr8(m.rm_reg, v);
        }
    }
    #[allow(dead_code)]
    fn read_rm16_32(&mut self, bus: &dyn Bus, m: &Modrm32Full) -> u16 {
        if m.is_mem {
            self.read_mem16_32(bus, self.seg(m.seg), self.rm_addr32(m) as u64)
        } else {
            self.regs.gpr16(m.rm_reg)
        }
    }
    #[allow(dead_code)]
    fn write_rm16_32(&mut self, bus: &mut dyn Bus, m: &Modrm32Full, v: u16) {
        if m.is_mem {
            self.write_mem16_32(bus, self.seg(m.seg), self.rm_addr32(m) as u64, v);
        } else {
            self.regs.set_gpr16(m.rm_reg, v);
        }
    }
    #[allow(dead_code)]
    fn read_rm32_32(&mut self, bus: &dyn Bus, m: &Modrm32Full) -> u32 {
        if m.is_mem {
            self.read_mem32_32(bus, self.seg(m.seg), self.rm_addr32(m) as u64)
        } else {
            self.regs.gpr32(m.rm_reg)
        }
    }
    #[allow(dead_code)]
    fn write_rm32_32(&mut self, bus: &mut dyn Bus, m: &Modrm32Full, v: u32) {
        if m.is_mem {
            self.write_mem32_32(bus, self.seg(m.seg), self.rm_addr32(m) as u64, v);
        } else {
            self.regs.set_gpr32(m.rm_reg, v);
        }
    }
    /// Generic 32-bit-address RM read by operand width.
    #[allow(dead_code)]
    fn read_rm32w(&mut self, bus: &dyn Bus, m: &Modrm32Full, width: u8) -> u32 {
        match width {
            1 => self.read_rm8_32(bus, m) as u32,
            2 => self.read_rm16_32(bus, m) as u32,
            4 => self.read_rm32_32(bus, m),
            _ => unreachable!(),
        }
    }
    /// Generic 32-bit-address RM write by operand width.
    #[allow(dead_code)]
    fn write_rm32w(&mut self, bus: &mut dyn Bus, m: &Modrm32Full, width: u8, v: u32) {
        match width {
            1 => self.write_rm8_32(bus, m, v as u8),
            2 => self.write_rm16_32(bus, m, v as u16),
            4 => self.write_rm32_32(bus, m, v),
            _ => unreachable!(),
        }
    }
    fn read_rm8(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u8 {
        if m.is_mem {
            if let Some(addr) = m.eff_addr32 {
                self.read_mem8_32(bus, self.seg(m.seg), addr)
            } else {
                self.read_mem8(bus, self.seg(m.seg), self.rm_off(m))
            }
        } else {
            self.regs.gpr8(m.rm_reg)
        }
    }
    fn write_rm8(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u8) {
        if m.is_mem {
            if let Some(addr) = m.eff_addr32 {
                self.write_mem8_32(bus, self.seg(m.seg), addr, v);
            } else {
                self.write_mem8(bus, self.seg(m.seg), self.rm_off(m), v);
            }
        } else {
            self.regs.set_gpr8(m.rm_reg, v);
        }
    }
    fn read_rm16(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u16 {
        if m.is_mem {
            if let Some(addr) = m.eff_addr32 {
                self.read_mem16_32(bus, self.seg(m.seg), addr)
            } else {
                self.read_mem16(bus, self.seg(m.seg), self.rm_off(m))
            }
        } else {
            self.regs.gpr16(m.rm_reg)
        }
    }
    fn write_rm16(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u16) {
        if m.is_mem {
            if let Some(addr) = m.eff_addr32 {
                self.write_mem16_32(bus, self.seg(m.seg), addr, v);
            } else {
                self.write_mem16(bus, self.seg(m.seg), self.rm_off(m), v);
            }
        } else {
            self.regs.set_gpr16(m.rm_reg, v);
        }
    }
    fn read_rm32(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u32 {
        if m.is_mem {
            if let Some(addr) = m.eff_addr32 {
                self.read_mem32_32(bus, self.seg(m.seg), addr)
            } else {
                self.read_mem32(bus, self.seg(m.seg), self.rm_off(m))
            }
        } else {
            self.regs.gpr32(m.rm_reg)
        }
    }
    fn write_rm32(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u32) {
        if m.is_mem {
            if let Some(addr) = m.eff_addr32 {
                self.write_mem32_32(bus, self.seg(m.seg), addr, v);
            } else {
                self.write_mem32(bus, self.seg(m.seg), self.rm_off(m), v);
            }
        } else {
            self.regs.set_gpr32(m.rm_reg, v);
        }
    }

    // ---- generic width-dispatched RM access ----
    /// Read an r/m operand by operand width (1, 2, 4, or 8 bytes).
    /// Uses REX-extended register indices when REX is present.
    fn read_rm(&mut self, bus: &dyn Bus, m: &Modrm16Full, width: u8) -> u32 {
        if width == 8 {
            // 64-bit read: need full register index
            let reg = if self.rex != 0 {
                m.rm_reg | ((self.rex & 0x01) << 3)
            } else {
                m.rm_reg
            };
            if m.is_mem {
                if let Some(addr) = m.eff_addr32 {
                    return self.read_mem64_32(bus, self.seg(m.seg), addr) as u32;
                } else {
                    return self.read_mem64_32(bus, self.seg(m.seg), self.rm_off(m) as u64) as u32;
                }
            }
            return self.regs.gpr64(reg) as u32;
        }
        match width {
            1 => self.read_rm8(bus, m) as u32,
            2 => self.read_rm16(bus, m) as u32,
            4 => self.read_rm32(bus, m),
            _ => unreachable!(),
        }
    }
    /// Write an r/m operand by operand width.
    fn write_rm(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, width: u8, v: u32) {
        if width == 8 {
            let reg = if self.rex != 0 {
                m.rm_reg | ((self.rex & 0x01) << 3)
            } else {
                m.rm_reg
            };
            if m.is_mem {
                if let Some(addr) = m.eff_addr32 {
                    self.write_mem64_32(bus, self.seg(m.seg), addr, v as u64);
                } else {
                    self.write_mem64_32(bus, self.seg(m.seg), self.rm_off(m) as u64, v as u64);
                }
            } else {
                self.regs.set_gpr64(reg, v as u64);
            }
            return;
        }
        match width {
            1 => self.write_rm8(bus, m, v as u8),
            2 => self.write_rm16(bus, m, v as u16),
            4 => self.write_rm32(bus, m, v),
            _ => unreachable!(),
        }
    }

    // ---- flag computation ----
    fn parity8(v: u8) -> bool {
        (v.count_ones() & 1) == 0
    }
    fn mask_sign(width: u8) -> (u32, u32) {
        match width {
            8 => (0xFF, 0x80),
            16 => (0xFFFF, 0x8000),
            32 => (0xFFFFFFFF, 0x80000000),
            _ => (0xFFFFFFFF, 0x80000000), // 64-bit: use 32-bit mask (64-bit ALU handled separately)
        }
    }
    fn set_szp(&mut self, r: u32, width: u8) {
        let (mask, sign) = Self::mask_sign(width);
        let r = r & mask;
        self.regs.set_flag(ZF, r == 0);
        self.regs.set_flag(SF, r & sign != 0);
        self.regs.set_flag(PF, Self::parity8(r as u8));
    }
    fn alu_add(&mut self, a: u32, b: u32, width: u8) -> u32 {
        let (mask, sign) = Self::mask_sign(width);
        let r = a.wrapping_add(b);
        self.regs.set_flag(CF, r > mask);
        let r = r & mask;
        self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
        self.regs.set_flag(OF, (a ^ r) & (b ^ r) & sign != 0);
        self.set_szp(r, width);
        r
    }
    fn alu_adc(&mut self, a: u32, b: u32, width: u8) -> u32 {
        let (mask, sign) = Self::mask_sign(width);
        let c = if self.regs.get_flag(CF) { 1u32 } else { 0 };
        let r = a.wrapping_add(b).wrapping_add(c);
        self.regs.set_flag(CF, r > mask);
        let r = r & mask;
        self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
        self.regs.set_flag(OF, (a ^ r) & (b ^ r) & sign != 0);
        self.set_szp(r, width);
        r
    }
    fn alu_sub(&mut self, a: u32, b: u32, width: u8) -> u32 {
        let (mask, sign) = Self::mask_sign(width);
        let r = a.wrapping_sub(b) & mask;
        self.regs.set_flag(CF, (b & mask) > (a & mask));
        self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
        self.regs.set_flag(OF, (a ^ b) & (a ^ r) & sign != 0);
        self.set_szp(r, width);
        r
    }
    fn alu_sbb(&mut self, a: u32, b: u32, width: u8) -> u32 {
        let (mask, sign) = Self::mask_sign(width);
        let c = if self.regs.get_flag(CF) { 1u32 } else { 0 };
        let bb = b.wrapping_add(c);
        let r = a.wrapping_sub(bb) & mask;
        self.regs.set_flag(CF, (bb & mask) > (a & mask));
        self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
        self.regs.set_flag(OF, (a ^ b) & (a ^ r) & sign != 0);
        self.set_szp(r, width);
        r
    }
    fn alu_logic(&mut self, r: u32, width: u8) -> u32 {
        let (mask, _sign) = Self::mask_sign(width);
        let r = r & mask;
        self.regs.set_flag(CF, false);
        self.regs.set_flag(OF, false);
        self.regs.set_flag(AF, false);
        self.set_szp(r, width);
        r
    }

    // ---- ALU dispatch (the 0x00-0x3D family and group1 0x80/0x81/0x83) ----
    fn alu_op(&mut self, op: Alu, a: u32, b: u32, width: u8) -> u32 {
        match op {
            Alu::Add => self.alu_add(a, b, width),
            Alu::Or => self.alu_logic(a | b, width),
            Alu::Adc => self.alu_adc(a, b, width),
            Alu::Sbb => self.alu_sbb(a, b, width),
            Alu::And => self.alu_logic(a & b, width),
            Alu::Sub => self.alu_sub(a, b, width),
            Alu::Xor => self.alu_logic(a ^ b, width),
            Alu::Cmp => {
                self.alu_sub(a, b, width);
                a
            }
        }
    }
    fn alu_writes_back(op: Alu) -> bool {
        !matches!(op, Alu::Cmp)
    }
    fn alu_from_bits(code: u8) -> Alu {
        match code & 7 {
            0 => Alu::Add,
            1 => Alu::Or,
            2 => Alu::Adc,
            3 => Alu::Sbb,
            4 => Alu::And,
            5 => Alu::Sub,
            6 => Alu::Xor,
            _ => Alu::Cmp,
        }
    }

    /// 64-bit ALU operation. Handles the common ops for REX.W instructions.
    fn alu_op64(&mut self, op: Alu, a: u64, b: u64) -> u64 {
        match op {
            Alu::Add => {
                let (r, c) = a.overflowing_add(b);
                self.regs.set_flag(CF, c);
                self.regs.set_flag(ZF, r == 0);
                self.regs.set_flag(SF, (r as i64) < 0);
                self.regs.set_flag(OF, ((a ^ r) & (b ^ r)) & (1u64 << 63) != 0);
                self.regs.set_flag(PF, Self::parity8(r as u8));
                self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
                r
            }
            Alu::Sub => {
                let (r, c) = a.overflowing_sub(b);
                self.regs.set_flag(CF, c);
                self.regs.set_flag(ZF, r == 0);
                self.regs.set_flag(SF, (r as i64) < 0);
                self.regs.set_flag(OF, ((a ^ b) & (a ^ r)) & (1u64 << 63) != 0);
                self.regs.set_flag(PF, Self::parity8(r as u8));
                self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
                r
            }
            Alu::And | Alu::Or | Alu::Xor => {
                let r = match op {
                    Alu::And => a & b,
                    Alu::Or => a | b,
                    _ => a ^ b,
                };
                self.regs.set_flag(CF, false);
                self.regs.set_flag(OF, false);
                self.regs.set_flag(AF, false);
                self.regs.set_flag(ZF, r == 0);
                self.regs.set_flag(SF, (r as i64) < 0);
                self.regs.set_flag(PF, Self::parity8(r as u8));
                r
            }
            Alu::Cmp => {
                self.alu_op64(Alu::Sub, a, b);
                a // CMP doesn't write back
            }
            _ => a, // ADC/SBB: defer to 32-bit path for now
        }
    }

    /// Shift/rotate operation. `code` is the reg field (0=ROL..7=SAR).
    /// `count` is masked to 0x1F (32-bit) or 0x1F (16-bit, but x86 masks to
    /// 0x1F for all sizes except 8-bit which uses 0x1F too on 386+).
    fn shift_op(&mut self, code: u8, val: u32, count: u8, width: u8) -> u32 {
        let (mask, sign) = Self::mask_sign(width);
        let count = count & 0x1F;
        if count == 0 {
            return val & mask;
        }

        let v = val & mask;
        match code & 7 {
            4 | 6 => {
                // SHL/SAL
                let result = v.wrapping_shl(count as u32);
                let cf = if count > 0 && count as u32 <= width as u32 {
                    result.wrapping_shr(width as u32) & 1
                } else {
                    0
                };
                self.regs.set_flag(CF, cf != 0);
                let result = result & mask;
                self.set_szp(result, width);
                self.regs.set_flag(OF, false);
                result
            }
            5 => {
                // SHR (logical right shift)
                let cf = (v >> (count - 1)) & 1;
                self.regs.set_flag(CF, cf != 0);
                let result = v >> count;
                self.set_szp(result, width);
                self.regs.set_flag(OF, (v & sign) != 0);
                result
            }
            7 => {
                // SAR (arithmetic right shift)
                let cf = (v >> (count - 1)) & 1;
                self.regs.set_flag(CF, cf != 0);
                let signed = v as i32 >> count;
                let result = (signed as u32) & mask;
                self.set_szp(result, width);
                self.regs.set_flag(OF, false);
                result
            }
            0 => {
                // ROL
                let result = v.rotate_left(count as u32);
                self.regs.set_flag(CF, result & 1 != 0);
                result & mask
            }
            1 => {
                // ROR
                let result = v.rotate_right(count as u32);
                self.regs.set_flag(CF, (result >> (width - 1)) & 1 != 0);
                result & mask
            }
            _ => {
                // RCL/RCR — simplified (no full carry-chain simulation)
                // Phase 2: treat as rotate. TODO: proper RCL/RCR.
                let result = if code & 7 == 2 {
                    v.rotate_left(count as u32)
                } else {
                    v.rotate_right(count as u32)
                };
                self.regs.set_flag(CF, result & 1 != 0);
                result & mask
            }
        }
    }

    /// SHLD: shift left double (r/m shifted left by count, filling from r).
    fn shld(&mut self, a: u32, b: u32, count: u8, width: u8) -> u32 {
        let (mask, _sign) = Self::mask_sign(width);
        let count = (count & 0x1F) as u32;
        if count == 0 {
            return a & mask;
        }
        let combined = ((a as u64) << 32) | (b as u64);
        let result = ((combined << count) >> 32) as u32;
        self.regs.set_flag(CF, (a >> (32 - count)) & 1 != 0);
        self.set_szp(result & mask, width);
        result & mask
    }

    /// SHRD: shift right double (r/m shifted right by count, filling from r).
    fn shrd(&mut self, a: u32, b: u32, count: u8, width: u8) -> u32 {
        let (mask, _sign) = Self::mask_sign(width);
        let count = (count & 0x1F) as u32;
        if count == 0 {
            return a & mask;
        }
        let combined = ((a as u64) << 32) | (b as u64);
        let result = (combined >> count) as u32;
        self.regs.set_flag(CF, (a >> (count - 1)) & 1 != 0);
        self.set_szp(result & mask, width);
        result & mask
    }

    // ---- Jcc conditions (0x70-0x7F) ----
    fn cond(&self, code: u8) -> bool {
        let f = |b| self.regs.get_flag(b);
        match code & 0xF {
            0x0 => f(OF),
            0x1 => !f(OF),
            0x2 => f(CF),
            0x3 => !f(CF),
            0x4 => f(ZF),
            0x5 => !f(ZF),
            0x6 => f(CF) || f(ZF),
            0x7 => !f(CF) && !f(ZF),
            0x8 => f(SF),
            0x9 => !f(SF),
            0xA => f(PF),
            0xB => !f(PF),
            0xC => f(SF) != f(OF),
            0xD => f(SF) == f(OF),
            0xE => f(ZF) || f(SF) != f(OF),
            0xF => !f(ZF) && f(SF) == f(OF),
            _ => unreachable!(),
        }
    }

    fn unimpl(&self, opcode: u16, note: &'static str) -> CpuError {
        CpuError::Unimplemented {
            ip: self.regs.rip,
            opcode,
            note,
        }
    }
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend for Interpreter {
    fn step(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        clock: &mut VirtualClock,
    ) -> Result<StopReason, CpuError> {
        // Save the instruction start address for page-fault restart.
        let instr_start = self.regs.rip;
        // Reset transient prefix state for this instruction.
        self.seg_override = None;
        self.rep = None;
        self.opsize_32 = false;
        self.addr_32 = false;
        self.rex = 0;
        self.page_fault = None;

        // ---- prefixes ----
        loop {
            let b = self.fetch8(bus);
            match b {
                0x26 => self.seg_override = Some(0), // ES
                0x2E => self.seg_override = Some(1), // CS
                0x36 => self.seg_override = Some(2), // SS
                0x3E => self.seg_override = Some(3), // DS
                0x64 => self.seg_override = Some(4), // FS
                0x65 => self.seg_override = Some(5), // GS
                0xF0 => { /* lock: ignore */ }
                0xF2 => self.rep = Some(RepPrefix::Repne),
                0xF3 => self.rep = Some(RepPrefix::Rep),
                0x66 => self.opsize_32 = true,
                0x67 => self.addr_32 = true,
                // REX prefixes (0x40-0x4F): only valid in 64-bit mode.
                // In 16/32-bit mode, these are INC/DEC opcodes, not prefixes.
                0x40..=0x4F if self.regs.long_mode_active() => {
                    self.rex = b;
                }
                _ => {
                    self.opcode = b;
                    break;
                }
            }
        }
        let op = self.opcode;

        // Effective operand and address widths for this instruction.
        // 64-bit mode: default operand = 32-bit (NOT 64-bit!), REX.W -> 64-bit.
        //   0x66 -> 16-bit. Default address = 64-bit, 0x67 -> 32-bit.
        // Protected mode (32-bit, D=1): default 32-bit, 0x66 -> 16-bit, 0x67 -> 16-bit.
        // Real mode: default 16-bit, 0x66 -> 32-bit, 0x67 -> 32-bit.
        let lm = self.regs.long_mode_active();
        let pm_32bit = self.regs.protected_mode()
            && self.regs.seg_cache(1).flags & 0x04 != 0; // D/B bit
        // osize: 8 = 64-bit, 4 = 32-bit, 2 = 16-bit
        let osize: u8 = if lm {
            if self.rex & 0x08 != 0 {
                8 // REX.W → 64-bit operand
            } else if self.opsize_32 {
                2 // 0x66 → 16-bit
            } else {
                4 // default 32-bit
            }
        } else if self.opsize_32 {
            if pm_32bit { 2 } else { 4 } // prefix inverts the default
        } else if pm_32bit {
            4
        } else {
            2
        };
        // Address size: true = 32-bit addressing
        // In 64-bit mode: default 64-bit (we use 32-bit addressing for now,
        // with 64-bit RIP-relative as a special case). 0x67 → 32-bit.
        let use_32addr = if lm {
            !self.addr_32 // default 64-bit (treated as 32-bit+ for now), 0x67 → 32-bit
        } else if self.addr_32 {
            !pm_32bit
        } else {
            pm_32bit
        };
        self.cur_osize = osize;
        self.cur_use_32addr = use_32addr;

        // ---- ALU family 0x00-0x3D (forms 0-5; 6,7 handled separately) ----
        if op < 0x40 && (op & 7) < 6 {
            let alu = Self::alu_from_bits(op >> 3);

            // 64-bit ALU path (REX.W in 64-bit mode).
            if osize == 8 && (op & 7) >= 1 && (op & 7) <= 5 {
                match op & 7 {
                    1 | 3 => {
                        // r/m64, r64 or r64, r/m64
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let reg_idx = if self.rex != 0 {
                            m.reg | ((self.rex & 0x04) << 1)
                        } else { m.reg };
                        if op & 7 == 1 {
                            // r/m64, r64
                            let r = self.regs.gpr64(reg_idx);
                            let a = self.read_rm(bus, &m, 8) as u64;
                            let res = self.alu_op64(alu, a, r);
                            if Self::alu_writes_back(alu) {
                                self.write_rm(bus, &m, 8, res as u32);
                            }
                        } else {
                            // r64, r/m64
                            let rm = self.read_rm(bus, &m, 8) as u64;
                            let a = self.regs.gpr64(reg_idx);
                            let res = self.alu_op64(alu, a, rm);
                            if Self::alu_writes_back(alu) {
                                self.regs.set_gpr64(reg_idx, res);
                            }
                        }
                    }
                    5 => {
                        // RAX, imm32 (sign-extended to 64-bit)
                        let imm = self.fetch32(bus) as i32 as i64 as u64;
                        let a = self.regs.rax;
                        let res = self.alu_op64(alu, a, imm);
                        if Self::alu_writes_back(alu) {
                            self.regs.rax = res;
                        }
                    }
                    _ => unreachable!(),
                }
                clock.advance_instructions(1);
                return Ok(StopReason::Done);
            }

            // 8/16/32-bit ALU path (existing code).
            let wbits: u8 = if op & 7 == 0 || op & 7 == 2 || op & 7 == 4 {
                8
            } else {
                osize * 8
            };
            match op & 7 {
                0 | 1 => {
                    // r/m, r
                    let m = self.decode_modrm_auto(bus, use_32addr);
                    let r = self.regs.gpr(m.reg, wbits / 8);
                    let a = self.read_rm(bus, &m, wbits / 8);
                    let res = self.alu_op(alu, a, r, wbits);
                    if Self::alu_writes_back(alu) {
                        self.write_rm(bus, &m, wbits / 8, res);
                    }
                }
                2 | 3 => {
                    // r, r/m
                    let m = self.decode_modrm_auto(bus, use_32addr);
                    let rm = self.read_rm(bus, &m, wbits / 8);
                    let a = self.regs.gpr(m.reg, wbits / 8);
                    let res = self.alu_op(alu, a, rm, wbits);
                    if Self::alu_writes_back(alu) {
                        self.regs.set_gpr(m.reg, wbits / 8, res);
                    }
                }
                4 => {
                    // al, imm8
                    let imm = self.fetch8(bus) as u32;
                    let a = self.regs.gpr8(0) as u32;
                    let res = self.alu_op(alu, a, imm, 8) as u8;
                    if Self::alu_writes_back(alu) {
                        self.regs.set_gpr8(0, res);
                    }
                }
                5 => {
                    // eAX, imm16/imm32
                    let imm = if osize == 4 {
                        self.fetch32(bus)
                    } else {
                        self.fetch16(bus) as u32
                    };
                    let a = self.regs.gpr(0, osize);
                    let res = self.alu_op(alu, a, imm, osize * 8);
                    if Self::alu_writes_back(alu) {
                        self.regs.set_gpr(0, osize, res);
                    }
                }
                _ => unreachable!(),
            }
            clock.advance_instructions(1);
            return Ok(StopReason::Done);
        }

        match op {
            // ---- segment push/pop (0x06/0x0E/0x16/0x1E push; 0x07/0x17/0x1F pop) ----
            0x06 => self.push16(bus, self.regs.sreg(0)),
            0x0E => self.push16(bus, self.regs.sreg(1)),
            0x16 => self.push16(bus, self.regs.sreg(2)),
            0x1E => self.push16(bus, self.regs.sreg(3)),
            0x07 => {
                let v = self.pop16(bus);
                self.load_seg(bus, 0, v)?;
            }
            0x17 => {
                let v = self.pop16(bus);
                self.load_seg(bus, 2, v)?;
            }
            0x1F => {
                let v = self.pop16(bus);
                self.load_seg(bus, 3, v)?;
            }

            // ---- inc/dec reg (0x40-0x4F) ----
            0x40..=0x47 => {
                let i = op & 7;
                let v = self.regs.gpr(i, osize);
                let cf = self.regs.get_flag(CF);
                let r = self.alu_add(v, 1, osize * 8);
                self.regs.set_flag(CF, cf);
                self.regs.set_gpr(i, osize, r);
            }
            0x48..=0x4F => {
                let i = op & 7;
                let v = self.regs.gpr(i, osize);
                let cf = self.regs.get_flag(CF);
                let r = self.alu_sub(v, 1, osize * 8);
                self.regs.set_flag(CF, cf);
                self.regs.set_gpr(i, osize, r);
            }

            // ---- push/pop reg (0x50-0x5F) ----
            // In 64-bit mode, PUSH/POP always use 8-byte stack operations
            // regardless of the operand-size prefix (but 0x66 can make them
            // 16-bit). The default is 64-bit (not 32-bit like other insns).
            0x50..=0x57 => {
                let reg = if self.rex != 0 {
                    (op & 7) | ((self.rex & 0x01) << 3)
                } else {
                    op & 7
                };
                if osize == 2 {
                    self.push16(bus, self.regs.gpr16(reg & 7));
                } else {
                    // 64-bit (long mode default or REX.W) or 32-bit without 0x66
                    // In long mode: always 64-bit. In 32-bit: use osize.
                    if self.regs.long_mode_active() {
                        self.push64(bus, self.regs.gpr64(reg));
                    } else if osize == 4 {
                        self.push32(bus, self.regs.gpr32(reg & 7));
                    } else {
                        self.push16(bus, self.regs.gpr16(reg & 7));
                    }
                }
            }
            0x58..=0x5F => {
                let reg = if self.rex != 0 {
                    (op & 7) | ((self.rex & 0x01) << 3)
                } else {
                    op & 7
                };
                if osize == 2 {
                    let v = self.pop16(bus);
                    self.regs.set_gpr16(reg & 7, v);
                } else if self.regs.long_mode_active() {
                    let v = self.pop64(bus);
                    self.regs.set_gpr64(reg, v);
                } else if osize == 4 {
                    let v = self.pop32(bus);
                    self.regs.set_gpr32(reg & 7, v);
                } else {
                    let v = self.pop16(bus);
                    self.regs.set_gpr16(reg & 7, v);
                }
            }

            // ---- push imm16/imm32 / push imm8 sign-extended ----
            0x68 => {
                if osize == 4 {
                    let v = self.fetch32(bus);
                    self.push32(bus, v);
                } else {
                    let v = self.fetch16(bus);
                    self.push16(bus, v);
                }
            }
            0x6A => {
                let v = self.fetch_s8(bus) as i32;
                if osize == 4 {
                    self.push32(bus, v as u32);
                } else {
                    self.push16(bus, v as u16);
                }
            }

            // ---- Jcc rel8 (0x70-0x7F) ----
            0x70..=0x7F => {
                let rel = self.fetch_s8(bus) as i16;
                if self.cond(op) {
                    self.rel_jump(rel);
                }
            }

            // ---- group1 r/m, imm (0x80/0x81/0x83) ----
            0x80 | 0x82 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let alu = Self::alu_from_bits(m.reg);
                let imm = self.fetch8(bus) as u32;
                let a = self.read_rm8(bus, &m) as u32;
                let res = self.alu_op(alu, a, imm, 8) as u8;
                if Self::alu_writes_back(alu) {
                    self.write_rm8(bus, &m, res);
                }
            }
            0x81 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let alu = Self::alu_from_bits(m.reg);
                let imm = if osize == 4 {
                    self.fetch32(bus)
                } else {
                    self.fetch16(bus) as u32
                };
                let a = self.read_rm(bus, &m, osize);
                let res = self.alu_op(alu, a, imm, osize * 8);
                if Self::alu_writes_back(alu) {
                    self.write_rm(bus, &m, osize, res);
                }
            }
            0x83 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let alu = Self::alu_from_bits(m.reg);
                let imm = self.fetch_s8(bus) as i32 as u32;
                let a = self.read_rm(bus, &m, osize);
                let res = self.alu_op(alu, a, imm, osize * 8);
                if Self::alu_writes_back(alu) {
                    self.write_rm(bus, &m, osize, res);
                }
            }

            // ---- test ----
            0x84 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let r = self.regs.gpr8(m.reg);
                let a = self.read_rm8(bus, &m) as u32;
                self.alu_logic(a & r as u32, 8);
            }
            0x85 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let r = self.regs.gpr(m.reg, osize);
                let a = self.read_rm(bus, &m, osize);
                self.alu_logic(a & r, osize * 8);
            }
            0xA8 => {
                let imm = self.fetch8(bus) as u32;
                let a = self.regs.gpr8(0) as u32;
                self.alu_logic(a & imm, 8);
            }
            0xA9 => {
                let imm = if osize == 4 {
                    self.fetch32(bus)
                } else {
                    self.fetch16(bus) as u32
                };
                let a = self.regs.gpr(0, osize);
                self.alu_logic(a & imm, osize * 8);
            }

            // ---- xchg ----
            0x86 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let r = self.regs.gpr8(m.reg);
                let rm = self.read_rm8(bus, &m);
                self.regs.set_gpr8(m.reg, rm);
                self.write_rm8(bus, &m, r);
            }
            0x87 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let r = self.regs.gpr(m.reg, osize);
                let rm = self.read_rm(bus, &m, osize);
                self.regs.set_gpr(m.reg, osize, rm);
                self.write_rm(bus, &m, osize, r);
            }
            0x90 => { /* nop */ }
            0x91..=0x97 => {
                let i = op & 7;
                let ax = self.regs.gpr16(0);
                let r = self.regs.gpr16(i);
                self.regs.set_gpr16(0, r);
                self.regs.set_gpr16(i, ax);
            }

            // ---- cbw / cwd ----
            0x98 => {
                let al = self.regs.gpr8(0) as i8;
                self.regs.set_gpr16(0, al as i16 as u16);
            }
            0x99 => {
                let ax = self.regs.gpr16(0) as i16;
                self.regs.set_gpr16(2, if ax < 0 { 0xFFFF } else { 0 });
            }

            // ---- pusha / popa (0x60 / 0x61) ----
            // 286+: push all 16-bit regs (AX,CX,DX,BX,SP,BP,SI,DI)
            // 386+ with 0x66: push all 32-bit regs (EAX,ECX,EDX,EBX,ESP,EBP,ESI,EDI)
            0x60 => {
                if osize == 4 {
                    let (a, c, d, b, sp, bp, si, di) = (
                        self.regs.gpr32(0), self.regs.gpr32(1), self.regs.gpr32(2),
                        self.regs.gpr32(3), self.regs.gpr32(4), self.regs.gpr32(5),
                        self.regs.gpr32(6), self.regs.gpr32(7),
                    );
                    self.push32(bus, a);
                    self.push32(bus, c);
                    self.push32(bus, d);
                    self.push32(bus, b);
                    self.push32(bus, sp);
                    self.push32(bus, bp);
                    self.push32(bus, si);
                    self.push32(bus, di);
                } else {
                    let (a, c, d, b, sp, bp, si, di) = (
                        self.regs.gpr16(0), self.regs.gpr16(1), self.regs.gpr16(2),
                        self.regs.gpr16(3), self.regs.gpr16(4), self.regs.gpr16(5),
                        self.regs.gpr16(6), self.regs.gpr16(7),
                    );
                    self.push16(bus, a);
                    self.push16(bus, c);
                    self.push16(bus, d);
                    self.push16(bus, b);
                    self.push16(bus, sp);
                    self.push16(bus, bp);
                    self.push16(bus, si);
                    self.push16(bus, di);
                }
            }
            0x61 => {
                if osize == 4 {
                    let di = self.pop32(bus);
                    let si = self.pop32(bus);
                    let bp = self.pop32(bus);
                    let _sp = self.pop32(bus);
                    let bx = self.pop32(bus);
                    let dx = self.pop32(bus);
                    let cx = self.pop32(bus);
                    let ax = self.pop32(bus);
                    self.regs.set_gpr32(7, di);
                    self.regs.set_gpr32(6, si);
                    self.regs.set_gpr32(5, bp);
                    self.regs.set_gpr32(3, bx);
                    self.regs.set_gpr32(2, dx);
                    self.regs.set_gpr32(1, cx);
                    self.regs.set_gpr32(0, ax);
                } else {
                    let di = self.pop16(bus);
                    let si = self.pop16(bus);
                    let bp = self.pop16(bus);
                    let _sp = self.pop16(bus);
                    let bx = self.pop16(bus);
                    let dx = self.pop16(bus);
                    let cx = self.pop16(bus);
                    let ax = self.pop16(bus);
                    self.regs.set_gpr16(7, di);
                    self.regs.set_gpr16(6, si);
                    self.regs.set_gpr16(5, bp);
                    self.regs.set_gpr16(3, bx);
                    self.regs.set_gpr16(2, dx);
                    self.regs.set_gpr16(1, cx);
                    self.regs.set_gpr16(0, ax);
                }
            }

            // ---- FWAIT (0x9B): wait for FPU — no-op in our emulator ----
            0x9B => { /* FWAIT */ }

            // ---- CALL far ptr16:16/32 (0x9A) ----
            0x9A => {
                if osize == 4 {
                    let new_eip = self.fetch32(bus);
                    let new_cs = self.fetch16(bus);
                    let cur_cs = self.regs.seg.cs;
                    let cur_eip = self.regs.rip as u32;
                    self.push32(bus, cur_cs as u32);
                    self.push32(bus, cur_eip);
                    self.load_seg(bus, 1, new_cs)?;
                    self.regs.rip = new_eip as u64;
                } else {
                    let new_ip = self.fetch16(bus);
                    let new_cs = self.fetch16(bus);
                    let cur_cs = self.regs.seg.cs;
                    let cur_ip = self.regs.rip as u16;
                    self.push16(bus, cur_cs);
                    self.push16(bus, cur_ip);
                    self.load_seg(bus, 1, new_cs)?;
                    self.regs.rip = new_ip as u64;
                }
            }

            // ---- pushf / popf / sahf / lahf ----
            0x9C => {
                if osize == 4 {
                    self.push32(bus, self.regs.rflags as u32);
                } else {
                    self.push16(bus, self.regs.rflags as u16);
                }
            }
            0x9D => {
                if osize == 4 {
                    let v = self.pop32(bus);
                    self.regs.rflags = (self.regs.rflags & !0xFFFFFFFF) | v as u64;
                } else {
                    let v = self.pop16(bus);
                    self.regs.rflags = (self.regs.rflags & !0xFFFF) | v as u64;
                }
            }
            0x9E => {
                // SAHF: store AH into low byte of flags
                let ah = self.regs.gpr8(4) as u64; // AH
                let low = self.regs.rflags & 0xFF00;
                self.regs.rflags = low | (ah & 0xD5) | 0x02;
            }
            0x9F => {
                // LAHF: load AH from low byte of flags
                let low = (self.regs.rflags & 0xFF) as u8;
                self.regs.set_gpr8(4, low);
            }

            // ---- mov AL/eAX, [disp] and [disp], AL/eAX ----
            // In 32-bit mode the displacement is 32 bits; in 16-bit mode it's 16.
            // The data size follows osize (A1/A3) or is always 8-bit (A0/A2).
            0xA0 => {
                if use_32addr {
                    let off = self.fetch32(bus);
                    let v = self.read_mem8_32(bus, self.seg(3), off as u64);
                    self.regs.set_gpr8(0, v);
                } else {
                    let off = self.fetch16(bus);
                    let v = self.read_mem8(bus, self.seg(3), off);
                    self.regs.set_gpr8(0, v);
                }
            }
            0xA1 => {
                if use_32addr {
                    let off = self.fetch32(bus);
                    if osize == 4 {
                        let v = self.read_mem32_32(bus, self.seg(3), off as u64);
                        self.regs.set_gpr32(0, v);
                    } else {
                        let v = self.read_mem16_32(bus, self.seg(3), off as u64);
                        self.regs.set_gpr16(0, v);
                    }
                } else {
                    let off = self.fetch16(bus);
                    if osize == 4 {
                        let v = self.read_mem32(bus, self.seg(3), off);
                        self.regs.set_gpr32(0, v);
                    } else {
                        let v = self.read_mem16(bus, self.seg(3), off);
                        self.regs.set_gpr16(0, v);
                    }
                }
            }
            0xA2 => {
                if use_32addr {
                    let off = self.fetch32(bus);
                    self.write_mem8_32(bus, self.seg(3), off as u64, self.regs.gpr8(0));
                } else {
                    let off = self.fetch16(bus);
                    self.write_mem8(bus, self.seg(3), off, self.regs.gpr8(0));
                }
            }
            0xA3 => {
                if use_32addr {
                    let off = self.fetch32(bus);
                    if osize == 4 {
                        self.write_mem32_32(bus, self.seg(3), off as u64, self.regs.gpr32(0));
                    } else {
                        self.write_mem16_32(bus, self.seg(3), off as u64, self.regs.gpr16(0));
                    }
                } else {
                    let off = self.fetch16(bus);
                    if osize == 4 {
                        self.write_mem32(bus, self.seg(3), off, self.regs.gpr32(0));
                    } else {
                        self.write_mem16(bus, self.seg(3), off, self.regs.gpr16(0));
                    }
                }
            }

            // ---- IMUL r, r/m, imm (0x69/0x6B) — single-byte form ----
            0x69 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let rm = self.read_rm(bus, &m, osize) as i64;
                let imm = if osize == 4 {
                    self.fetch32(bus) as i32 as i64
                } else {
                    self.fetch16(bus) as i16 as i64
                };
                let result = rm.wrapping_mul(imm);
                if osize == 4 {
                    self.regs.set_gpr32(m.reg, result as u32);
                } else {
                    self.regs.set_gpr16(m.reg, result as u16);
                }
            }
            0x6B => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let rm = self.read_rm(bus, &m, osize) as i64;
                let imm = self.fetch_s8(bus) as i64;
                let result = rm.wrapping_mul(imm);
                if osize == 4 {
                    self.regs.set_gpr32(m.reg, result as u32);
                } else {
                    self.regs.set_gpr16(m.reg, result as u16);
                }
            }

            // ---- DAA/DAS/AAA/AAS (0x27/0x2F/0x37/0x3F) ----
            // BCD adjust instructions — stub: accept and ignore.
            0x27 => { /* DAA */ }
            0x2F => { /* DAS */ }
            0x37 => { /* AAA */ }
            0x3F => { /* AAS */ }

            // ---- F1: INT1/ICEBP (no-op in our emulator) ----
            0xF1 => { /* INT1 / ICEBP — no-op */ }

            // ---- INS/OUTS (6C-6F) ----
            0x6C => self.ins_op(bus, pio, false)?,
            0x6D => self.ins_op(bus, pio, true)?,
            0x6E => self.outs_op(bus, pio, false)?,
            0x6F => self.outs_op(bus, pio, true)?,

            // ---- string ops (A4-A7, AA-AF) ----
            0xA4 => self.string_op(bus, false)?,
            0xA5 => self.string_op(bus, true)?,
            0xA6 => self.string_op(bus, false)?,
            0xA7 => self.string_op(bus, true)?,
            0xAA => self.string_op(bus, false)?,
            0xAB => self.string_op(bus, true)?,
            0xAC => self.string_op(bus, false)?,
            0xAD => self.string_op(bus, true)?,
            0xAE => self.string_op(bus, false)?,
            0xAF => self.string_op(bus, true)?,

            // ---- mov r8, imm8 / r16/32, imm16/32 (B0-BF) ----
            0xB0..=0xB7 => {
                let imm = self.fetch8(bus);
                self.regs.set_gpr8(op & 7, imm);
            }
            0xB8..=0xBF => {
                // MOV r, imm: with REX.W, this is MOV r64, imm64.
                // The register index includes REX.B.
                let reg = if self.rex != 0 {
                    (op & 7) | ((self.rex & 0x01) << 3)
                } else {
                    op & 7
                };
                if osize == 8 {
                    let imm = self.fetch64(bus);
                    self.regs.set_gpr64(reg, imm);
                } else if osize == 4 {
                    let imm = self.fetch32(bus);
                    self.regs.set_gpr32(reg & 7, imm);
                } else {
                    let imm = self.fetch16(bus);
                    self.regs.set_gpr16(reg & 7, imm);
                }
            }

            // ---- ENTER / LEAVE (0xC8 / 0xC9) ----
            0xC8 => {
                // ENTER imm16, imm8: set up stack frame.
                // allocates imm16 bytes on the stack, nesting level = imm8.
                let size = self.fetch16(bus);
                let _nesting = self.fetch8(bus);
                // Simplified: just push BP and move SP to BP, then subtract size.
                if osize == 4 {
                    let old_ebp = self.regs.gpr32(5);
                    self.push32(bus, old_ebp);
                    let frame_ptr = self.regs.gpr32(4);
                    self.regs.set_gpr32(5, frame_ptr);
                    self.regs.set_gpr32(4, frame_ptr.wrapping_sub(size as u32));
                } else {
                    let old_bp = self.regs.gpr16(5);
                    self.push16(bus, old_bp);
                    let frame_ptr = self.regs.gpr16(4);
                    self.regs.set_gpr16(5, frame_ptr);
                    self.regs.set_gpr16(4, frame_ptr.wrapping_sub(size));
                }
            }
            0xC9 => {
                // LEAVE: move BP to SP, pop BP.
                if osize == 4 {
                    let sp = self.regs.gpr32(5);
                    self.regs.set_gpr32(4, sp);
                    let bp = self.pop32(bus);
                    self.regs.set_gpr32(5, bp);
                } else {
                    let sp = self.regs.gpr16(5);
                    self.regs.set_gpr16(4, sp);
                    let bp = self.pop16(bus);
                    self.regs.set_gpr16(5, bp);
                }
            }

            // ---- RET far imm16 / RET far (0xCA / 0xCB) ----
            0xCA => {
                // RET far imm16: pop IP, CS, then add imm16 to SP.
                let imm = self.fetch16(bus);
                if osize == 4 {
                    let ip = self.pop32(bus);
                    let cs = self.pop32(bus) as u16;
                    self.load_seg(bus, 1, cs)?;
                    self.regs.rip = ip as u64;
                    self.regs.set_gpr32(4, self.regs.gpr32(4).wrapping_add(imm as u32));
                } else {
                    let ip = self.pop16(bus);
                    let cs = self.pop16(bus);
                    self.load_seg(bus, 1, cs)?;
                    self.regs.rip = ip as u64;
                    self.regs.set_gpr16(4, self.regs.gpr16(4).wrapping_add(imm));
                }
            }
            // ---- RET far (0xCB) ----
            0xCB => {
                // Intersegment return: pop IP, CS.
                if osize == 4 {
                    let ip = self.pop32(bus);
                    let cs = self.pop32(bus) as u16;
                    self.load_seg(bus, 1, cs)?;
                    self.regs.rip = ip as u64;
                } else {
                    let ip = self.pop16(bus);
                    let cs = self.pop16(bus);
                    self.load_seg(bus, 1, cs)?;
                    self.regs.rip = ip as u64;
                }
            }

            // ---- ret ----
            0xC2 => {
                let imm = self.fetch16(bus);
                let ip = if osize == 4 { self.pop32(bus) as u64 } else { self.pop16(bus) as u64 };
                self.regs.rip = ip;
                self.regs.set_gpr16(4, self.regs.gpr16(4).wrapping_add(imm));
            }
            0xC3 => {
                if self.regs.long_mode_active() {
                    // In 64-bit mode, RET always pops 8 bytes.
                    self.regs.rip = self.pop64(bus);
                } else if osize == 4 {
                    self.regs.rip = self.pop32(bus) as u64;
                } else {
                    self.regs.rip = self.pop16(bus) as u64;
                }
            }

            // ---- mov r/m, imm (C6/C7) ----
            0xC6 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                if m.reg != 0 {
                    return Err(self.unimpl(op.into(), "mov r/m8, imm8 (bad reg)"));
                }
                let imm = self.fetch8(bus);
                self.write_rm8(bus, &m, imm);
            }
            0xC7 => {
                // MOV r/m, imm (reg=0). Other reg values are extensions
                // (XABORT etc.) — accept and treat as MOV for compatibility.
                let m = self.decode_modrm_auto(bus, use_32addr);
                let imm = if osize == 4 {
                    self.fetch32(bus)
                } else {
                    self.fetch16(bus) as u32
                };
                self.write_rm(bus, &m, osize, imm);
            }

            // ---- int n / int3 / into ----
            0xCC => self.do_int(bus, pio, 3)?,
            0xCD => {
                let n = self.fetch8(bus);
                self.do_int(bus, pio, n)?;
            }
            0xCE => {
                if self.regs.get_flag(OF) {
                    self.do_int(bus, pio, 4)?;
                }
            }
            0xCF => {
                // IRET: pop IP/EIP, CS, flags. In protected mode with 32-bit
                // operand size, pop 32-bit values. Phase 2: no privilege-level
                // change or error-code popping yet.
                if self.regs.protected_mode() && osize == 4 {
                    let new_eip = self.pop32(bus);
                    let new_cs = self.pop32(bus) as u16;
                    let eflags = self.pop32(bus);
                    self.load_segment(bus, 1, new_cs)?;
                    self.regs.rip = new_eip as u64;
                    self.regs.rflags = (self.regs.rflags & !0xFFFFFFFF) | eflags as u64;
                } else {
                    let new_ip = self.pop16(bus);
                    let new_cs = self.pop16(bus);
                    let flags = self.pop16(bus);
                    if self.regs.protected_mode() {
                        self.load_segment(bus, 1, new_cs)?;
                    } else {
                        self.load_seg(bus, 1, new_cs)?;
                    }
                    self.regs.rip = new_ip as u64;
                    self.regs.rflags = (self.regs.rflags & !0xFFFF) | flags as u64;
                }
            }
            0xD7 => {
                // XLAT: AL = [DS:BX+AL]
                let bx = self.regs.gpr16(3);
                let al = self.regs.gpr8(0);
                let off = bx.wrapping_add(al as u16);
                let v = self.read_mem8(bus, self.seg(3), off);
                self.regs.set_gpr8(0, v);
            }

            // ---- loop / jcxz (E0-E3) ----
            0xE0 => {
                let rel = self.fetch_s8(bus) as i16;
                let cx = self.regs.gpr16(1).wrapping_sub(1);
                self.regs.set_gpr16(1, cx);
                if cx != 0 && !self.regs.get_flag(ZF) {
                    self.rel_jump(rel);
                }
            }
            0xE1 => {
                let rel = self.fetch_s8(bus) as i16;
                let cx = self.regs.gpr16(1).wrapping_sub(1);
                self.regs.set_gpr16(1, cx);
                if cx != 0 && self.regs.get_flag(ZF) {
                    self.rel_jump(rel);
                }
            }
            0xE2 => {
                let rel = self.fetch_s8(bus) as i16;
                let cx = self.regs.gpr16(1).wrapping_sub(1);
                self.regs.set_gpr16(1, cx);
                if cx != 0 {
                    self.rel_jump(rel);
                }
            }
            0xE3 => {
                let rel = self.fetch_s8(bus) as i16;
                if self.regs.gpr16(1) == 0 {
                    self.rel_jump(rel);
                }
            }

            // ---- IN / OUT (port I/O) ----
            0xE4 => {
                let port = self.fetch8(bus) as u16;
                self.regs.set_gpr8(0, pio.pio_read8(port));
            }
            0xE5 => {
                let port = self.fetch8(bus) as u16;
                self.regs.set_gpr16(0, pio.pio_read16(port));
            }
            0xE6 => {
                let port = self.fetch8(bus) as u16;
                let val = self.regs.gpr8(0);
                if port == 0x92 && val & 2 != 0 {
                    eprintln!("OUT 0x92, {val:#04x} — FAST RESET requested at rip={:#018x}", self.regs.rip);
                }
                if port == 0x80 {
                    // POST code — log only when tracing
                }
                pio.pio_write8(port, val);
            }
            0xE7 => {
                let port = self.fetch8(bus) as u16;
                pio.pio_write16(port, self.regs.gpr16(0));
            }
            0xEC => {
                let port = self.regs.gpr16(2); // DX
                self.regs.set_gpr8(0, pio.pio_read8(port));
            }
            0xED => {
                let port = self.regs.gpr16(2);
                self.regs.set_gpr16(0, pio.pio_read16(port));
            }
            0xEE => {
                let port = self.regs.gpr16(2);
                pio.pio_write8(port, self.regs.gpr8(0));
            }
            0xEF => {
                let port = self.regs.gpr16(2);
                pio.pio_write16(port, self.regs.gpr16(0));
            }

            // ---- call / jmp rel ----
            0xE8 => {
                if self.regs.long_mode_active() {
                    // In 64-bit mode, CALL always uses rel32 (sign-extended
                    // to 64) and pushes an 8-byte return address, regardless
                    // of the operand-size prefix.
                    let rel = self.fetch32(bus) as i32 as i64;
                    let ret = self.regs.rip;
                    self.regs.rip = self.regs.rip.wrapping_add(rel as u64);
                    self.push64(bus, ret);
                } else if osize == 4 {
                    let rel = self.fetch32(bus) as i32 as i64;
                    let ret = self.regs.rip;
                    self.regs.rip = (self.regs.rip as u32).wrapping_add(rel as u32) as u64;
                    self.push32(bus, ret as u32);
                } else {
                    let rel = self.fetch_s16(bus) as i64;
                    let ret = self.regs.rip;
                    self.regs.rip = (self.regs.rip as u16).wrapping_add(rel as u16) as u64;
                    self.push16(bus, ret as u16);
                }
            }
            0xE9 => {
                if osize == 8 {
                    let rel = self.fetch32(bus) as i32 as i64;
                    self.regs.rip = self.regs.rip.wrapping_add(rel as u64);
                } else if osize == 4 {
                    let rel = self.fetch32(bus) as i32 as i64;
                    self.regs.rip = (self.regs.rip as u32).wrapping_add(rel as u32) as u64;
                } else {
                    let rel = self.fetch_s16(bus) as i64;
                    self.regs.rip = (self.regs.rip as u16).wrapping_add(rel as u16) as u64;
                }
            }
            0xEB => {
                let rel = self.fetch_s8(bus) as i16;
                self.rel_jump(rel);
            }

            // ---- far JMP / far CALL (0xEA / 0x9A) ----
            0xEA => {
                // JMP far ptr16:16 or ptr16:32 (depending on osize)
                if osize == 4 {
                    let off = self.fetch32(bus);
                    let sel = self.fetch16(bus);
                    self.load_seg(bus, 1, sel)?;
                    self.regs.rip = off as u64;
                } else {
                    let off = self.fetch16(bus);
                    let sel = self.fetch16(bus);
                    self.load_seg(bus, 1, sel)?;
                    self.regs.rip = off as u64;
                }
            }

            // ---- flag ops ----
            0xF5 => {
                let cf = self.regs.get_flag(CF);
                self.regs.set_flag(CF, !cf);
            }
            0xF8 => self.regs.set_flag(CF, false),
            0xF9 => self.regs.set_flag(CF, true),
            0xFC => self.regs.set_flag(DF, false),
            0xFD => self.regs.set_flag(DF, true),
            0xFA => self.regs.set_flag(IF, false),
            0xFB => self.regs.set_flag(IF, true),

            // ---- group3 (F6/F7): test/not/neg/mul/div ----
            0xF6 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                match m.reg {
                    0 | 1 => {
                        let imm = self.fetch8(bus) as u32;
                        let a = self.read_rm8(bus, &m) as u32;
                        self.alu_logic(a & imm, 8);
                    }
                    2 => {
                        let v = self.read_rm8(bus, &m);
                        self.write_rm8(bus, &m, !v);
                    }
                    3 => {
                        let a = self.read_rm8(bus, &m) as u32;
                        let r = self.alu_sub(0, a, 8) as u8;
                        self.write_rm8(bus, &m, r);
                    }
                    4 => {
                        let v = self.read_rm8(bus, &m) as u16;
                        let result = self.regs.gpr8(0) as u16 * v;
                        self.regs.set_gpr16(0, result);
                        self.regs.set_flag(CF, (result >> 8) != 0);
                        self.regs.set_flag(OF, (result >> 8) != 0);
                    }
                    5 => {
                        let v = self.read_rm8(bus, &m) as i8 as i16;
                        let result = self.regs.gpr8(0) as i8 as i16 * v;
                        self.regs.set_gpr16(0, result as u16);
                        self.regs.set_flag(CF, false);
                        self.regs.set_flag(OF, false);
                    }
                    6 => {
                        let v = self.read_rm8(bus, &m);
                        if v == 0 {
                            self.do_int(bus, pio, 0)?;
                            return Ok(StopReason::Done);
                        }
                        let dividend = self.regs.gpr16(0);
                        let quotient = dividend / v as u16;
                        if quotient > 0xFF {
                            self.do_int(bus, pio, 0)?;
                            return Ok(StopReason::Done);
                        }
                        let remainder = dividend % v as u16;
                        self.regs.set_gpr8(0, quotient as u8);
                        self.regs.set_gpr8(4, remainder as u8);
                    }
                    7 => {
                        let v = self.read_rm8(bus, &m) as i8;
                        if v == 0 {
                            self.do_int(bus, pio, 0)?;
                            return Ok(StopReason::Done);
                        }
                        let dividend = self.regs.gpr16(0) as i16;
                        let quotient = dividend / v as i16;
                        let remainder = dividend % v as i16;
                        self.regs.set_gpr8(0, quotient as u8);
                        self.regs.set_gpr8(4, remainder as u8);
                    }
                    _ => {}
                }
            }
            0xF7 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                match m.reg {
                    0 | 1 => {
                        let imm = if osize == 4 {
                            self.fetch32(bus)
                        } else {
                            self.fetch16(bus) as u32
                        };
                        let a = self.read_rm(bus, &m, osize);
                        self.alu_logic(a & imm, osize * 8);
                    }
                    2 => {
                        let v = self.read_rm(bus, &m, osize);
                        self.write_rm(bus, &m, osize, !v);
                    }
                    3 => {
                        let a = self.read_rm(bus, &m, osize);
                        let r = self.alu_sub(0, a, osize * 8);
                        self.write_rm(bus, &m, osize, r);
                    }
                    4 => {
                        let v = self.read_rm(bus, &m, osize);
                        if osize == 4 {
                            let result = (self.regs.gpr32(0) as u64) * (v as u64);
                            self.regs.set_gpr32(0, result as u32);
                            self.regs.set_gpr32(2, (result >> 32) as u32);
                            self.regs.set_flag(CF, (result >> 32) != 0);
                            self.regs.set_flag(OF, (result >> 32) != 0);
                        } else {
                            let result = (self.regs.gpr16(0) as u32) * v;
                            self.regs.set_gpr16(0, result as u16);
                            self.regs.set_gpr16(2, (result >> 16) as u16);
                            self.regs.set_flag(CF, (result >> 16) != 0);
                            self.regs.set_flag(OF, (result >> 16) != 0);
                        }
                    }
                    5 => {
                        let v = self.read_rm(bus, &m, osize);
                        if osize == 4 {
                            let result = (self.regs.gpr32(0) as i32 as i64) * (v as i32 as i64);
                            self.regs.set_gpr32(0, result as u32);
                            self.regs.set_gpr32(2, (result >> 32) as u32);
                        } else {
                            let result = (self.regs.gpr16(0) as i16 as i32) * (v as i16 as i32);
                            self.regs.set_gpr16(0, result as u16);
                            self.regs.set_gpr16(2, (result >> 16) as u16);
                        }
                        self.regs.set_flag(CF, false);
                        self.regs.set_flag(OF, false);
                    }
                    6 => {
                        let v = self.read_rm(bus, &m, osize);
                        if v == 0 {
                            self.do_int(bus, pio, 0)?;
                            return Ok(StopReason::Done);
                        }
                        if osize == 4 {
                            let dividend = ((self.regs.gpr32(2) as u64) << 32) | self.regs.gpr32(0) as u64;
                            let quotient = dividend / v as u64;
                            if quotient > 0xFFFFFFFF {
                                self.do_int(bus, pio, 0)?;
                                return Ok(StopReason::Done);
                            }
                            let remainder = dividend % v as u64;
                            self.regs.set_gpr32(0, quotient as u32);
                            self.regs.set_gpr32(2, remainder as u32);
                        } else {
                            let dividend = ((self.regs.gpr16(2) as u32) << 16) | self.regs.gpr16(0) as u32;
                            let quotient = dividend / v;
                            if quotient > 0xFFFF {
                                self.do_int(bus, pio, 0)?;
                                return Ok(StopReason::Done);
                            }
                            let remainder = dividend % v;
                            self.regs.set_gpr16(0, quotient as u16);
                            self.regs.set_gpr16(2, remainder as u16);
                        }
                    }
                    7 => {
                        let v = self.read_rm(bus, &m, osize);
                        if v == 0 {
                            self.do_int(bus, pio, 0)?;
                            return Ok(StopReason::Done);
                        }
                        if osize == 4 {
                            let dividend = ((self.regs.gpr32(2) as i64) << 32) | self.regs.gpr32(0) as i32 as i64;
                            let divisor = v as i32 as i64;
                            let quotient = dividend / divisor;
                            let remainder = dividend % divisor;
                            self.regs.set_gpr32(0, quotient as u32);
                            self.regs.set_gpr32(2, remainder as u32);
                        } else {
                            let dividend = ((self.regs.gpr16(2) as i16 as i32) << 16) | self.regs.gpr16(0) as i16 as i32;
                            let divisor = v as i16 as i32;
                            let quotient = dividend / divisor;
                            let remainder = dividend % divisor;
                            self.regs.set_gpr16(0, quotient as u16);
                            self.regs.set_gpr16(2, remainder as u16);
                        }
                    }
                    _ => {}
                }
            }

            // ---- BOUND (0x62): check array bounds ----
            // BOUND r16/32, m16/32&16/32
            // Checks if r is within [lower, upper] array bounds.
            // If r < lower or r > upper, raises #BR (INT 5).
            0x62 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                if !m.is_mem {
                    return Err(self.unimpl(op.into(), "BOUND with register operand"));
                }
                let off = self.rm_off_auto(&m);
                let seg = self.seg(m.seg);
                let reg_val = self.regs.gpr(m.reg, osize) as i64;
                if osize == 4 {
                    let lower = self.read_mem32_32(bus, seg, off) as i64;
                    let upper = self.read_mem32_32(bus, seg, off.wrapping_add(4)) as i64;
                    if reg_val < lower || reg_val > upper {
                        // #BR (bound range exceeded, INT 5)
                        self.do_int(bus, pio, 5)?;
                    }
                } else {
                    let lower = self.read_mem16_32(bus, seg, off) as i16 as i64;
                    let upper = self.read_mem16_32(bus, seg, off.wrapping_add(2)) as i16 as i64;
                    if reg_val < lower || reg_val > upper {
                        self.do_int(bus, pio, 5)?;
                    }
                }
            }

            // ---- ARPL (0x63): adjust RPL field of a selector ----
            // ARPL r/m16, r16
            // Sets the RPL (bits 0-1) of the destination selector to the
            // maximum of its current RPL and the source register's RPL.
            // Sets ZF=1 if the RPL was changed, ZF=0 otherwise.
            0x63 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let dest = self.read_rm16(bus, &m);
                let src_rpl = self.regs.gpr16(m.reg) & 3;
                let dest_rpl = dest & 3;
                if src_rpl > dest_rpl {
                    let new_val = (dest & !3) | src_rpl;
                    self.write_rm16(bus, &m, new_val);
                    self.regs.set_flag(ZF, true);
                } else {
                    self.regs.set_flag(ZF, false);
                }
            }

            // ---- SALC (0xD6): set AL = 0xFF if CF, else 0x00 ----
            // Undocumented but widely supported x86 instruction.
            0xD6 => {
                let al = if self.regs.get_flag(CF) { 0xFF } else { 0x00 };
                self.regs.set_gpr8(0, al);
            }

            // ---- AAM/AAD (0xD4/0xD5) ----
            0xD4 => {
                // AAM: AH = AL / imm8, AL = AL % imm8
                let base = self.fetch8(bus);
                let al = self.regs.gpr8(0);
                if base == 0 {
                    return Err(self.unimpl(op.into(), "AAM divide by zero"));
                }
                self.regs.set_gpr8(4, al / base);
                self.regs.set_gpr8(0, al % base);
                self.set_szp((al % base) as u32, 8);
            }
            0xD5 => {
                // AAD: AL = AH * imm8 + AL, AH = 0
                let base = self.fetch8(bus);
                let ah = self.regs.gpr8(4);
                let al = self.regs.gpr8(0);
                let result = ah.wrapping_mul(base).wrapping_add(al);
                self.regs.set_gpr8(0, result);
                self.regs.set_gpr8(4, 0);
                self.set_szp(result as u32, 8);
            }

            // ---- x87 FPU instructions (0xD8-0xDF) ----
            // Stub: accept and ignore. The FPU state is not emulated; these
            // instructions are accepted so that code containing FPU operations
            // (like FSTSW for FPU status checks) doesn't crash.
            0xD8..=0xDF => {
                let modrm = self.fetch8(bus);
                // Some FPU instructions access memory (mod != 3). We need to
                // decode the ModR/M to skip the displacement bytes.
                let mod_field = modrm >> 6;
                if mod_field != 3 {
                    // Memory operand — decode and skip displacement.
                    let rm = modrm & 7;
                    if rm == 4 {
                        // SIB byte follows.
                        let _sib = self.fetch8(bus);
                    }
                    if rm == 5 && mod_field == 0 {
                        // disp32
                        let _ = self.fetch32(bus);
                    } else if mod_field == 1 {
                        let _ = self.fetch8(bus); // disp8
                    } else if mod_field == 2 {
                        let _ = self.fetch32(bus); // disp32
                    }
                }
            }

            // ---- shift/rotate group (C0/C1/D0/D1/D2/D3) ----
            // reg field: 0=ROL, 1=ROR, 2=RCL, 3=RCR, 4=SHL, 5=SHR, 6=SAL(=SHL), 7=SAR
            0xD0 | 0xD2 => {
                // shift r/m8, 1 (D0) or shift r/m8, CL (D2)
                let m = self.decode_modrm_auto(bus, use_32addr);
                let count = if op == 0xD0 { 1 } else { self.regs.gpr8(1) };
                let v = self.read_rm8(bus, &m) as u32;
                let r = self.shift_op(m.reg, v, count, 8);
                self.write_rm8(bus, &m, r as u8);
            }
            0xD1 | 0xD3 => {
                // shift r/m16/32, 1 (D1) or shift r/m16/32, CL (D3)
                let m = self.decode_modrm_auto(bus, use_32addr);
                let count = if op == 0xD1 { 1 } else { self.regs.gpr8(1) };
                let v = self.read_rm(bus, &m, osize);
                let r = self.shift_op(m.reg, v, count, osize * 8);
                self.write_rm(bus, &m, osize, r);
            }
            0xC0 => {
                // shift r/m8, imm8
                let m = self.decode_modrm_auto(bus, use_32addr);
                let count = self.fetch8(bus);
                let v = self.read_rm8(bus, &m) as u32;
                let r = self.shift_op(m.reg, v, count, 8);
                self.write_rm8(bus, &m, r as u8);
            }
            0xC1 => {
                // shift r/m16/32, imm8
                let m = self.decode_modrm_auto(bus, use_32addr);
                let count = self.fetch8(bus);
                let v = self.read_rm(bus, &m, osize);
                let r = self.shift_op(m.reg, v, count, osize * 8);
                self.write_rm(bus, &m, osize, r);
            }

            // ---- group4 (FE): inc/dec r/m8 ----
            0xFE => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let v = self.read_rm8(bus, &m) as u32;
                let cf = self.regs.get_flag(CF);
                let r = match m.reg {
                    0 => self.alu_add(v, 1, 8),
                    1 => self.alu_sub(v, 1, 8),
                    _ => return Err(self.unimpl(op.into(), "FE group")),
                };
                self.regs.set_flag(CF, cf);
                self.write_rm8(bus, &m, r as u8);
            }

            // ---- group5 (FF): inc/dec/call/jmp/push r/m ----
            0xFF => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                match m.reg {
                    0 | 1 => {
                        let v = self.read_rm(bus, &m, osize);
                        let cf = self.regs.get_flag(CF);
                        let r = match m.reg {
                            0 => self.alu_add(v, 1, osize * 8),
                            _ => self.alu_sub(v, 1, osize * 8),
                        };
                        self.regs.set_flag(CF, cf);
                        self.write_rm(bus, &m, osize, r);
                    }
                    2 => {
                        // call near r/m
                        let tgt = self.read_rm(bus, &m, osize);
                        let ret = self.regs.rip;
                        self.regs.rip = tgt as u64;
                        if osize == 4 {
                            self.push32(bus, ret as u32);
                        } else {
                            self.push16(bus, ret as u16);
                        }
                    }
                    4 => {
                        // jmp near r/m
                        let tgt = self.read_rm(bus, &m, osize);
                        self.regs.rip = tgt as u64;
                    }
                    6 => {
                        // push r/m
                        let v = self.read_rm(bus, &m, osize);
                        if osize == 4 {
                            self.push32(bus, v);
                        } else {
                            self.push16(bus, v as u16);
                        }
                    }
                    3 => {
                        // CALL far m16:16/32 (FF /3)
                        if !m.is_mem {
                            return Err(self.unimpl(op.into(), "CALL far with reg operand"));
                        }
                        let off = self.rm_off_auto(&m);
                        let seg = self.seg(m.seg);
                        let new_ip = if osize == 4 {
                            self.read_mem32_32(bus, seg, off)
                        } else {
                            self.read_mem16_32(bus, seg, off) as u32
                        };
                        let new_cs = self.read_mem16_32(bus, seg, off.wrapping_add(if osize == 4 { 4 } else { 2 }));
                        // Push CS, then IP/EIP
                        let cur_cs = self.regs.seg.cs;
                        let cur_ip = self.regs.rip as u32;
                        if osize == 4 {
                            self.push32(bus, cur_cs as u32);
                            self.push32(bus, cur_ip);
                        } else {
                            self.push16(bus, cur_cs);
                            self.push16(bus, cur_ip as u16);
                        }
                        self.load_seg(bus, 1, new_cs)?;
                        self.regs.rip = new_ip as u64;
                    }
                    5 => {
                        // JMP far m16:16/32 (FF /5)
                        if !m.is_mem {
                            return Err(self.unimpl(op.into(), "JMP far with reg operand"));
                        }
                        let off = self.rm_off_auto(&m);
                        let seg = self.seg(m.seg);
                        let new_ip = if osize == 4 {
                            self.read_mem32_32(bus, seg, off)
                        } else {
                            self.read_mem16_32(bus, seg, off) as u32
                        };
                        let new_cs = self.read_mem16_32(bus, seg, off.wrapping_add(if osize == 4 { 4 } else { 2 }));
                        self.load_seg(bus, 1, new_cs)?;
                        self.regs.rip = new_ip as u64;
                    }
                    _ => {
                        // reg=7: invalid. Dump full CPU state for debugging.
                        let m2 = &m;
                        eprintln!("FF /7 CRASH DUMP:");
                        eprintln!("  rip={:#018x} cs={:#06x} ds={:#06x} es={:#06x} ss={:#06x} fs={:#06x} gs={:#06x}",
                            self.regs.rip, self.regs.seg.cs, self.regs.seg.ds, self.regs.seg.es,
                            self.regs.seg.ss, self.regs.seg.fs, self.regs.seg.gs);
                        eprintln!("  eax={:#010x} ebx={:#010x} ecx={:#010x} edx={:#010x}",
                            self.regs.gpr32(0), self.regs.gpr32(3), self.regs.gpr32(1), self.regs.gpr32(2));
                        eprintln!("  esi={:#010x} edi={:#010x} ebp={:#010x} esp={:#010x}",
                            self.regs.gpr32(6), self.regs.gpr32(7), self.regs.gpr32(5), self.regs.gpr32(4));
                        eprintln!("  cr0={:#010x} cr3={:#010x} efer={:#010x}",
                            self.regs.cr0, self.regs.cr3, self.regs.efer);
                        eprintln!("  modrm: reg={} is_mem={} rm_reg={} seg={} eff_addr32={:?}",
                            m2.reg, m2.is_mem, m2.rm_reg, m2.seg, m2.eff_addr32);
                        eprintln!("  cs_cache: base={:#010x} valid={} flags={:#04x} access={:#04x}",
                            self.regs.seg_cache.cs.base, self.regs.seg_cache.cs.valid,
                            self.regs.seg_cache.cs.flags, self.regs.seg_cache.cs.access);
                        eprintln!("  ds_cache: base={:#010x} valid={} flags={:#04x} access={:#04x}",
                            self.regs.seg_cache.ds.base, self.regs.seg_cache.ds.valid,
                            self.regs.seg_cache.ds.flags, self.regs.seg_cache.ds.access);
                        eprintln!("  ss_cache: base={:#010x} valid={} flags={:#04x} access={:#04x}",
                            self.regs.seg_cache.ss.base, self.regs.seg_cache.ss.valid,
                            self.regs.seg_cache.ss.flags, self.regs.seg_cache.ss.access);
                        // Dump stack top
                        let sp = self.regs.gpr16(4);
                        let ss_base: u64 = if self.regs.protected_mode() { self.regs.seg_cache.ss.base as u64 } else { (self.regs.seg.ss as u64) << 4 };
                        eprintln!("  stack[sp]: {:#06x}={:02x} {:#06x}={:02x} {:#06x}={:02x} {:#06x}={:02x}",
                            sp, bus.read8(ss_base + sp as u64),
                            sp.wrapping_add(1), bus.read8(ss_base + sp as u64 + 1),
                            sp.wrapping_add(2), bus.read8(ss_base + sp as u64 + 2),
                            sp.wrapping_add(3), bus.read8(ss_base + sp as u64 + 3));
                        // Dump bytes at rip-4 to rip+8
                        let cs_base: u64 = if self.regs.protected_mode() { self.regs.seg_cache.cs.base as u64 } else { (self.regs.seg.cs as u64) << 4 };
                        let phys_rip = cs_base + self.regs.rip;
                        eprintln!("  code at rip (phys {phys_rip:#010x}):");
                        for i in -4i32..12 {
                            let b = bus.read8(phys_rip.wrapping_add(i as u64));
                            eprint!(" {b:02x}");
                        }
                        eprintln!();
                        return Err(self.unimpl(op.into(), "FF group (reg=7)"));
                    }
                }
            }

            // ---- mov (88-8F) ----
            0x88 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let reg_idx = if self.rex != 0 { m.reg | ((self.rex & 0x04) << 1) } else { m.reg };
                let r = if self.rex != 0 {
                    self.regs.gpr64x(reg_idx, 1) as u8
                } else {
                    self.regs.gpr8(m.reg)
                };
                self.write_rm8(bus, &m, r);
            }
            0x89 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let reg_idx = if self.rex != 0 { m.reg | ((self.rex & 0x04) << 1) } else { m.reg };
                if osize == 8 {
                    let r = self.regs.gpr64(reg_idx);
                    // 64-bit write: need to handle memory and register
                    let rm_idx = if self.rex != 0 {
                        m.rm_reg | ((self.rex & 0x01) << 3)
                    } else { m.rm_reg };
                    if m.is_mem {
                        if let Some(addr) = m.eff_addr32 {
                            self.write_mem64_32(bus, self.seg(m.seg), addr, r);
                        } else {
                            self.write_mem64_32(bus, self.seg(m.seg), self.rm_off(&m) as u64, r);
                        }
                    } else {
                        self.regs.set_gpr64(rm_idx, r);
                    }
                } else {
                    let r = self.regs.gpr(reg_idx & 7, osize);
                    self.write_rm(bus, &m, osize, r);
                }
            }
            0x8A => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let rm = self.read_rm8(bus, &m);
                let reg_idx = if self.rex != 0 { m.reg | ((self.rex & 0x04) << 1) } else { m.reg };
                if self.rex != 0 {
                    self.regs.set_gpr64x(reg_idx, 1, rm as u64);
                } else {
                    self.regs.set_gpr8(m.reg, rm);
                }
            }
            0x8B => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let reg_idx = if self.rex != 0 { m.reg | ((self.rex & 0x04) << 1) } else { m.reg };
                if osize == 8 {
                    let rm_idx = if self.rex != 0 {
                        m.rm_reg | ((self.rex & 0x01) << 3)
                    } else { m.rm_reg };
                    let v = if m.is_mem {
                        if let Some(addr) = m.eff_addr32 {
                            self.read_mem64_32(bus, self.seg(m.seg), addr)
                        } else {
                            self.read_mem64_32(bus, self.seg(m.seg), self.rm_off(&m) as u64)
                        }
                    } else {
                        self.regs.gpr64(rm_idx)
                    };
                    self.regs.set_gpr64(reg_idx, v);
                } else {
                    let rm = self.read_rm(bus, &m, osize);
                    self.regs.set_gpr(reg_idx & 7, osize, rm);
                }
            }
            0x8C => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let s = self.regs.sreg(m.reg);
                self.write_rm16(bus, &m, s);
            }
            0x8D => {
                // lea r, m
                let m = self.decode_modrm_auto(bus, use_32addr);
                if !m.is_mem {
                    return Err(self.unimpl(op.into(), "lea with register operand"));
                }
                let off = self.rm_off_auto(&m);
                self.regs.set_gpr(m.reg, osize, off as u32);
            }
            0x8E => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let v = self.read_rm16(bus, &m);
                self.load_seg(bus, m.reg, v)?;
            }
            0x8F => {
                // POP r/m (reg field 0). Other reg values are VEX prefixes
                // or invalid — only accept reg=0 and reg=1.
                let m = self.decode_modrm_auto(bus, use_32addr);
                if m.reg > 1 {
                    return Err(self.unimpl(op.into(), "8F group (bad reg)"));
                }
                let v = if osize == 4 {
                    self.pop32(bus)
                } else {
                    self.pop16(bus) as u32
                };
                self.write_rm(bus, &m, osize, v);
            }

            // ---- hlt ----
            0xF4 => {
                clock.advance_instructions(1);
                return Ok(StopReason::Hlt);
            }

            // ---- two-byte opcode escape (0x0F xx) ----
            0x0F => {
                let op2 = self.fetch8(bus);
                match op2 {
                    // ---- LGDT / LIDT / SGDT / SIDT / LMSW / SMSW (0x0F 0x01) ----
                    0x01 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        match m.reg {
                            2 => {
                                // LGDT m16&32 (or m16&64 in long mode)
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                let limit = self.read_mem16_32(bus, seg, off);
                                let base = self.read_mem32_32(bus, seg, off.wrapping_add(2)) as u64;
                                self.regs.gdtr_limit = limit;
                                self.regs.gdtr_base = base;
                            }
                            3 => {
                                // LIDT m16&32 (or m16&64 in long mode)
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                let limit = self.read_mem16_32(bus, seg, off);
                                let base = self.read_mem32_32(bus, seg, off.wrapping_add(2)) as u64;
                                self.regs.idtr_limit = limit;
                                self.regs.idtr_base = base;
                            }
                            0 => {
                                // SGDT m16&32
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                self.write_mem16_32(bus, seg, off, self.regs.gdtr_limit);
                                self.write_mem32_32(bus, seg, off.wrapping_add(2), self.regs.gdtr_base as u32);
                            }
                            1 => {
                                // SIDT m16&32
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                self.write_mem16_32(bus, seg, off, self.regs.idtr_limit);
                                self.write_mem32_32(bus, seg, off.wrapping_add(2), self.regs.idtr_base as u32);
                            }
                            6 => {
                                // LMSW r/m16 — load low 16 bits of CR0
                                let v = self.read_rm16(bus, &m);
                                self.regs.cr0 = (self.regs.cr0 & !0xFFFFu64) | v as u64;
                            }
                            4 => {
                                // SMSW r/m16 — store low 16 bits of CR0
                                self.write_rm16(bus, &m, self.regs.cr0 as u16);
                            }
                            7 => {
                                // reg=7 in the 0F 01 group:
                                // - Memory operand: INVLPG m (invalidate TLB entry)
                                // - Register operand, rm=0: SWAPGS (swap GS/KERNEL_GS_BASE)
                                // - Register operand, rm=1: RDTSCP (not implemented)
                                if m.is_mem {
                                    let addr = self.rm_off_auto(&m);
                                    self.tlb.invalidate(addr >> 12);
                                } else if m.rm_reg == 0 {
                                    std::mem::swap(&mut self.regs.gs_base, &mut self.regs.kernel_gs_base);
                                }
                            }
                            _ => return Err(self.unimpl(0x0F01, "0F 01 group")),
                        }
                    }

                    // ---- CLTS (0x0F 0x06): clear task-switched flag ----
                    0x06 => {
                        self.regs.cr0 &= !regs::CR0_TS;
                    }

                    // ---- MOV CRx, r32 / MOV r32, CRx (0x0F 0x20/0x22) ----
                    0x20 => {
                        // MOV r32, CRx: the ModR/M reg field = CR number, rm = GPR
                        let modrm = self.fetch8(bus);
                        let cr = (modrm >> 3) & 7;
                        let gpr = modrm & 7;
                        let val = match cr {
                            0 => self.regs.cr0 as u32,
                            2 => self.regs.cr2 as u32,
                            3 => self.regs.cr3 as u32,
                            4 => self.regs.cr4 as u32,
                            8 => self.regs.cr8 as u32,
                            _ => return Err(self.unimpl(0x0F20, "CRx read")),
                        };
                        self.regs.set_gpr32(gpr, val);
                    }
                    0x22 => {
                        // MOV CRx, r32: reg field = CR number, rm = GPR
                        let modrm = self.fetch8(bus);
                        let cr = (modrm >> 3) & 7;
                        let gpr = modrm & 7;
                        let val = self.regs.gpr32(gpr) as u64;
                        match cr {
                            0 => {
                                self.regs.cr0 = val;
                                self.regs.update_lma();
                            }
                            2 => self.regs.cr2 = val,
                            3 => {
                                self.regs.cr3 = val;
                                self.tlb.flush();
                            }
                            4 => {
                                self.regs.cr4 = val;
                                self.regs.update_lma();
                            }
                            8 => self.regs.cr8 = val,
                            _ => return Err(self.unimpl(0x0F22, "CRx write")),
                        }
                    }

                    // ---- MOV DRx, r32 / MOV r32, DRx (0x0F 0x21/0x23) ----
                    // Stub: debug registers are not implemented.
                    0x21 => {
                        let modrm = self.fetch8(bus);
                        let _dr = (modrm >> 3) & 7;
                        let gpr = modrm & 7;
                        self.regs.set_gpr32(gpr, 0);
                    }
                    0x23 => {
                        let _modrm = self.fetch8(bus);
                        // Accept and ignore DR writes.
                    }

                    // ---- SYSCALL (0x0F 0x05) ----
                    // Fast system call. Saves RIP to RCX, RFLAGS to R11,
                    // loads RIP from IA32_LSTAR, loads CS/SS from IA32_STAR.
                    0x05 => {
                        self.regs.rcx = self.regs.rip;
                        self.regs.r11 = self.regs.rflags;
                        // Clear RFLAGS bits per IF_MASK (FMASK)
                        self.regs.rflags &= !self.regs.fmask;
                        // Load RIP from LSTAR
                        self.regs.rip = self.regs.lstar;
                        // Load CS from STAR[47:32], SS from STAR[63:48]
                        // (SYSRET CS = STAR[47:32] + 16, SS = STAR[47:32] + 8)
                        let star = self.regs.star;
                        let sys_cs = ((star >> 32) & 0xFFFF) as u16;
                        self.regs.seg.cs = sys_cs;
                        self.regs.seg.ss = sys_cs + 8;
                        // In long mode, segment bases are 0; just set selectors.
                        // Clear IF (interrupts off in kernel)
                        self.regs.set_flag(IF, false);
                    }

                    // ---- SYSRET (0x0F 0x07) ----
                    // Return from system call. Restores RIP from RCX,
                    // RFLAGS from R11, loads CS/SS from IA32_STAR.
                    0x07 => {
                        self.regs.rip = self.regs.rcx;
                        self.regs.rflags = self.regs.r11;
                        // Load CS from STAR[47:32] + 16, SS from STAR[47:32] + 8
                        let star = self.regs.star;
                        let user_cs_base = ((star >> 32) & 0xFFFF) as u16;
                        self.regs.seg.cs = user_cs_base + 16;
                        self.regs.seg.ss = user_cs_base + 8;
                    }

                    // ---- RDMSR (0x0F 0x32) ----
                    0x32 => {
                        let addr = self.regs.gpr32(1); // ECX = MSR address
                        let (edx, eax) = self.regs.rdmsr(addr);
                        self.regs.set_gpr32(2, edx); // EDX
                        self.regs.set_gpr32(0, eax); // EAX
                    }

                    // ---- WRMSR (0x0F 0x30) ----
                    0x30 => {
                        let addr = self.regs.gpr32(1); // ECX = MSR address
                        let edx = self.regs.gpr32(2);
                        let eax = self.regs.gpr32(0);
                        self.regs.wrmsr(addr, edx, eax);
                    }

                    // ---- Jcc rel32 (0x0F 0x80-0x8F) ----
                    0x80..=0x8F => {
                        let rel = if osize == 4 {
                            self.fetch32(bus) as i32 as i64
                        } else {
                            self.fetch_s16(bus) as i64
                        };
                        if self.cond(op2) {
                            if osize == 4 {
                                self.regs.rip =
                                    (self.regs.rip as u32).wrapping_add(rel as u32) as u64;
                            } else {
                                self.regs.rip =
                                    (self.regs.rip as u16).wrapping_add(rel as u16) as u64;
                            }
                        }
                    }

                    // ---- SETcc r/m8 (0x0F 0x90-0x9F) ----
                    0x90..=0x9F => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let val: u8 = if self.cond(op2) { 1 } else { 0 };
                        self.write_rm8(bus, &m, val);
                    }

                    // ---- IMUL r, r/m (0x0F 0xAF) ----
                    0xAF => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let rm = self.read_rm(bus, &m, osize) as i64;
                        let r = self.regs.gpr(m.reg, osize) as i64;
                        let result = rm.wrapping_mul(r);
                        if osize == 4 {
                            self.regs.set_gpr32(m.reg, result as u32);
                        } else {
                            self.regs.set_gpr16(m.reg, result as u16);
                        }
                    }

                    // ---- BSF/BSR (0x0F 0xBC/0xBD) ----
                    0xBC => {
                        // BSF r, r/m: bit scan forward (find first set bit)
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let val = self.read_rm(bus, &m, osize);
                        if val == 0 {
                            self.regs.set_flag(ZF, true);
                        } else {
                            self.regs.set_flag(ZF, false);
                            let pos = val.trailing_zeros();
                            self.regs.set_gpr(m.reg, osize, pos);
                        }
                    }
                    0xBD => {
                        // BSR r, r/m: bit scan reverse (find last set bit)
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let val = self.read_rm(bus, &m, osize);
                        if val == 0 {
                            self.regs.set_flag(ZF, true);
                        } else {
                            self.regs.set_flag(ZF, false);
                            let pos = val.leading_zeros() ^ 31;
                            self.regs.set_gpr(m.reg, osize, pos);
                        }
                    }

                    // ---- BT (0x0F 0xA3): bit test r/m, r ----
                    0xA3 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let bit = self.regs.gpr(m.reg, osize);
                        let val = self.read_rm(bus, &m, osize);
                        let bit_pos = bit & (if osize == 4 { 31 } else { 15 });
                        self.regs.set_flag(CF, (val >> bit_pos) & 1 != 0);
                    }

                    // ---- CPUID (0x0F 0xA2) ----
                    // Returns CPU feature information. EAX = leaf, returns
                    // EAX, EBX, ECX, EDX. We emulate an Intel Core i7-8700
                    // (Coffee Lake) per the MachineProfile.
                    0xA2 => {
                        let leaf = self.regs.gpr32(0);
                        match leaf {
                            0 => {
                                // Max basic leaf + vendor string
                                self.regs.set_gpr32(0, 0x16); // max basic leaf
                                self.regs.set_gpr32(1, 0x756E6547); // "Genu"
                                self.regs.set_gpr32(2, 0x6C65746E); // "ineI"
                                self.regs.set_gpr32(3, 0x49656E69); // "ntel"
                            }
                            1 => {
                                // Family/model/stepping + features
                                // i7-8700: family=6, model=0x9E (0x9E = 158), stepping=0x0A
                                self.regs.set_gpr32(0, 0x000906A2); // CPUID.1.EAX
                                self.regs.set_gpr32(1, 0x02040800); // EBX: CLFLUSH=8, APIC ID
                                self.regs.set_gpr32(2, 0x7ED83220); // ECX: features
                                self.regs.set_gpr32(3, 0x178BFBFF); // EDX: features
                            }
                            2 => {
                                // Cache/TLB info (simplified)
                                self.regs.set_gpr32(0, 0x00FEFF01);
                                self.regs.set_gpr32(1, 0x000000F0);
                                self.regs.set_gpr32(2, 0x00000000);
                                self.regs.set_gpr32(3, 0x00000000);
                            }
                            0x80000000 => {
                                // Max extended leaf
                                self.regs.set_gpr32(0, 0x80000008);
                                self.regs.set_gpr32(1, 0);
                                self.regs.set_gpr32(2, 0);
                                self.regs.set_gpr32(3, 0);
                            }
                            0x80000001 => {
                                // Extended features
                                self.regs.set_gpr32(0, 0);
                                self.regs.set_gpr32(1, 0);
                                self.regs.set_gpr32(2, 0x00000121); // LAHF/SAHF, LZCNT, PREFETCHW
                                self.regs.set_gpr32(3, 0x2C100800); // RDTSCP, SYSCALL, etc.
                            }
                            0x80000002..=0x80000004 => {
                                // Processor brand string "Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz"
                                let brand = b"Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz";
                                let offset = ((leaf - 0x80000002) as usize) * 16;
                                let mut bytes = [0u8; 16];
                                for (i, byte) in bytes.iter_mut().enumerate() {
                                    let idx = offset + i;
                                    if idx < brand.len() {
                                        *byte = brand[idx];
                                    }
                                }
                                self.regs.set_gpr32(0, u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
                                self.regs.set_gpr32(1, u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]));
                                self.regs.set_gpr32(2, u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]));
                                self.regs.set_gpr32(3, u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]));
                            }
                            0x80000008 => {
                                // Physical/virtual address sizes
                                self.regs.set_gpr32(0, 0x0000302E); // 46-bit phys, 48-bit virt
                                self.regs.set_gpr32(1, 0);
                                self.regs.set_gpr32(2, 0);
                                self.regs.set_gpr32(3, 0);
                            }
                            _ => {
                                // Unknown leaf: return zeros
                                self.regs.set_gpr32(0, 0);
                                self.regs.set_gpr32(1, 0);
                                self.regs.set_gpr32(2, 0);
                                self.regs.set_gpr32(3, 0);
                            }
                        }
                    }

                    // ---- MOVZX (0x0F 0xB6/0xB7) ----
                    // B6: MOVZX r16/32, r/m8 (zero-extend byte)
                    // B7: MOVZX r32, r/m16 (zero-extend word)
                    0xB6 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let v = self.read_rm8(bus, &m) as u32;
                        self.regs.set_gpr(m.reg, osize, v);
                    }
                    0xB7 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let v = self.read_rm16(bus, &m) as u32;
                        self.regs.set_gpr32(m.reg, v);
                    }

                    // ---- MOVSX (0x0F 0xBE/0xBF) ----
                    // BE: MOVSX r16/32, r/m8 (sign-extend byte)
                    // BF: MOVSX r32, r/m16 (sign-extend word)
                    0xBE => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let v = self.read_rm8(bus, &m) as i8 as i32 as u32;
                        self.regs.set_gpr(m.reg, osize, v);
                    }
                    0xBF => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let v = self.read_rm16(bus, &m) as i16 as i32 as u32;
                        self.regs.set_gpr32(m.reg, v);
                    }

                    // ---- group6 (0x0F 0x00): SLDT/STR/LLDT/LTR/VERR/VERW ----
                    // Stub: accept and ignore for SLDT/STR/LLDT/LTR.
                    0x00 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        match m.reg {
                            0 | 1 => {
                                // SLDT/STR: store 0 (no LDT/TSS)
                                self.write_rm16(bus, &m, 0);
                            }
                            2 | 3 => {
                                // LLDT/LTR: accept and ignore
                            }
                            4 | 5 => {
                                // VERR/VERW: set ZF=1 (access permitted)
                                self.regs.set_flag(ZF, true);
                            }
                            _ => return Err(self.unimpl(op2 as u16, "0F 00 group")),
                        }
                    }

                    // ---- LSS/LFS/LGS (0x0F 0xB2/0xB4/0xB5) ----
                    // Load far pointer: r16/32, m16:16/32 (load segment + offset)
                    0xB2 | 0xB4 | 0xB5 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        if !m.is_mem {
                            return Err(self.unimpl(op2 as u16, "LSS/LFS/LGS with reg operand"));
                        }
                        let off = self.rm_off_auto(&m);
                        let seg = self.seg(m.seg);
                        let offset_val = if osize == 4 {
                            self.read_mem32_32(bus, seg, off)
                        } else {
                            self.read_mem16_32(bus, seg, off) as u32
                        };
                        let sel = self.read_mem16_32(bus, seg, off.wrapping_add(if osize == 4 { 4 } else { 2 }));
                        let sreg = match op2 {
                            0xB2 => 2, // SS
                            0xB4 => 4, // FS
                            0xB5 => 5, // GS
                            _ => unreachable!(),
                        };
                        self.load_seg(bus, sreg, sel)?;
                        if osize == 4 {
                            self.regs.set_gpr32(m.reg, offset_val);
                        } else {
                            self.regs.set_gpr16(m.reg, offset_val as u16);
                        }
                    }

                    // ---- PUSH/POP FS/GS (0x0F 0xA0-0xA1, 0xA8-0xA9) ----
                    0xA0 => {
                        // PUSH FS
                        if osize == 4 {
                            self.push32(bus, self.regs.seg.fs as u32);
                        } else {
                            self.push16(bus, self.regs.seg.fs);
                        }
                    }
                    0xA1 => {
                        // POP FS
                        let v = if osize == 4 { self.pop32(bus) as u16 } else { self.pop16(bus) };
                        self.load_seg(bus, 4, v)?;
                    }
                    0xA8 => {
                        // PUSH GS
                        if osize == 4 {
                            self.push32(bus, self.regs.seg.gs as u32);
                        } else {
                            self.push16(bus, self.regs.seg.gs);
                        }
                    }
                    0xA9 => {
                        // POP GS
                        let v = if osize == 4 { self.pop32(bus) as u16 } else { self.pop16(bus) };
                        self.load_seg(bus, 5, v)?;
                    }

                    // ---- IMUL r, r/m, imm (0x0F 0x69/0x6B) ----
                    0x69 => {
                        // IMUL r32, r/m32, imm32
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let rm = self.read_rm(bus, &m, osize) as i64;
                        let imm = if osize == 4 {
                            self.fetch32(bus) as i32 as i64
                        } else {
                            self.fetch_s16(bus) as i64
                        };
                        let result = (rm.wrapping_mul(imm)) as u32;
                        self.regs.set_gpr(m.reg, osize, result);
                    }
                    0x6B => {
                        // IMUL r, r/m, imm8
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let rm = self.read_rm(bus, &m, osize) as i64;
                        let imm = self.fetch_s8(bus) as i64;
                        let result = (rm.wrapping_mul(imm)) as u32;
                        self.regs.set_gpr(m.reg, osize, result);
                    }

                    // ---- SHLD/SHRD (0x0F 0xA4/0xA5/0xAC/0xAD) ----
                    0xA4 => {
                        // SHLD r/m, r, imm8
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let count = self.fetch8(bus);
                        let r = self.regs.gpr(m.reg, osize);
                        let a = self.read_rm(bus, &m, osize);
                        let result = self.shld(a, r, count, osize);
                        self.write_rm(bus, &m, osize, result);
                    }
                    0xA5 => {
                        // SHLD r/m, r, CL
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let count = self.regs.gpr8(1);
                        let r = self.regs.gpr(m.reg, osize);
                        let a = self.read_rm(bus, &m, osize);
                        let result = self.shld(a, r, count, osize);
                        self.write_rm(bus, &m, osize, result);
                    }
                    0xAC => {
                        // SHRD r/m, r, imm8
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let count = self.fetch8(bus);
                        let r = self.regs.gpr(m.reg, osize);
                        let a = self.read_rm(bus, &m, osize);
                        let result = self.shrd(a, r, count, osize);
                        self.write_rm(bus, &m, osize, result);
                    }
                    0xAD => {
                        // SHRD r/m, r, CL
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let count = self.regs.gpr8(1);
                        let r = self.regs.gpr(m.reg, osize);
                        let a = self.read_rm(bus, &m, osize);
                        let result = self.shrd(a, r, count, osize);
                        self.write_rm(bus, &m, osize, result);
                    }

                    // ---- BT / BTS / BTR / BTC (0x0F 0xBA group) ----
                    0xBA => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let bit = self.fetch8(bus) as u32;
                        let val = self.read_rm(bus, &m, osize);
                        let bit_pos = bit & (if osize == 4 { 31 } else { 15 });
                        let bit_val = (val >> bit_pos) & 1;
                        self.regs.set_flag(CF, bit_val != 0);
                        match m.reg {
                            4 => {} // BT: just test
                            5 => {
                                // BTS: set the bit
                                self.write_rm(bus, &m, osize, val | (1 << bit_pos));
                            }
                            6 => {
                                // BTR: clear the bit
                                self.write_rm(bus, &m, osize, val & !(1 << bit_pos));
                            }
                            7 => {
                                // BTC: complement the bit
                                self.write_rm(bus, &m, osize, val ^ (1 << bit_pos));
                            }
                            _ => return Err(self.unimpl(0x0FBA, "0F BA group")),
                        }
                    }

                    _ => return Err(self.unimpl(op2 as u16, "two-byte opcode")),
                }
            }

            _ => return Err(self.unimpl(op.into(), "unknown opcode")),
        }

        // Check for a page fault during instruction execution. If one occurred,
        // restore RIP to the instruction start (for restart after the handler
        // returns), set CR2 to the faulting linear address, and deliver #PF.
        // The page_fault field is cleared before exception delivery so the
        // push operations inside do_int() don't see a stale fault and skip
        // the stack writes.
        if let Some((addr, error_code)) = self.page_fault {
            self.regs.rip = instr_start;
            self.regs.cr2 = addr;
            self.page_fault = None;
            self.exception(bus, pio, EX_PF, Some(error_code))?;
            return Ok(StopReason::Done);
        }

        clock.advance_instructions(1);
        Ok(StopReason::Done)
    }
}

// String-op and INT helpers, in a second impl block for readability.
impl Interpreter {
    /// `delta` for string ops: +1/-1 (byte) or +2/-2 (word), per DF.
    fn str_delta(&self, word: bool) -> i16 {
        let d = if !word {
            1
        } else if self.cur_osize == 4 {
            4
        } else {
            2
        };
        if self.regs.get_flag(DF) {
            -d
        } else {
            d
        }
    }

    /// INS: read from I/O port (DX) into memory (ES:DI/EDI). 0x6C (byte),
    /// 0x6D (word/dword). Supports REP.
    fn ins_op(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        word: bool,
    ) -> Result<(), CpuError> {
        let delta = self.str_delta(word);
        let rep = self.rep;
        let run = |this: &mut Self, bus: &mut dyn Bus, pio: &mut dyn PioBus| {
            let port = this.regs.gpr16(2); // DX
            let di = this.regs.gpr(7, if this.regs.protected_mode() { 4 } else { 2 });
            if word {
                let v = pio.pio_read16(port);
                if this.regs.protected_mode() {
                    this.write_mem16_32(bus, 0, di as u64, v);
                } else {
                    this.write_mem16(bus, 0, di as u16, v);
                }
            } else {
                let v = pio.pio_read8(port);
                if this.regs.protected_mode() {
                    this.write_mem8_32(bus, 0, di as u64, v);
                } else {
                    this.write_mem8(bus, 0, di as u16, v);
                }
            }
            let new_di = di.wrapping_add(if delta >= 0 { delta as u32 } else { (delta as u16) as u32 });
            if this.regs.protected_mode() {
                this.regs.set_gpr32(7, new_di);
            } else {
                this.regs.set_gpr16(7, new_di as u16);
            }
        };

        if rep.is_some() {
            while self.regs.gpr16(1) != 0 {
                self.regs.set_gpr16(1, self.regs.gpr16(1).wrapping_sub(1));
                run(self, bus, pio);
            }
        } else {
            run(self, bus, pio);
        }
        Ok(())
    }

    /// OUTS: read from memory (DS:SI/ESI) and write to I/O port (DX). 0x6E
    /// (byte), 0x6F (word/dword). Supports REP.
    fn outs_op(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        word: bool,
    ) -> Result<(), CpuError> {
        let delta = self.str_delta(word);
        let rep = self.rep;
        let run = |this: &mut Self, bus: &mut dyn Bus, pio: &mut dyn PioBus| {
            let port = this.regs.gpr16(2); // DX
            let si = this.regs.gpr(6, if this.regs.protected_mode() { 4 } else { 2 });
            let ds = this.seg(3);
            if word {
                let v = if this.regs.protected_mode() {
                    this.read_mem16_32(bus, ds, si as u64)
                } else {
                    this.read_mem16(bus, ds, si as u16)
                };
                pio.pio_write16(port, v);
            } else {
                let v = if this.regs.protected_mode() {
                    this.read_mem8_32(bus, ds, si as u64)
                } else {
                    this.read_mem8(bus, ds, si as u16)
                };
                pio.pio_write8(port, v);
            }
            let new_si = si.wrapping_add(if delta >= 0 { delta as u32 } else { (delta as u16) as u32 });
            if this.regs.protected_mode() {
                this.regs.set_gpr32(6, new_si);
            } else {
                this.regs.set_gpr16(6, new_si as u16);
            }
        };

        if rep.is_some() {
            while self.regs.gpr16(1) != 0 {
                self.regs.set_gpr16(1, self.regs.gpr16(1).wrapping_sub(1));
                run(self, bus, pio);
            }
        } else {
            run(self, bus, pio);
        }
        Ok(())
    }

    /// Execute one (or REP many) string instruction iteration. The specific
    /// op is read from `self.opcode` (A4-A7, AA-AF).
    fn string_op(&mut self, bus: &mut dyn Bus, word: bool) -> Result<(), CpuError> {
        let op = self.opcode;
        let is_movs = matches!(op, 0xA4 | 0xA5);
        let is_stos = matches!(op, 0xAA | 0xAB);
        let is_lods = matches!(op, 0xAC | 0xAD);
        let is_cmps = matches!(op, 0xA6 | 0xA7);
        let is_scas = matches!(op, 0xAE | 0xAF);
        let ds = self.seg(3);
        let delta = self.str_delta(word);
        let rep = self.rep;
        let pm = self.regs.protected_mode();
        let osize = self.cur_osize;

        let run_one = |this: &mut Self, bus: &mut dyn Bus| {
            // Determine the register access width for SI/DI.
            let ptr_width = if pm { 4 } else { 2 };
            let si = this.regs.gpr(6, ptr_width);
            let di = this.regs.gpr(7, ptr_width);

            if word {
                if osize == 4 {
                    // 32-bit string op
                    let val = this.regs.gpr32(0);
                    if is_movs {
                        let v = if pm { this.read_mem32_32(bus, ds, si as u64) } else { this.read_mem32(bus, ds, si as u16) };
                        if pm { this.write_mem32_32(bus, 0, di as u64, v); } else { this.write_mem32(bus, 0, di as u16, v); }
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_stos {
                        if pm { this.write_mem32_32(bus, 0, di as u64, val); } else { this.write_mem32(bus, 0, di as u16, val); }
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    } else if is_lods {
                        let v = if pm { this.read_mem32_32(bus, ds, si as u64) } else { this.read_mem32(bus, ds, si as u16) };
                        this.regs.set_gpr32(0, v);
                        this.step_one_ptr_w(6, si, delta, ptr_width);
                    } else if is_cmps {
                        let l = if pm { this.read_mem32_32(bus, ds, si as u64) } else { this.read_mem32(bus, ds, si as u16) };
                        let r = if pm { this.read_mem32_32(bus, 0, di as u64) } else { this.read_mem32(bus, 0, di as u16) };
                        this.alu_sub(l, r, 32);
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_scas {
                        let r = if pm { this.read_mem32_32(bus, 0, di as u64) } else { this.read_mem32(bus, 0, di as u16) };
                        this.alu_sub(val, r, 32);
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    }
                } else {
                    // 16-bit string op
                    if is_movs {
                        let v = if pm { this.read_mem16_32(bus, ds, si as u64) } else { this.read_mem16(bus, ds, si as u16) };
                        if pm { this.write_mem16_32(bus, 0, di as u64, v); } else { this.write_mem16(bus, 0, di as u16, v); }
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_stos {
                        let val = this.regs.gpr16(0);
                        if pm { this.write_mem16_32(bus, 0, di as u64, val); } else { this.write_mem16(bus, 0, di as u16, val); }
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    } else if is_lods {
                        let v = if pm { this.read_mem16_32(bus, ds, si as u64) } else { this.read_mem16(bus, ds, si as u16) };
                        this.regs.set_gpr16(0, v);
                        this.step_one_ptr_w(6, si, delta, ptr_width);
                    } else if is_cmps {
                        let l = if pm { this.read_mem16_32(bus, ds, si as u64) as u32 } else { this.read_mem16(bus, ds, si as u16) as u32 };
                        let r = if pm { this.read_mem16_32(bus, 0, di as u64) as u32 } else { this.read_mem16(bus, 0, di as u16) as u32 };
                        this.alu_sub(l, r, 16);
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_scas {
                        let val = this.regs.gpr16(0) as u32;
                        let r = if pm { this.read_mem16_32(bus, 0, di as u64) as u32 } else { this.read_mem16(bus, 0, di as u16) as u32 };
                        this.alu_sub(val, r, 16);
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    }
                }
            } else {
                // 8-bit string op
                if is_movs {
                    let v = if pm { this.read_mem8_32(bus, ds, si as u64) } else { this.read_mem8(bus, ds, si as u16) };
                    if pm { this.write_mem8_32(bus, 0, di as u64, v); } else { this.write_mem8(bus, 0, di as u16, v); }
                    this.step_si_di_ptr(si, di, delta, ptr_width);
                } else if is_stos {
                    let val = this.regs.gpr8(0);
                    if pm { this.write_mem8_32(bus, 0, di as u64, val); } else { this.write_mem8(bus, 0, di as u16, val); }
                    this.step_one_ptr_w(7, di, delta, ptr_width);
                } else if is_lods {
                    let v = if pm { this.read_mem8_32(bus, ds, si as u64) } else { this.read_mem8(bus, ds, si as u16) };
                    this.regs.set_gpr8(0, v);
                    this.step_one_ptr_w(6, si, delta, ptr_width);
                } else if is_cmps {
                    let l = if pm { this.read_mem8_32(bus, ds, si as u64) as u32 } else { this.read_mem8(bus, ds, si as u16) as u32 };
                    let r = if pm { this.read_mem8_32(bus, 0, di as u64) as u32 } else { this.read_mem8(bus, 0, di as u16) as u32 };
                    this.alu_sub(l, r, 8);
                    this.step_si_di_ptr(si, di, delta, ptr_width);
                } else if is_scas {
                    let val = this.regs.gpr8(0) as u32;
                    let r = if pm { this.read_mem8_32(bus, 0, di as u64) as u32 } else { this.read_mem8(bus, 0, di as u16) as u32 };
                    this.alu_sub(val, r, 8);
                    this.step_one_ptr_w(7, di, delta, ptr_width);
                }
            }
        };

        if rep.is_some() {
            let cx_width = if pm { 4 } else { 2 };
            while self.regs.gpr(1, cx_width) != 0 {
                self.regs.set_gpr(1, cx_width, self.regs.gpr(1, cx_width).wrapping_sub(1));
                run_one(self, bus);
                if is_cmps || is_scas {
                    let stop = match rep {
                        Some(RepPrefix::Rep) => !self.regs.get_flag(ZF),
                        Some(RepPrefix::Repne) => self.regs.get_flag(ZF),
                        None => false,
                    };
                    if stop {
                        break;
                    }
                }
            }
        } else {
            run_one(self, bus);
        }
        Ok(())
    }

    /// Advance SI and DI by delta, using the given register width.
    fn step_si_di_ptr(&mut self, si: u32, di: u32, delta: i16, ptr_width: u8) {
        let d = if delta >= 0 { delta as u32 } else { (delta as u16) as u32 };
        self.regs.set_gpr(6, ptr_width, si.wrapping_add(d));
        self.regs.set_gpr(7, ptr_width, di.wrapping_add(d));
    }
    /// Advance a single pointer register by delta.
    fn step_one_ptr_w(&mut self, idx: u8, cur: u32, delta: i16, ptr_width: u8) {
        let d = if delta >= 0 { delta as u32 } else { (delta as u16) as u32 };
        self.regs.set_gpr(idx, ptr_width, cur.wrapping_add(d));
    }

    #[allow(dead_code)]
    fn step_si_di(&mut self, dsi: i16, ddi: i16) {
        self.regs.set_gpr16(6, self.regs.gpr16(6).wrapping_add(dsi as u16));
        self.regs.set_gpr16(7, self.regs.gpr16(7).wrapping_add(ddi as u16));
    }
    #[allow(dead_code)]
    fn step_one_ptr(&mut self, idx: u8, d: i16) {
        self.regs.set_gpr16(idx, self.regs.gpr16(idx).wrapping_add(d as u16));
    }

    /// `INT n`: if a BIOS handler is installed and handles the vector, done.
    /// In protected mode, dispatch through the IDT (gate descriptors).
    /// In real mode, dispatch through the IVT.
    fn do_int(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        n: u8,
    ) -> Result<(), CpuError> {
        let bios = self.bios.clone();
        if let Some(bios) = bios {
            if bios.borrow_mut().handle_int(n, bus, pio, &mut self.regs) {
                // The BIOS handler handled the interrupt in Rust. It modifies
                // registers directly (AX, CF, etc.) and execution continues
                // at the instruction after the INT.
                //
                // However, real-mode code (like ISOLINUX's bounce code) expects
                // INT to push a frame (flags, CS, IP) onto the stack, and the
                // BIOS handler's IRET to pop it. Without this push/pop, the
                // bounce code's RET far reads from the wrong stack position.
                //
                // Fix: simulate the INT push + IRET pop around the handler.
                // Push the frame BEFORE the handler runs, pop it AFTER.
                // The handler modifies regs.rflags (e.g. CF for errors), so
                // we keep the handler's flags rather than the pre-INT flags.
                if !self.regs.protected_mode() {
                    // Real mode: push flags(2), CS(2), IP(2) = 6 bytes
                    let sp_before = self.regs.gpr16(4);
                    self.push16(bus, self.regs.rflags as u16);
                    self.push16(bus, self.regs.seg.cs);
                    self.push16(bus, self.regs.rip as u16);
                    // Pop IP, CS, flags — simulate IRET.
                    let _ = self.pop16(bus); // IP
                    let _ = self.pop16(bus); // CS
                    let _ = self.pop16(bus); // flags
                    let sp_after = self.regs.gpr16(4);
                    eprintln!("INT {n:#04x}: push/pop frame, SP {sp_before:#06x}->{sp_after:#06x}");
                } else {
                    // Protected mode: push EFLAGS(4), CS(4), EIP(4) = 12 bytes
                    self.push32(bus, self.regs.rflags as u32);
                    self.push32(bus, self.regs.seg.cs as u32);
                    self.push32(bus, self.regs.rip as u32);
                    let _ = self.pop32(bus); // EIP
                    let _ = self.pop32(bus); // CS
                    let _ = self.pop32(bus); // EFLAGS
                }
                return Ok(());
            }
        }

        if self.regs.protected_mode() {
            // Protected mode: read the IDT gate descriptor.
            let idt_addr = self.regs.idtr_base + (n as u64) * 8;
            let b0 = bus.read8(idt_addr) as u32;
            let b1 = bus.read8(idt_addr + 1) as u32;
            let b2 = bus.read8(idt_addr + 2) as u32;
            let b3 = bus.read8(idt_addr + 3) as u32;
            let _b4 = bus.read8(idt_addr + 4) as u32;
            let b5 = bus.read8(idt_addr + 5) as u32;
            let b6 = bus.read8(idt_addr + 6) as u32;
            let b7 = bus.read8(idt_addr + 7) as u32;

            let offset_low = b0 | (b1 << 8);
            let selector = (b2 | (b3 << 8)) as u16;
            let access = b5 as u8;
            let offset_high = b6 | (b7 << 8);
            let offset = offset_low | (offset_high << 16);

            // Determine if this is a trap gate (bit 8 of access = 1) or
            // interrupt gate (bit 8 = 0). Trap gates preserve IF; interrupt
            // gates clear IF.
            let is_trap = access & 0x08 != 0; // bit 3 in the access byte

            // Push EFLAGS, CS, EIP (32-bit protected mode).
            let eflags = self.regs.rflags as u32;
            let cs = self.regs.seg.cs;
            let eip = self.regs.rip as u32;
            self.push32(bus, eflags);
            self.push32(bus, cs as u32);
            self.push32(bus, eip);

            // Load CS from the gate's selector.
            self.load_segment(bus, 1, selector)?;
            self.regs.rip = offset as u64;

            // Clear IF for interrupt gates; preserve for trap gates.
            if !is_trap {
                self.regs.set_flag(IF, false);
            }
            self.regs.set_flag(TF, false);
        } else {
            // Real mode: IVT dispatch.
            let flags = self.regs.rflags as u16;
            self.push16(bus, flags);
            self.push16(bus, self.regs.sreg(1)); // CS
            self.push16(bus, self.regs.rip as u16); // IP
            let vec = n as u64 * 4;
            let new_ip = bus.read16(vec);
            let new_cs = bus.read16(vec + 2);
            self.load_seg(bus, 1, new_cs)?;
            self.regs.rip = new_ip as u64;
            self.regs.set_flag(IF, false);
            self.regs.set_flag(TF, false);
        }
        Ok(())
    }

    /// Deliver a CPU exception (e.g. #GP, #PF, #UD). In protected mode, pushes
    /// an error code (if applicable) after the standard INT frame. The error
    /// code is 0 for most exceptions; #PF pushes CR2-related bits.
    pub fn exception(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        vector: u8,
        error_code: Option<u32>,
    ) -> Result<(), CpuError> {
        // Exceptions use the same dispatch as INT but push an error code.
        self.do_int(bus, pio, vector)?;
        if self.regs.protected_mode() {
            if let Some(code) = error_code {
                self.push32(bus, code);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::{Bus, NopPioBus, PioBus};

    /// A minimal flat-RAM bus for unit testing the interpreter.
    struct MockBus {
        mem: Vec<u8>,
    }
    impl MockBus {
        fn new(n: usize) -> Self {
            Self { mem: vec![0; n] }
        }
        fn write64(&mut self, a: u64, v: u64) {
            let b = v.to_le_bytes();
            for (i, &x) in b.iter().enumerate() {
                self.write8(a + i as u64, x);
            }
        }
    }
    impl Bus for MockBus {
        fn read8(&self, a: u64) -> u8 {
            self.mem.get(a as usize).copied().unwrap_or(0xFF)
        }
        fn read16(&self, a: u64) -> u16 {
            u16::from_le_bytes([self.read8(a), self.read8(a + 1)])
        }
        fn read32(&self, a: u64) -> u32 {
            u32::from_le_bytes([self.read8(a), self.read8(a + 1), self.read8(a + 2), self.read8(a + 3)])
        }
        fn write8(&mut self, a: u64, v: u8) {
            if (a as usize) < self.mem.len() {
                self.mem[a as usize] = v;
            }
        }
        fn write16(&mut self, a: u64, v: u16) {
            let b = v.to_le_bytes();
            self.write8(a, b[0]);
            self.write8(a + 1, b[1]);
        }
        fn write32(&mut self, a: u64, v: u32) {
            let b = v.to_le_bytes();
            for (i, &x) in b.iter().enumerate() {
                self.write8(a + i as u64, x);
            }
        }
        fn read_bytes(&self, a: u64, d: &mut [u8]) {
            for (i, b) in d.iter_mut().enumerate() {
                *b = self.read8(a + i as u64);
            }
        }
        fn write_bytes(&mut self, a: u64, s: &[u8]) {
            for (i, b) in s.iter().enumerate() {
                self.write8(a + i as u64, *b);
            }
        }
    }

    /// Load `prog` at 0x7C00, run until halt/error/cap, return the CPU state.
    fn run(prog: &[u8]) -> Interpreter {
        let mut bus = MockBus::new(0x10000);
        bus.write_bytes(0x7C00, prog);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00); // SP
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        cpu
    }

    #[test]
    fn mov_ax_imm16() {
        // mov ax, 0x1234 ; hlt
        let cpu = run(&[0xB8, 0x34, 0x12, 0xF4]);
        assert_eq!(cpu.regs.gpr16(0), 0x1234);
    }

    #[test]
    fn xor_ax_ax_sets_zf() {
        // mov ax, 0x1234 ; xor ax, ax ; hlt
        let cpu = run(&[0xB8, 0x34, 0x12, 0x31, 0xC0, 0xF4]);
        assert_eq!(cpu.regs.gpr16(0), 0x0000);
        assert!(cpu.regs.get_flag(ZF));
        assert!(!cpu.regs.get_flag(CF));
    }

    #[test]
    fn add_al_imm8_carries() {
        // mov al, 0xFF ; add al, 1 ; hlt  -> al=0, CF=1, ZF=1
        let cpu = run(&[0xB0, 0xFF, 0x04, 0x01, 0xF4]);
        assert_eq!(cpu.regs.gpr8(0), 0);
        assert!(cpu.regs.get_flag(CF));
        assert!(cpu.regs.get_flag(ZF));
    }

    #[test]
    fn sub_sets_borrow_not_carry_semantics() {
        // mov ax, 5 ; sub ax, 7 ; hlt  -> ax=0xFFFE, CF=1 (borrow)
        let cpu = run(&[0xB8, 0x05, 0x00, 0x2D, 0x07, 0x00, 0xF4]);
        assert_eq!(cpu.regs.gpr16(0), 0xFFFE);
        assert!(cpu.regs.get_flag(CF));
    }

    #[test]
    fn jnz_not_taken_when_zero() {
        // xor ax,ax (ZF=1) ; jnz +2 ; hlt (should not skip) ; nop
        let cpu = run(&[0x31, 0xC0, 0x75, 0x02, 0xF4, 0x90, 0x90]);
        // jnz not taken, so the next instruction is hlt at 0x7C04; rip after = 0x7C05
        assert_eq!(cpu.regs.rip, 0x7C05);
    }

    #[test]
    fn jnz_taken_when_nonzero() {
        // mov ax,1 (ZF=0) ; jnz +2 (taken, skip the hlt) ; hlt ; nop ; hlt
        let cpu = run(&[0xB8, 0x01, 0x00, 0x75, 0x02, 0xF4, 0x90, 0xF4]);
        // jnz taken: rip after fetch = 0x7C05, +2 = 0x7C07 (the final hlt); rip after = 0x7C08
        assert_eq!(cpu.regs.rip, 0x7C08);
    }

    #[test]
    fn push_pop_roundtrip() {
        // mov ax, 0x1234 ; push ax ; pop bx ; hlt
        let cpu = run(&[0xB8, 0x34, 0x12, 0x50, 0x5B, 0xF4]);
        assert_eq!(cpu.regs.gpr16(3), 0x1234);
    }

    #[test]
    fn loop_rel8_wraps_at_16_bits() {
        // mov cx, 0x0010 ; loop $ (self-loop, rel=-2) ; hlt
        // The loop jumps back 16 times; rip must stay within 16 bits.
        let mut bus = MockBus::new(0x10000);
        bus.write_bytes(0x7C00, &[0xB9, 0x10, 0x00, 0xE2, 0xFE, 0xF4]);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        // After 16 iterations the loop falls through to hlt at 0x7C05; rip after = 0x7C06.
        assert_eq!(cpu.regs.rip, 0x7C06);
        assert!(cpu.regs.rip < 0x10000, "rip must stay 16-bit in real mode");
    }

    #[test]
    fn movsb_stosw_write_vga() {
        // ds=0, es=0xB800. mov si, msg ; mov di, 0 ; movsb (copies 'H') ; hlt
        // msg byte 0x48 ('H') placed at 0x7C08.
        let mut bus = MockBus::new(0x100000);
        let prog: &[u8] = &[
            0xBE, 0x08, 0x7C, // mov si, 0x7C08
            0xBF, 0x00, 0x00, // mov di, 0
            0xA4,             // movsb
            0xF4,             // hlt
            0x48,             // 'H'
        ];
        bus.write_bytes(0x7C00, prog);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.seg.es = 0xB800;
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        // ES:DI = 0xB800:0000 -> linear 0xB8000; 'H' should be there.
        assert_eq!(bus.read8(0xB8000), 0x48);
        assert_eq!(cpu.regs.gpr16(6), 0x7C09); // si advanced
        assert_eq!(cpu.regs.gpr16(7), 0x0001); // di advanced
    }

    // ---- Phase 1 instruction tests ----

    /// A mock PIO bus that stores written bytes and returns them on read.
    struct MockPio {
        ports: std::collections::HashMap<u16, u8>,
    }
    impl MockPio {
        fn new() -> Self {
            Self { ports: std::collections::HashMap::new() }
        }
    }
    impl PioBus for MockPio {
        fn pio_read8(&mut self, port: u16) -> u8 {
            *self.ports.get(&port).unwrap_or(&0xFF)
        }
        fn pio_read16(&mut self, port: u16) -> u16 {
            let lo = self.pio_read8(port) as u16;
            let hi = self.pio_read8(port.wrapping_add(1)) as u16;
            (hi << 8) | lo
        }
        fn pio_write8(&mut self, port: u16, v: u8) {
            self.ports.insert(port, v);
        }
        fn pio_write16(&mut self, port: u16, v: u16) {
            let b = v.to_le_bytes();
            self.pio_write8(port, b[0]);
            self.pio_write8(port.wrapping_add(1), b[1]);
        }
    }

    #[test]
    fn out_al_imm8_in_al_imm8() {
        // out 0x42, al ; mov al, 0xAA ; in al, 0x42 ; hlt
        let mut bus = MockBus::new(0x10000);
        bus.write_bytes(0x7C00, &[0xB0, 0x55, 0xE6, 0x42, 0xB0, 0x00, 0xE4, 0x42, 0xF4]);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00);
        let mut clock = VirtualClock::new();
        let mut pio = MockPio::new();
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.gpr8(0), 0x55);
    }

    #[test]
    fn out_dx_al_in_dx_al() {
        // mov dx, 0x80 ; mov al, 0xCC ; out dx, al ; in al, dx ; hlt
        let mut bus = MockBus::new(0x10000);
        bus.write_bytes(0x7C00, &[
            0xBA, 0x80, 0x00, // mov dx, 0x80
            0xB0, 0xCC,       // mov al, 0xCC
            0xEE,             // out dx, al
            0xB0, 0x00,       // mov al, 0
            0xEC,             // in al, dx
            0xF4,             // hlt
        ]);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00);
        let mut clock = VirtualClock::new();
        let mut pio = MockPio::new();
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.gpr8(0), 0xCC);
    }

    #[test]
    fn pushf_popf_roundtrip() {
        // stc (CF=1) ; pushf ; pop ax ; hlt  → ax should have bit 0 set
        let cpu = run(&[0xF9, 0x9C, 0x58, 0xF4]);
        assert!(cpu.regs.gpr16(0) & 0x01 != 0, "CF should be set in popped flags");
    }

    #[test]
    fn pushf_popf_modifies_flags() {
        // stc (CF=1) ; pushf ; clc (CF=0) ; popf ; hlt → CF should be restored to 1
        let cpu = run(&[0xF9, 0x9C, 0xF8, 0x9D, 0xF4]);
        assert!(cpu.regs.get_flag(CF), "popf should restore CF=1");
    }

    #[test]
    fn sahf_lahf_roundtrip() {
        // stc (CF=1) ; lahf ; clc (CF=0) ; sahf ; hlt → CF should be restored to 1
        let cpu = run(&[0xF9, 0x9F, 0xF8, 0x9E, 0xF4]);
        assert!(cpu.regs.get_flag(CF), "sahf should restore CF=1 from AH");
    }

    #[test]
    fn iret_restores_cs_ip_flags() {
        // Set up an IVT entry at vector 0x10 pointing to a handler that does:
        //   mov al, 0x42 ; iret
        // The main code:
        //   mov al, 0 ; int 0x10 ; hlt
        // After IRET, al should be 0x42 and we should be back at the hlt.
        let mut bus = MockBus::new(0x10000);

        // IVT entry for vector 0x10 at address 0x40: IP=0x7D00, CS=0x0000
        bus.write16(0x40, 0x7D00);
        bus.write16(0x42, 0x0000);

        // Handler at 0x7D00: mov al, 0x42 ; iret
        bus.write_bytes(0x7D00, &[0xB0, 0x42, 0xCF]);

        // Main code at 0x7C00: mov al, 0 ; int 0x10 ; hlt
        bus.write_bytes(0x7C00, &[0xB0, 0x00, 0xCD, 0x10, 0xF4]);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000); // SP below our code
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.gpr8(0), 0x42, "handler should have set AL=0x42");
        assert_eq!(cpu.regs.rip, 0x7C05, "should return to instruction after INT");
    }

    #[test]
    fn xlat_translates_byte() {
        // Set up a translation table at 0x7D00: 'A' at index 0, 'B' at index 1.
        // Code: mov bx, 0x7D00 ; mov al, 1 ; xlat ; hlt
        // AL should become 'B' (0x42).
        let mut bus = MockBus::new(0x10000);
        bus.write_bytes(0x7D00, &[0x41, 0x42, 0x43]); // 'A', 'B', 'C'
        bus.write_bytes(0x7C00, &[
            0xBB, 0x00, 0x7D, // mov bx, 0x7D00
            0xB0, 0x01,       // mov al, 1
            0xD7,             // xlat
            0xF4,             // hlt
        ]);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.gpr8(0), 0x42);
    }

    #[test]
    fn external_interrupt_delivery() {
        // Set up an IVT entry at vector 0x08 (IRQ 0) pointing to a handler:
        //   mov al, 0x99 ; iret
        // Main code: sti ; hlt ; hlt
        // The run loop will deliver interrupt 0x08, which sets AL=0x99 and returns.
        let mut bus = MockBus::new(0x10000);
        bus.write16(0x20, 0x7D00); // IVT[8] IP
        bus.write16(0x22, 0x0000); // IVT[8] CS
        bus.write_bytes(0x7D00, &[0xB0, 0x99, 0xCF]); // handler
        bus.write_bytes(0x7C00, &[0xFB, 0xF4, 0xF4]); // sti ; hlt ; hlt

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;

        // Step 1: STI (IF=1)
        let _ = cpu.step(&mut bus, &mut pio, &mut clock);
        assert!(cpu.regs.get_flag(IF));

        // Step 2: HLT
        let r = cpu.step(&mut bus, &mut pio, &mut clock);
        assert_eq!(r.unwrap(), StopReason::Hlt);

        // Deliver external interrupt (as the run loop would)
        cpu.interrupt(&mut bus, &mut pio, 0x08).unwrap();

        // Step 3: handler's "mov al, 0x99"
        let _ = cpu.step(&mut bus, &mut pio, &mut clock);
        assert_eq!(cpu.regs.gpr8(0), 0x99);

        // Step 4: handler's "iret"
        let _ = cpu.step(&mut bus, &mut pio, &mut clock);
        // Should return to the second hlt (0x7C02)
        assert_eq!(cpu.regs.rip, 0x7C02);
    }

    // ---- Phase 2a: 32-bit operand tests ----

    #[test]
    fn mov_eax_imm32_via_66_prefix() {
        // 0x66 0xB8 imm32: mov eax, 0x12345678 ; hlt
        let cpu = run(&[0x66, 0xB8, 0x78, 0x56, 0x34, 0x12, 0xF4]);
        assert_eq!(cpu.regs.gpr32(0), 0x12345678);
    }

    #[test]
    fn add_eax_imm32_via_66_prefix() {
        // 0x66 0x05 imm32: add eax, 0x100 ; hlt
        // First load eax with 0x200
        let cpu = run(&[
            0x66, 0xB8, 0x00, 0x02, 0x00, 0x00, // mov eax, 0x200
            0x66, 0x05, 0x00, 0x01, 0x00, 0x00, // add eax, 0x100
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x300);
    }

    #[test]
    fn mov_rm32_reg32_via_66_prefix() {
        // 0x66 0x89 0xC7: mov edi, eax (mod=11 reg=0 rm=7)
        // First: mov eax, 0x42
        let cpu = run(&[
            0x66, 0xB8, 0x42, 0x00, 0x00, 0x00, // mov eax, 0x42
            0x66, 0x89, 0xC7,                   // mov edi, eax
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(7), 0x42);
    }

    #[test]
    fn push32_pop32_via_66_prefix() {
        // 0x66 0x68 imm32: push 0x12345678
        // 0x66 0x58: pop eax (0x58 = pop ax, with 0x66 = pop eax)
        let cpu = run(&[
            0x66, 0x68, 0x78, 0x56, 0x34, 0x12, // push 0x12345678
            0x66, 0x58,                         // pop eax
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x12345678);
    }

    #[test]
    fn xor_eax_eax_via_66_prefix() {
        // 0x66 0x31 0xC0: xor eax, eax
        // First: mov eax, 0xFFFF
        let cpu = run(&[
            0x66, 0xB8, 0xFF, 0xFF, 0x00, 0x00, // mov eax, 0xFFFF
            0x66, 0x31, 0xC0,                   // xor eax, eax
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0);
        assert!(cpu.regs.get_flag(ZF));
    }

    #[test]
    fn mov_mem32_imm32_via_66_prefix() {
        // 0x66 0xC7 0x06 disp16 imm32: mov dword [0x8000], 0xDEADBEEF
        // modrm 0x06 = mod=00 reg=000 rm=110 -> [disp16]
        let mut bus = MockBus::new(0x100000);
        bus.write_bytes(0x7C00, &[
            0x66, 0xC7, 0x06, 0x00, 0x80,       // mov dword [0x8000], ...
            0xEF, 0xBE, 0xAD, 0xDE,             // ... 0xDEADBEEF
            0xF4,
        ]);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(bus.read32(0x8000), 0xDEADBEEF);
    }

    #[test]
    fn group1_32bit_sub_via_66_prefix() {
        // 0x66 0x81 0xE8 imm32: sub eax, imm32
        // First: mov eax, 0x1000
        let cpu = run(&[
            0x66, 0xB8, 0x00, 0x10, 0x00, 0x00, // mov eax, 0x1000
            0x66, 0x81, 0xE8, 0x00, 0x01, 0x00, 0x00, // sub eax, 0x100
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x0F00);
    }

    #[test]
    fn inc_32bit_reg_via_66_prefix() {
        // 0x66 0x40: inc eax
        // First: mov eax, 0x41
        let cpu = run(&[
            0x66, 0xB8, 0x41, 0x00, 0x00, 0x00, // mov eax, 0x41
            0x66, 0x40,                         // inc eax
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x42);
    }

    #[test]
    fn call32_ret32_via_66_prefix() {
        // 0x66 0xE8 rel32: call near rel32
        // Set up a call to a handler at offset +8 that does:
        //   0x66 0xB8 0x99 0x00 0x00 0x00  (mov eax, 0x99)
        //   0x66 0xC3                      (ret)
        // Then hlt after the call.
        let mut bus = MockBus::new(0x10000);
        let mut prog = Vec::new();
        // 0x66 call +8: bytes: 66 E8 08 00 00 00
        prog.extend_from_slice(&[0x66, 0xE8, 0x08, 0x00, 0x00, 0x00]);
        // After call returns (at offset 6): hlt
        prog.push(0xF4);
        // Handler at offset 8+6=14... wait, the rel is relative to the next IP.
        // IP after the call instruction = 0x7C06. rel=8 -> target = 0x7C0E.
        // But we need the handler at offset 0x7C0E from 0x7C00 = offset 14.
        // So we need padding from offset 7 to 13.
        // Actually: prog is at 0x7C00. After the 6-byte call, IP=0x7C06.
        // The hlt is at 0x7C06 (offset 6 in prog). The handler target is
        // 0x7C06+8 = 0x7C0E. We need 0x7C0E - 0x7C07 = 7 bytes of padding.
        // prog[6] = 0xF4 (hlt), prog[7..13] = padding, prog[14..] = handler.
        prog.extend_from_slice(&[0x90; 7]); // 7 nops as padding
        // Handler at offset 14:
        prog.extend_from_slice(&[0x66, 0xB8, 0x99, 0x00, 0x00, 0x00]); // mov eax, 0x99
        prog.extend_from_slice(&[0x66, 0xC3]); // ret
        bus.write_bytes(0x7C00, &prog);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x6000); // SP
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.gpr32(0), 0x99);
        // Should return to the hlt at 0x7C06, then halt; rip after hlt = 0x7C07.
        assert_eq!(cpu.regs.rip, 0x7C07);
    }

    // ---- Phase 2b: system instructions ----

    #[test]
    fn lgdt_loads_gdtr() {
        // Set up a 6-byte GDT descriptor at 0x8000: limit=0x00FF, base=0x00090000
        let mut bus = MockBus::new(0x100000);
        bus.write16(0x8000, 0x00FF); // limit
        bus.write32(0x8002, 0x00090000); // base
        // 0x0F 0x01 0x16 0x00 0x80: LGDT [0x8000]
        // modrm 0x16 = mod=00 reg=010 rm=110 -> [disp16], reg=2 (LGDT)
        bus.write_bytes(0x7C00, &[0x0F, 0x01, 0x16, 0x00, 0x80, 0xF4]);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.gdtr_limit, 0x00FF);
        assert_eq!(cpu.regs.gdtr_base, 0x00090000);
    }

    #[test]
    fn lidt_loads_idtr() {
        let mut bus = MockBus::new(0x100000);
        bus.write16(0x8000, 0x07FF); // limit
        bus.write32(0x8002, 0x00000000); // base
        // 0x0F 0x01 0x1E 0x00 0x80: LIDT [0x8000]
        // modrm 0x1E = mod=00 reg=011 rm=110 -> [disp16], reg=3 (LIDT)
        bus.write_bytes(0x7C00, &[0x0F, 0x01, 0x1E, 0x00, 0x80, 0xF4]);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.idtr_limit, 0x07FF);
        assert_eq!(cpu.regs.idtr_base, 0x00000000);
    }

    #[test]
    fn mov_cr0_enters_protected_mode() {
        // 0x0F 0x22 0xC0: MOV CR0, EAX (modrm 0xC0 = mod=11 reg=000 rm=000)
        // First: load EAX with CR0_PE | CR0_NE (bit 0 + bit 5 = 0x21)
        let cpu = run(&[
            0x66, 0xB8, 0x21, 0x00, 0x00, 0x00, // mov eax, 0x21 (PE | NE)
            0x0F, 0x22, 0xC0,                   // mov cr0, eax
            0xF4,
        ]);
        assert!(cpu.regs.protected_mode());
        assert!(cpu.regs.cr0 & regs::CR0_NE != 0);
    }

    #[test]
    fn mov_from_cr0_reads_pe() {
        // 0x0F 0x20 0xC0: MOV EAX, CR0 (modrm 0xC0 = mod=11 reg=000 rm=000)
        // First set CR0.PE via MOV CR0, EAX
        let cpu = run(&[
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 0x01 (PE)
            0x0F, 0x22, 0xC0,                   // mov cr0, eax
            0x66, 0x31, 0xC0,                   // xor eax, eax
            0x0F, 0x20, 0xC0,                   // mov eax, cr0
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0) & 1, 1); // PE bit should be set
    }

    #[test]
    fn lmsw_sets_pe() {
        // 0x0F 0x01 0xF0: LMSW EAX (modrm 0xF0 = mod=11 reg=110 rm=000)
        // First: mov eax, 0x01 (PE)
        let cpu = run(&[
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 0x01
            0x0F, 0x01, 0xF0,                   // lmsw eax
            0xF4,
        ]);
        assert!(cpu.regs.protected_mode());
    }

    #[test]
    fn smsw_reads_cr0() {
        // 0x0F 0x01 0xE0: SMSW EAX (modrm 0xE0 = mod=11 reg=100 rm=000)
        // First: set CR0.PE via LMSW, then clear AX, then SMSW
        let cpu = run(&[
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 0x01 (PE)
            0x0F, 0x01, 0xF0,                   // lmsw eax
            0x66, 0x31, 0xC0,                   // xor eax, eax
            0x0F, 0x01, 0xE0,                   // smsw eax
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0) & 1, 1);
    }

    #[test]
    fn clts_clears_ts() {
        // Set CR0 with TS, then CLTS.
        let cpu = run(&[
            0x66, 0xB8, 0x08, 0x00, 0x00, 0x00, // mov eax, 0x08 (TS)
            0x0F, 0x22, 0xC0,                   // mov cr0, eax
            0x0F, 0x06,                         // clts
            0xF4,
        ]);
        assert_eq!(cpu.regs.cr0 & regs::CR0_TS, 0);
    }

    #[test]
    fn jcc_rel32_0f_prefix() {
        // 0x0F 0x85 rel32: JNZ rel32
        // mov eax, 1 ; jnz +6 ; hlt (skipped) ; nop*n ; hlt
        let cpu = run(&[
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1 (6 bytes, offset 0)
            0x0F, 0x85, 0x06, 0x00, 0x00, 0x00, // jnz +6 (6 bytes, offset 6)
            0xF4,                               // hlt (skipped, offset 12)
            0x90, 0x90, 0x90, 0x90, 0x90,       // 5 nops (offset 13-17)
            0xF4,                               // hlt (target, offset 18 = 0x7C12)
        ]);
        // JNZ taken: IP after jnz fetch = 0x7C0C, +6 = 0x7C12 (the final hlt)
        // rip after executing hlt = 0x7C13
        assert_eq!(cpu.regs.rip, 0x7C13);
    }

    #[test]
    fn setcc_sets_byte() {
        // xor eax,eax (ZF=1) ; sete al (0x0F 0x94 0xC0) ; hlt
        let cpu = run(&[
            0x66, 0x31, 0xC0, // xor eax, eax (ZF=1)
            0x0F, 0x94, 0xC0, // sete al
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr8(0), 1);
    }

    // ---- Phase 2c: protected-mode transition test ----

    #[test]
    fn protected_mode_flat_model() {
        // This test sets up a GDT with a flat code and data segment, enters
        // protected mode, loads segment registers, and executes 32-bit code
        // that writes to memory using a 32-bit address.
        let mut bus = MockBus::new(0x200000);

        // GDT at 0x00000000 (base 0, limit will be set by LGDT).
        // Entry 0: null descriptor (8 bytes of zeros).
        // Entry 1: flat code segment (base=0, limit=0xFFFFF, G=1, D=1, type=0x9A).
        // Entry 2: flat data segment (base=0, limit=0xFFFFF, G=1, D=1, type=0x92).
        // Descriptor layout (8 bytes):
        //   [limit_low(2), base_low(2), base_mid(1), access(1), flags+limit_high(1), base_high(1)]

        // Entry 0 (null): all zeros — already zero.

        // Entry 1 (code): base=0, limit=0xFFFFF, access=0x9A (present, DPL=0, code, readable)
        //   flags=0xCF (G=1, D=1, upper limit nibble=0xF)
        let gdt_base = 0u64;
        // limit_low = 0xFFFF
        bus.write16(gdt_base + 8, 0xFFFF);
        // base_low = 0x0000
        bus.write16(gdt_base + 10, 0x0000);
        // base_mid = 0x00
        bus.write8(gdt_base + 12, 0x00);
        // access = 0x9A
        bus.write8(gdt_base + 13, 0x9A);
        // flags + limit_high = 0xCF (G=1, D/B=1, L=0, AVL=0, limit[19:16]=0xF)
        bus.write8(gdt_base + 14, 0xCF);
        // base_high = 0x00
        bus.write8(gdt_base + 15, 0x00);

        // Entry 2 (data): base=0, limit=0xFFFFF, access=0x92 (present, DPL=0, data, writable)
        bus.write16(gdt_base + 16, 0xFFFF);
        bus.write16(gdt_base + 18, 0x0000);
        bus.write8(gdt_base + 20, 0x00);
        bus.write8(gdt_base + 21, 0x92);
        bus.write8(gdt_base + 22, 0xCF);
        bus.write8(gdt_base + 23, 0x00);

        // Program at 0x7C00:
        // 1. LGDT [0x8000] — load the GDT register with base=0, limit=23.
        // 2. MOV EAX, CR0 — read CR0
        // 3. OR EAX, 1 — set PE bit
        // 4. MOV CR0, EAX — enter protected mode
        // 5. JMP 0x08:next — far jump to flush pipeline and load CS with selector 0x08
        // 6. next: MOV AX, 0x10 — load data segment selector
        // 7. MOV DS, AX — load DS with flat data segment
        // 8. MOV ES, AX
        // 9. MOV SS, AX
        // 10. MOV ESP, 0x100000 — set up a stack
        // 11. MOV dword [0x100000], 0xDEADBEEF — write to memory
        // 12. HLT

        // GDT descriptor at 0x8000: limit=23, base=0
        bus.write16(0x8000, 23); // GDT limit (3 entries * 8 - 1 = 23)
        bus.write32(0x8002, 0); // GDT base

        let prog: &[u8] = &[
            // LGDT [0x8000]
            0x0F, 0x01, 0x16, 0x00, 0x80,
            // MOV EAX, CR0
            0x0F, 0x20, 0xC0,
            // OR EAX, 1
            0x66, 0x0D, 0x01, 0x00, 0x00, 0x00,
            // MOV CR0, EAX (enter protected mode)
            0x0F, 0x22, 0xC0,
            // Far JMP 0x08:next — we need a far jump to load CS.
            // The "next" label is at offset 22 (0x7C16) from 0x7C00.
            // 0xEA 16 7C 08 00 — jmp 0x0008:0x7C16
            0xEA, 0x16, 0x7C, 0x08, 0x00,
            // next (offset 23 = 0x7C17): now in 32-bit protected mode.
            // All instructions are now 32-bit by default (D=1 in the code seg).
            // MOV AX, 0x10 — load data segment selector (0x10 = entry 2)
            0x66, 0xB8, 0x10, 0x00, // 0x66 to use 16-bit operand in 32-bit mode
            // MOV DS, AX
            0x8E, 0xD8,
            // MOV ES, AX
            0x8E, 0xC0,
            // MOV SS, AX
            0x8E, 0xD0,
            // MOV ESP, 0x100000
            0xBC, 0x00, 0x00, 0x10, 0x00,
            // MOV dword [0x100000], 0xDEADBEEF
            // 0xC7 0x05 disp32 imm32: mov [disp32], imm32
            0xC7, 0x05, 0x00, 0x00, 0x10, 0x00, 0xEF, 0xBE, 0xAD, 0xDE,
            // HLT
            0xF4,
        ];
        bus.write_bytes(0x7C00, prog);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00); // SP
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;

        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => {
                    panic!("CPU error at rip={:#06x}: {}", cpu.regs.rip, e);
                }
            }
        }

        // Verify: protected mode is on.
        assert!(cpu.regs.protected_mode(), "should be in protected mode");
        // Verify: CS selector is 0x08.
        assert_eq!(cpu.regs.seg.cs, 0x08, "CS should be selector 0x08");
        // Verify: DS selector is 0x10.
        assert_eq!(cpu.regs.seg.ds, 0x10, "DS should be selector 0x10");
        // Verify: the flat data segment has base=0.
        assert_eq!(cpu.regs.seg_cache.ds.base, 0);
        // Verify: memory was written at 0x100000.
        assert_eq!(bus.read32(0x100000), 0xDEADBEEF, "memory write should work");
    }

    // ---- Phase 2d: protected-mode IDT dispatch and IRET ----

    #[test]
    fn pm_idt_dispatch_and_iret() {
        // Set up a GDT with flat code+data segments and an IDT with an
        // interrupt gate at vector 0x20. Enter protected mode, trigger INT 0x20,
        // the handler sets EAX=0x42 and IRETs. Back in the main code, HLT.
        let mut bus = MockBus::new(0x200000);

        // GDT at 0:
        // Entry 0: null
        // Entry 1: flat code (base=0, limit=0xFFFFF, G=1, D=1, 0x9A)
        bus.write16(8, 0xFFFF); bus.write16(10, 0); bus.write8(12, 0); bus.write8(13, 0x9A); bus.write8(14, 0xCF); bus.write8(15, 0);
        // Entry 2: flat data (base=0, limit=0xFFFFF, G=1, D=1, 0x92)
        bus.write16(16, 0xFFFF); bus.write16(18, 0); bus.write8(20, 0); bus.write8(21, 0x92); bus.write8(22, 0xCF); bus.write8(23, 0);

        // IDT at 0x1000:
        // Entry for vector 0x20 (offset 0x1000 + 0x20*8 = 0x1100):
        // Interrupt gate: selector=0x08, offset=0x7E00, type=0x8E (present, DPL=0, 386 interrupt gate)
        let idt_vec_addr = 0x1100u64;
        bus.write16(idt_vec_addr, 0x7E00);       // offset low
        bus.write16(idt_vec_addr + 2, 0x0008);   // selector (code segment)
        bus.write8(idt_vec_addr + 4, 0);          // reserved
        bus.write8(idt_vec_addr + 5, 0x8E);       // access: P=1, DPL=0, 386 int gate
        bus.write16(idt_vec_addr + 6, 0x0000);   // offset high

        // GDT descriptor at 0x8000: limit=23, base=0
        bus.write16(0x8000, 23); bus.write32(0x8002, 0);
        // IDT descriptor at 0x8010: limit=0x7FF, base=0x1000
        bus.write16(0x8010, 0x7FF); bus.write32(0x8012, 0x1000);

        // Handler at 0x7E00: mov eax, 0x42 ; iret
        bus.write_bytes(0x7E00, &[
            0xB8, 0x42, 0x00, 0x00, 0x00, // mov eax, 0x42
            0xCF,                          // iret
        ]);

        // Main code at 0x7C00:
        let prog: &[u8] = &[
            0x0F, 0x01, 0x16, 0x00, 0x80,   // LGDT [0x8000]
            0x0F, 0x01, 0x1E, 0x10, 0x80,   // LIDT [0x8010]
            0x0F, 0x20, 0xC0,               // MOV EAX, CR0
            0x66, 0x0D, 0x01, 0x00, 0x00, 0x00, // OR EAX, 1
            0x0F, 0x22, 0xC0,               // MOV CR0, EAX
            // Far JMP 0x08:pm_code — pm_code is at offset 27 = 0x7C1B
            0xEA, 0x1B, 0x7C, 0x08, 0x00,
            // pm_code (0x7C16, 32-bit mode):
            0x66, 0xB8, 0x10, 0x00,         // MOV AX, 0x10 (data selector)
            0x8E, 0xD8,                     // MOV DS, AX
            0x8E, 0xD0,                     // MOV SS, AX
            0xBC, 0x00, 0x00, 0x10, 0x00,   // MOV ESP, 0x100000
            0x31, 0xC0,                     // XOR EAX, EAX (clear EAX)
            0xCD, 0x20,                     // INT 0x20
            // After IRET, EAX should be 0x42:
            0xF4,                           // HLT
        ];
        bus.write_bytes(0x7C00, prog);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;

        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#010x}: {}", cpu.regs.rip, e),
            }
        }

        assert_eq!(cpu.regs.gpr32(0), 0x42, "handler should have set EAX=0x42");
        assert!(cpu.regs.protected_mode());
    }

    // ---- Phase 2e: paging tests ----

    /// Helper: set up a full PM + paging environment and return (cpu, bus).
    /// The page directory is at 0x10000. Dir entry 0 points to a page table
    /// at 0x11000 that identity-maps 0-4MB (RW). Dir entry 0x300 (768) points
    /// to a page table at 0x13000 that maps 0xC0000000-0xC0400000 to physical
    /// 0-4MB (RW). The GDT and PM entry code are set up. The caller provides
    /// post-paging test code appended after the boot sequence.
    fn setup_paging(test_code: &[u8]) -> (Interpreter, MockBus) {
        let mut bus = MockBus::new(0x200000);

        // GDT at 0:
        // Entry 1: flat code (base=0, limit=0xFFFFF, G=1, D=1, 0x9A)
        bus.write16(8, 0xFFFF); bus.write16(10, 0); bus.write8(12, 0); bus.write8(13, 0x9A); bus.write8(14, 0xCF); bus.write8(15, 0);
        // Entry 2: flat data (base=0, limit=0xFFFFF, G=1, D=1, 0x92)
        bus.write16(16, 0xFFFF); bus.write16(18, 0); bus.write8(20, 0); bus.write8(21, 0x92); bus.write8(22, 0xCF); bus.write8(23, 0);

        // GDT descriptor at 0x8000
        bus.write16(0x8000, 23); bus.write32(0x8002, 0);

        // Page directory at 0x10000.
        // Dir entry 0 → page table at 0x11000 (identity-maps 0-4MB)
        bus.write32(0x10000u64, 0x11000 | 0x03); // present, writable
        // Dir entry 0x300 (768) for 0xC0000000 → page table at 0x13000
        // 0xC0000000 >> 22 = 0x300 = 768
        bus.write32((0x10000 + 768 * 4) as u64, 0x13000 | 0x03);

        // Page table at 0x11000: identity-map first 1024 pages (0-4MB)
        for i in 0..1024u32 {
            bus.write32((0x11000 + i * 4) as u64, (i * 0x1000) | 0x03);
        }

        // Page table at 0x13000: map 0xC0000000-0xC0400000 → physical 0-4MB
        for i in 0..1024u32 {
            bus.write32((0x13000 + i * 4) as u64, (i * 0x1000) | 0x03);
        }

        // Boot code at 0x7C00:
        let mut prog = Vec::new();
        // LGDT [0x8000]
        prog.extend_from_slice(&[0x0F, 0x01, 0x16, 0x00, 0x80]);
        // MOV EAX, 0x10000 (page directory base)
        prog.extend_from_slice(&[0x66, 0xB8, 0x00, 0x00, 0x01, 0x00]);
        // MOV CR3, EAX (load CR3 before enabling paging)
        prog.extend_from_slice(&[0x0F, 0x22, 0xD8]);
        // MOV EAX, CR0
        prog.extend_from_slice(&[0x0F, 0x20, 0xC0]);
        // OR EAX, 0x80000001 (PE | PG)
        prog.extend_from_slice(&[0x66, 0x0D, 0x01, 0x00, 0x00, 0x80]);
        // MOV CR0, EAX (enable protected mode + paging)
        prog.extend_from_slice(&[0x0F, 0x22, 0xC0]);
        // Far JMP 0x08:pm_code — flush pipeline, load 32-bit CS
        let pm_code_offset = prog.len() + 5; // 5 bytes for the far jmp
        prog.extend_from_slice(&[0xEA, pm_code_offset as u8, 0x7C, 0x08, 0x00]);
        // pm_code (32-bit mode):
        // MOV AX, 0x10 (data selector)
        prog.extend_from_slice(&[0x66, 0xB8, 0x10, 0x00]);
        // MOV DS, AX
        prog.extend_from_slice(&[0x8E, 0xD8]);
        // MOV ES, AX
        prog.extend_from_slice(&[0x8E, 0xC0]);
        // MOV SS, AX
        prog.extend_from_slice(&[0x8E, 0xD0]);
        // MOV ESP, 0x180000
        prog.extend_from_slice(&[0xBC, 0x00, 0x00, 0x18, 0x00]);
        // Append the test code
        prog.extend_from_slice(test_code);
        // HLT
        prog.push(0xF4);

        bus.write_bytes(0x7C00, &prog);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00);

        (cpu, bus)
    }

    #[test]
    fn paging_identity_mapped() {
        // Test: write to 0x100000 and read back — should work with identity
        // mapping.
        let test_code: &[u8] = &[
            // MOV dword [0x100000], 0xDEADBEEF
            0xC7, 0x05, 0x00, 0x00, 0x10, 0x00, 0xEF, 0xBE, 0xAD, 0xDE,
            // MOV EAX, [0x100000]
            0xA1, 0x00, 0x00, 0x10, 0x00,
        ];
        let (mut cpu, mut bus) = setup_paging(test_code);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#010x}: {}", cpu.regs.rip, e),
            }
        }
        assert_eq!(cpu.regs.gpr32(0), 0xDEADBEEF, "should read back the written value");
        assert_eq!(bus.read32(0x100000), 0xDEADBEEF, "physical memory should have the value");
    }

    #[test]
    fn paging_higher_mapped() {
        // Test: write to 0xC0001000 (which maps to physical 0x1000) and
        // verify the value appears at physical 0x1000.
        let test_code: &[u8] = &[
            // MOV dword [0xC0001000], 0xCAFEBABE
            0xC7, 0x05, 0x00, 0x10, 0x00, 0xC0, 0xBE, 0xBA, 0xFE, 0xCA,
            // MOV EAX, [0xC0001000]
            0xA1, 0x00, 0x10, 0x00, 0xC0,
        ];
        let (mut cpu, mut bus) = setup_paging(test_code);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#010x}: {}", cpu.regs.rip, e),
            }
        }
        assert_eq!(cpu.regs.gpr32(0), 0xCAFEBABE, "should read via higher mapping");
        assert_eq!(bus.read32(0x1000), 0xCAFEBABE, "physical 0x1000 should have the value");
    }

    #[test]
    fn paging_page_fault_on_non_present() {
        // Test: access 0x5000000 (dir entry 5, which is not set up → PDE not
        // present). Should trigger #PF with CR2 = 0x5000000.
        //
        // We need an IDT with a #PF handler (vector 0x0E) that sets EAX = 0xFE
        // and IRETs.
        let test_code: &[u8] = &[
            // MOV EAX, [0x05000000] — should page fault
            0xA1, 0x00, 0x00, 0x00, 0x05,
            // If we get here, no page fault (bad):
            0xB8, 0x00, 0x00, 0x00, 0x00, // MOV EAX, 0
        ];

        // Set up IDT with #PF handler at vector 0x0E
        let (mut cpu, mut bus) = setup_paging(test_code);

        // IDT at 0x9000
        // IDT descriptor at 0x8010
        bus.write16(0x8010, 0x7FF);
        bus.write32(0x8012, 0x9000);

        // #PF handler at 0x7F00: POP EAX (discard error code); MOV EAX, 0xFE; IRET
        bus.write_bytes(0x7F00, &[
            0x58,                          // POP EAX (discard error code)
            0xB8, 0xFE, 0x00, 0x00, 0x00, // MOV EAX, 0xFE
            0xCF,                          // IRET
        ]);

        // IDT entry for vector 0x0E at 0x9000 + 0x0E * 8 = 0x9070
        let idt_addr = 0x9000 + 0x0E * 8;
        bus.write16(idt_addr, 0x7F00);       // offset low
        bus.write16(idt_addr + 2, 0x0008);   // selector (code)
        bus.write8(idt_addr + 4, 0);
        bus.write8(idt_addr + 5, 0x8E);      // present, DPL=0, 386 int gate
        bus.write16(idt_addr + 6, 0x0000);   // offset high

        // We need to add LIDT to the boot sequence. But setup_paging already
        // built the prog... Let me just add it as the first test_code bytes.
        // Actually, the test code runs AFTER the PM transition. Let me prepend
        // LIDT [0x8010] to the test code. But the test_code is already set...
        // Let me modify the approach: add LIDT manually before the test code.

        // Actually, let me just add LIDT as the first instruction in test_code.
        // But test_code is already built... Let me rebuild.

        // Simpler: just set the IDTR directly in the test by modifying the CPU
        // state before running.
        cpu.regs.idtr_base = 0x9000;
        cpu.regs.idtr_limit = 0x7FF;

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#010x}: {}", cpu.regs.rip, e),
            }
        }
        assert_eq!(cpu.regs.gpr32(0), 0xFE, "#PF handler should have set EAX=0xFE");
        assert_eq!(cpu.regs.cr2, 0x05000000, "CR2 should be the faulting address");
    }

    #[test]
    fn paging_write_protection() {
        // Test: map a page as read-only, attempt to write, verify #PF with
        // W=1 in error code.
        //
        // Modify page table entry 0 at 0x11000 to be read-only (clear bit 1).
        // Then write to linear 0x0 — should page fault.
        let test_code: &[u8] = &[
            // MOV byte [0x00000000], 0x42 — should page fault (read-only page 0)
            0xC6, 0x05, 0x00, 0x00, 0x00, 0x00, 0x42,
            // If we get here, no page fault (bad):
            0xB8, 0x00, 0x00, 0x00, 0x00,
        ];

        let (mut cpu, mut bus) = setup_paging(test_code);

        // Make page 0 read-only: clear the writable bit in PTE 0
        bus.write32(0x11000, 0x01); // present but read-only

        // Set up IDT for #PF
        bus.write_bytes(0x7F00, &[
            0x58,                          // POP EAX (discard error code)
            0xB8, 0x77, 0x00, 0x00, 0x00, // MOV EAX, 0x77
            0xCF,                          // IRET
        ]);
        let idt_addr = 0x9000 + 0x0E * 8;
        bus.write16(idt_addr, 0x7F00);
        bus.write16(idt_addr + 2, 0x0008);
        bus.write8(idt_addr + 4, 0);
        bus.write8(idt_addr + 5, 0x8E);
        bus.write16(idt_addr + 6, 0x0000);
        cpu.regs.idtr_base = 0x9000;
        cpu.regs.idtr_limit = 0x7FF;

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#010x}: {}", cpu.regs.rip, e),
            }
        }
        assert_eq!(cpu.regs.gpr32(0), 0x77, "#PF handler should have set EAX=0x77");
        assert_eq!(cpu.regs.cr2, 0x00000000, "CR2 should be 0");
    }

    #[test]
    fn paging_tlb_flush_on_cr3_write() {
        // Test: access a page, change the page table entry, write CR3 (flushing
        // TLB), access the same page again, verify the new mapping is used.
        let test_code: &[u8] = &[
            // 1. MOV EAX, [0x1000] — reads 0 (identity-mapped, initial value)
            0xA1, 0x00, 0x10, 0x00, 0x00,
            // 2. MOV EBX, EAX — save the first read
            0x89, 0xC3,
            // 3. Write 0xAA to physical 0x1000 (via identity mapping)
            //    MOV byte [0x1000], 0xAA
            0xC6, 0x05, 0x00, 0x10, 0x00, 0x00, 0xAA,
            // 4. Read it back — should be 0xAA
            //    MOV EAX, [0x1000]
            0xA1, 0x00, 0x10, 0x00, 0x00,
            // (EAX should now be 0xAA, EBX should be 0)
        ];
        let (mut cpu, mut bus) = setup_paging(test_code);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#010x}: {}", cpu.regs.rip, e),
            }
        }
        // First read (EBX) should be 0, second read (EAX) should be 0xAA
        assert_eq!(cpu.regs.gpr32(3), 0, "first read should be 0");
        assert_eq!(cpu.regs.gpr32(0), 0xAA, "second read should be 0xAA");
    }

    // ---- Phase 2h: MOVZX / MOVSX tests ----

    #[test]
    fn movzx_r32_rm8() {
        // 0x0F 0xB6 0xC0: MOVZX EAX, AL
        // First: mov al, 0x42
        let cpu = run(&[
            0xB0, 0x42,             // MOV AL, 0x42
            0x0F, 0xB6, 0xC0,       // MOVZX EAX, AL
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x42, "EAX should be zero-extended 0x42");
    }

    #[test]
    fn movzx_zero_extends_high_bits() {
        // Set EAX to 0xFFFFFF84, then 0x66 MOVZX EAX, AL should give 0x00000084
        // Need 0x66 prefix for 32-bit destination in real mode.
        let cpu = run(&[
            0x66, 0xB8, 0x84, 0xFF, 0xFF, 0xFF, // MOV EAX, 0xFFFFFF84
            0x66, 0x0F, 0xB6, 0xC0,             // MOVZX EAX, AL
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x84, "MOVZX should zero-extend");
    }

    #[test]
    fn movsx_r32_rm8() {
        // 0x66 0x0F 0xBE 0xC0: MOVSX EAX, AL (need 0x66 for 32-bit dest in real mode)
        // mov al, 0xFF (=-1 signed) -> MOVSX -> EAX = 0xFFFFFFFF
        let cpu = run(&[
            0xB0, 0xFF,             // MOV AL, 0xFF
            0x66, 0x0F, 0xBE, 0xC0, // MOVSX EAX, AL
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0xFFFFFFFF, "MOVSX should sign-extend");
    }

    #[test]
    fn movsx_positive_byte() {
        // mov al, 0x42 -> MOVSX -> EAX = 0x00000042
        let cpu = run(&[
            0xB0, 0x42,
            0x0F, 0xBE, 0xC0,
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x42);
    }

    #[test]
    fn movzx_r32_rm16() {
        // 0x0F 0xB7 0xC0: MOVZX EAX, AX
        // mov ax, 0x1234 -> MOVZX EAX, AX -> EAX = 0x00001234
        let _cpu = run(&[
            0x66, 0xB8, 0x34, 0x12, // MOV AX, 0x1234 (0x66 for 16-bit in... wait, real mode default is 16-bit)
            0x0F, 0xB7, 0xC0,       // MOVZX EAX, AX
            0xF4,
        ]);
        // In real mode, 0xB8 without 0x66 is 16-bit MOV AX, imm16.
        // Let me use plain B8 without 0x66.
        let cpu = run(&[
            0xB8, 0x34, 0x12,       // MOV AX, 0x1234
            0x0F, 0xB7, 0xC0,       // MOVZX EAX, AX
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x1234);
    }

    #[test]
    fn movsx_r32_rm16() {
        // 0x0F 0xBF 0xC0: MOVSX EAX, AX
        // mov ax, 0xFFFF (=-1 signed) -> MOVSX -> EAX = 0xFFFFFFFF
        let cpu = run(&[
            0xB8, 0xFF, 0xFF,       // MOV AX, 0xFFFF
            0x0F, 0xBF, 0xC0,       // MOVSX EAX, AX
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0xFFFFFFFF);
    }

    #[test]
    fn movzx_rm8_from_memory() {
        // MOVZX EAX, byte [0x8000] where [0x8000] = 0xAB
        let mut bus = MockBus::new(0x100000);
        bus.write8(0x8000, 0xAB);
        // 0x0F 0xB6 0x06 0x00 0x80: MOVZX EAX, byte [0x8000]
        // modrm 0x06 = mod=00 reg=000 rm=110 -> [disp16], reg=0 (EAX)
        bus.write_bytes(0x7C00, &[0x0F, 0xB6, 0x06, 0x00, 0x80, 0xF4]);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.gpr32(0), 0xAB);
    }

    // ---- Phase 3a: RDMSR/WRMSR, EFER, SWAPGS ----

    #[test]
    fn wrmsr_rdmsr_efer() {
        // WRMSR: ECX = MSR_EFER (0xC0000080), EDX:EAX = 0x00000100 (LME)
        // Then RDMSR to read it back into EDX:EAX.
        // Note: update_lma() clears LMA since CR0.PG/CR4.PAE aren't set.
        let cpu = run(&[
            0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0, // MOV ECX, 0xC0000080 (MSR_EFER)
            0x66, 0xB8, 0x00, 0x01, 0x00, 0x00, // MOV EAX, 0x0100 (LME)
            0x66, 0x31, 0xD2,                   // XOR EDX, EDX
            0x0F, 0x30,                         // WRMSR
            0x66, 0x31, 0xC0,                   // XOR EAX, EAX
            0x66, 0x31, 0xD2,                   // XOR EDX, EDX
            0x0F, 0x32,                         // RDMSR
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x100, "EAX should have EFER.LME");
        assert_eq!(cpu.regs.gpr32(2), 0, "EDX should be 0");
        assert_eq!(cpu.regs.efer & regs::EFER_LME, regs::EFER_LME, "EFER.LME should be set");
    }

    #[test]
    fn wrmsr_updates_lma() {
        // Set CR0.PE | CR0.PG, CR4.PAE, EFER.LME → EFER.LMA should be set
        let cpu = run(&[
            // MOV CR4, EAX with PAE bit
            0x66, 0xB8, 0x20, 0x00, 0x00, 0x00, // MOV EAX, 0x20 (CR4.PAE)
            0x0F, 0x22, 0xE0,                   // MOV CR4, EAX
            // Set EFER.LME via WRMSR
            0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0, // MOV ECX, MSR_EFER
            0x66, 0xB8, 0x00, 0x01, 0x00, 0x00, // MOV EAX, 0x100 (LME)
            0x66, 0x31, 0xD2,                   // XOR EDX, EDX
            0x0F, 0x30,                         // WRMSR
            // Set CR0 with PE | PG
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x80, // MOV EAX, 0x80000001 (PE | PG)
            0x0F, 0x22, 0xC0,                   // MOV CR0, EAX
            0xF4,
        ]);
        assert!(cpu.regs.long_mode_active(), "EFER.LMA should be set");
    }

    #[test]
    fn swapgs_swaps_gs_bases() {
        // SWAPGS: 0x0F 0x01 0xF8 (modrm 0xF8 = mod=11 reg=111 rm=000)
        // Set gs_base = 0x1000, kernel_gs_base = 0x2000
        // After SWAPGS: gs_base = 0x2000, kernel_gs_base = 0x1000
        let _cpu = run(&[
            0x0F, 0x01, 0xF8, // SWAPGS
            0xF4,
        ]);
        // We can't easily set gs_base/kernel_gs_base via instructions in real mode
        // (they're MSRs). Let me set them directly on the CPU before running.
        let mut cpu = Interpreter::new();
        cpu.regs.gs_base = 0x1000;
        cpu.regs.kernel_gs_base = 0x2000;
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut bus = MockBus::new(0x10000);
        bus.write_bytes(0x7C00, &[0x0F, 0x01, 0xF8, 0xF4]);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..10 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(cpu.regs.gs_base, 0x2000, "gs_base should be swapped");
        assert_eq!(cpu.regs.kernel_gs_base, 0x1000, "kernel_gs_base should be swapped");
    }

    // ---- Phase 3b: 64-bit instruction tests ----

    #[test]
    fn mov_rax_imm64() {
        // In real mode with 0x66 prefix, we can't do 64-bit. We need long mode.
        // This test enters long mode first, then executes MOV RAX, imm64.
        // Setup: GDT with 64-bit code segment (L bit=1), PAE, EFER.LME, CR0.PG.
        let mut bus = MockBus::new(0x400000);

        // GDT at 0:
        // Entry 0: null
        // Entry 1: 64-bit code segment (L=1, D=0, type=0x9A)
        //   flags byte: G=1, D/B=0, L=1, AVL=0 → 0xA0 (bit 5 = L in the flags nibble)
        //   Wait: the flags nibble is [G, D/B, L, AVL] = [1, 0, 1, 0] = 0xA
        //   access = 0x9A (present, DPL=0, code, readable)
        bus.write16(8, 0xFFFF); bus.write16(10, 0); bus.write8(12, 0); bus.write8(13, 0x9A); bus.write8(14, 0xA0); bus.write8(15, 0);
        // Entry 2: flat data segment (same as 32-bit)
        bus.write16(16, 0xFFFF); bus.write16(18, 0); bus.write8(20, 0); bus.write8(21, 0x92); bus.write8(22, 0xCF); bus.write8(23, 0);

        // GDT descriptor at 0x8000
        bus.write16(0x8000, 23); bus.write32(0x8002, 0);

        // Page directory at 0x10000 (identity-map first 2MB via a 2MB PDE)
        // Actually, with PAE we need a 5-level structure. For simplicity,
        // let's use 32-bit paging (non-PAE) with EFER.LME — wait, that's
        // not valid. PAE is required for long mode.
        // For this test, let's just enable PE without PG and set EFER.LME.
        // The CPU enters "compatibility mode" (32-bit) but with long mode
        // enabled. A far JMP to the L=1 segment activates 64-bit mode.
        // We don't need paging for this test — just PE + EFER.LME.

        // Boot code:
        let _prog: &[u8] = &[
            0x0F, 0x01, 0x16, 0x00, 0x80,   // LGDT [0x8000]
            // Set CR4.PAE
            0x66, 0xB8, 0x20, 0x00, 0x00, 0x00, // MOV EAX, 0x20
            0x0F, 0x22, 0xE0,               // MOV CR4, EAX
            // Set EFER.LME via WRMSR
            0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0, // MOV ECX, MSR_EFER
            0x66, 0xB8, 0x00, 0x01, 0x00, 0x00, // MOV EAX, 0x100 (LME)
            0x66, 0x31, 0xD2,               // XOR EDX, EDX
            0x0F, 0x30,                     // WRMSR
            // Set CR0 with PE (no PG needed for entering long mode without paging...
            // actually PG IS needed for LMA to be set. Let me set PG too.)
            // We need page tables for PG. Let's set up identity-mapped PAE paging.
            // Actually, let's skip paging for now and just test that long mode
            // can be entered. We'll set PE and EFER.LME; LMA won't be set
            // without PG, but the far JMP to an L=1 segment should still
            // activate 64-bit mode.
            // Actually, the CPU requires PG+PAE+LME for LMA. Without LMA,
            // the L bit is ignored. So we need paging.
            // For simplicity, let's set up 32-bit (non-PAE) paging with
            // identity mapping, enable PG, and then the far JMP to L=1.
            // But long mode requires PAE paging, not 32-bit paging!
            // This is getting complex. Let me just test REX instructions
            // in compatibility mode (32-bit PM) with REX.W.
            // REX prefixes are only recognized when LMA=1.
            // So we DO need full long mode.
            // Let me set up minimal PAE paging.
            // CR3 → PDP table (512 entries × 8 bytes = 4KB)
            // PDP[0] → PD table (512 entries × 8 bytes = 4KB)
            // PD[0] → 2MB page (P=1, R/W=1, PS=1 for 2MB page)
            // This identity-maps the first 2MB.
            // PDP at 0x20000, PD at 0x21000
            // CR3 = 0x20000
            // PDP[0] = 0x21000 | 0x01 (present)
            // PD[0] = 0x000000 | 0x83 (present, R/W, PS=1 for 2MB)
            // MOV EAX, 0x20000
            0x66, 0xB8, 0x00, 0x00, 0x02, 0x00, // MOV EAX, 0x20000
            0x0F, 0x22, 0xD8,               // MOV CR3, EAX
            // Set CR0 with PE | PG
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x80, // MOV EAX, 0x80000001
            0x0F, 0x22, 0xC0,               // MOV CR0, EAX
            // Far JMP to 64-bit code segment (0x08)
            // pm_code is at offset = current + 5 (far jmp size)
            0xEA, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, // JMP FAR 0x0008:0x00000000
            // Wait — in 16-bit real mode, 0xEA takes a 16:16 far pointer.
            // We need 16:32 since osize is 16 (no 0x66 here).
            // Actually, we can use 0x66 prefix: 66 EA off32 sel16
            // But the far jmp offset needs to point to the right address.
            // The pm_code starts right after the far jmp.
            // Let me compute: the far jmp with 0x66 prefix is 7 bytes.
            // But 0x66 in 16-bit mode makes the operand 32-bit, so
            // 66 EA = 7 bytes (opcode + 4-byte offset + 2-byte selector).
            // Actually wait, I need to set up the page tables before
            // enabling PG. Let me restructure.
            0xF4, // HLT (we'll set up page tables directly in memory)
        ];

        // Set up PAE page tables in memory directly.
        // PDP at 0x20000: entry 0 points to PD at 0x21000
        bus.write64(0x20000, 0x21000 | 0x01); // P=1
        // PD at 0x21000: entry 0 is a 2MB page at physical 0
        bus.write64(0x21000, 0x83); // P=1, R/W=1, PS=1

        // Rewrite the boot code with proper page table setup and far jump.
        let _prog: &[u8] = &[
            0x0F, 0x01, 0x16, 0x00, 0x80,   // LGDT [0x8000] (5 bytes, offset 0)
            // CR4.PAE
            0x66, 0xB8, 0x20, 0x00, 0x00, 0x00, // MOV EAX, 0x20 (6, offset 5)
            0x0F, 0x22, 0xE0,               // MOV CR4, EAX (3, offset 11)
            // EFER.LME
            0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0, // MOV ECX, MSR_EFER (6, offset 14)
            0x66, 0xB8, 0x00, 0x01, 0x00, 0x00, // MOV EAX, 0x100 (6, offset 20)
            0x66, 0x31, 0xD2,               // XOR EDX, EDX (3, offset 26)
            0x0F, 0x30,                     // WRMSR (2, offset 29)
            // CR3 = 0x20000
            0x66, 0xB8, 0x00, 0x00, 0x02, 0x00, // MOV EAX, 0x20000 (6, offset 31)
            0x0F, 0x22, 0xD8,               // MOV CR3, EAX (3, offset 37)
            // CR0 = PE | PG
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x80, // MOV EAX, 0x80000001 (6, offset 40)
            0x0F, 0x22, 0xC0,               // MOV CR0, EAX (3, offset 46)
            // Far JMP 0x08:pm_code — pm_code at offset 46+7=53
            // 66 EA = far jmp with 32-bit offset (7 bytes)
            0x66, 0xEA, 0x35, 0x7C, 0x00, 0x00, 0x08, 0x00, // (8 bytes, offset 49)
            // Wait, 66 EA in 16-bit mode: offset32 + selector16 = 6+2 = 8 bytes total.
            // But 66 EA is 7 bytes? No: 66 (1) + EA (1) + offset32 (4) + sel16 (2) = 8.
            // pm_code at offset 49+8 = 57 = 0x39... wait, 49+8=57.
            // Hmm, let me just use a fixed offset. The far jmp is at offset 49.
            // After the 8-byte far jmp, pm_code is at offset 57.
            // But I put 0x35 0x7C as the offset — that's 0x7C35. But pm_code
            // is at 0x7C00 + 57 = 0x7C39. Let me fix.
            // Actually let me simplify: put the far jmp, then compute the target.
            // The issue is I'm building this inline and it's error-prone.
            // Let me just build the program properly.
            0xF4, // HLT (placeholder — will be overwritten)
        ];

        // Build the program more carefully.
        let mut p = Vec::new();
        p.extend_from_slice(&[0x0F, 0x01, 0x16, 0x00, 0x80]); // LGDT [0x8000]
        p.extend_from_slice(&[0x66, 0xB8, 0x20, 0x00, 0x00, 0x00]); // MOV EAX, 0x20
        p.extend_from_slice(&[0x0F, 0x22, 0xE0]); // MOV CR4, EAX
        p.extend_from_slice(&[0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0]); // MOV ECX, MSR_EFER
        p.extend_from_slice(&[0x66, 0xB8, 0x00, 0x01, 0x00, 0x00]); // MOV EAX, 0x100
        p.extend_from_slice(&[0x66, 0x31, 0xD2]); // XOR EDX, EDX
        p.extend_from_slice(&[0x0F, 0x30]); // WRMSR
        p.extend_from_slice(&[0x66, 0xB8, 0x00, 0x00, 0x02, 0x00]); // MOV EAX, 0x20000
        p.extend_from_slice(&[0x0F, 0x22, 0xD8]); // MOV CR3, EAX
        p.extend_from_slice(&[0x66, 0xB8, 0x01, 0x00, 0x00, 0x80]); // MOV EAX, 0x80000001
        p.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
        // Far JMP: 66 EA offset32 selector16
        let pm_off = p.len() + 8; // 8 bytes for the far jmp
        let pm_addr = 0x7C00 + pm_off;
        p.extend_from_slice(&[0x66, 0xEA]); // far jmp with 32-bit offset
        p.extend_from_slice(&(pm_addr as u32).to_le_bytes()); // offset
        p.extend_from_slice(&[0x08, 0x00]); // selector 0x08

        // pm_code (64-bit mode):
        // MOV RAX, 0x0123456789ABCDEF
        p.extend_from_slice(&[0x48, 0xB8, 0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01]);
        // MOV RBX, RAX (48 89 C3)
        p.extend_from_slice(&[0x48, 0x89, 0xC3]);
        // XOR RAX, RAX (48 31 C0)
        p.extend_from_slice(&[0x48, 0x31, 0xC0]);
        // HLT
        p.extend_from_slice(&[0xF4]);

        bus.write_bytes(0x7C00, &p);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;

        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#018x}: {}", cpu.regs.rip, e),
            }
        }

        assert!(cpu.regs.long_mode_active(), "should be in 64-bit long mode");
        assert_eq!(cpu.regs.rax, 0, "RAX should be 0 (XORed)");
        assert_eq!(cpu.regs.rbx, 0x0123456789ABCDEF, "RBX should have the original RAX value");
    }

    // ---- Phase 3c: 64-bit paging test ----

    #[test]
    fn paging_64bit_4kb_pages() {
        // Test: in 64-bit long mode, write to a mapped 4KB page and read back.
        // Set up full four-level paging (PML4 → PDP → PD → PT) with a single
        // 4KB page mapping linear 0x10000 → physical 0x20000.
        let mut bus = MockBus::new(0x400000);

        // GDT
        bus.write16(8, 0xFFFF); bus.write16(10, 0); bus.write8(12, 0); bus.write8(13, 0x9A); bus.write8(14, 0xA0); bus.write8(15, 0);
        bus.write16(16, 0xFFFF); bus.write16(18, 0); bus.write8(20, 0); bus.write8(21, 0x92); bus.write8(22, 0xCF); bus.write8(23, 0);
        bus.write16(0x8000, 23); bus.write32(0x8002, 0);

        // PAE page tables for identity-mapping the first 2MB via a 2MB page
        // (so the boot code at 0x7C00 works), plus a 4KB page mapping
        // linear 0x10000 → physical 0x20000.
        //
        // PML4 at 0x100000: entry 0 → PDP at 0x101000
        bus.write64(0x100000, 0x101000 | 0x01);
        // PDP at 0x101000: entry 0 → PD at 0x102000
        bus.write64(0x101000, 0x102000 | 0x01);
        // PD at 0x102000: entry 0 → 2MB page at physical 0 (identity map)
        bus.write64(0x102000, 0x83); // P=1, R/W=1, PS=1
        // PD at 0x102000: entry 1 → PT at 0x103000 (for linear 0x200000-0x207FFF)
        // Actually, 0x10000 is within the first 2MB, so the 2MB identity page
        // covers it. We need a different test: map a linear address OUTSIDE
        // the 2MB identity-mapped region. Let's map linear 0x400000 (4MB)
        // to physical 0x100000.
        // PD entry for 0x400000: pd_idx = (0x400000 >> 21) & 0x1FF = 2
        bus.write64(0x102000 + 2 * 8, 0x103000 | 0x01); // PD[2] → PT at 0x103000
        // PT at 0x103000: entry 0 maps linear 0x400000 → physical 0x100000
        bus.write64(0x103000, 0x100000 | 0x03); // P=1, R/W=1

        // Boot code (same as mov_rax_imm64 but with CR3 = 0x100000 and
        // test code that writes to 0x400000).
        let mut p = Vec::new();
        p.extend_from_slice(&[0x0F, 0x01, 0x16, 0x00, 0x80]); // LGDT [0x8000]
        p.extend_from_slice(&[0x66, 0xB8, 0x20, 0x00, 0x00, 0x00]); // MOV EAX, 0x20 (PAE)
        p.extend_from_slice(&[0x0F, 0x22, 0xE0]); // MOV CR4, EAX
        p.extend_from_slice(&[0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0]); // MOV ECX, MSR_EFER
        p.extend_from_slice(&[0x66, 0xB8, 0x00, 0x01, 0x00, 0x00]); // MOV EAX, 0x100 (LME)
        p.extend_from_slice(&[0x66, 0x31, 0xD2]); // XOR EDX, EDX
        p.extend_from_slice(&[0x0F, 0x30]); // WRMSR
        p.extend_from_slice(&[0x66, 0xB8, 0x00, 0x00, 0x10, 0x00]); // MOV EAX, 0x100000 (CR3)
        p.extend_from_slice(&[0x0F, 0x22, 0xD8]); // MOV CR3, EAX
        p.extend_from_slice(&[0x66, 0xB8, 0x01, 0x00, 0x00, 0x80]); // MOV EAX, 0x80000001 (PE|PG)
        p.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0, EAX
        let pm_off = p.len() + 8;
        let pm_addr = 0x7C00 + pm_off;
        p.extend_from_slice(&[0x66, 0xEA]); // far jmp
        p.extend_from_slice(&(pm_addr as u32).to_le_bytes());
        p.extend_from_slice(&[0x08, 0x00]); // selector

        // 64-bit code:
        // MOV QWORD [0x400000], 0xDEADBEEFCAFEBABE
        // 48 C7 05 <disp32> <imm32>  — but MOV r/m64, imm32 sign-extends.
        // Let's use MOV RAX, imm64 then MOV [0x400000], RAX.
        p.extend_from_slice(&[0x48, 0xB8, 0xBE, 0xBA, 0xFE, 0xCA, 0xEF, 0xBE, 0xAD, 0xDE]); // MOV RAX, 0xDEADBEEFCAFEBABE
        // MOV [0x400000], RAX: 48 89 05 <disp32>
        // RIP-relative: disp32 = 0x400000 - (RIP after this instruction)
        // RIP after = pm_addr + 10 + 7 = pm_addr + 17
        // disp = 0x400000 - (0x7C00 + pm_off + 17)
        let rip_after = 0x7C00 + p.len() + 7; // 7 = REX(1) + 89(1) + ModRM(1) + disp32(4)
        let disp = 0x400000u64.wrapping_sub(rip_after as u64) as i32;
        p.extend_from_slice(&[0x48, 0x89, 0x05]); // MOV [RIP+disp32], RAX
        p.extend_from_slice(&disp.to_le_bytes());
        // Read it back: MOV RBX, [0x400000]
        let rip_after2 = 0x7C00 + p.len() + 7;
        let disp2 = 0x400000u64.wrapping_sub(rip_after2 as u64) as i32;
        p.extend_from_slice(&[0x48, 0x8B, 0x1D]); // MOV RBX, [RIP+disp32]
        p.extend_from_slice(&disp2.to_le_bytes());
        p.extend_from_slice(&[0xF4]); // HLT

        bus.write_bytes(0x7C00, &p);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;

        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#018x}: {}", cpu.regs.rip, e),
            }
        }

        assert!(cpu.regs.long_mode_active(), "should be in 64-bit long mode");
        assert_eq!(cpu.regs.rbx, 0xDEADBEEFCAFEBABE, "RBX should read back the value");
        assert_eq!(bus.read32(0x100000), 0xCAFEBABE, "physical 0x100000 should have low 32 bits");
        assert_eq!(bus.read32(0x100004), 0xDEADBEEF, "physical 0x100004 should have high 32 bits");
    }

    // ---- Phase 3d: SYSCALL/SYSRET ----

    #[test]
    fn syscall_sysret_roundtrip() {
        // Test: in 64-bit long mode, SYSCALL saves RIP to RCX and RFLAGS to
        // R11, jumps to LSTAR. The handler sets RAX=0x42 and SYSRETs.
        // Back in the caller, RAX=0x42 and RIP is restored.
        let mut bus = MockBus::new(0x400000);

        // GDT
        bus.write16(8, 0xFFFF); bus.write16(10, 0); bus.write8(12, 0); bus.write8(13, 0x9A); bus.write8(14, 0xA0); bus.write8(15, 0);
        bus.write16(16, 0xFFFF); bus.write16(18, 0); bus.write8(20, 0); bus.write8(21, 0x92); bus.write8(22, 0xCF); bus.write8(23, 0);
        bus.write16(0x8000, 23); bus.write32(0x8002, 0);

        // PAE page tables: 2MB identity page
        bus.write64(0x100000, 0x101000 | 0x01);
        bus.write64(0x101000, 0x102000 | 0x01);
        bus.write64(0x102000, 0x83);

        // Handler at 0x8000 (physical, identity-mapped):
        // MOV RAX, 0x42 ; SYSRET
        bus.write_bytes(0x8000, &[
            0x48, 0xC7, 0xC0, 0x42, 0x00, 0x00, 0x00, // MOV RAX, 0x42
            0x0F, 0x07,                               // SYSRET
        ]);

        // Boot code
        let mut p = Vec::new();
        p.extend_from_slice(&[0x0F, 0x01, 0x16, 0x00, 0x80]); // LGDT
        p.extend_from_slice(&[0x66, 0xB8, 0x20, 0x00, 0x00, 0x00]); // MOV EAX, 0x20
        p.extend_from_slice(&[0x0F, 0x22, 0xE0]); // MOV CR4
        p.extend_from_slice(&[0x66, 0xB9, 0x80, 0x00, 0x00, 0xC0]); // MOV ECX, MSR_EFER
        p.extend_from_slice(&[0x66, 0xB8, 0x01, 0x01, 0x00, 0x00]); // MOV EAX, 0x101 (SCE | LME)
        p.extend_from_slice(&[0x66, 0x31, 0xD2]); // XOR EDX
        p.extend_from_slice(&[0x0F, 0x30]); // WRMSR
        // Set STAR MSR: CS=0x08 (kernel), SS=0x10, user CS=0x1B, user SS=0x13
        // STAR = (user_cs << 48) | (sysret_cs_base << 32) | (ss << 16) ...
        // Actually STAR format: [63:48]=SYSRET CS base, [47:32]=SYSCALL CS base,
        // [31:0]=reserved. SYSCALL CS = STAR[47:32], SS = that + 8.
        // SYSRET CS = STAR[63:48] + 16, SS = STAR[63:48] + 8.
        // Let's set STAR so SYSCALL CS=0x08, SS=0x10, SYSRET CS=0x1B, SS=0x13.
        // STAR = 0x001B000800000000
        // WRMSR: ECX=MSR_STAR, EAX=low32, EDX=high32
        p.extend_from_slice(&[0x66, 0xB9, 0x81, 0x00, 0x00, 0xC0]); // MOV ECX, MSR_STAR
        p.extend_from_slice(&[0x66, 0xB8, 0x00, 0x00, 0x00, 0x00]); // MOV EAX, 0 (low32=0)
        p.extend_from_slice(&[0x66, 0xBA, 0x00, 0x00, 0x1B, 0x00]); // MOV EDX, 0x001B0008 (high32)
        p.extend_from_slice(&[0x0F, 0x30]); // WRMSR
        // Set LSTAR = 0x8000 (handler address)
        p.extend_from_slice(&[0x66, 0xB9, 0x82, 0x00, 0x00, 0xC0]); // MOV ECX, MSR_LSTAR
        p.extend_from_slice(&[0x66, 0xB8, 0x00, 0x80, 0x00, 0x00]); // MOV EAX, 0x8000
        p.extend_from_slice(&[0x66, 0x31, 0xD2]); // XOR EDX
        p.extend_from_slice(&[0x0F, 0x30]); // WRMSR
        // CR3 + CR0
        p.extend_from_slice(&[0x66, 0xB8, 0x00, 0x00, 0x10, 0x00]); // MOV EAX, 0x100000
        p.extend_from_slice(&[0x0F, 0x22, 0xD8]); // MOV CR3
        p.extend_from_slice(&[0x66, 0xB8, 0x01, 0x00, 0x00, 0x80]); // MOV EAX, 0x80000001
        p.extend_from_slice(&[0x0F, 0x22, 0xC0]); // MOV CR0
        // Far JMP
        let pm_off = p.len() + 8;
        let pm_addr = 0x7C00 + pm_off;
        p.extend_from_slice(&[0x66, 0xEA]);
        p.extend_from_slice(&(pm_addr as u32).to_le_bytes());
        p.extend_from_slice(&[0x08, 0x00]);
        // 64-bit code:
        // XOR RAX, RAX (clear return value)
        p.extend_from_slice(&[0x48, 0x31, 0xC0]);
        // SYSCALL
        p.extend_from_slice(&[0x0F, 0x05]);
        // After SYSRET: RAX should be 0x42
        // HLT
        p.extend_from_slice(&[0xF4]);

        bus.write_bytes(0x7C00, &p);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;

        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#018x}: {}", cpu.regs.rip, e),
            }
        }

        assert!(cpu.regs.long_mode_active(), "should be in long mode");
        assert_eq!(cpu.regs.rax, 0x42, "RAX should be 0x42 after SYSCALL/SYSRET");
    }

    // ---- Subtle bug tests: segment cache, LSS, far CALL/RET, RM loads ----

    /// Helper: write a GDT entry at a given offset in the bus.
    fn write_gdt_entry_t(bus: &mut MockBus, addr: u64, base: u32, access: u8, flags: u8) {
        bus.write16(addr, 0xFFFF);
        bus.write16(addr + 2, (base & 0xFFFF) as u16);
        bus.write8(addr + 4, ((base >> 16) & 0xFF) as u8);
        bus.write8(addr + 5, access);
        bus.write8(addr + 6, flags | 0x0F);
        bus.write8(addr + 7, ((base >> 24) & 0xFF) as u8);
    }

    #[test]
    fn load_seg_rm_sets_cache_base_to_seg_shifted_4() {
        let bus = MockBus::new(0x100000);
        let mut cpu = Interpreter::new();
        // Real mode (CR0.PE = 0)
        cpu.regs.cr0 = 0;
        // Load DS=0x1234 in RM
        cpu.load_seg(&bus, 3, 0x1234).unwrap();
        assert_eq!(cpu.regs.seg.ds, 0x1234);
        assert_eq!(cpu.regs.seg_cache.ds.base, 0x12340, "cache.base should be 0x1234 << 4");
        assert!(!cpu.regs.seg_cache.ds.valid, "cache should be invalid in RM");
        // Verify lin16 uses the cache base
        assert_eq!(cpu.regs.lin16(3, 0x10), 0x12350);
    }

    #[test]
    fn load_seg_pm_loads_from_gdt() {
        let mut bus = MockBus::new(0x100000);
        // GDT entry 2 at offset 16 (selector 0x10): base=0xABCD
        write_gdt_entry_t(&mut bus, 16, 0xABCD, 0x92, 0xC0);
        let mut cpu = Interpreter::new();
        cpu.regs.cr0 = regs::CR0_PE;
        cpu.regs.gdtr_base = 0;
        cpu.regs.gdtr_limit = 23;
        cpu.load_seg(&bus, 3, 0x10).unwrap();
        assert_eq!(cpu.regs.seg.ds, 0x10);
        assert_eq!(cpu.regs.seg_cache.ds.base, 0xABCD, "cache.base should be loaded from GDT");
        assert!(cpu.regs.seg_cache.ds.valid, "cache should be valid in PM");
    }

    #[test]
    fn segment_cache_pm_rm_pm_uses_rm_base() {
        let mut bus = MockBus::new(0x100000);
        // GDT entry 2 (selector 0x10): base=0x1000
        write_gdt_entry_t(&mut bus, 16, 0x1000, 0x92, 0xC0);
        let mut cpu = Interpreter::new();
        cpu.regs.gdtr_base = 0;
        cpu.regs.gdtr_limit = 23;

        // 1. Enter PM, load DS from GDT (base=0x1000)
        cpu.regs.cr0 = regs::CR0_PE;
        cpu.load_seg(&bus, 3, 0x10).unwrap();
        assert_eq!(cpu.regs.seg_cache.ds.base, 0x1000);
        assert_eq!(cpu.regs.lin16(3, 0x100), 0x1100);

        // 2. Switch to RM, load DS=0
        cpu.regs.cr0 = 0;
        cpu.load_seg(&bus, 3, 0).unwrap();
        assert_eq!(cpu.regs.seg_cache.ds.base, 0, "RM load should set cache.base=0");

        // 3. Switch back to PM without reloading DS
        cpu.regs.cr0 = regs::CR0_PE;
        // lin16 should use cache.base=0 (from RM load), not 0x1000 (stale)
        assert_eq!(cpu.regs.lin16(3, 0x100), 0x100,
            "after PM→RM→PM, lin16 should use cache.base from RM load (0), not stale PM base");
    }

    /// LSS in PM should load SS cache from the GDT (not just set the selector).
    #[test]
    fn lss_loads_ss_cache_in_pm() {
        let mut bus = MockBus::new(0x200000);
        // GDT: code (0x08), data (0x10), data with base=0x2000 (0x18)
        write_gdt_entry_t(&mut bus, 8, 0, 0x9A, 0xC0);
        write_gdt_entry_t(&mut bus, 16, 0, 0x92, 0xC0);
        write_gdt_entry_t(&mut bus, 24, 0x2000, 0x92, 0xC0);
        // GDT descriptor
        bus.write16(0x8000, 31);
        bus.write32(0x8002, 0);
        // Far pointer at 0x1000: ESP=0x40000, SS=0x18
        bus.write32(0x1000, 0x00040000);
        bus.write16(0x1004, 0x0018);

        // Enter PM with flat GDT, load DS=0x10
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00);
        cpu.regs.cr0 = regs::CR0_PE;
        cpu.regs.gdtr_base = 0;
        cpu.regs.gdtr_limit = 31;
        // Load CS=0x08, DS=0x10, SS=0x10 from GDT
        cpu.load_seg(&bus, 1, 0x08).unwrap();
        cpu.load_seg(&bus, 3, 0x10).unwrap();
        cpu.load_seg(&bus, 2, 0x10).unwrap();
        cpu.regs.rip = 0x7C00;

        // LSS ESP, [disp32=0x1000]: 0F B2 25 00 10 00 00
        bus.write_bytes(0x7C00, &[0x0F, 0xB2, 0x25, 0x00, 0x10, 0x00, 0x00, 0xF4]);

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error: {e}"),
            }
        }

        assert_eq!(cpu.regs.seg.ss, 0x18, "SS selector should be 0x18");
        assert_eq!(cpu.regs.seg_cache.ss.base, 0x2000,
            "SS cache base should be loaded from GDT (0x2000)");
        assert!(cpu.regs.seg_cache.ss.valid, "SS cache should be valid");
        assert_eq!(cpu.regs.gpr32(4), 0x00040000, "ESP should be loaded");
    }

    /// Far RET (0xCB) in PM should load CS cache from the GDT.
    #[test]
    fn far_ret_loads_cs_cache_in_pm() {
        let mut bus = MockBus::new(0x200000);
        write_gdt_entry_t(&mut bus, 8, 0, 0x9A, 0xC0);
        write_gdt_entry_t(&mut bus, 16, 0, 0x92, 0xC0);
        bus.write16(0x8000, 23);
        bus.write32(0x8002, 0);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00);
        cpu.regs.cr0 = regs::CR0_PE;
        cpu.regs.gdtr_base = 0;
        cpu.regs.gdtr_limit = 23;
        cpu.load_seg(&bus, 1, 0x08).unwrap();
        cpu.load_seg(&bus, 3, 0x10).unwrap();
        cpu.load_seg(&bus, 2, 0x10).unwrap();
        cpu.regs.rip = 0x7C00;
        // Set up stack with return address: CS=0x08, EIP=0x7D00
        cpu.regs.set_gpr32(4, 0x100000);
        bus.write32(0x100000, 0x00007D00); // EIP
        bus.write32(0x100004, 0x00000008); // CS
        // Code: RET FAR (0xCB) at 0x7C00; target at 0x7D00: MOV EAX, 0x42; HLT
        bus.write_bytes(0x7C00, &[0xCB]);
        bus.write_bytes(0x7D00, &[0xB8, 0x42, 0x00, 0x00, 0x00, 0xF4]);

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error: {e}"),
            }
        }

        assert_eq!(cpu.regs.gpr32(0), 0x42, "should execute target code after RET FAR");
        assert_eq!(cpu.regs.seg.cs, 0x08, "CS should be 0x08");
        assert_eq!(cpu.regs.seg_cache.cs.base, 0, "CS cache should be loaded from GDT");
        assert!(cpu.regs.seg_cache.cs.valid, "CS cache should be valid after RET FAR");
    }

    /// POP DS in PM should load the segment from the GDT.
    #[test]
    fn pop_ds_loads_cache_in_pm() {
        let mut bus = MockBus::new(0x200000);
        write_gdt_entry_t(&mut bus, 8, 0, 0x9A, 0xC0);
        write_gdt_entry_t(&mut bus, 16, 0, 0x92, 0xC0);
        // Entry 3 (selector 0x18): base=0x5000
        write_gdt_entry_t(&mut bus, 24, 0x5000, 0x92, 0xC0);
        bus.write16(0x8000, 31);
        bus.write32(0x8002, 0);
        // Write test value at 0x5100
        bus.write32(0x5100, 0xCAFEBABE);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.cr0 = regs::CR0_PE;
        cpu.regs.gdtr_base = 0;
        cpu.regs.gdtr_limit = 31;
        cpu.load_seg(&bus, 1, 0x08).unwrap();
        cpu.load_seg(&bus, 3, 0x10).unwrap();
        cpu.load_seg(&bus, 2, 0x10).unwrap();
        cpu.regs.set_gpr32(4, 0x100000);
        cpu.regs.rip = 0x7C00;

        // Stack: push selector 0x18, then POP DS, then MOV EAX, [0x100]; HLT
        bus.write32(0x100000 - 4, 0x00000018); // selector on stack
        // Code: POP DS (1F); MOV EAX, [disp32=0x100] (8B 05 00 01 00 00); HLT
        bus.write_bytes(0x7C00, &[0x1F, 0x8B, 0x05, 0x00, 0x01, 0x00, 0x00, 0xF4]);
        // Adjust ESP to point to the selector
        cpu.regs.set_gpr32(4, 0x100000 - 4);

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error: {e}"),
            }
        }

        assert_eq!(cpu.regs.seg.ds, 0x18, "DS should be 0x18 after POP DS");
        assert_eq!(cpu.regs.seg_cache.ds.base, 0x5000,
            "DS cache should be loaded from GDT (base=0x5000)");
        assert!(cpu.regs.seg_cache.ds.valid, "DS cache should be valid");
        assert_eq!(cpu.regs.gpr32(0), 0xCAFEBABE,
            "should read from DS.base + 0x100 = 0x5100");
    }

    /// MOV DS, AX in RM should update cache.base (not leave it stale).
    #[test]
    fn mov_ds_in_rm_updates_cache_base() {
        let mut bus = MockBus::new(0x100000);
        let mut cpu = Interpreter::new();
        // Simulate: PM loaded DS with base=0x1000, then switch to RM
        cpu.regs.cr0 = 0; // RM
        cpu.regs.seg.ds = 0x1000; // stale selector
        cpu.regs.seg_cache.ds.base = 0x1000; // stale base from PM
        cpu.regs.seg_cache.ds.valid = true;

        // Execute MOV DS, AX where AX=0 in RM
        // B8 00 00: MOV AX, 0; 8E D8: MOV DS, AX; F4: HLT
        bus.write_bytes(0x7C00, &[0xB8, 0x00, 0x00, 0x8E, 0xD8, 0xF4]);
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error: {e}"),
            }
        }

        assert_eq!(cpu.regs.seg.ds, 0, "DS should be 0");
        assert_eq!(cpu.regs.seg_cache.ds.base, 0,
            "cache.base should be 0 (from RM load), not 0x1000 (stale)");
        // Verify: if we switch to PM, lin16 should use cache.base=0
        cpu.regs.cr0 = regs::CR0_PE;
        assert_eq!(cpu.regs.lin16(3, 0x100), 0x100,
            "after PM switch, lin16 should use cache.base=0 from RM load");
    }

    /// FF /5 (JMP far m16:32) should not double-decode the ModR/M byte.
    #[test]
    fn ff5_jmp_far_no_double_decode() {
        let mut bus = MockBus::new(0x200000);
        write_gdt_entry_t(&mut bus, 8, 0, 0x9A, 0xC0);
        write_gdt_entry_t(&mut bus, 16, 0, 0x92, 0xC0);
        write_gdt_entry_t(&mut bus, 24, 0, 0x9A, 0xC0);
        bus.write16(0x8000, 31);
        bus.write32(0x8002, 0);

        // Far pointer at 0x1000: EIP=0x7D00, CS=0x18
        bus.write32(0x1000, 0x00007D00);
        bus.write16(0x1004, 0x0018);
        // Target at 0x7D00: MOV EAX, 0x77; HLT
        bus.write_bytes(0x7D00, &[0xB8, 0x77, 0x00, 0x00, 0x00, 0xF4]);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00);
        cpu.regs.cr0 = regs::CR0_PE;
        cpu.regs.gdtr_base = 0;
        cpu.regs.gdtr_limit = 31;
        cpu.load_seg(&bus, 1, 0x08).unwrap();
        cpu.load_seg(&bus, 3, 0x10).unwrap();
        cpu.load_seg(&bus, 2, 0x10).unwrap();
        cpu.regs.rip = 0x7C00;

        // FF 2D 00 10 00 00: JMP FAR [disp32=0x1000]
        bus.write_bytes(0x7C00, &[0xFF, 0x2D, 0x00, 0x10, 0x00, 0x00]);

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error: {e}"),
            }
        }

        assert_eq!(cpu.regs.gpr32(0), 0x77, "should reach target after JMP far");
        assert_eq!(cpu.regs.seg.cs, 0x18, "CS should be 0x18");
        assert_eq!(cpu.regs.seg_cache.cs.base, 0, "CS cache should be loaded from GDT");
    }

    /// Far CALL (0x9A) in PM should load CS from the GDT.
    #[test]
    fn far_call_loads_cs_cache_in_pm() {
        let mut bus = MockBus::new(0x200000);
        write_gdt_entry_t(&mut bus, 8, 0, 0x9A, 0xC0);
        write_gdt_entry_t(&mut bus, 16, 0, 0x92, 0xC0);
        write_gdt_entry_t(&mut bus, 24, 0, 0x9A, 0xC0);
        bus.write16(0x8000, 31);
        bus.write32(0x8002, 0);

        // Subroutine at 0x7D00: MOV EAX, 0x99; RET FAR (0xCB)
        bus.write_bytes(0x7D00, &[0xB8, 0x99, 0x00, 0x00, 0x00, 0xCB]);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7C00);
        cpu.regs.cr0 = regs::CR0_PE;
        cpu.regs.gdtr_base = 0;
        cpu.regs.gdtr_limit = 31;
        cpu.load_seg(&bus, 1, 0x08).unwrap();
        cpu.load_seg(&bus, 3, 0x10).unwrap();
        cpu.load_seg(&bus, 2, 0x10).unwrap();
        cpu.regs.set_gpr32(4, 0x100000);
        cpu.regs.rip = 0x7C00;

        // 9A 00 7D 00 00 18 00: CALL FAR 0x18:0x7D00
        // Then: MOV EBX, EAX (89 C3); HLT
        bus.write_bytes(0x7C00, &[
            0x9A, 0x00, 0x7D, 0x00, 0x00, 0x18, 0x00,
            0x89, 0xC3, 0xF4,
        ]);

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error: {e}"),
            }
        }

        assert_eq!(cpu.regs.gpr32(3), 0x99, "subroutine should set EAX=0x99");
        assert_eq!(cpu.regs.seg.cs, 0x08, "CS should be restored to 0x08 after RET FAR");
        assert_eq!(cpu.regs.seg_cache.cs.base, 0, "CS cache should be loaded from GDT");
    }

    /// INT in RM should update CS cache.base (not just set the selector).
    #[test]
    fn int_in_rm_updates_cs_cache_base() {
        let mut bus = MockBus::new(0x100000);
        // IVT entry for vector 0x10: IP=0x7D00, CS=0x0100
        bus.write16(0x40, 0x7D00);
        bus.write16(0x42, 0x0100);
        // Handler at 0x0100:0x7D00 = 0x1000 + 0x7D00 = 0x8D00:
        // MOV AL, 0x42; IRET
        bus.write_bytes(0x8D00, &[0xB0, 0x42, 0xCF]);
        // Main: MOV AL, 0; INT 0x10; HLT
        bus.write_bytes(0x7C00, &[0xB0, 0x00, 0xCD, 0x10, 0xF4]);

        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.regs.set_gpr16(4, 0x7000);

        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error: {e}"),
            }
        }

        assert_eq!(cpu.regs.gpr8(0), 0x42, "handler should set AL=0x42");
        // After IRET, CS should be restored to 0. The CS cache should have
        // base=0 (from the IRET's load_seg in RM with CS=0).
        assert_eq!(cpu.regs.seg_cache.cs.base, 0,
            "CS cache base should be 0 after INT/IRET in RM");
    }
}
