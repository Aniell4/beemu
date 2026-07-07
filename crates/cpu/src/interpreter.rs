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

use crate::backend::{BiosHandler, CpuBackend, CpuError, StopReason};
use crate::modrm::Modrm16Full;
use crate::regs::{Regs, AF, CF, DF, IF, OF, PF, SF, TF, ZF};

/// The real-mode interpreter (the reference `CpuBackend`).
pub struct Interpreter {
    pub regs: Regs,
    /// The opcode byte that broke the prefix loop (stashed so string-op helpers
    /// can tell which instruction they're executing). Transient per step.
    opcode: u8,
    // Transient per-instruction prefix state.
    seg_override: Option<u8>,
    rep: Option<RepPrefix>,
    opsize_32: bool,
    addr_32: bool,
    /// Optional BIOS interrupt handler (INT 10h, INT 16h, etc.).
    bios: Option<Rc<RefCell<dyn BiosHandler>>>,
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
            bios: None,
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

    // ---- instruction fetch (CS:IP, little-endian) ----
    fn fetch8(&mut self, bus: &dyn Bus) -> u8 {
        let lin = self.regs.lin(1, self.regs.rip as u16);
        let b = bus.read8(lin);
        self.regs.rip = self.regs.rip.wrapping_add(1);
        b
    }
    fn fetch16(&mut self, bus: &dyn Bus) -> u16 {
        let lo = self.fetch8(bus) as u16;
        let hi = self.fetch8(bus) as u16;
        (hi << 8) | lo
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

    // ---- control flow (real mode: IP is 16-bit, wrap at 16 bits) ----
    fn rel_jump(&mut self, rel: i16) {
        self.regs.rip = (self.regs.rip as u16).wrapping_add(rel as u16) as u64;
    }

    // ---- memory access via the bus ----
    fn read_mem8(&self, bus: &dyn Bus, seg: u8, off: u16) -> u8 {
        bus.read8(self.regs.lin(seg, off))
    }
    fn read_mem16(&self, bus: &dyn Bus, seg: u8, off: u16) -> u16 {
        let lin = self.regs.lin(seg, off);
        bus.read16(lin)
    }
    fn write_mem8(&mut self, bus: &mut dyn Bus, seg: u8, off: u16, v: u8) {
        bus.write8(self.regs.lin(seg, off), v);
    }
    fn write_mem16(&mut self, bus: &mut dyn Bus, seg: u8, off: u16, v: u16) {
        bus.write16(self.regs.lin(seg, off), v);
    }

    // ---- stack (SS:SP) ----
    fn push16(&mut self, bus: &mut dyn Bus, v: u16) {
        let sp = self.regs.gpr16(4).wrapping_sub(2);
        self.regs.set_gpr16(4, sp);
        self.write_mem16(bus, 2, sp, v);
    }
    fn pop16(&mut self, bus: &mut dyn Bus) -> u16 {
        let sp = self.regs.gpr16(4);
        let v = self.read_mem16(bus, 2, sp);
        self.regs.set_gpr16(4, sp.wrapping_add(2));
        v
    }

    // ---- ModR/M operand access ----
    fn decode_modrm(&mut self, bus: &dyn Bus) -> Modrm16Full {
        let modrm = self.fetch8(bus);
        Modrm16Full::decode(modrm, || self.fetch8(bus))
    }
    fn rm_off(&self, m: &Modrm16Full) -> u16 {
        m.offset(
            self.regs.gpr16(3),
            self.regs.gpr16(5),
            self.regs.gpr16(6),
            self.regs.gpr16(7),
        )
    }
    fn read_rm8(&self, bus: &dyn Bus, m: &Modrm16Full) -> u8 {
        if m.is_mem {
            self.read_mem8(bus, self.seg(m.seg), self.rm_off(m))
        } else {
            self.regs.gpr8(m.rm_reg)
        }
    }
    fn write_rm8(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u8) {
        if m.is_mem {
            self.write_mem8(bus, self.seg(m.seg), self.rm_off(m), v);
        } else {
            self.regs.set_gpr8(m.rm_reg, v);
        }
    }
    fn read_rm16(&self, bus: &dyn Bus, m: &Modrm16Full) -> u16 {
        if m.is_mem {
            self.read_mem16(bus, self.seg(m.seg), self.rm_off(m))
        } else {
            self.regs.gpr16(m.rm_reg)
        }
    }
    fn write_rm16(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u16) {
        if m.is_mem {
            self.write_mem16(bus, self.seg(m.seg), self.rm_off(m), v);
        } else {
            self.regs.set_gpr16(m.rm_reg, v);
        }
    }

    // ---- flag computation ----
    fn parity8(v: u8) -> bool {
        (v.count_ones() & 1) == 0
    }
    fn mask_sign(width: u8) -> (u32, u32) {
        if width == 8 {
            (0xFF, 0x80)
        } else {
            (0xFFFF, 0x8000)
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
        // Reset transient prefix state for this instruction.
        self.seg_override = None;
        self.rep = None;
        self.opsize_32 = false;
        self.addr_32 = false;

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
                0xF0 => { /* lock: ignore in Phase 0 */ }
                0xF2 => self.rep = Some(RepPrefix::Repne),
                0xF3 => self.rep = Some(RepPrefix::Rep),
                0x66 => {
                    self.opsize_32 = true;
                    return Err(self.unimpl(0x66, "32-bit operand size (Phase 2)"));
                }
                0x67 => {
                    self.addr_32 = true;
                    return Err(self.unimpl(0x67, "32-bit address size (Phase 2)"));
                }
                _ => {
                    self.opcode = b;
                    break;
                }
            }
        }
        let op = self.opcode;

        // ---- ALU family 0x00-0x3D (forms 0-5; 6,7 handled separately) ----
        if op < 0x40 && (op & 7) < 6 {
            let alu = Self::alu_from_bits(op >> 3);
            match op & 7 {
                0 => {
                    // r/m8, r8
                    let m = self.decode_modrm(bus);
                    let r = self.regs.gpr8(m.reg);
                    let a = self.read_rm8(bus, &m) as u32;
                    let res = self.alu_op(alu, a, r as u32, 8) as u8;
                    if Self::alu_writes_back(alu) {
                        self.write_rm8(bus, &m, res);
                    }
                }
                1 => {
                    // r/m16, r16
                    let m = self.decode_modrm(bus);
                    let r = self.regs.gpr16(m.reg);
                    let a = self.read_rm16(bus, &m) as u32;
                    let res = self.alu_op(alu, a, r as u32, 16) as u16;
                    if Self::alu_writes_back(alu) {
                        self.write_rm16(bus, &m, res);
                    }
                }
                2 => {
                    // r8, r/m8
                    let m = self.decode_modrm(bus);
                    let rm = self.read_rm8(bus, &m);
                    let a = self.regs.gpr8(m.reg) as u32;
                    let res = self.alu_op(alu, a, rm as u32, 8) as u8;
                    if Self::alu_writes_back(alu) {
                        self.regs.set_gpr8(m.reg, res);
                    }
                }
                3 => {
                    // r16, r/m16
                    let m = self.decode_modrm(bus);
                    let rm = self.read_rm16(bus, &m);
                    let a = self.regs.gpr16(m.reg) as u32;
                    let res = self.alu_op(alu, a, rm as u32, 16) as u16;
                    if Self::alu_writes_back(alu) {
                        self.regs.set_gpr16(m.reg, res);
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
                    // ax, imm16
                    let imm = self.fetch16(bus) as u32;
                    let a = self.regs.gpr16(0) as u32;
                    let res = self.alu_op(alu, a, imm, 16) as u16;
                    if Self::alu_writes_back(alu) {
                        self.regs.set_gpr16(0, res);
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
                self.regs.set_sreg(0, v);
            }
            0x17 => {
                let v = self.pop16(bus);
                self.regs.set_sreg(2, v);
            }
            0x1F => {
                let v = self.pop16(bus);
                self.regs.set_sreg(3, v);
            }

            // ---- inc/dec 16-bit reg (0x40-0x4F) ----
            0x40..=0x47 => {
                let i = op & 7;
                let v = self.regs.gpr16(i) as u32;
                // inc preserves CF
                let cf = self.regs.get_flag(CF);
                let r = self.alu_add(v, 1, 16);
                self.regs.set_flag(CF, cf);
                self.regs.set_gpr16(i, r as u16);
            }
            0x48..=0x4F => {
                let i = op & 7;
                let v = self.regs.gpr16(i) as u32;
                let cf = self.regs.get_flag(CF);
                let r = self.alu_sub(v, 1, 16);
                self.regs.set_flag(CF, cf);
                self.regs.set_gpr16(i, r as u16);
            }

            // ---- push/pop 16-bit reg (0x50-0x5F) ----
            0x50..=0x57 => self.push16(bus, self.regs.gpr16(op & 7)),
            0x58..=0x5F => {
                let v = self.pop16(bus);
                self.regs.set_gpr16(op & 7, v);
            }

            // ---- push imm16 / push imm8 sign-extended ----
            0x68 => {
                let v = self.fetch16(bus);
                self.push16(bus, v);
            }
            0x6A => {
                let v = self.fetch_s8(bus) as i16 as u16;
                self.push16(bus, v);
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
                let m = self.decode_modrm(bus);
                let alu = Self::alu_from_bits(m.reg);
                let imm = self.fetch8(bus) as u32;
                let a = self.read_rm8(bus, &m) as u32;
                let res = self.alu_op(alu, a, imm, 8) as u8;
                if Self::alu_writes_back(alu) {
                    self.write_rm8(bus, &m, res);
                }
            }
            0x81 => {
                let m = self.decode_modrm(bus);
                let alu = Self::alu_from_bits(m.reg);
                let imm = self.fetch16(bus) as u32;
                let a = self.read_rm16(bus, &m) as u32;
                let res = self.alu_op(alu, a, imm, 16) as u16;
                if Self::alu_writes_back(alu) {
                    self.write_rm16(bus, &m, res);
                }
            }
            0x83 => {
                let m = self.decode_modrm(bus);
                let alu = Self::alu_from_bits(m.reg);
                let imm = self.fetch_s8(bus) as i16 as u16 as u32;
                let a = self.read_rm16(bus, &m) as u32;
                let res = self.alu_op(alu, a, imm, 16) as u16;
                if Self::alu_writes_back(alu) {
                    self.write_rm16(bus, &m, res);
                }
            }

            // ---- test ----
            0x84 => {
                let m = self.decode_modrm(bus);
                let r = self.regs.gpr8(m.reg);
                let a = self.read_rm8(bus, &m) as u32;
                self.alu_logic(a & r as u32, 8);
            }
            0x85 => {
                let m = self.decode_modrm(bus);
                let r = self.regs.gpr16(m.reg);
                let a = self.read_rm16(bus, &m) as u32;
                self.alu_logic(a & r as u32, 16);
            }
            0xA8 => {
                let imm = self.fetch8(bus) as u32;
                let a = self.regs.gpr8(0) as u32;
                self.alu_logic(a & imm, 8);
            }
            0xA9 => {
                let imm = self.fetch16(bus) as u32;
                let a = self.regs.gpr16(0) as u32;
                self.alu_logic(a & imm, 16);
            }

            // ---- xchg ----
            0x86 => {
                let m = self.decode_modrm(bus);
                let r = self.regs.gpr8(m.reg);
                let rm = self.read_rm8(bus, &m);
                self.regs.set_gpr8(m.reg, rm);
                self.write_rm8(bus, &m, r);
            }
            0x87 => {
                let m = self.decode_modrm(bus);
                let r = self.regs.gpr16(m.reg);
                let rm = self.read_rm16(bus, &m);
                self.regs.set_gpr16(m.reg, rm);
                self.write_rm16(bus, &m, r);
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

            // ---- pushf / popf / sahf / lahf ----
            0x9C => self.push16(bus, self.regs.rflags as u16),
            0x9D => {
                let v = self.pop16(bus);
                self.regs.rflags = (self.regs.rflags & !0xFFFF) | v as u64;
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

            // ---- mov al/ax, [disp16] and [disp16], al/ax ----
            0xA0 => {
                let off = self.fetch16(bus);
                self.regs.set_gpr8(0, self.read_mem8(bus, self.seg(3), off));
            }
            0xA1 => {
                let off = self.fetch16(bus);
                self.regs.set_gpr16(0, self.read_mem16(bus, self.seg(3), off));
            }
            0xA2 => {
                let off = self.fetch16(bus);
                self.write_mem8(bus, self.seg(3), off, self.regs.gpr8(0));
            }
            0xA3 => {
                let off = self.fetch16(bus);
                self.write_mem16(bus, self.seg(3), off, self.regs.gpr16(0));
            }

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

            // ---- mov r8, imm8 / r16, imm16 (B0-BF) ----
            0xB0..=0xB7 => {
                let imm = self.fetch8(bus);
                self.regs.set_gpr8(op & 7, imm);
            }
            0xB8..=0xBF => {
                let imm = self.fetch16(bus);
                self.regs.set_gpr16(op & 7, imm);
            }

            // ---- ret ----
            0xC2 => {
                let imm = self.fetch16(bus);
                let ip = self.pop16(bus);
                self.regs.rip = ip as u64;
                self.regs.set_gpr16(4, self.regs.gpr16(4).wrapping_add(imm));
            }
            0xC3 => {
                let ip = self.pop16(bus);
                self.regs.rip = ip as u64;
            }

            // ---- mov r/m, imm (C6/C7) ----
            0xC6 => {
                let m = self.decode_modrm(bus);
                if m.reg != 0 {
                    return Err(self.unimpl(op.into(), "mov r/m8, imm8 (bad reg)"));
                }
                let imm = self.fetch8(bus);
                self.write_rm8(bus, &m, imm);
            }
            0xC7 => {
                let m = self.decode_modrm(bus);
                if m.reg != 0 {
                    return Err(self.unimpl(op.into(), "mov r/m16, imm16 (bad reg)"));
                }
                let imm = self.fetch16(bus);
                self.write_rm16(bus, &m, imm);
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
                // IRET: pop IP, CS, flags
                let new_ip = self.pop16(bus);
                let new_cs = self.pop16(bus);
                let flags = self.pop16(bus);
                self.regs.set_sreg(1, new_cs);
                self.regs.rip = new_ip as u64;
                self.regs.rflags = (self.regs.rflags & !0xFFFF) | flags as u64;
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
                pio.pio_write8(port, self.regs.gpr8(0));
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
                let rel = self.fetch_s16(bus);
                let ret = self.regs.rip as u16;
                self.rel_jump(rel);
                self.push16(bus, ret);
            }
            0xE9 => {
                let rel = self.fetch_s16(bus);
                self.rel_jump(rel);
            }
            0xEB => {
                let rel = self.fetch_s8(bus) as i16;
                self.rel_jump(rel);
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

            // ---- group3 (F6/F7): test/not/neg; mul/div deferred ----
            0xF6 => {
                let m = self.decode_modrm(bus);
                match m.reg {
                    0 | 1 => {
                        // test r/m8, imm8
                        let imm = self.fetch8(bus) as u32;
                        let a = self.read_rm8(bus, &m) as u32;
                        self.alu_logic(a & imm, 8);
                    }
                    2 => {
                        // not
                        let v = self.read_rm8(bus, &m);
                        self.write_rm8(bus, &m, !v);
                    }
                    3 => {
                        // neg
                        let a = self.read_rm8(bus, &m) as u32;
                        let r = self.alu_sub(0, a, 8) as u8;
                        self.write_rm8(bus, &m, r);
                    }
                    _ => return Err(self.unimpl(op.into(), "mul/div (F6 group)")),
                }
            }
            0xF7 => {
                let m = self.decode_modrm(bus);
                match m.reg {
                    0 | 1 => {
                        let imm = self.fetch16(bus) as u32;
                        let a = self.read_rm16(bus, &m) as u32;
                        self.alu_logic(a & imm, 16);
                    }
                    2 => {
                        let v = self.read_rm16(bus, &m);
                        self.write_rm16(bus, &m, !v);
                    }
                    3 => {
                        let a = self.read_rm16(bus, &m) as u32;
                        let r = self.alu_sub(0, a, 16) as u16;
                        self.write_rm16(bus, &m, r);
                    }
                    _ => return Err(self.unimpl(op.into(), "mul/div (F7 group)")),
                }
            }

            // ---- group4 (FE): inc/dec r/m8 ----
            0xFE => {
                let m = self.decode_modrm(bus);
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

            // ---- group5 (FF): inc/dec/call/jmp/push r/m16 ----
            0xFF => {
                let m = self.decode_modrm(bus);
                match m.reg {
                    0 | 1 => {
                        let v = self.read_rm16(bus, &m) as u32;
                        let cf = self.regs.get_flag(CF);
                        let r = match m.reg {
                            0 => self.alu_add(v, 1, 16),
                            _ => self.alu_sub(v, 1, 16),
                        };
                        self.regs.set_flag(CF, cf);
                        self.write_rm16(bus, &m, r as u16);
                    }
                    2 => {
                        // call near r/m16
                        let tgt = self.read_rm16(bus, &m);
                        let ret = self.regs.rip;
                        self.regs.rip = tgt as u64;
                        self.push16(bus, ret as u16);
                    }
                    4 => {
                        // jmp near r/m16
                        let tgt = self.read_rm16(bus, &m);
                        self.regs.rip = tgt as u64;
                    }
                    6 => {
                        // push r/m16
                        let v = self.read_rm16(bus, &m);
                        self.push16(bus, v);
                    }
                    _ => return Err(self.unimpl(op.into(), "FF group (callf/jmpf)")),
                }
            }

            // ---- mov (88-8F) ----
            0x88 => {
                let m = self.decode_modrm(bus);
                let r = self.regs.gpr8(m.reg);
                self.write_rm8(bus, &m, r);
            }
            0x89 => {
                let m = self.decode_modrm(bus);
                let r = self.regs.gpr16(m.reg);
                self.write_rm16(bus, &m, r);
            }
            0x8A => {
                let m = self.decode_modrm(bus);
                let rm = self.read_rm8(bus, &m);
                self.regs.set_gpr8(m.reg, rm);
            }
            0x8B => {
                let m = self.decode_modrm(bus);
                let rm = self.read_rm16(bus, &m);
                self.regs.set_gpr16(m.reg, rm);
            }
            0x8C => {
                let m = self.decode_modrm(bus);
                let s = self.regs.sreg(m.reg);
                self.write_rm16(bus, &m, s);
            }
            0x8D => {
                // lea r16, m
                let m = self.decode_modrm(bus);
                if !m.is_mem {
                    return Err(self.unimpl(op.into(), "lea with register operand"));
                }
                let off = self.rm_off(&m);
                self.regs.set_gpr16(m.reg, off);
            }
            0x8E => {
                let m = self.decode_modrm(bus);
                let v = self.read_rm16(bus, &m);
                self.regs.set_sreg(m.reg, v);
            }
            0x8F => {
                // pop r/m16 (reg field must be 0)
                let m = self.decode_modrm(bus);
                if m.reg != 0 {
                    return Err(self.unimpl(op.into(), "8F group (bad reg)"));
                }
                let v = self.pop16(bus);
                self.write_rm16(bus, &m, v);
            }

            // ---- hlt ----
            0xF4 => {
                clock.advance_instructions(1);
                return Ok(StopReason::Hlt);
            }

            // ---- two-byte opcode escape ----
            0x0F => return Err(self.unimpl(0x0F, "two-byte opcode (Phase 1+)")),

            _ => return Err(self.unimpl(op.into(), "unknown opcode")),
        }

        clock.advance_instructions(1);
        Ok(StopReason::Done)
    }
}

// String-op and INT helpers, in a second impl block for readability.
impl Interpreter {
    /// `delta` for string ops: +1/-1 (byte) or +2/-2 (word), per DF.
    fn str_delta(&self, word: bool) -> i16 {
        let d = if word { 2 } else { 1 };
        if self.regs.get_flag(DF) {
            -d
        } else {
            d
        }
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
        let is_cmp = is_cmps || is_scas;
        let ds = self.seg(3); // source segment (overridable); dest is always ES
        let delta = self.str_delta(word);
        let rep = self.rep;

        let run_one = |this: &mut Self, bus: &mut dyn Bus| {
            if word {
                if is_movs {
                    let v = this.read_mem16(bus, ds, this.regs.gpr16(6));
                    this.write_mem16(bus, 0, this.regs.gpr16(7), v);
                    this.step_si_di(delta, delta);
                } else if is_stos {
                    this.write_mem16(bus, 0, this.regs.gpr16(7), this.regs.gpr16(0));
                    this.step_one_ptr(7, delta);
                } else if is_lods {
                    let v = this.read_mem16(bus, ds, this.regs.gpr16(6));
                    this.regs.set_gpr16(0, v);
                    this.step_one_ptr(6, delta);
                } else if is_cmps {
                    let l = this.read_mem16(bus, ds, this.regs.gpr16(6)) as u32;
                    let r = this.read_mem16(bus, 0, this.regs.gpr16(7)) as u32;
                    this.alu_sub(l, r, 16);
                    this.step_si_di(delta, delta);
                } else if is_scas {
                    let l = this.regs.gpr16(0) as u32;
                    let r = this.read_mem16(bus, 0, this.regs.gpr16(7)) as u32;
                    this.alu_sub(l, r, 16);
                    this.step_one_ptr(7, delta);
                }
            } else {
                if is_movs {
                    let v = this.read_mem8(bus, ds, this.regs.gpr16(6));
                    this.write_mem8(bus, 0, this.regs.gpr16(7), v);
                    this.step_si_di(delta, delta);
                } else if is_stos {
                    this.write_mem8(bus, 0, this.regs.gpr16(7), this.regs.gpr8(0));
                    this.step_one_ptr(7, delta);
                } else if is_lods {
                    let v = this.read_mem8(bus, ds, this.regs.gpr16(6));
                    this.regs.set_gpr8(0, v);
                    this.step_one_ptr(6, delta);
                } else if is_cmps {
                    let l = this.read_mem8(bus, ds, this.regs.gpr16(6)) as u32;
                    let r = this.read_mem8(bus, 0, this.regs.gpr16(7)) as u32;
                    this.alu_sub(l, r, 8);
                    this.step_si_di(delta, delta);
                } else if is_scas {
                    let l = this.regs.gpr8(0) as u32;
                    let r = this.read_mem8(bus, 0, this.regs.gpr16(7)) as u32;
                    this.alu_sub(l, r, 8);
                    this.step_one_ptr(7, delta);
                }
            }
        };

        if rep.is_some() {
            while self.regs.gpr16(1) != 0 {
                self.regs.set_gpr16(1, self.regs.gpr16(1).wrapping_sub(1));
                run_one(self, bus);
                if is_cmp {
                    let stop = match rep {
                        Some(RepPrefix::Rep) => !self.regs.get_flag(ZF),    // repe: stop if ZF=0
                        Some(RepPrefix::Repne) => self.regs.get_flag(ZF),  // repne: stop if ZF=1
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

    fn step_si_di(&mut self, dsi: i16, ddi: i16) {
        self.regs.set_gpr16(6, self.regs.gpr16(6).wrapping_add(dsi as u16));
        self.regs.set_gpr16(7, self.regs.gpr16(7).wrapping_add(ddi as u16));
    }
    fn step_one_ptr(&mut self, idx: u8, d: i16) {
        self.regs.set_gpr16(idx, self.regs.gpr16(idx).wrapping_add(d as u16));
    }

    /// `INT n`: if a BIOS handler is installed and handles the vector, done.
    /// Otherwise, push flags/CS/IP; load CS:IP from the real-mode IVT; clear
    /// IF/TF.
    fn do_int(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        n: u8,
    ) -> Result<(), CpuError> {
        let bios = self.bios.clone();
        if let Some(bios) = bios {
            if bios.borrow_mut().handle_int(n, bus, pio, &mut self.regs) {
                return Ok(());
            }
        }
        let flags = self.regs.rflags as u16;
        self.push16(bus, flags);
        self.push16(bus, self.regs.sreg(1)); // CS
        self.push16(bus, self.regs.rip as u16); // IP
        let vec = n as u64 * 4;
        let new_ip = bus.read16(vec);
        let new_cs = bus.read16(vec + 2);
        self.regs.set_sreg(1, new_cs);
        self.regs.rip = new_ip as u64;
        self.regs.set_flag(IF, false);
        self.regs.set_flag(TF, false);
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
}
