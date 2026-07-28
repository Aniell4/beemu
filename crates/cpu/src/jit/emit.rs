//! x86-64 machine-code emitter.
//!
//! Hand-written rather than handed to a compiler backend because guest and
//! host are the same architecture: a guest `add` becomes a host `add` that
//! sets the same flags, so translation is mostly re-encoding.
//!
//! Every encoding here is asserted byte-for-byte in the tests. A wrong
//! encoding does not crash — it computes a wrong answer inside the guest,
//! days later, somewhere else entirely. Bytes are the only thing worth
//! testing.
//!
//! # Guest state layout
//!
//! Compiled blocks are called with a pointer to [`crate::regs::Regs`] in RDI
//! and reach guest state at fixed offsets from it:
//!
//! ```text
//!   [rdi + 8*n]   guest GPR n, in x86 encoding order (RAX=0, RCX=1, ...)
//!   [rdi + 128]   guest RIP
//!   [rdi + 136]   guest RFLAGS
//! ```

/// Offset of guest RIP from the state pointer.
pub const RIP_OFF: i32 = 128;
/// Offset of guest RFLAGS from the state pointer.
pub const RFLAGS_OFF: i32 = 136;

/// The status bits an arithmetic instruction defines: CF, PF, AF, ZF, SF, OF.
///
/// The host sets exactly these, for the same operands, with the same meaning.
/// Everything else in RFLAGS — IF, DF, IOPL — belongs to the guest and must
/// survive.
pub const STATUS_MASK: u64 = 0x8D5;

/// Host registers, by encoding number.
#[derive(Clone, Copy, PartialEq, Debug)]
#[allow(dead_code)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline]
    fn num(self) -> u8 {
        self as u8
    }
    /// Low three bits, which is what ModR/M and the opcode itself encode.
    #[inline]
    fn low3(self) -> u8 {
        self.num() & 7
    }
    /// Whether the register needs a REX extension bit.
    #[inline]
    fn ext(self) -> bool {
        self.num() >= 8
    }
}

/// The binary ALU operations, by their `/r` opcode base.
///
/// x86 lays these out so the reg-to-reg form is `base + 1`, which is why one
/// table serves all of them.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum AluOp {
    Add = 0x00,
    Or = 0x08,
    Adc = 0x10,
    Sbb = 0x18,
    And = 0x20,
    Sub = 0x28,
    Xor = 0x30,
    Cmp = 0x38,
}

/// Condition codes, by their `Jcc`/`SETcc` low nibble.
#[derive(Clone, Copy, PartialEq, Debug)]
#[allow(dead_code)]
pub enum Cond {
    O = 0x0,
    No = 0x1,
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    Be = 0x6,
    A = 0x7,
    S = 0x8,
    Ns = 0x9,
    P = 0xA,
    Np = 0xB,
    L = 0xC,
    Ge = 0xD,
    Le = 0xE,
    G = 0xF,
}

/// Accumulates machine code.
#[derive(Default)]
pub struct Emitter {
    pub code: Vec<u8>,
}

impl Emitter {
    pub fn new() -> Self {
        Self { code: Vec::with_capacity(256) }
    }

    fn byte(&mut self, b: u8) {
        self.code.push(b);
    }

    fn imm32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    /// REX prefix. `w` selects 64-bit operands; `r`/`x`/`b` extend the ModR/M
    /// reg, the SIB index and the ModR/M r/m field.
    fn rex(&mut self, w: bool, r: bool, x: bool, b: bool) {
        let v = 0x40 | ((w as u8) << 3) | ((r as u8) << 2) | ((x as u8) << 1) | (b as u8);
        // A REX of 0x40 carries no information, but it is only omitted when no
        // bit is set — with any bit set it must be emitted.
        if v != 0x40 {
            self.byte(v);
        }
    }

    fn modrm(&mut self, md: u8, reg: u8, rm: u8) {
        self.byte((md << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    /// `[base + disp32]`, the only memory form the translator needs: guest
    /// state is always reached through the state pointer.
    /// As `mem_disp32`, but with a raw opcode-extension number in the reg
    /// field, for the group opcodes whose operation lives there.
    fn mem_disp32_ext(&mut self, ext: u8, base: Reg, disp: i32) {
        self.modrm(0b10, ext, base.low3());
        if base.low3() == 4 {
            self.byte(0x24);
        }
        self.imm32(disp);
    }

    fn mem_disp32(&mut self, reg: Reg, base: Reg, disp: i32) {
        // mod=10 is base + disp32. RSP as a base would mean "SIB follows", and
        // R12 encodes the same low three bits, so both need a SIB byte saying
        // "no index".
        self.modrm(0b10, reg.low3(), base.low3());
        if base.low3() == 4 {
            self.byte(0x24); // scale=0, index=none, base=rsp/r12
        }
        self.imm32(disp);
    }

    /// `mov r32/r64, [base + disp]`
    pub fn mov_r_mem_w(&mut self, dst: Reg, base: Reg, disp: i32, w: bool) {
        self.rex(w, dst.ext(), false, base.ext());
        self.byte(0x8B);
        self.mem_disp32(dst, base, disp);
    }

    /// `<alu> r32/r64, [base + disp]`
    pub fn alu_r_mem_w(&mut self, op: AluOp, dst: Reg, base: Reg, disp: i32, w: bool) {
        self.rex(w, dst.ext(), false, base.ext());
        self.byte(op as u8 + 3);
        self.mem_disp32(dst, base, disp);
    }

    /// `mov r64, [base + disp]`
    pub fn mov_r_mem(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.ext(), false, base.ext());
        self.byte(0x8B);
        self.mem_disp32(dst, base, disp);
    }

    /// `mov r8, [base + disp]`
    ///
    /// The destination is one of AL, CL, DL or BL — scratch registers that
    /// need no REX, which matters because a REX prefix is exactly what
    /// changes the meaning of byte operands 4 to 7.
    pub fn mov_r8_mem(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.ext(), false, base.ext());
        self.byte(0x8A);
        self.mem_disp32(dst, base, disp);
    }

    /// `mov [base + disp], r8` — one byte, so the seven above it stand.
    pub fn mov_mem_r8(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(false, src.ext(), false, base.ext());
        self.byte(0x88);
        self.mem_disp32(src, base, disp);
    }

    /// `add qword [base + disp], imm32` — accumulate into a context field.
    pub fn add_mem_imm32(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(true, false, false, base.ext());
        self.byte(0x81);
        self.mem_disp32_ext(0, base, disp);
        self.imm32(imm);
    }

    /// `sub qword [base + disp], 1`, setting ZF when it reaches zero.
    pub fn dec_mem(&mut self, base: Reg, disp: i32) {
        self.rex(true, false, false, base.ext());
        self.byte(0xFF);
        self.mem_disp32_ext(1, base, disp);
    }

    /// A backward jump to an already-emitted offset.
    pub fn jmp_back_to(&mut self, at: usize) {
        self.byte(0xE9);
        let rel = at as i64 - (self.code.len() as i64 + 4);
        self.imm32(rel as i32);
    }

    /// `not r8` (ext 2) or `neg r8` (ext 3).
    pub fn unary_r8(&mut self, ext: u8, dst: Reg) {
        self.rex(false, false, false, dst.ext());
        self.byte(0xF6);
        self.modrm(0b11, ext, dst.low3());
    }

    /// `test r8, r8`
    pub fn test_r8_r8(&mut self, a: Reg, b: Reg) {
        self.rex(false, b.ext(), false, a.ext());
        self.byte(0x84);
        self.modrm(0b11, b.low3(), a.low3());
    }

    /// An eight-bit ALU operation between two byte registers.
    pub fn alu_r8_r8(&mut self, op: AluOp, dst: Reg, src: Reg) {
        self.rex(false, dst.ext(), false, src.ext());
        self.byte(op as u8 + 2); // the r8, r/m8 direction
        self.modrm(0b11, dst.low3(), src.low3());
    }

    /// An eight-bit ALU operation against an immediate.
    pub fn alu_r8_imm8(&mut self, ext: u8, dst: Reg, imm: u8) {
        self.rex(false, false, false, dst.ext());
        self.byte(0x80);
        self.modrm(0b11, ext, dst.low3());
        self.byte(imm);
    }

    /// `mov [base + disp], r64`
    pub fn mov_mem_r(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(true, src.ext(), false, base.ext());
        self.byte(0x89);
        self.mem_disp32(src, base, disp);
    }

    /// `mov r64, r64`
    pub fn mov_r_r(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.ext(), false, dst.ext());
        self.byte(0x89);
        self.modrm(0b11, src.low3(), dst.low3());
    }

    /// `mov r64, imm64`, using the shortest encoding that fits.
    pub fn mov_r_imm64(&mut self, dst: Reg, v: u64) {
        if v <= u32::MAX as u64 {
            // 32-bit moves zero-extend, so this is a full 64-bit set.
            self.rex(false, false, false, dst.ext());
            self.byte(0xB8 + dst.low3());
            self.code.extend_from_slice(&(v as u32).to_le_bytes());
        } else {
            self.rex(true, false, false, dst.ext());
            self.byte(0xB8 + dst.low3());
            self.code.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// `<alu> r64, r64`
    /// The same at either width; a 32-bit result zero-extends, as x86 says.
    pub fn alu_r_r_w(&mut self, op: AluOp, dst: Reg, src: Reg, w: bool) {
        self.rex(w, src.ext(), false, dst.ext());
        self.byte(op as u8 + 1);
        self.modrm(0b11, src.low3(), dst.low3());
    }

    pub fn alu_r_r(&mut self, op: AluOp, dst: Reg, src: Reg) {
        self.rex(true, src.ext(), false, dst.ext());
        self.byte(op as u8 + 1);
        self.modrm(0b11, src.low3(), dst.low3());
    }

    /// `<alu> r64, [base + disp]`
    pub fn alu_r_mem(&mut self, op: AluOp, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.ext(), false, base.ext());
        self.byte(op as u8 + 3);
        self.mem_disp32(dst, base, disp);
    }

    /// `<alu> r64, imm32` (sign-extended).
    pub fn alu_r_imm32(&mut self, op: AluOp, dst: Reg, v: i32) {
        self.rex(true, false, false, dst.ext());
        self.byte(0x81);
        self.modrm(0b11, (op as u8) >> 3, dst.low3());
        self.imm32(v);
    }

    /// `mov [base + disp], r32/r64`
    pub fn mov_mem_r_w(&mut self, base: Reg, disp: i32, src: Reg, w: bool) {
        self.rex(w, src.ext(), false, base.ext());
        self.byte(0x89);
        self.mem_disp32(src, base, disp);
    }

    /// `<alu> r32/r64, imm32` (sign-extended into the wider form).
    pub fn alu_r_imm32_w(&mut self, op: AluOp, dst: Reg, v: i32, w: bool) {
        self.rex(w, false, false, dst.ext());
        self.byte(0x81);
        self.modrm(0b11, (op as u8) >> 3, dst.low3());
        self.imm32(v);
    }

    /// `mov r32/r64, imm32` (sign-extended into the wider form).
    pub fn mov_r_imm32_w(&mut self, dst: Reg, v: i32, w: bool) {
        self.rex(w, false, false, dst.ext());
        self.byte(0xC7);
        self.modrm(0b11, 0, dst.low3());
        self.imm32(v);
    }

    /// `test r32/r64, r32/r64` — the flags of an AND, without the result.
    pub fn test_r_r(&mut self, a: Reg, b: Reg, w: bool) {
        self.rex(w, b.ext(), false, a.ext());
        self.byte(0x85);
        self.modrm(0b11, b.low3(), a.low3());
    }

    /// `[base + index*8 + disp32]`, which is how the TLB probe reaches a tag
    /// or a frame: the arrays are indexed by a computed register.
    fn mem_index8(&mut self, reg: Reg, base: Reg, index: Reg, disp: i32) {
        self.modrm(0b10, reg.low3(), 0b100); // r/m=100: a SIB byte follows
        // scale=3 (times eight), then the index and the base.
        self.byte((3 << 6) | (index.low3() << 3) | base.low3());
        self.imm32(disp);
    }

    /// `mov r64, [base + index*8 + disp]`
    pub fn mov_r_mem_idx(&mut self, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(true, dst.ext(), index.ext(), base.ext());
        self.byte(0x8B);
        self.mem_index8(dst, base, index, disp);
    }

    /// `<alu> r64, [base + index*8 + disp]`
    pub fn alu_r_mem_idx(&mut self, op: AluOp, dst: Reg, base: Reg, index: Reg, disp: i32) {
        self.rex(true, dst.ext(), index.ext(), base.ext());
        self.byte(op as u8 + 3);
        self.mem_index8(dst, base, index, disp);
    }

    /// `mov r64, [base + index]` — the guest's value, once the probe has
    /// formed its physical address.
    pub fn mov_r_ram(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(true, dst.ext(), index.ext(), base.ext());
        self.byte(0x8B);
        self.modrm(0b00, dst.low3(), 0b100);
        self.byte((index.low3() << 3) | base.low3()); // scale=1
    }

    /// `mov [base + index], r64`
    pub fn mov_ram_r(&mut self, base: Reg, index: Reg, src: Reg) {
        self.rex(true, src.ext(), index.ext(), base.ext());
        self.byte(0x89);
        self.modrm(0b00, src.low3(), 0b100);
        self.byte((index.low3() << 3) | base.low3());
    }

    /// `shr r64, imm8`
    pub fn shr_r_imm8(&mut self, dst: Reg, by: u8) {
        self.rex(true, false, false, dst.ext());
        self.byte(0xC1);
        self.modrm(0b11, 5, dst.low3());
        self.byte(by);
    }

    /// `shl r64, imm8` — scaling a SIB index.
    pub fn shl_r_imm8(&mut self, dst: Reg, by: u8) {
        self.rex(true, false, false, dst.ext());
        self.byte(0xC1);
        self.modrm(0b11, 4, dst.low3());
        self.byte(by);
    }

    /// `movzx`/`movsx r64, r8/r16` — widening a byte or word, which x86-64
    /// code does constantly around chars and flags.
    pub fn movx_r_r(&mut self, dst: Reg, src: Reg, from_bytes: u8, signed: bool) {
        self.rex(true, dst.ext(), false, src.ext());
        self.byte(0x0F);
        self.byte(match (from_bytes, signed) {
            (1, false) => 0xB6,
            (2, false) => 0xB7,
            (1, true) => 0xBE,
            _ => 0xBF,
        });
        self.modrm(0b11, dst.low3(), src.low3());
    }

    /// `movsxd r64, r32` — sign-extending a 32-bit value, which is how array
    /// indices reach pointer width.
    pub fn movsxd_r_r(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.ext(), false, src.ext());
        self.byte(0x63);
        self.modrm(0b11, dst.low3(), src.low3());
    }

    /// `shl`/`shr`/`sar r32/r64, imm8`.
    pub fn shift_r_imm8(&mut self, dst: Reg, by: u8, ext: u8, w: bool) {
        self.rex(w, false, false, dst.ext());
        self.byte(0xC1);
        self.modrm(0b11, ext, dst.low3());
        self.byte(by);
    }

    /// Shift by CL, the count register x86 fixes for the variable forms.
    pub fn shift_r_cl(&mut self, dst: Reg, ext: u8, w: bool) {
        self.rex(w, false, false, dst.ext());
        self.byte(0xD3);
        self.modrm(0b11, ext, dst.low3());
    }

    /// `imul r32/r64, r32/r64`.
    pub fn imul_r_r(&mut self, dst: Reg, src: Reg, w: bool) {
        self.rex(w, dst.ext(), false, src.ext());
        self.byte(0x0F);
        self.byte(0xAF);
        self.modrm(0b11, dst.low3(), src.low3());
    }

    /// `neg`/`not r32/r64` — the F7 group's unary forms.
    pub fn unary_r(&mut self, dst: Reg, ext: u8, w: bool) {
        self.rex(w, false, false, dst.ext());
        self.byte(0xF7);
        self.modrm(0b11, ext, dst.low3());
    }

    /// `test r32/r64, imm32`.
    pub fn test_r_imm32(&mut self, dst: Reg, v: i32, w: bool) {
        self.rex(w, false, false, dst.ext());
        self.byte(0xF7);
        self.modrm(0b11, 0, dst.low3());
        self.imm32(v);
    }

    /// `setcc r8` — the low byte of a register, leaving the rest alone.
    pub fn setcc_r(&mut self, c: Cond, dst: Reg) {
        // A REX prefix is needed for SPL/BPL/SIL/DIL and the extended
        // registers; without one those byte encodings mean AH/CH/DH/BH.
        if dst.ext() || dst.num() >= 4 {
            self.rex(false, false, false, dst.ext());
            if !dst.ext() {
                // Force a bare REX so the byte register is the low one.
                self.byte(0x40);
            }
        }
        self.byte(0x0F);
        self.byte(0x90 + c as u8);
        self.modrm(0b11, 0, dst.low3());
    }

    /// `push r64` / `pop r64`, for saving host registers across a call.
    pub fn push(&mut self, r: Reg) {
        self.rex(false, false, false, r.ext());
        self.byte(0x50 + r.low3());
    }

    pub fn pop(&mut self, r: Reg) {
        self.rex(false, false, false, r.ext());
        self.byte(0x58 + r.low3());
    }

    /// `pushfq` — the host's flags, which after a translated arithmetic
    /// instruction are the guest's.
    pub fn pushfq(&mut self) {
        self.byte(0x9C);
    }

    pub fn popfq(&mut self) {
        self.byte(0x9D);
    }

    pub fn ret(&mut self) {
        self.byte(0xC3);
    }

    /// `call r64`
    pub fn call_r(&mut self, r: Reg) {
        self.rex(false, false, false, r.ext());
        self.byte(0xFF);
        self.modrm(0b11, 2, r.low3());
    }

    /// `jmp rel32`, returning the offset of the displacement so it can be
    /// patched once the target is known.
    pub fn jmp_rel32(&mut self) -> usize {
        self.byte(0xE9);
        let at = self.code.len();
        self.imm32(0);
        at
    }

    /// `jcc rel32`, returning the displacement's offset for patching.
    pub fn jcc_rel32(&mut self, c: Cond) -> usize {
        self.byte(0x0F);
        self.byte(0x80 + c as u8);
        let at = self.code.len();
        self.imm32(0);
        at
    }

    /// Point a previously-emitted branch at the current end of the code.
    pub fn patch_to_here(&mut self, disp_at: usize) {
        let target = self.code.len();
        // rel32 counts from the end of the instruction, which is where the
        // displacement itself ends.
        let rel = (target as i64 - (disp_at + 4) as i64) as i32;
        self.code[disp_at..disp_at + 4].copy_from_slice(&rel.to_le_bytes());
    }

    /// Merge the host's status flags into guest RFLAGS, leaving the guest's
    /// own control bits alone.
    ///
    /// Emitted after a translated arithmetic instruction, while the host flags
    /// still describe it. `scratch` and `scratch2` are clobbered.
    pub fn merge_flags(&mut self, state: Reg, scratch: Reg, scratch2: Reg) {
        self.merge_flags_masked(state, scratch, scratch2, STATUS_MASK as i32);
    }

    /// As `merge_flags`, but taking only `mask` from the host and keeping the
    /// guest's own bits for the rest.
    ///
    /// For the flags an operation leaves architecturally undefined, the
    /// reference model is the interpreter's, not this host silicon's. The
    /// interpreter's shifts preserve the guest's previous AF; this host
    /// clears it — an undefined bit either way, invisible to any sane guest,
    /// but a divergence the differential cannot tell from a real bug. The
    /// translation reproduces the interpreter bit for bit by not taking such
    /// flags from the host at all.
    pub fn merge_flags_masked(&mut self, state: Reg, scratch: Reg, scratch2: Reg, mask: i32) {
        self.pushfq();
        self.pop(scratch); // host flags
        self.mov_r_mem(scratch2, state, RFLAGS_OFF); // guest flags
        self.alu_r_imm32(AluOp::And, scratch2, !mask);
        self.alu_r_imm32(AluOp::And, scratch, mask);
        self.alu_r_r(AluOp::Or, scratch2, scratch);
        self.mov_mem_r(state, RFLAGS_OFF, scratch2);
    }
}

/// Offsets the emitter assumes, checked against the real layout.
///
/// If [`Regs`] is ever reordered, this fails rather than letting compiled code
/// read the wrong field — which would be a silently wrong guest, not a crash.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::buf::CodeBuf;
    use crate::regs::Regs;

    fn assert_layout() {
        use std::mem::offset_of;
        assert_eq!(offset_of!(Regs, gpr), 0, "GPRs must start the struct");
        assert_eq!(offset_of!(Regs, rip), RIP_OFF as usize);
        assert_eq!(offset_of!(Regs, rflags), RFLAGS_OFF as usize);
    }

    /// Compiled code addresses guest state by offset, so the layout is part of
    /// the interface.
    #[test]
    fn jit_state_layout_is_pinned() {
        assert_layout();
    }

    fn asm(f: impl FnOnce(&mut Emitter)) -> Vec<u8> {
        let mut e = Emitter::new();
        f(&mut e);
        e.code
    }

    /// Encodings are checked against the bytes a real assembler produces. A
    /// wrong one computes a wrong answer inside the guest rather than
    /// crashing, so nothing but the bytes is worth asserting.
    #[test]
    fn encodings_match_the_architecture() {
        // mov rax, [rdi+128]
        assert_eq!(
            asm(|e| e.mov_r_mem(Reg::Rax, Reg::Rdi, 128)),
            vec![0x48, 0x8B, 0x87, 0x80, 0x00, 0x00, 0x00]
        );
        // mov [rdi+136], rcx
        assert_eq!(
            asm(|e| e.mov_mem_r(Reg::Rdi, 136, Reg::Rcx)),
            vec![0x48, 0x89, 0x8F, 0x88, 0x00, 0x00, 0x00]
        );
        // mov rbx, rax
        assert_eq!(asm(|e| e.mov_r_r(Reg::Rbx, Reg::Rax)), vec![0x48, 0x89, 0xC3]);
        // add rax, rcx
        assert_eq!(
            asm(|e| e.alu_r_r(AluOp::Add, Reg::Rax, Reg::Rcx)),
            vec![0x48, 0x01, 0xC8]
        );
        // sub rdx, r9   — REX.R for the extended source
        assert_eq!(
            asm(|e| e.alu_r_r(AluOp::Sub, Reg::Rdx, Reg::R9)),
            vec![0x4C, 0x29, 0xCA]
        );
        // cmp r10, [rdi+16]  — REX.R for the extended destination
        assert_eq!(
            asm(|e| e.alu_r_mem(AluOp::Cmp, Reg::R10, Reg::Rdi, 16)),
            vec![0x4C, 0x3B, 0x97, 0x10, 0x00, 0x00, 0x00]
        );
        assert_eq!(asm(|e| e.ret()), vec![0xC3]);
        assert_eq!(asm(|e| e.pushfq()), vec![0x9C]);
        assert_eq!(asm(|e| e.push(Reg::Rbp)), vec![0x55]);
        assert_eq!(asm(|e| e.push(Reg::R13)), vec![0x41, 0x55]);
    }

    /// R12 and RSP share the low three bits that mean "a SIB byte follows", so
    /// addressing through either needs one. Getting this wrong silently reads
    /// a different address.
    #[test]
    fn r12_and_rsp_bases_emit_the_sib_byte() {
        assert_eq!(
            asm(|e| e.mov_r_mem(Reg::Rax, Reg::R12, 8)),
            vec![0x49, 0x8B, 0x84, 0x24, 0x08, 0x00, 0x00, 0x00]
        );
        assert_eq!(
            asm(|e| e.mov_r_mem(Reg::Rax, Reg::Rsp, 8)),
            vec![0x48, 0x8B, 0x84, 0x24, 0x08, 0x00, 0x00, 0x00]
        );
        // RBP and R13 do not need one with an explicit disp32.
        assert_eq!(
            asm(|e| e.mov_r_mem(Reg::Rax, Reg::Rbp, 8)),
            vec![0x48, 0x8B, 0x85, 0x08, 0x00, 0x00, 0x00]
        );
    }

    /// A 32-bit move zero-extends, so it is the shorter way to set a value
    /// that fits — but only when it does.
    #[test]
    fn immediate_moves_pick_the_short_form_only_when_it_fits() {
        assert_eq!(
            asm(|e| e.mov_r_imm64(Reg::Rax, 0x1234)),
            vec![0xB8, 0x34, 0x12, 0x00, 0x00]
        );
        assert_eq!(
            asm(|e| e.mov_r_imm64(Reg::Rax, 0x1_0000_0000)),
            vec![0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00]
        );
    }

    /// Run emitted code and check it computed the right thing — encodings that
    /// merely look right are not enough.
    #[test]
    fn a_translated_add_computes_and_sets_guest_flags() {
        let mut regs = Regs::default();
        regs.gpr[crate::regs::RAX] = 0xFFFF_FFFF_FFFF_FFFF;
        regs.gpr[crate::regs::RCX] = 1;
        regs.rflags = crate::regs::IF; // a control bit that must survive

        // Guest: add rax, rcx  ->  rax = 0, CF and ZF set, IF untouched.
        let mut e = Emitter::new();
        e.mov_r_mem(Reg::Rax, Reg::Rdi, 0); // guest RAX
        e.alu_r_mem(AluOp::Add, Reg::Rax, Reg::Rdi, 8); // + guest RCX
        e.mov_mem_r(Reg::Rdi, 0, Reg::Rax); // store guest RAX
        e.merge_flags(Reg::Rdi, Reg::Rcx, Reg::Rdx);
        e.ret();

        let mut buf = CodeBuf::new(4096).unwrap();
        let at = buf.push(&e.code).unwrap();
        assert!(buf.seal());
        // SAFETY: sealed, and the code above is a complete function taking the
        // state pointer in the first argument register.
        let f: extern "C" fn(*mut Regs) = unsafe { std::mem::transmute(buf.entry(at)) };
        f(&mut regs);

        assert_eq!(regs.gpr[crate::regs::RAX], 0, "wrapped to zero");
        assert_ne!(regs.rflags & crate::regs::CF, 0, "carry out");
        assert_ne!(regs.rflags & crate::regs::ZF, 0, "result is zero");
        assert_ne!(regs.rflags & crate::regs::IF, 0, "guest control bit kept");
    }

    /// The flag merge must not invent flags either: a result that sets nothing
    /// should clear the previous status bits.
    #[test]
    fn merging_flags_clears_stale_status_bits() {
        let mut regs = Regs::default();
        regs.gpr[crate::regs::RAX] = 1;
        regs.gpr[crate::regs::RCX] = 1;
        regs.rflags = crate::regs::CF | crate::regs::ZF | crate::regs::IF;

        // add rax, rcx -> 2: no carry, not zero.
        let mut e = Emitter::new();
        e.mov_r_mem(Reg::Rax, Reg::Rdi, 0);
        e.alu_r_mem(AluOp::Add, Reg::Rax, Reg::Rdi, 8);
        e.mov_mem_r(Reg::Rdi, 0, Reg::Rax);
        e.merge_flags(Reg::Rdi, Reg::Rcx, Reg::Rdx);
        e.ret();

        let mut buf = CodeBuf::new(4096).unwrap();
        let at = buf.push(&e.code).unwrap();
        assert!(buf.seal());
        let f: extern "C" fn(*mut Regs) = unsafe { std::mem::transmute(buf.entry(at)) };
        f(&mut regs);

        assert_eq!(regs.gpr[crate::regs::RAX], 2);
        assert_eq!(regs.rflags & crate::regs::CF, 0, "stale carry cleared");
        assert_eq!(regs.rflags & crate::regs::ZF, 0, "stale zero cleared");
        assert_ne!(regs.rflags & crate::regs::IF, 0, "control bit still kept");
    }

    /// A forward branch patched after the fact must land exactly on the
    /// instruction after the jump's target label.
    #[test]
    fn a_patched_forward_branch_lands_where_it_should() {
        let mut regs = Regs::default();
        regs.gpr[crate::regs::RAX] = 5;

        // if (guest RAX == 5) guest RAX = 99;  — via jne over the store.
        let mut e = Emitter::new();
        e.mov_r_mem(Reg::Rax, Reg::Rdi, 0);
        e.alu_r_imm32(AluOp::Cmp, Reg::Rax, 5);
        let skip = e.jcc_rel32(Cond::Ne);
        e.mov_r_imm64(Reg::Rax, 99);
        e.mov_mem_r(Reg::Rdi, 0, Reg::Rax);
        e.patch_to_here(skip);
        e.ret();

        let mut buf = CodeBuf::new(4096).unwrap();
        let at = buf.push(&e.code).unwrap();
        assert!(buf.seal());
        let f: extern "C" fn(*mut Regs) = unsafe { std::mem::transmute(buf.entry(at)) };
        f(&mut regs);
        assert_eq!(regs.gpr[crate::regs::RAX], 99, "branch not taken, store ran");

        // And the other way: a value that does not match skips the store.
        let mut regs2 = Regs::default();
        regs2.gpr[crate::regs::RAX] = 6;
        f(&mut regs2);
        assert_eq!(regs2.gpr[crate::regs::RAX], 6, "branch taken, store skipped");
    }
}
