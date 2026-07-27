//! Translating a run of guest instructions into one host function.
//!
//! A block starts at a guest RIP and runs to the first instruction that can
//! change control flow, the end of the page, or a length cap. It never spans a
//! page, so the physical frame it was translated from is the only one that can
//! invalidate it.
//!
//! Instructions the translator handles become host instructions. Everything
//! else becomes a call to [`rt::interpret_one`]. That is the whole safety
//! argument for growing this: coverage is a performance question, never a
//! correctness one, because the interpreter is always underneath.
//!
//! # Calling convention
//!
//! A block is `extern "C" fn(*mut JitCtx) -> u64`, returning the number of
//! guest instructions it retired. It keeps the context in RBX and the guest
//! register file in R12, both callee-saved so they survive the calls it makes.

use super::emit::{AluOp, Cond, Emitter, Reg, RIP_OFF};
use crate::decode::layout;
use crate::modrm::Modrm32Full;
use crate::regs::Regs;

/// Most guest instructions a single block will hold.
pub const MAX_BLOCK_INSTRS: u32 = 64;

/// A block must earn its translation: compiling costs far more than
/// interpreting once, so only code that repeats is worth it.
pub const HOT_THRESHOLD: u32 = 50;

/// Offset of the guest register file pointer inside [`JitCtx`].
const CTX_REGS: i32 = 0;

/// How an instruction was translated.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum How {
    /// Emitted as host instructions.
    Native,
    /// Emitted as a call back into the interpreter.
    Fallback,
}

/// Guest register `n` lives here, relative to the register-file pointer.
#[inline]
fn gpr_at(n: u8) -> i32 {
    n as i32 * 8
}

/// The ALU opcodes whose `r/m, r` form is a plain host operation on the same
/// operands with the same flags.
fn alu_of(opcode: u16) -> Option<(AluOp, bool, bool)> {
    // (operation, destination is r/m, result is stored)
    Some(match opcode {
        0x01 => (AluOp::Add, true, true),
        0x09 => (AluOp::Or, true, true),
        0x21 => (AluOp::And, true, true),
        0x29 => (AluOp::Sub, true, true),
        0x31 => (AluOp::Xor, true, true),
        0x39 => (AluOp::Cmp, true, false),
        0x03 => (AluOp::Add, false, true),
        0x0B => (AluOp::Or, false, true),
        0x23 => (AluOp::And, false, true),
        0x2B => (AluOp::Sub, false, true),
        0x33 => (AluOp::Xor, false, true),
        0x3B => (AluOp::Cmp, false, false),
        // ADC and SBB are deliberately absent. They *read* the carry flag, and
        // the host's carry at that point is whatever the last emitted
        // instruction left there — not the guest's. Translating them would
        // need the guest's flags loaded into the host's first, which is a
        // `popfq` per instruction; until that is worth doing they interpret.
        _ => return None,
    })
}

/// Whether this opcode can move RIP other than by advancing it, and so has to
/// end the block — that is where the run loop gets its say, and where
/// interrupts are checked.
fn ends_block(opcode: u16) -> bool {
    matches!(opcode,
        0x70..=0x7F        // Jcc rel8
        | 0xE0..=0xE3      // LOOP / JrCXZ
        | 0xE8 | 0xE9 | 0xEB | 0xEA   // CALL / JMP
        | 0xC2 | 0xC3 | 0xCA | 0xCB   // RET
        | 0xCC..=0xCF      // INT3 / INT / INTO / IRET
        | 0xF4             // HLT
        | 0xFF             // may be CALL/JMP/PUSH through memory
        | 0x0F80..=0x0F8F  // Jcc rel32
        | 0x0F05 | 0x0F07  // SYSCALL / SYSRET
        | 0x0F0B           // UD2
        | 0x0F30..=0x0F35  // MSRs, RDTSC
        | 0x0FA2           // CPUID
        // Anything that can change what the rest of this block's addresses
        // mean. A `mov cr3, rax` swaps the address space underneath us, and
        // the instructions after it in the block were translated from the
        // mapping that is no longer in force; group 7 covers LGDT/LIDT/LMSW
        // and INVLPG, which move the ground the same way.
        | 0x0F00 | 0x0F01  // group 6 / group 7
        | 0x0F06           // CLTS
        | 0x0F20..=0x0F23  // MOV to/from CR and DR
        | 0x0F08 | 0x0F09  // INVD / WBINVD
    )
}

/// Emit the guest's RIP advance for a natively translated instruction.
///
/// Emitted after the flags have been captured: this is an `add` and would
/// otherwise overwrite the flags the guest is owed.
fn advance_rip(e: &mut Emitter, state: Reg, len: u8) {
    e.mov_r_mem(Reg::Rax, state, RIP_OFF);
    e.alu_r_imm32(AluOp::Add, Reg::Rax, len as i32);
    e.mov_mem_r(state, RIP_OFF, Reg::Rax);
}

/// Translate one instruction. `None` means it ends the block.
fn translate_one(
    e: &mut Emitter,
    regs: &Regs,
    read: &mut impl FnMut(u32) -> u8,
    at: u32,
    ctx: Reg,
    state: Reg,
) -> Option<(How, u8)> {
    let l = layout(regs, &mut |o: u8| read(at + o as u32));
    if l.len == 0 || ends_block(l.opcode) {
        return None;
    }

    // Native forms: 64-bit register-to-register arithmetic and moves, where
    // the guest operation and the host operation are the same instruction on
    // the same values, and the flags the host sets are the flags the guest is
    // owed. Only REX.W forms — the narrower ones need the result masked to
    // width, which is not free and is not what makes code hot.
    let wide = l.rex & 0x08 != 0;
    if wide {
        if let Some(modrm_at) = l.modrm_at {
            let modrm = read(at + modrm_at as u32);
            // Register-to-register only for now: a memory operand has to go
            // through the MMU, which is the next piece of work.
            if modrm >> 6 == 3 {
                let m = Modrm32Full::decode(modrm, None, l.rex, || 0);
                // For a register operand the decoder hands back the raw
                // three-bit fields: REX.R extends `reg` and REX.B extends
                // `rm`, and applying them is the caller's job — the
                // interpreter does the same at its own use sites. Skipping
                // either addresses RCX and RAX where the guest said R9 and R8.
                let reg = m.reg | ((l.rex & 0x04) << 1);
                let rm = m.rm_reg | ((l.rex & 0x01) << 3);
                if let Some((op, dst_is_rm, stores)) = alu_of(l.opcode) {
                    let (dst, src) = if dst_is_rm { (rm, reg) } else { (reg, rm) };
                    e.mov_r_mem(Reg::Rax, state, gpr_at(dst));
                    e.alu_r_mem(op, Reg::Rax, state, gpr_at(src));
                    if stores {
                        e.mov_mem_r(state, gpr_at(dst), Reg::Rax);
                    }
                    e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }
                // MOV r/m64, r64 and MOV r64, r/m64 — no flags.
                if l.opcode == 0x89 || l.opcode == 0x8B {
                    let (dst, src) = if l.opcode == 0x89 { (rm, reg) } else { (reg, rm) };
                    e.mov_r_mem(Reg::Rax, state, gpr_at(src));
                    e.mov_mem_r(state, gpr_at(dst), Reg::Rax);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }
            }
        }
    }

    // Everything else: hand this one instruction to the interpreter.
    e.mov_r_r(Reg::Rdi, ctx);
    e.mov_r_imm64(Reg::Rax, super::rt::interpret_one as *const () as u64);
    e.call_r(Reg::Rax);
    Some((How::Fallback, l.len))
}

/// The result of translating a block.
pub struct Compiled {
    pub code: Vec<u8>,
    /// Guest instructions covered.
    pub instrs: u32,
    /// Guest bytes covered.
    pub bytes: u32,
    /// How many of those were emitted as host instructions rather than calls.
    pub native: u32,
}

/// Discover and translate the block starting at the guest's current RIP.
///
/// `read` supplies guest instruction bytes at an offset from the block start.
pub fn compile(regs: &Regs, read: &mut impl FnMut(u32) -> u8) -> Option<Compiled> {
    let mut e = Emitter::new();
    let ctx = Reg::Rbx;
    let state = Reg::R12;

    // Prologue. RBX and R12 are callee-saved and must be given back; RBP is
    // pushed as well to keep the stack 16-byte aligned at the call sites,
    // which the ABI requires.
    e.push(Reg::Rbx);
    e.push(Reg::R12);
    e.push(Reg::Rbp);
    e.mov_r_r(ctx, Reg::Rdi);
    e.mov_r_mem(state, ctx, CTX_REGS);

    let mut at: u32 = 0;
    let mut count: u32 = 0;
    let mut native: u32 = 0;
    let mut leaves: Vec<usize> = Vec::new();
    let start_page_off = (regs.rip & 0xFFF) as u32;

    while count < MAX_BLOCK_INSTRS {
        // Never let a block span a page: the frame it was translated from is
        // what invalidates it, and the next frame can be unmapped or rewritten
        // independently of it.
        if start_page_off + at >= 0x1000 {
            break;
        }
        let Some((how, len)) = translate_one(&mut e, regs, read, at, ctx, state) else {
            break;
        };
        if start_page_off + at + len as u32 > 0x1000 {
            break;
        }
        if how == How::Native {
            native += 1;
        } else {
            // A fallback returns non-zero when the guest faulted, halted or
            // errored; the block has to stop there and let the run loop see it.
            e.alu_r_imm32(AluOp::Cmp, Reg::Rax, 0);
            leaves.push(e.jcc_rel32(Cond::Ne));
        }
        at += len as u32;
        count += 1;
    }

    if count == 0 {
        return None;
    }

    for l in leaves {
        e.patch_to_here(l);
    }
    e.pop(Reg::Rbp);
    e.pop(Reg::R12);
    e.pop(Reg::Rbx);
    e.ret();

    Some(Compiled { code: e.code, instrs: count, bytes: at, native })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::buf::CodeBuf;
    use crate::jit::rt::JitCtx;
    use crate::regs::{CF, IF, RAX, RBX, RCX, ZF};

    /// Compiled code reaches the register file at a fixed offset in the
    /// context, so that offset is part of the interface.
    #[test]
    fn context_layout_is_pinned() {
        use std::mem::offset_of;
        assert_eq!(offset_of!(JitCtx, regs), CTX_REGS as usize);
    }

    /// A register file set up as 64-bit code, which is the only mode the
    /// native forms translate for.
    fn long_mode_regs() -> Regs {
        Regs {
            rip: 0x1000,
            cr0: (1 << 31) | 1,
            efer: (1 << 10) | (1 << 8), // LMA | LME
            ..Default::default()
        }
    }

    /// Compile and run one instruction, end to end: guest bytes in, host code
    /// out, and the answer in the guest's registers.
    ///
    /// The instruction is followed by `ret`, which ends the block — so the
    /// block holds exactly the instruction under test and never emits a
    /// fallback call.
    fn run_one(regs: &mut Regs, code: &[u8]) -> Compiled {
        let mut bytes = code.to_vec();
        bytes.resize(32, 0xC3); // ret: ends the block
        let c = compile(regs, &mut |o| bytes[o as usize]).expect("compiles");
        assert_eq!(c.instrs, 1, "exactly the instruction under test");
        assert_eq!(c.native, 1, "and it was translated natively");

        let mut buf = CodeBuf::new(8192).unwrap();
        let at = buf.push(&c.code).unwrap();
        assert!(buf.seal());
        let mut ctx = JitCtx {
            regs,
            cpu: std::ptr::null_mut(),
            bus: std::ptr::null_mut::<TestBus>(),
            pio: std::ptr::null_mut::<beemu_mem::NopPioBus>(),
            clock: std::ptr::null_mut(),
            exited: 0,
            result: None,
            retired: 0,
        };
        // SAFETY: sealed buffer, entry from `push`, and the block is one
        // natively translated instruction, so it only ever touches `ctx.regs`
        // — the null pointers are never dereferenced.
        let f: extern "C" fn(*mut JitCtx) -> u64 = unsafe { std::mem::transmute(buf.entry(at)) };
        f(&mut ctx);
        c
    }

    /// Only needed to give the context's unused bus pointer a concrete type.
    /// A natively translated block never calls back, so none of this runs.
    struct TestBus;
    impl beemu_mem::Bus for TestBus {
        fn read8(&self, _: u64) -> u8 {
            unreachable!("a native block does not touch the bus")
        }
        fn read16(&self, _: u64) -> u16 {
            unreachable!()
        }
        fn read32(&self, _: u64) -> u32 {
            unreachable!()
        }
        fn write8(&mut self, _: u64, _: u8) {
            unreachable!()
        }
        fn write16(&mut self, _: u64, _: u16) {
            unreachable!()
        }
        fn write32(&mut self, _: u64, _: u32) {
            unreachable!()
        }
        fn read_bytes(&self, _: u64, _: &mut [u8]) {
            unreachable!()
        }
        fn write_bytes(&mut self, _: u64, _: &[u8]) {
            unreachable!()
        }
    }

    /// `add rbx, rcx` with REX.W, register to register: the guest's arithmetic
    /// done by the host, with the host's flags becoming the guest's.
    #[test]
    fn a_native_add_computes_and_sets_flags() {
        let mut regs = long_mode_regs();
        regs.gpr[RBX] = u64::MAX;
        regs.gpr[RCX] = 1;
        regs.rflags = IF;

        run_one(&mut regs, &[0x48, 0x01, 0xCB]); // add rbx, rcx
        assert_eq!(regs.gpr[RBX], 0, "wrapped to zero");
        assert_ne!(regs.rflags & CF, 0, "carry out");
        assert_ne!(regs.rflags & ZF, 0, "result is zero");
        assert_ne!(regs.rflags & IF, 0, "guest control bit kept");
        assert_eq!(regs.rip, 0x1003, "RIP advanced by the instruction's length");
    }

    /// A result that sets nothing must clear the stale flags it inherited.
    #[test]
    fn a_native_add_clears_flags_it_no_longer_sets() {
        let mut regs = long_mode_regs();
        regs.gpr[RBX] = 1;
        regs.gpr[RCX] = 1;
        regs.rflags = IF | CF | ZF;

        run_one(&mut regs, &[0x48, 0x01, 0xCB]);
        assert_eq!(regs.gpr[RBX], 2);
        assert_eq!(regs.rflags & CF, 0, "stale carry cleared");
        assert_eq!(regs.rflags & ZF, 0, "stale zero cleared");
        assert_ne!(regs.rflags & IF, 0, "control bit still kept");
    }

    /// `mov rbx, rcx` must move the value and leave flags alone.
    #[test]
    fn a_native_mov_moves_without_touching_flags() {
        let mut regs = long_mode_regs();
        regs.gpr[RBX] = 7;
        regs.gpr[RCX] = 99;
        regs.rflags = IF | CF;

        run_one(&mut regs, &[0x48, 0x89, 0xCB]); // mov rbx, rcx
        assert_eq!(regs.gpr[RBX], 99);
        assert_ne!(regs.rflags & CF, 0, "mov must not disturb a flag");
        assert_eq!(regs.rip, 0x1003);
    }

    /// The direction bit picks which operand is the destination; getting it
    /// backwards would corrupt the wrong register silently.
    #[test]
    fn the_modrm_direction_bit_picks_the_right_destination() {
        let mut regs = long_mode_regs();
        regs.gpr[RBX] = 7;
        regs.gpr[RCX] = 99;
        run_one(&mut regs, &[0x48, 0x8B, 0xCB]); // mov rcx, rbx
        assert_eq!(regs.gpr[RCX], 7, "rcx took rbx's value");
        assert_eq!(regs.gpr[RBX], 7, "rbx unchanged");
    }

    /// `cmp` sets flags but must not write the destination.
    #[test]
    fn a_native_cmp_does_not_store_its_result() {
        let mut regs = long_mode_regs();
        regs.gpr[RBX] = 5;
        regs.gpr[RCX] = 5;

        run_one(&mut regs, &[0x48, 0x39, 0xCB]); // cmp rbx, rcx
        assert_eq!(regs.gpr[RBX], 5, "cmp does not write back");
        assert_ne!(regs.rflags & ZF, 0, "equal");
    }

    /// REX.B and REX.R reach the upper eight registers; a dropped extension
    /// bit would address r8 as rax.
    #[test]
    fn rex_extension_bits_reach_the_upper_registers() {
        use crate::regs::{R8, R9};
        let mut regs = long_mode_regs();
        regs.gpr[R8] = 10;
        regs.gpr[R9] = 32;
        // 4D 01 C8 = add r8, r9
        run_one(&mut regs, &[0x4D, 0x01, 0xC8]);
        assert_eq!(regs.gpr[R8], 42);
        assert_eq!(regs.gpr[RAX], 0, "rax must be untouched");
    }

    /// Narrower operand sizes are not translated natively yet, and must fall
    /// back rather than be mistranslated as 64-bit.
    #[test]
    fn a_non_rex_w_form_is_not_claimed_as_native() {
        let regs = long_mode_regs();
        // 01 CB = add ebx, ecx — 32-bit, so it must not take the native path.
        let bytes = [0x01u8, 0xCB, 0xC3, 0xC3];
        let c = compile(&regs, &mut |o| bytes[o as usize]).expect("compiles");
        assert_eq!(c.native, 0, "32-bit forms fall back");
    }

    /// Control flow ends a block so the run loop can deliver interrupts.
    #[test]
    fn control_flow_ends_a_block() {
        for op in [0xE9u16, 0xC3, 0xF4, 0x74, 0x0F80, 0x0F05, 0xFF] {
            assert!(ends_block(op), "opcode {op:#x} must end a block");
        }
        for op in [0x01u16, 0x89, 0x8B, 0x39] {
            assert!(!ends_block(op), "opcode {op:#x} must not end a block");
        }
    }

    /// A block that begins with control flow has nothing to translate.
    #[test]
    fn a_block_starting_at_a_jump_is_not_compiled() {
        let regs = long_mode_regs();
        let bytes = [0xC3u8; 16]; // ret
        assert!(compile(&regs, &mut |o| bytes[o as usize]).is_none());
    }

    /// Blocks must not run off the end of their page: the frame a block was
    /// translated from is what invalidates it, and the next one can be
    /// unmapped or rewritten independently.
    #[test]
    fn a_block_stops_at_the_page_boundary() {
        let mut regs = long_mode_regs();
        regs.rip = 0x1FFA; // six bytes left in the page
        let bytes = [0x90u8; 64]; // nops, which never end a block
        let c = compile(&regs, &mut |o| bytes[o as usize]).expect("compiles");
        assert!(c.bytes <= 6, "stopped at the page edge, covered {}", c.bytes);
    }
}
