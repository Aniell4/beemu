//! Translating a run of guest instructions into one host function.
//!
//! A block starts at a guest RIP and runs to the first instruction that can
//! change control flow, the end of the page, or a length cap. It never spans a
//! page, so the physical frame it was translated from is the only one that can
//! invalidate it.
//!
//! Instructions the translator handles natively become host instructions.
//! Everything else becomes a call to [`rt::interpret_one`]. That is the whole
//! safety argument for growing this: coverage is a performance question, never
//! a correctness one, because the interpreter is always underneath.

use super::emit::{AluOp, Cond, Emitter, Reg};
use crate::decode::{layout, Layout};
use crate::regs::Regs;

/// Most guest instructions a single block will hold.
pub const MAX_BLOCK_INSTRS: usize = 64;

/// A block must earn its translation: compiling costs more than interpreting
/// once, so only code that repeats is worth it.
pub const HOT_THRESHOLD: u32 = 32;

/// What compiled code reports back when it returns.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Exit {
    /// The block ran to its end; the guest is at the next instruction.
    Fallthrough = 0,
    /// A callback asked to leave — a fault, a halt, an error.
    Callback = 1,
}

/// One translated block.
pub struct Block {
    /// Guest physical address of the first byte. The cache key.
    pub phys: u64,
    /// Mode the translation assumed.
    pub mode: u8,
    /// Guest instructions covered.
    pub instrs: u32,
    /// Guest bytes covered, so a partial-page write can be checked against it.
    pub bytes: u32,
    /// Offset of the entry point in the code buffer.
    pub entry: usize,
}

/// How an instruction was translated, for diagnostics and for deciding whether
/// a block was worth compiling at all.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum How {
    /// Emitted as host instructions.
    Native,
    /// Emitted as a call back into the interpreter.
    Fallback,
}

/// Translate one guest instruction, or say it must end the block.
///
/// Returns `None` for anything that changes control flow: those end a block so
/// the run loop gets a say between blocks, which is where interrupts are
/// checked.
fn translate_one(e: &mut Emitter, l: &Layout, ctx: Reg, state: Reg) -> Option<How> {
    // Control flow ends a block. Everything that writes RIP other than by
    // advancing it lands here: jumps, calls, returns, interrupts, halts.
    let ends_block = matches!(l.opcode,
        0x70..=0x7F        // Jcc rel8
        | 0xE0..=0xE3      // LOOP/JCXZ
        | 0xE8 | 0xE9 | 0xEB | 0xEA   // CALL/JMP
        | 0xC2 | 0xC3 | 0xCA | 0xCB   // RET
        | 0xCC..=0xCF      // INT/IRET
        | 0xF4             // HLT
        | 0x0F80..=0x0F8F  // Jcc rel32
        | 0x0F05 | 0x0F07  // SYSCALL/SYSRET
        | 0x0F0B           // UD2
        | 0x0F30..=0x0F35  // MSR/TSC
        | 0x0FA2           // CPUID
    );
    if ends_block {
        return None;
    }

    // NOTE: no instruction is translated natively yet. `Layout` reports where
    // the ModR/M byte is but not what it decodes to, so the register numbers a
    // native `add rax, rcx` needs are not available here. Threading the decoded
    // operands through is the next step, and until it exists every instruction
    // takes the path below — correct, and no faster than interpreting.
    //
    // Everything else: call the interpreter for this one instruction, then
    // check whether it asked to leave.
    e.mov_r_r(Reg::Rdi, ctx);
    e.mov_r_imm64(Reg::Rax, super::rt::interpret_one as *const () as u64);
    e.call_r(Reg::Rax);
    let _ = state;
    Some(How::Fallback)
}

/// Discover and translate the block starting at the guest's current RIP.
///
/// `read` supplies guest instruction bytes at an offset from the block start.
/// Returns the emitted code and how many guest instructions it covers.
pub fn compile(regs: &Regs, read: &mut impl FnMut(u32) -> u8) -> Option<(Vec<u8>, u32, u32)> {
    let mut e = Emitter::new();
    // System V: the first argument is in RDI. Keep the context pointer in a
    // callee-saved register so it survives the calls this block makes, and
    // save what we are required to.
    let ctx = Reg::Rbx;
    let state = Reg::R12;
    e.push(Reg::Rbx);
    e.push(Reg::R12);
    e.push(Reg::Rbp); // keeps the stack 16-byte aligned for the calls below
    e.mov_r_r(ctx, Reg::Rdi);
    // The guest register file lives at a fixed offset inside the interpreter,
    // which the caller passes in the context; load it once.
    e.mov_r_mem(state, ctx, 0); // ctx.cpu
    let _ = state;

    let mut at: u32 = 0;
    let mut count: u32 = 0;
    let mut native = 0u32;
    let start_page_off = (regs.rip & 0xFFF) as u32;

    while count < MAX_BLOCK_INSTRS as u32 {
        // Never let a block span a page: the frame it came from is what
        // invalidates it, and a second frame could be unmapped or rewritten
        // independently.
        if start_page_off + at >= 0x1000 {
            break;
        }
        let l = layout(regs, &mut |o: u8| read(at + o as u32));
        if l.len == 0 || start_page_off + at + l.len as u32 > 0x1000 {
            break;
        }
        match translate_one(&mut e, &l, ctx, state) {
            None => break,
            Some(How::Native) => native += 1,
            Some(How::Fallback) => {}
        }
        // Leave the block if the callback said to.
        e.alu_r_imm32(AluOp::Cmp, Reg::Rax, 0);
        let leave = e.jcc_rel32(Cond::Ne);
        e.patch_to_here(leave);
        at += l.len as u32;
        count += 1;
    }

    if count == 0 {
        return None;
    }
    let _ = native;

    e.pop(Reg::Rbp);
    e.pop(Reg::R12);
    e.pop(Reg::Rbx);
    e.ret();
    Some((e.code, count, at))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block has to stop at control flow so the run loop gets a say between
    /// blocks — that is where interrupts are checked.
    #[test]
    fn control_flow_ends_a_block() {
        let mut e = Emitter::new();
        for op in [0xE9u16, 0xC3, 0xF4, 0x74, 0x0F80, 0x0F05] {
            let l = Layout { opcode: op, len: 1, ..Default::default() };
            assert_eq!(
                translate_one(&mut e, &l, Reg::Rbx, Reg::R12),
                None,
                "opcode {op:#x} must end the block"
            );
        }
    }

    /// Anything not handled natively still has to be translated — as a call
    /// into the interpreter — so a block can cover arbitrary code.
    #[test]
    fn an_unhandled_instruction_becomes_a_callback() {
        let mut e = Emitter::new();
        let l = Layout { opcode: 0x88, len: 2, ..Default::default() };
        assert_eq!(
            translate_one(&mut e, &l, Reg::Rbx, Reg::R12),
            Some(How::Fallback)
        );
        assert!(!e.code.is_empty(), "a callback emits code");
    }
}
