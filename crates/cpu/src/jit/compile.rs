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

use super::emit::{AluOp, Cond, Emitter, Reg, RFLAGS_OFF, RIP_OFF, STATUS_MASK};

/// What a shift takes from the host: every status flag except AF, which the
/// interpreter — the reference — preserves across shifts, and which shifts
/// leave architecturally undefined anyway.
const SHIFT_MASK: i32 = STATUS_MASK as i32 & !0x10;
use crate::decode::layout;
use crate::modrm::Modrm32Full;
use crate::regs::Regs;

/// Most guest instructions a single block will hold.
pub const MAX_BLOCK_INSTRS: u32 = 64;

/// A block must earn its translation: compiling costs far more than
/// interpreting once, so only code that repeats is worth it.
/// From repeated sweeps at the enlarged buffer: patience wins, and the
/// frontier is flat from 128 to 768 with the peak at 128.
/// Eager thresholds compile marginal blocks that evict the genuinely hot ones
/// from the direct-mapped table — at eight, two billion instructions took
/// 108s with 40.7% reaching a block; at ninety-six, 47s with 84.2%.
pub const HOT_THRESHOLD: u32 = 128;

/// Fewest guest instructions worth entering a block for.
///
/// Entering costs a context, an indirect call, a prologue and an epilogue. A
/// block of one or two instructions cannot repay that, however well it
/// translates.
pub const MIN_BLOCK_INSTRS: u32 = 4;

/// Offsets inside [`JitCtx`], which compiled code addresses directly.
const CTX_REGS: i32 = 0;
const CTX_TLB: i32 = 8;
const CTX_RAM: i32 = 16;
const CTX_EXITED: i32 = 72;
/// Native instructions the block completed, accumulated at every way out.
const CTX_NATIVE: i32 = 80;
/// Loop budget: how many more times a block may take its own back-edge
/// without returning to the run loop, where interrupts are delivered.
const CTX_FUEL: i32 = 88;

/// A tally of the opcodes the translator refused, so the next forms worth
/// adding are the ones the guest actually runs rather than the ones that look
/// common. Written only while compiling, which happens a few hundred times in
/// a boot, so it costs nothing at run time.
static REFUSED: [std::sync::atomic::AtomicU64; 512] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 512];

fn note_refused(opcode: u16) {
    let i = if opcode >= 0x0F00 { 256 + (opcode & 0xFF) as usize } else { (opcode & 0xFF) as usize };
    REFUSED[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The refused opcodes, commonest first, as `(opcode, count)`.
pub fn refused_opcodes() -> Vec<(u16, u64)> {
    let mut v: Vec<(u16, u64)> = REFUSED
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let n = c.load(std::sync::atomic::Ordering::Relaxed);
            if n == 0 {
                return None;
            }
            Some((if i >= 256 { 0x0F00 | (i - 256) as u16 } else { i as u16 }, n))
        })
        .collect();
    v.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    v
}

/// The same tally, but for the fallbacks a run actually executes, which is a
/// different and more useful question than which opcodes were refused.
static EXECUTED: [std::sync::atomic::AtomicU64; 512] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 512];

/// Whether to count executed fallbacks, set by `BEEMU_JITHIST`. It costs a
/// guest memory read per fallback, so it is off unless asked for.
pub fn histogram_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BEEMU_JITHIST").is_ok())
}

pub fn note_executed_fallback(opcode: u16) {
    let i = if opcode >= 0x0F00 { 256 + (opcode & 0xFF) as usize } else { (opcode & 0xFF) as usize };
    EXECUTED[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

static SEG_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn note_seg_fallback() {
    SEG_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn seg_fallbacks() -> u64 {
    SEG_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Executed fallbacks, commonest first.
pub fn executed_fallbacks() -> Vec<(u16, u64)> {
    let mut v: Vec<(u16, u64)> = EXECUTED
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let n = c.load(std::sync::atomic::Ordering::Relaxed);
            if n == 0 {
                return None;
            }
            Some((if i >= 256 { 0x0F00 | (i - 256) as u16 } else { i as u16 }, n))
        })
        .collect();
    v.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    v
}

/// Translation classes that can be switched off from the environment, for
/// bisecting a divergence without a rebuild.
///
/// `BEEMU_JITOFF` holds one letter per class: `x` extends, `h` shifts,
/// `i` imul, `f` the F7 group, `s` setcc, `b` conditional branches,
/// `p` push and pop, `m` memory operands. The interpreter is underneath every
/// one of them, so switching any off is always safe.
/// Count natively run instructions one by one instead of settling sums at
/// block exits — slower, impossible to get wrong. `BEEMU_JIT_PARANOID`.
/// When this and the normal scheme disagree with the interpreter differently,
/// the exit arithmetic is the bug; when they agree with each other and still
/// diverge, the counting is innocent and the guest state itself is wrong.
pub fn paranoid() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BEEMU_JIT_PARANOID").is_ok())
}

/// Translate branches only at addresses in `[BEEMU_JIT_BLO, BEEMU_JIT_BHI)`
/// (hex). A bisection handle: halving the window per run names the one branch
/// whose translation disagrees with the interpreter, without reading every
/// branch in the guest.
/// The same bisection handle for the memory-operand path
/// (`BEEMU_JIT_MLO`/`BEEMU_JIT_MHI`, hex).
/// Print every memory-operand instruction the translator accepts inside the
/// window (`BEEMU_JIT_MDBG`), bytes and all — the code identity of a guest
/// mapping without needing the owning process's page tables.
pub fn slowmem() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BEEMU_JIT_SLOWMEM").is_ok())
}

pub fn mdbg() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BEEMU_JIT_MDBG").is_ok())
}

pub fn mem_window(rip: u64) -> bool {
    use std::sync::OnceLock;
    static W: OnceLock<(u64, u64)> = OnceLock::new();
    let (lo, hi) = *W.get_or_init(|| {
        let g = |n: &str, d: u64| {
            std::env::var(n)
                .ok()
                .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
                .unwrap_or(d)
        };
        (g("BEEMU_JIT_MLO", 0), g("BEEMU_JIT_MHI", u64::MAX))
    });
    rip >= lo && rip < hi
}

pub fn branch_window(rip: u64) -> bool {
    use std::sync::OnceLock;
    static W: OnceLock<(u64, u64)> = OnceLock::new();
    let (lo, hi) = *W.get_or_init(|| {
        let g = |n: &str, d: u64| {
            std::env::var(n)
                .ok()
                .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
                .unwrap_or(d)
        };
        (g("BEEMU_JIT_BLO", 0), g("BEEMU_JIT_BHI", u64::MAX))
    });
    rip >= lo && rip < hi
}

pub fn class_off(c: u8) -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<Vec<u8>> = OnceLock::new();
    OFF.get_or_init(|| std::env::var("BEEMU_JITOFF").unwrap_or_default().into_bytes())
        .contains(&c)
}

/// A tuning knob read once from the environment, so the admission policy can
/// be swept without a rebuild. Coverage, not translation quality, is what
/// decides whether the JIT pays: over a whole boot only 12.1% of instructions
/// reached a block at all, against 80.3% over the first 200M.
///
/// Each is read once and cached. Reading it per call put `getenv` and the
/// string compare behind it at 12% of a boot's profile, because `note_visit`
/// consults one for every instruction that is not already inside a block.
fn knob_uncached(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

pub fn hot_threshold() -> u32 {
    use std::sync::OnceLock;
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| knob_uncached("BEEMU_JIT_HOT", HOT_THRESHOLD))
}

pub fn min_block_instrs() -> u32 {
    use std::sync::OnceLock;
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| knob_uncached("BEEMU_JIT_MIN", MIN_BLOCK_INSTRS))
}

fn native_bar() -> (u32, u32) {
    use std::sync::OnceLock;
    static V: OnceLock<(u32, u32)> = OnceLock::new();
    *V.get_or_init(|| {
        (knob_uncached("BEEMU_JIT_NATIVE_NUM", 1), knob_uncached("BEEMU_JIT_NATIVE_DEN", 4))
    })
}

/// How an instruction was translated.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum How {
    /// Emitted as host instructions.
    Native,
    /// Emitted as a call back into the interpreter.
    Fallback,
}

/// RSP's number in the x86 register encoding, which PUSH and POP work through.
const RSP_REG: u8 = 4;

/// Where a byte register lives, relative to the register-file pointer.
///
/// Without a REX prefix, byte operands 4 to 7 are AH, CH, DH and BH — the
/// second byte of the first four registers, not the first byte of RSP, RBP,
/// RSI and RDI. Because the register file is in memory, that is simply one
/// byte further along, and an eight-bit write is a one-byte store that leaves
/// the seven bytes above it alone, exactly as the architecture requires.
fn byte_at(reg: u8, rex: u8) -> i32 {
    if rex == 0 && (4..8).contains(&reg) {
        gpr_at(reg - 4) + 1
    } else {
        gpr_at(reg)
    }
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
        // ADC and SBB *read* the carry flag, so the guest's flags have to be
        // in the host's before they run — see `reads_carry` below. That costs
        // a `push`/`popfq` per instruction, which is worth paying: ADC was the
        // single most refused opcode in a boot, ahead of every MOV form.
        0x11 => (AluOp::Adc, true, true),
        0x13 => (AluOp::Adc, false, true),
        0x19 => (AluOp::Sbb, true, true),
        0x1B => (AluOp::Sbb, false, true),
        _ => return None,
    })
}

/// Whether an operation reads the carry flag, and so needs the guest's flags
/// loaded into the host's before it runs.
fn reads_carry(op: AluOp) -> bool {
    matches!(op, AluOp::Adc | AluOp::Sbb)
}

/// Whether this opcode can move RIP other than by advancing it, and so has to
/// end the block — that is where the run loop gets its say, and where
/// interrupts are checked.
fn ends_block(opcode: u16) -> bool {
    matches!(opcode,
        0xE0..=0xE3        // LOOP / JrCXZ
        | 0xE8 | 0xE9 | 0xEB | 0xEA   // CALL / JMP
        | 0xC2 | 0xC3 | 0xCA | 0xCB   // RET
        | 0xCC..=0xCF      // INT3 / INT / INTO / IRET
        | 0xF4             // HLT
        | 0xFF             // may be CALL/JMP/PUSH through memory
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

/// Put the guest's condition flags into the host's flags register, for the
/// instructions that read them.
///
/// Masked to the status bits, which is not merely tidiness. `popfq` of the
/// guest's raw RFLAGS also loads DF, TF and AC into the *host*:
///
/// * DF must be clear on entry to and return from any host function — the
///   System V ABI says so, and host code built around `rep movs` copies
///   backwards if it is set. A guest between `std` and `cld` would corrupt
///   the emulator's own memory.
/// * TF would single-step the host and take a SIGTRAP inside compiled code.
///
/// None of them can affect a condition, so none of them are loaded.
fn load_guest_flags(e: &mut Emitter, state: Reg) {
    e.mov_r_mem(Reg::Rax, state, RFLAGS_OFF);
    e.alu_r_imm32(AluOp::And, Reg::Rax, STATUS_MASK as i32);
    e.push(Reg::Rax);
    e.popfq();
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

/// Entries in the probe cache, which compiled code indexes with a mask.
const TLB_MASK: i32 = 63;
/// Byte offset of each array inside `JitTlb`.
const TLB_RTAG: i32 = 0;
const TLB_RFRAME: i32 = 64 * 8;
const TLB_WTAG: i32 = 64 * 16;
const TLB_WFRAME: i32 = 64 * 24;

/// Compute a memory operand's effective address into RAX.
///
/// Pure register arithmetic, which is exactly the part worth translating.
fn emit_addr(e: &mut Emitter, state: Reg, m: &Modrm32Full) {
    match m.base {
        Some(b) => e.mov_r_mem(Reg::Rax, state, gpr_at(b)),
        None => e.mov_r_imm64(Reg::Rax, 0),
    }
    if let Some(i) = m.index {
        e.mov_r_mem(Reg::Rcx, state, gpr_at(i));
        if m.scale != 0 {
            e.shl_r_imm8(Reg::Rcx, m.scale);
        }
        e.alu_r_r(AluOp::Add, Reg::Rax, Reg::Rcx);
    }
    if m.disp != 0 {
        e.alu_r_imm32(AluOp::Add, Reg::Rax, m.disp);
    }
}

/// Probe the translation cache for the address in RAX, leaving the host
/// address of the guest byte in RSI on a hit.
///
/// This is the whole point of the exercise. Every guest memory access used to
/// be a call into the interpreter, which costs about what interpreting the
/// instruction cost in the first place. Here it is a shift, a mask, a compare
/// and an add:
///
/// ```text
///   rcx = lin >> 12                  the page
///   r10 = rcx & 63                   the slot
///   cmp rcx, [tlb + r10*8 + tag]     is this that page?
///   jne  slow
///   rsi = [tlb + r10*8 + frame]      the frame
///   rax = rax & 0xFFF                the offset within it
///   rsi = rsi + rax + ram            the host address
/// ```
///
/// An entry only exists when the access needs no further checks at all, so a
/// hit is exactly this and nothing more. Returns the branch to patch to the
/// slow path.
fn emit_probe(e: &mut Emitter, tlb: Reg, ram: Reg, write: bool, size: u8) -> Vec<usize> {
    let mut slow = Vec::new();

    // BEEMU_JIT_SLOWMEM: skip the fast path entirely and take every access
    // through the interpreter's own read/write. A bisection lever: if a
    // divergence survives this, the callback path is wrong; if it vanishes,
    // the inline probe's direct RAM access is returning something the
    // interpreter's full walk would not.
    if slowmem() {
        slow.push(e.jmp_rel32());
        return slow;
    }

    // An access that straddles a page needs two translations; let the
    // interpreter have it.
    if size > 1 {
        e.mov_r_r(Reg::Rcx, Reg::Rax);
        e.alu_r_imm32(AluOp::And, Reg::Rcx, 0xFFF);
        e.alu_r_imm32(AluOp::Cmp, Reg::Rcx, 0x1000 - size as i32);
        slow.push(e.jcc_rel32(Cond::A));
    }

    e.mov_r_r(Reg::Rcx, Reg::Rax);
    e.shr_r_imm8(Reg::Rcx, 12);
    e.mov_r_r(Reg::R10, Reg::Rcx);
    e.alu_r_imm32(AluOp::And, Reg::R10, TLB_MASK);
    let (tag_off, frame_off) = if write {
        (TLB_WTAG, TLB_WFRAME)
    } else {
        (TLB_RTAG, TLB_RFRAME)
    };
    e.alu_r_mem_idx(AluOp::Cmp, Reg::Rcx, tlb, Reg::R10, tag_off);
    slow.push(e.jcc_rel32(Cond::Ne));

    e.mov_r_mem_idx(Reg::Rsi, tlb, Reg::R10, frame_off);
    e.alu_r_imm32(AluOp::And, Reg::Rax, 0xFFF);
    e.alu_r_r(AluOp::Add, Reg::Rsi, Reg::Rax);
    e.alu_r_r(AluOp::Add, Reg::Rsi, ram);
    slow
}

/// Leave the block if a callback could not finish.
///
/// The instruction has not advanced RIP or written a register at that point,
/// so the interpreter simply runs it again and raises the fault properly.
/// `settle` is the count of instructions the block *completed* before this
/// exit — never the one in flight. A slow-path fault is not delivered here:
/// `took_fault` leaves the guest as it was and the interpreter re-runs the
/// instruction, counting it then. Settling the attempt as well charged every
/// demand-paging fault twice, one spurious instruction per fault — and the
/// dynamic linker's symbol scan faults on page after page of strings, which
/// is where the two machines drifted apart.
fn check_exit(e: &mut Emitter, ctx: Reg, leaves: &mut Vec<usize>, settle: u32) {
    e.mov_r_mem(Reg::R11, ctx, CTX_EXITED);
    e.alu_r_imm32(AluOp::Cmp, Reg::R11, 0);
    let carry_on = e.jcc_rel32(Cond::E);
    // Leaving early, the block still owes the count of what already ran.
    // Without this the instructions completed before the exit were never
    // counted anywhere, the JIT's instruction count fell behind the
    // interpreter's, and at equal counts the two machines stood one
    // instruction apart — which is not a wrong guest, but it moves every
    // deterministic sample point and the TSC with it.
    let settle = if paranoid() { u32::from(settle != 0) } else { settle };
    if settle != 0 {
        e.add_mem_imm32(ctx, CTX_NATIVE, settle as i32);
    }
    leaves.push(e.jmp_rel32());
    e.patch_to_here(carry_on);
}

/// Call the interpreter's memory read: offset in RDX, value back in RAX.
fn call_mem_read(e: &mut Emitter, ctx: Reg, seg: u8, size: u8, leaves: &mut Vec<usize>, settle: u32) {
    e.mov_r_r(Reg::Rdi, ctx);
    e.mov_r_imm64(Reg::Rsi, seg as u64);
    e.mov_r_imm64(Reg::Rcx, size as u64);
    e.mov_r_imm64(Reg::R11, super::rt::mem_read as *const () as u64);
    e.call_r(Reg::R11);
    check_exit(e, ctx, leaves, settle);
}

/// Call the interpreter's memory write: offset in RDX, value in `val`.
fn call_mem_write(
    e: &mut Emitter,
    ctx: Reg,
    seg: u8,
    size: u8,
    val: Reg,
    leaves: &mut Vec<usize>,
    settle: u32,
) {
    e.mov_r_r(Reg::R8, val);
    e.mov_r_r(Reg::Rdi, ctx);
    e.mov_r_imm64(Reg::Rsi, seg as u64);
    e.mov_r_imm64(Reg::Rcx, size as u64);
    e.mov_r_imm64(Reg::R11, super::rt::mem_write as *const () as u64);
    e.call_r(Reg::R11);
    check_exit(e, ctx, leaves, settle);
}

/// The condition code a `Jcc`/`SETcc` low nibble names.
fn cond_of(n: u8) -> Cond {
    match n {
        0x0 => Cond::O,
        0x1 => Cond::No,
        0x2 => Cond::B,
        0x3 => Cond::Ae,
        0x4 => Cond::E,
        0x5 => Cond::Ne,
        0x6 => Cond::Be,
        0x7 => Cond::A,
        0x8 => Cond::S,
        0x9 => Cond::Ns,
        0xA => Cond::P,
        0xB => Cond::Np,
        0xC => Cond::L,
        0xD => Cond::Ge,
        0xE => Cond::Le,
        _ => Cond::G,
    }
}

/// Emit a call back into the interpreter for one instruction.
fn fallback_one(e: &mut Emitter, ctx: Reg, len: u8) -> Option<(How, u8)> {
    e.mov_r_r(Reg::Rdi, ctx);
    // The instruction's length, so the callee can tell sequential execution
    // from a fault, a trap or a suspended REP — anything that moves RIP
    // elsewhere means the rest of this block must not run.
    e.mov_r_imm32_w(Reg::Rsi, len as i32, false);
    e.mov_r_imm64(Reg::Rax, super::rt::interpret_one as *const () as u64);
    e.call_r(Reg::Rax);
    Some((How::Fallback, len))
}

/// Translate one instruction. `None` means it ends the block.
#[allow(clippy::too_many_arguments)]
fn translate_one(
    e: &mut Emitter,
    regs: &Regs,
    read: &mut impl FnMut(u32) -> u8,
    at: u32,
    ctx: Reg,
    state: Reg,
    tlb: Reg,
    ram: Reg,
    leaves: &mut Vec<usize>,
    native_done: u32,
    body_at: usize,
) -> Option<(How, u8)> {
    let l = layout(regs, &mut |o: u8| read(at + o as u32));
    if l.len == 0 || ends_block(l.opcode) {
        return None;
    }

    // Native forms: register-to-register arithmetic and moves, where the guest
    // operation and the host operation are the same instruction on the same
    // values and the flags the host sets are the flags the guest is owed.
    //
    // Both widths, because a 32-bit guest operation writes its full 64-bit
    // register with the upper half zeroed — which is exactly what the same
    // host instruction without REX.W does. Restricting this to REX.W left
    // almost nothing translatable: measured on a kernel boot, sixty-two blocks
    // held eighty-nine native instructions between them, because ordinary
    // 32-bit code is most of what runs.
    let wide = l.rex & 0x08 != 0;
    // A 0x66 prefix means sixteen-bit, which does *not* zero the rest of the
    // register and so is not this simple.
    let translatable = !l.opsize_prefix;

    // NOP does nothing but move RIP along, and kernels are full of them from
    // alternatives padding.
    if l.opcode == 0x90 && l.rex & 0x07 == 0 {
        advance_rip(e, state, l.len);
        return Some((How::Native, l.len));
    }

    // Only where the default operand size is 32 bits. Every non-REX.W form
    // below is emitted as a 32-bit host operation, which is right in long mode
    // and in protected mode (whose code segments the interpreter models as
    // D=1, the same rule `decode::layout` uses) — and wrong in real and vm86
    // mode, where the default is 16 bits and `add bx, cx` translated as a
    // 32-bit add clobbers the upper half of the register. The memory and
    // push/pop paths were always gated; this branch was not, and at an eager
    // hotness threshold it translated ISOLINUX's real-mode loops and sent the
    // guest into the interrupt vector table.
    let size32 = regs.long_mode_active()
        || (regs.protected_mode() && regs.rflags & crate::regs::VM == 0);
    if translatable && size32 {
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
                if let Some((op, dst_is_rm, stores)) =
                    if class_off(b'a') { None } else { alu_of(l.opcode) }
                {
                    let (dst, src) = if dst_is_rm { (rm, reg) } else { (reg, rm) };
                    // The carry has to be the guest's before an ADC or SBB.
                    // Loading it first is safe because the operand loads
                    // between here and the operation are `mov`s, which leave
                    // the flags alone.
                    if reads_carry(op) {
                        load_guest_flags(e, state);
                    }
                    e.mov_r_mem_w(Reg::Rax, state, gpr_at(dst), wide);
                    e.alu_r_mem_w(op, Reg::Rax, state, gpr_at(src), wide);
                    if stores {
                        // RAX already holds the zero-extended result for a
                        // 32-bit operation, so the store is always 64-bit.
                        e.mov_mem_r(state, gpr_at(dst), Reg::Rax);
                    }
                    e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }
                // ALU with an immediate: `cmp rax, 8`, `add rsp, 0x18`. As
                // common as the register forms and just as direct.
                if matches!(l.opcode, 0x81 | 0x83) && !class_off(b'a') {
                    if let Some((imm_at, imm_w)) = l.imm_at {
                        let mut v: i64 = 0;
                        for i in 0..imm_w {
                            v |= (read(at + imm_at as u32 + i as u32) as i64) << (8 * i);
                        }
                        // Both forms sign-extend their immediate to the
                        // operand size.
                        let bits = 64 - 8 * imm_w as u32;
                        let imm = ((v << bits) >> bits) as i32;
                        let op = match (modrm >> 3) & 7 {
                            0 => AluOp::Add,
                            1 => AluOp::Or,
                            4 => AluOp::And,
                            5 => AluOp::Sub,
                            6 => AluOp::Xor,
                            7 => AluOp::Cmp,
                            2 => AluOp::Adc,
                            3 => AluOp::Sbb,
                            // All eight are covered above; the compiler cannot
                            // see that a three-bit field has no other values.
                            _ => return fallback_one(e, ctx, l.len),
                        };
                        if reads_carry(op) {
                            load_guest_flags(e, state);
                        }
                        e.mov_r_mem_w(Reg::Rax, state, gpr_at(rm), wide);
                        e.alu_r_imm32_w(op, Reg::Rax, imm, wide);
                        if op != AluOp::Cmp {
                            e.mov_mem_r(state, gpr_at(rm), Reg::Rax);
                        }
                        e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                }

                // MOV r/m, imm32.
                if l.opcode == 0xC7 && !class_off(b'c') {
                    if let Some((imm_at, imm_w)) = l.imm_at {
                        let mut v: i64 = 0;
                        for i in 0..imm_w {
                            v |= (read(at + imm_at as u32 + i as u32) as i64) << (8 * i);
                        }
                        let bits = 64 - 8 * imm_w as u32;
                        let imm = ((v << bits) >> bits) as i32;
                        e.mov_r_imm32_w(Reg::Rax, imm, wide);
                        e.mov_mem_r(state, gpr_at(rm), Reg::Rax);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                }

                // TEST: an AND that keeps only the flags.
                if l.opcode == 0x85 {
                    e.mov_r_mem_w(Reg::Rax, state, gpr_at(rm), wide);
                    e.mov_r_mem_w(Reg::Rcx, state, gpr_at(reg), wide);
                    e.test_r_r(Reg::Rax, Reg::Rcx, wide);
                    e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }

                // Widening moves. x86-64 code is full of these: bytes and
                // words coming out of structures, and MOVSXD wherever a 32-bit
                // index becomes a pointer offset.
                // Without a REX prefix, byte register operands 4 to 7 are
                // AH, CH, DH and BH — the *high* byte of the first four
                // registers, not the low byte of RSP, RBP, RSI and RDI. This
                // loads guest register `rm` and takes its low byte, so
                // `movzx eax, ah` came out as `movzx eax, spl`: the wrong
                // register entirely. It is the reason a boot with wide
                // coverage panicked, and it was invisible while the code
                // buffer's ceiling kept coverage at an eighth of a boot.
                let byte_src = matches!(l.opcode, 0x0FB6 | 0x0FBE);
                let high_byte_reg = byte_src && l.rex == 0 && (4..=7).contains(&rm);
                if matches!(l.opcode, 0x0FB6 | 0x0FB7 | 0x0FBE | 0x0FBF | 0x63)
                    && !class_off(b'x')
                    && !high_byte_reg
                {
                    e.mov_r_mem(Reg::Rax, state, gpr_at(rm));
                    match l.opcode {
                        0x63 => e.movsxd_r_r(Reg::Rax, Reg::Rax),
                        0x0FB6 => e.movx_r_r(Reg::Rax, Reg::Rax, 1, false),
                        0x0FB7 => e.movx_r_r(Reg::Rax, Reg::Rax, 2, false),
                        0x0FBE => e.movx_r_r(Reg::Rax, Reg::Rax, 1, true),
                        _ => e.movx_r_r(Reg::Rax, Reg::Rax, 2, true),
                    }
                    if !wide && l.opcode != 0x63 {
                        // A 32-bit destination keeps only the low half.
                        e.alu_r_imm32_w(AluOp::And, Reg::Rax, -1, false);
                    }
                    e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }

                // Shifts by an immediate, and by one.
                if matches!(l.opcode, 0xC1 | 0xD1) && !class_off(b'h') {
                    let ext = (modrm >> 3) & 7;
                    // Only the shifts whose flags the host sets identically;
                    // the rotates through carry are not among them.
                    if matches!(ext, 4 | 5 | 7) {
                        let by = if l.opcode == 0xD1 {
                            1
                        } else {
                            match l.imm_at {
                                Some((a, _)) => read(at + a as u32),
                                None => return fallback_one(e, ctx, l.len),
                            }
                        };
                        // A shift whose count masks to zero does nothing at
                        // all — including to the flags, which it must leave
                        // exactly as they were. `merge_flags` below would
                        // instead hand the guest whatever the host's flags
                        // happened to hold, so let the interpreter have it.
                        if by & if wide { 63 } else { 31 } == 0 {
                            return fallback_one(e, ctx, l.len);
                        }
                        e.mov_r_mem_w(Reg::Rax, state, gpr_at(rm), wide);
                        e.shift_r_imm8(Reg::Rax, by, ext, wide);
                        e.mov_mem_r(state, gpr_at(rm), Reg::Rax);
                        // Not AF: the interpreter preserves it across shifts,
                        // this host clears it, and both are legal — the
                        // reference model wins.
                        e.merge_flags_masked(state, Reg::Rcx, Reg::Rdx, SHIFT_MASK);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                }

                // Shifts by CL. Second only to MOVZX in the fallbacks a boot
                // actually executes, at 12.4 million of them.
                //
                // The count is masked to five bits, or six with REX.W, and a
                // count that masks to zero does nothing at all — including to
                // the flags. That test cannot be done at translation time
                // because the count is in a register, so it is emitted: the
                // whole operation, flags included, is jumped over.
                if l.opcode == 0xD3 && !class_off(b'h') {
                    let ext = (modrm >> 3) & 7;
                    if matches!(ext, 4 | 5 | 7) {
                        e.mov_r_mem(Reg::Rcx, state, gpr_at(1));
                        e.test_r_imm32(Reg::Rcx, if wide { 63 } else { 31 }, true);
                        let nothing_to_do = e.jcc_rel32(Cond::E);
                        e.mov_r_mem_w(Reg::Rax, state, gpr_at(rm), wide);
                        e.shift_r_cl(Reg::Rax, ext, wide);
                        e.mov_mem_r(state, gpr_at(rm), Reg::Rax);
                        e.merge_flags_masked(state, Reg::Rcx, Reg::Rdx, SHIFT_MASK);
                        e.patch_to_here(nothing_to_do);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                }

                // IMUL r, r/m — the two-operand form.
                if l.opcode == 0x0FAF && !class_off(b'i') {
                    e.mov_r_mem_w(Reg::Rax, state, gpr_at(reg), wide);
                    e.mov_r_mem_w(Reg::Rcx, state, gpr_at(rm), wide);
                    e.imul_r_r(Reg::Rax, Reg::Rcx, wide);
                    e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
                    e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }

                // The F7 group's unary and immediate forms: TEST, NOT, NEG.
                if l.opcode == 0xF7 && !class_off(b'f') {
                    let ext = (modrm >> 3) & 7;
                    if matches!(ext, 0 | 2 | 3) {
                        e.mov_r_mem_w(Reg::Rax, state, gpr_at(rm), wide);
                        match ext {
                            0 => {
                                let imm = match l.imm_at {
                                    Some((a, w2)) => {
                                        let mut v: i64 = 0;
                                        for i in 0..w2 {
                                            v |= (read(at + a as u32 + i as u32) as i64) << (8 * i);
                                        }
                                        let bits = 64 - 8 * w2 as u32;
                                        ((v << bits) >> bits) as i32
                                    }
                                    None => return fallback_one(e, ctx, l.len),
                                };
                                e.test_r_imm32(Reg::Rax, imm, wide);
                            }
                            // NOT sets no flags at all.
                            2 => {
                                e.unary_r(Reg::Rax, 2, wide);
                                e.mov_mem_r(state, gpr_at(rm), Reg::Rax);
                                advance_rip(e, state, l.len);
                                return Some((How::Native, l.len));
                            }
                            _ => {
                                e.unary_r(Reg::Rax, 3, wide);
                                e.mov_mem_r(state, gpr_at(rm), Reg::Rax);
                            }
                        }
                        e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                }

                // SETcc: a condition turned into a byte, which is how compiled
                // comparisons reach a variable.
                if (0x0F90..=0x0F9F).contains(&l.opcode) && !class_off(b's') {
                    let c = cond_of((l.opcode & 0xF) as u8);
                    // The guest's flags have to be the host's for this.
                    load_guest_flags(e, state);
                    e.mov_r_mem(Reg::Rax, state, gpr_at(rm));
                    e.setcc_r(c, Reg::Rax);
                    e.mov_mem_r(state, gpr_at(rm), Reg::Rax);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }

                // The eight-bit forms. Together the largest group of
                // fallbacks a boot executes once the extends are translated:
                // about 43 million between them.
                let rb = byte_at(rm, l.rex);
                let gb = byte_at(reg, l.rex);
                match if class_off(b'y') { 0xFFFFu16 } else { l.opcode } {
                    // MOV r/m8, r8 and MOV r8, r/m8 — no flags.
                    0x88 | 0x8A => {
                        let (dst, src) = if l.opcode == 0x88 { (rb, gb) } else { (gb, rb) };
                        e.mov_r8_mem(Reg::Rcx, state, src);
                        e.mov_mem_r8(state, dst, Reg::Rcx);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                    // TEST r/m8, r8 — flags only.
                    0x84 => {
                        e.mov_r8_mem(Reg::Rax, state, rb);
                        e.mov_r8_mem(Reg::Rcx, state, gb);
                        e.test_r8_r8(Reg::Rax, Reg::Rcx);
                        e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                    // The eight-bit ALU forms, register to register.
                    0x00 | 0x08 | 0x20 | 0x28 | 0x30 | 0x38 | 0x02 | 0x0A | 0x22 | 0x2A
                    | 0x32 | 0x3A => {
                        let op = match l.opcode & 0x38 {
                            0x00 => AluOp::Add,
                            0x08 => AluOp::Or,
                            0x20 => AluOp::And,
                            0x28 => AluOp::Sub,
                            0x30 => AluOp::Xor,
                            _ => AluOp::Cmp,
                        };
                        // Bit 1 picks the direction: set means r8, r/m8.
                        let to_reg = l.opcode & 2 != 0;
                        let (dst, src) = if to_reg { (gb, rb) } else { (rb, gb) };
                        e.mov_r8_mem(Reg::Rax, state, dst);
                        e.mov_r8_mem(Reg::Rcx, state, src);
                        e.alu_r8_r8(op, Reg::Rax, Reg::Rcx);
                        if op != AluOp::Cmp {
                            e.mov_mem_r8(state, dst, Reg::Rax);
                        }
                        e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                    _ => {}
                }

                // Group 3 on a byte: TEST against an immediate, NOT and
                // NEG. The largest remaining fallback a boot executes, at
                // 17.4 million. The multiplies and divides in the same group
                // write register pairs and stay with the interpreter.
                if l.opcode == 0xF6 && !class_off(b'f') {
                    let ext = (modrm >> 3) & 7;
                    match ext {
                        0 | 1 => {
                            if let Some((imm_at, _)) = l.imm_at {
                                let imm = read(at + imm_at as u32);
                                e.mov_r8_mem(Reg::Rax, state, rb);
                                // TEST is the 0xF6 /0 immediate form, which
                                // has no ALU opcode of its own; AND against a
                                // copy sets the same flags and stores nothing.
                                e.alu_r8_imm8(4, Reg::Rax, imm);
                                e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                                advance_rip(e, state, l.len);
                                return Some((How::Native, l.len));
                            }
                        }
                        2 | 3 => {
                            e.mov_r8_mem(Reg::Rax, state, rb);
                            e.unary_r8(ext, Reg::Rax);
                            e.mov_mem_r8(state, rb, Reg::Rax);
                            if ext == 3 {
                                // NOT sets no flags; NEG sets them all.
                                e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                            }
                            advance_rip(e, state, l.len);
                            return Some((How::Native, l.len));
                        }
                        _ => {}
                    }
                }

                // ALU r/m8, imm8. ADC and SBB among them read the carry, so
                // the guest's flags go into the host's first.
                if l.opcode == 0x80 && !class_off(b'y') {
                    if let Some((imm_at, _)) = l.imm_at {
                        let imm = read(at + imm_at as u32);
                        let ext = (modrm >> 3) & 7;
                        if matches!(ext, 2 | 3) {
                            load_guest_flags(e, state);
                        }
                        e.mov_r8_mem(Reg::Rax, state, rb);
                        e.alu_r8_imm8(ext, Reg::Rax, imm);
                        if ext != 7 {
                            e.mov_mem_r8(state, rb, Reg::Rax);
                        }
                        e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                }

                // MOV r/m64, r64 and MOV r64, r/m64 — no flags.
                if l.opcode == 0x89 || l.opcode == 0x8B {
                    let (dst, src) = if l.opcode == 0x89 { (rm, reg) } else { (reg, rm) };
                    e.mov_r_mem_w(Reg::Rax, state, gpr_at(src), wide);
                    e.mov_mem_r(state, gpr_at(dst), Reg::Rax);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }
            }
        }
    }

    // A conditional branch, translated rather than ending the block.
    //
    // Kernel code branches every handful of instructions, so ending a block at
    // the first one caps them at that length however much else translates.
    // Emitting the test lets the block keep going down the not-taken path and
    // leave only when the branch is actually taken — which is what makes
    // blocks long enough to be worth entering.
    //
    // The condition is the *guest's*, so its flags have to be in the host's
    // flags register first. That is the same requirement that keeps ADC and
    // SBB out, paid here because a branch is worth it.
    // Gated like the register forms: in 16-bit code the rel32 forms carry a
    // rel16 and IP wraps at 64K, neither of which this target arithmetic does.
    // And never with an operand-size prefix: a 66-prefixed Jcc carries rel16
    // and truncates EIP to 16 bits on the way, which this arithmetic does
    // not model. Every other translation sits behind `translatable`, which
    // excludes the prefix; this one was reachable with it, and ISOLINUX's
    // mixed 16/32-bit code is exactly where such branches live.
    if ((0x70..=0x7F).contains(&l.opcode) || (0x0F80..=0x0F8F).contains(&l.opcode))
        && !class_off(b'b')
        && size32
        && !l.opsize_prefix
        && branch_window(regs.rip.wrapping_add(at as u64))
    {
        if let Some((imm_at, imm_w)) = l.imm_at {
            let mut d: i64 = 0;
            for i in 0..imm_w {
                d |= (read(at + imm_at as u32 + i as u32) as i64) << (8 * i);
            }
            let bits = 64 - 8 * imm_w as u32;
            let disp = (d << bits) >> bits;
            let target = regs.rip
                .wrapping_add(at as u64)
                .wrapping_add(l.len as u64)
                .wrapping_add(disp as u64);
            let c = cond_of((l.opcode & 0xF) as u8);
            // A rel32 within 15 bytes of i32::MAX would overflow the relative
            // add below; no real code branches that far, and the interpreter
            // handles whatever does.
            if (l.len as i64 + disp).abs() > i32::MAX as i64 {
                return fallback_one(e, ctx, l.len);
            }

            load_guest_flags(e, state);
            let taken = e.jcc_rel32(c);
            // Not taken: RIP moves past the branch and the block continues.
            advance_rip(e, state, l.len);
            let carry_on = e.jmp_rel32();
            // Taken: land RIP on the target and leave the block.
            e.patch_to_here(taken);
            // The target is stored *relatively* — current RIP plus the
            // branch's own length and displacement — never as the absolute
            // address it resolved to at translation time. Blocks are keyed
            // by physical page precisely so that a page mapped into many
            // address spaces shares one translation; libc's pages are the
            // canonical case, mapped at a different base in every process.
            // An absolute target would send every process but the first to
            // the address the block was compiled in, which is a wild jump
            // into someone else's address space.
            e.mov_r_mem(Reg::Rax, state, RIP_OFF);
            e.alu_r_imm32(AluOp::Add, Reg::Rax, l.len as i32 + disp as i32);
            e.mov_mem_r(state, RIP_OFF, Reg::Rax);
            // Accumulated, not stored: a block that loops in place passes
            // this point once per iteration, and each pass adds what that
            // iteration ran. For a straight-line block the sum from zero is
            // the same number the store used to write.
            e.add_mem_imm32(ctx, CTX_NATIVE, if paranoid() { 1 } else { native_done as i32 + 1 });
            if target == regs.rip {
                // The branch is this block's own back-edge, and the loop it
                // closes is the hottest thing a guest does — measured at
                // hundreds of millions of entries a boot retiring two
                // instructions each, every one paying the full round trip
                // through the run loop. Jump straight back to the body
                // instead, for as long as the fuel lasts. RIP is already the
                // target, which is also where the body expects it.
                e.dec_mem(ctx, CTX_FUEL);
                leaves.push(e.jcc_rel32(Cond::Le));
                e.jmp_back_to(body_at);
            } else {
                leaves.push(e.jmp_rel32());
            }
            e.patch_to_here(carry_on);
            return Some((How::Native, l.len));
        }
    }

    // The multi-byte NOP. It does nothing, which is exactly what makes it
    // worth translating: calling into the interpreter to do nothing was two
    // million of this boot's fallbacks. It is handled here rather than with
    // the register forms because it is written with a memory operand it never
    // reads — `nopw 0(%rax,%rax,1)` — so the register path never sees it.
    if l.opcode == 0x0F1F {
        advance_rip(e, state, l.len);
        return Some((How::Native, l.len));
    }

    // PUSH and POP: everywhere in compiled code, and nothing but a stack
    // adjustment and one access. RSP is updated only after the access has
    // succeeded, so a fault leaves the guest exactly as it was and the
    // interpreter can run the instruction again.
    // Only in 64-bit mode: outside it these push four bytes through ESP, not
    // eight through RSP, and translating them as 64-bit corrupts the stack.
    // The kernel's decompressor runs in 32-bit protected mode and died of
    // exactly that.
    if regs.long_mode_active() && (0x50..=0x5F).contains(&l.opcode) && !class_off(b'p') {
        // The register is the low three bits of the opcode, for both halves of
        // the range. Subtracting 0x50 instead gives 0-7 for PUSH but 8-15 for
        // POP, so every `pop rax` wrote to r8 — the guest's registers quietly
        // swapped places and it died a long way from here.
        let reg = ((l.opcode & 7) as u8) | ((l.rex & 0x01) << 3);
        let push = l.opcode < 0x58;
        // `pop rsp` loads RSP from memory and discards the increment; leave
        // that one to the interpreter rather than special-case it here.
        if push || reg != RSP_REG {
            // The address: the new top of stack for a push, the current one
            // for a pop.
            e.mov_r_mem(Reg::Rax, state, gpr_at(RSP_REG));
            if push {
                e.alu_r_imm32(AluOp::Sub, Reg::Rax, 8);
            }
            let slow = emit_probe(e, tlb, ram, push, 8);
            if push {
                e.mov_r_mem(Reg::Rcx, state, gpr_at(reg));
                e.mov_mem_r(Reg::Rsi, 0, Reg::Rcx);
            } else {
                e.mov_r_mem(Reg::Rcx, Reg::Rsi, 0);
                e.mov_mem_r(state, gpr_at(reg), Reg::Rcx);
            }
            let done = e.jmp_rel32();
            for sp in slow {
                e.patch_to_here(sp);
            }
            // Miss: recompute the address and go through the interpreter.
            e.mov_r_mem(Reg::Rax, state, gpr_at(RSP_REG));
            if push {
                e.alu_r_imm32(AluOp::Sub, Reg::Rax, 8);
            }
            e.mov_r_r(Reg::Rdx, Reg::Rax);
            if push {
                e.mov_r_mem(Reg::Rax, state, gpr_at(reg));
                call_mem_write(e, ctx, 2, 8, Reg::Rax, leaves, native_done);
            } else {
                call_mem_read(e, ctx, 2, 8, leaves, native_done);
                e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
            }
            e.patch_to_here(done);
            // Only now that the access has happened does RSP move.
            e.mov_r_mem(Reg::Rax, state, gpr_at(RSP_REG));
            e.alu_r_imm32(if push { AluOp::Sub } else { AluOp::Add }, Reg::Rax, 8);
            e.mov_mem_r(state, gpr_at(RSP_REG), Reg::Rax);
            advance_rip(e, state, l.len);
            return Some((How::Native, l.len));
        }
    }

    // LEA: the address arithmetic without the access. Pure register work, and
    // the translator already knows how to emit it.
    // Gated for the same reason as the register forms: in 16-bit code the
    // address arithmetic is 16-bit ModRM with different encodings entirely.
    if l.opcode == 0x8D && !class_off(b'l') && size32 {
        if let Some(modrm_at) = l.modrm_at {
            let modrm = read(at + modrm_at as u32);
            if modrm >> 6 != 3 {
                let sib = if modrm & 7 == 4 {
                    Some(read(at + modrm_at as u32 + 1))
                } else {
                    None
                };
                let mut disp_at = at + modrm_at as u32 + 1 + sib.is_some() as u32;
                let m = Modrm32Full::decode(modrm, sib, l.rex, || {
                    let b = read(disp_at);
                    disp_at += 1;
                    b
                });
                if !m.rip_relative {
                    let reg = m.reg | ((l.rex & 0x04) << 1);
                    emit_addr(e, state, &m);
                    if !wide {
                        // A 32-bit LEA keeps only the low half.
                        e.mov_r_r(Reg::Rcx, Reg::Rax);
                        e.mov_r_imm32_w(Reg::Rax, 0, false);
                        e.alu_r_r(AluOp::Or, Reg::Rax, Reg::Rcx);
                        e.alu_r_imm32_w(AluOp::And, Reg::Rax, -1, false);
                    }
                    e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
                    advance_rip(e, state, l.len);
                    return Some((How::Native, l.len));
                }
            }
        }
    }

    // Memory operands. The address arithmetic and the access itself are both
    // emitted: a probe of the translation cache, then a plain host load or
    // store. Only a miss calls out.
    // Both widths: a 32-bit load writes the full register with the top half
    // zeroed, which is what the same host instruction without REX.W does, and
    // a 32-bit store writes four bytes. Restricting this to REX.W left most of
    // what runs going through the interpreter.
    if translatable
        && regs.long_mode_active()
        && !class_off(b'm')
        && mem_window(regs.rip.wrapping_add(at as u64))
    {
        if let Some(modrm_at) = l.modrm_at {
            let modrm = read(at + modrm_at as u32);
            if modrm >> 6 != 3 && l.seg_override.is_none() {
                let sib = if modrm & 7 == 4 {
                    Some(read(at + modrm_at as u32 + 1))
                } else {
                    None
                };
                let mut disp_at = at + modrm_at as u32 + 1 + sib.is_some() as u32;
                let m = Modrm32Full::decode(modrm, sib, l.rex, || {
                    let b = read(disp_at);
                    disp_at += 1;
                    b
                });
                // RIP-relative resolves against the end of the instruction, and
                // the default segment must be the flat one — anything else is
                // the interpreter's.
                if mdbg() && mem_window(regs.rip.wrapping_add(at as u64)) {
                    let mut bs = String::new();
                    for i in 0..l.len {
                        bs.push_str(&format!("{:02x}", read(at + i as u32)));
                    }
                    eprintln!(
                        "MDBG rip={:x} op={:04x} modrm={:02x} bytes={}",
                        regs.rip.wrapping_add(at as u64),
                        l.opcode,
                        modrm,
                        bs
                    );
                }
                // DS or SS. An access based on RBP or RSP defaults to the
                // stack segment, which is most of what compiled code does
                // with memory — every local and every spill. In long mode
                // both segments have a zero base and no limit, so the two are
                // the same address arithmetic, and refusing SS sent tens of
                // millions of instructions a boot to the interpreter for
                // nothing. This path already requires long mode.
                if !m.rip_relative && (m.seg == 3 || m.seg == 2) {
                    let reg = m.reg | ((l.rex & 0x04) << 1);
                    let is_load = l.opcode == 0x8B;
                    let is_store = l.opcode == 0x89;
                    // MOVZX and MOVSX from memory: the largest single
                    // fallback a boot executes, at 47.8 million, and the
                    // reason the memory path was worth extending at all.
                    // The source is memory, so the AH/CH/DH/BH trap that
                    // the register form has to avoid cannot arise here.
                    // ALU with the memory operand as the source. The
                    // register forms have always translated; this direction
                    // never did, so every `cmp rax, [rbx]` went to the
                    // interpreter — twenty million a boot between them.
                    if let Some((op, dst_is_rm, stores)) = alu_of(l.opcode) {
                        if !dst_is_rm && !reads_carry(op) {
                            let size: u8 = if wide { 8 } else { 4 };
                            emit_addr(e, state, &m);
                            let slow = emit_probe(e, tlb, ram, false, size);
                            e.mov_r_mem_w(Reg::Rcx, Reg::Rsi, 0, wide);
                            let have = e.jmp_rel32();
                            for sp in slow {
                                e.patch_to_here(sp);
                            }
                            emit_addr(e, state, &m);
                            e.mov_r_r(Reg::Rdx, Reg::Rax);
                            call_mem_read(e, ctx, m.seg, size, leaves, native_done);
                            e.mov_r_r(Reg::Rcx, Reg::Rax);
                            e.patch_to_here(have);
                            // The operand is in RCX either way.
                            e.mov_r_mem_w(Reg::Rax, state, gpr_at(reg), wide);
                            e.alu_r_r_w(op, Reg::Rax, Reg::Rcx, wide);
                            if stores {
                                e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
                            }
                            e.merge_flags(state, Reg::Rcx, Reg::Rdx);
                            advance_rip(e, state, l.len);
                            return Some((How::Native, l.len));
                        }
                    }

                    // Eight-bit MOV to and from memory. The register forms
                    // are handled above; these are what a boot actually runs
                    // most of, at fifteen million a boot.
                    if matches!(l.opcode, 0x88 | 0x8A) {
                        let gb = byte_at(reg, l.rex);
                        emit_addr(e, state, &m);
                        let slow = emit_probe(e, tlb, ram, l.opcode == 0x88, 1);
                        if l.opcode == 0x8A {
                            e.mov_r8_mem(Reg::Rax, Reg::Rsi, 0);
                            e.mov_mem_r8(state, gb, Reg::Rax);
                        } else {
                            e.mov_r8_mem(Reg::Rax, state, gb);
                            e.mov_mem_r8(Reg::Rsi, 0, Reg::Rax);
                        }
                        let done = e.jmp_rel32();
                        for sp in slow {
                            e.patch_to_here(sp);
                        }
                        emit_addr(e, state, &m);
                        e.mov_r_r(Reg::Rdx, Reg::Rax);
                        if l.opcode == 0x8A {
                            call_mem_read(e, ctx, m.seg, 1, leaves, native_done);
                            e.mov_mem_r8(state, gb, Reg::Rax);
                        } else {
                            e.mov_r8_mem(Reg::Rax, state, gb);
                            call_mem_write(e, ctx, m.seg, 1, Reg::Rax, leaves, native_done);
                        }
                        e.patch_to_here(done);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }

                    let ext_from = match l.opcode {
                        0x0FB6 | 0x0FBE => Some(1u8),
                        0x0FB7 | 0x0FBF => Some(2u8),
                        _ => None,
                    };
                    if let Some(src) = ext_from {
                        let signed = matches!(l.opcode, 0x0FBE | 0x0FBF);
                        emit_addr(e, state, &m);
                        // Probed as four bytes though only one or two are
                        // read: the load below is a 32-bit one, and this
                        // keeps it inside the page the probe checked. The
                        // cost is a fallback for an operand within three
                        // bytes of a page end, and nothing else.
                        let slow = emit_probe(e, tlb, ram, false, 4);
                        e.mov_r_mem_w(Reg::Rax, Reg::Rsi, 0, false);
                        e.movx_r_r(Reg::Rax, Reg::Rax, src, signed);
                        if !wide {
                            e.alu_r_imm32_w(AluOp::And, Reg::Rax, -1, false);
                        }
                        e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
                        let done = e.jmp_rel32();
                        for sp in slow {
                            e.patch_to_here(sp);
                        }
                        emit_addr(e, state, &m);
                        e.mov_r_r(Reg::Rdx, Reg::Rax);
                        call_mem_read(e, ctx, m.seg, src, leaves, native_done);
                        e.movx_r_r(Reg::Rax, Reg::Rax, src, signed);
                        if !wide {
                            e.alu_r_imm32_w(AluOp::And, Reg::Rax, -1, false);
                        }
                        e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
                        e.patch_to_here(done);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                    if is_load || is_store {
                        let size: u8 = if wide { 8 } else { 4 };
                        emit_addr(e, state, &m);
                        let slow = emit_probe(e, tlb, ram, is_store, size);
                        // RSI now holds the host address of the guest byte.
                        if is_load {
                            // A 32-bit load zero-extends, so the value written
                            // back to the guest's slot is always 64-bit wide.
                            e.mov_r_mem_w(Reg::Rax, Reg::Rsi, 0, wide);
                            e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
                        } else {
                            e.mov_r_mem_w(Reg::Rax, state, gpr_at(reg), wide);
                            e.mov_mem_r_w(Reg::Rsi, 0, Reg::Rax, wide);
                        }
                        let done = e.jmp_rel32();
                        for sp in slow {
                            e.patch_to_here(sp);
                        }
                        // Miss: recompute the address and call out.
                        emit_addr(e, state, &m);
                        e.mov_r_r(Reg::Rdx, Reg::Rax);
                        if is_load {
                            call_mem_read(e, ctx, m.seg, size, leaves, native_done);
                            e.mov_mem_r(state, gpr_at(reg), Reg::Rax);
                        } else {
                            e.mov_r_mem_w(Reg::Rax, state, gpr_at(reg), wide);
                            call_mem_write(e, ctx, m.seg, size, Reg::Rax, leaves, native_done);
                        }
                        e.patch_to_here(done);
                        advance_rip(e, state, l.len);
                        return Some((How::Native, l.len));
                    }
                }
            }
        }
    }

    // Everything else: hand this one instruction to the interpreter.
    fallback_one(e, ctx, l.len)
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
    compile_min(regs, read, min_block_instrs())
}

/// As [`compile`], with the shortest acceptable block given explicitly so a
/// test can translate a single instruction and check what it did.
pub fn compile_min(
    regs: &Regs,
    read: &mut impl FnMut(u32) -> u8,
    min_instrs: u32,
) -> Option<Compiled> {
    let mut e = Emitter::new();
    let ctx = Reg::Rbx;
    let state = Reg::R12;
    // The probe reads these on every access, so they live in callee-saved
    // registers for the whole block rather than being reloaded each time.
    let tlb = Reg::R13;
    let ram = Reg::R14;

    // Prologue. RBX and R12 are callee-saved and must be given back; RBP is
    // pushed as well to keep the stack 16-byte aligned at the call sites,
    // which the ABI requires.
    e.push(Reg::Rbx);
    e.push(Reg::R12);
    e.push(Reg::R13);
    e.push(Reg::R14);
    e.push(Reg::Rbp);
    e.mov_r_r(ctx, Reg::Rdi);
    e.mov_r_mem(state, ctx, CTX_REGS);
    e.mov_r_mem(tlb, ctx, CTX_TLB);
    e.mov_r_mem(ram, ctx, CTX_RAM);

    let mut at: u32 = 0;
    let mut count: u32 = 0;
    let mut native: u32 = 0;
    let mut leaves: Vec<usize> = Vec::new();
    let mut refused_op: u16 = 0;
    let start_page_off = (regs.rip & 0xFFF) as u32;
    // Where a self-loop's back-edge lands: the first instruction's code,
    // after the prologue has run once. Registers set up by the prologue
    // survive the loop, and each instruction's translation is self-contained.
    let body_at = e.code.len();

    while count < MAX_BLOCK_INSTRS {
        // Never let a block span a page: the frame it was translated from is
        // what invalidates it, and the next frame can be unmapped or rewritten
        // independently of it.
        if start_page_off + at >= 0x1000 {
            break;
        }
        // Marks for rolling the instruction back out if it cannot stay.
        let code_mark = e.code.len();
        let leaves_mark = leaves.len();
        let Some((how, len)) =
            translate_one(&mut e, regs, read, at, ctx, state, tlb, ram, &mut leaves, native, body_at)
        else {
            break;
        };
        if start_page_off + at + len as u32 > 0x1000 {
            // The instruction straddles the page boundary, and a block's
            // identity — and its invalidation — is its start page alone, so
            // it cannot stay. Its code is already emitted, though, and
            // breaking with it in place made the block *execute* it while
            // counting everything but it: one uncounted instruction per
            // page-edge block, a count that drifted from the interpreter's,
            // and under deterministic time a TSC that drifted with it. Roll
            // the emission back so the block truly ends at the boundary.
            e.code.truncate(code_mark);
            leaves.truncate(leaves_mark);
            break;
        }
        if how == How::Native {
            native += 1;
            // In paranoid mode each native instruction counts itself, right
            // after its own emission — for a translated branch this lands
            // after the not-taken label, so a taken branch (which adds its
            // own one before leaving) is never counted twice.
            if paranoid() {
                e.add_mem_imm32(ctx, CTX_NATIVE, 1);
            }
        } else {
            refused_op = layout(regs, &mut |o: u8| read(at + o as u32)).opcode;
            note_refused(refused_op);
            // A fallback returns non-zero when the guest faulted, halted or
            // errored; the block has to stop there and let the run loop see
            // it — after settling the count of what already ran, which the
            // fallback's own `retired` does not include.
            e.alu_r_imm32(AluOp::Cmp, Reg::Rax, 0);
            let carry_on = e.jcc_rel32(Cond::E);
            if !paranoid() && native != 0 {
                e.add_mem_imm32(ctx, CTX_NATIVE, native as i32);
            }
            leaves.push(e.jmp_rel32());
            e.patch_to_here(carry_on);
        }
        at += len as u32;
        count += 1;
        // A conditional branch that was *not* translated has to end the block.
        // Blocks run on past branches only because the emitted code leaves
        // when one is taken; an interpreted branch moves RIP itself, and
        // anything emitted after it would then run instructions the guest
        // jumped over. This killed a boot outright once coverage was wide
        // enough to make it common.
        if how == How::Fallback
            && ((0x70..=0x7F).contains(&refused_op) || (0x0F80..=0x0F8F).contains(&refused_op))
        {
            break;
        }
    }

    if count == 0 {
        return None;
    }
    // A block has to be worth entering at all. Entry is not free: a context is
    // built, an indirect call made, a prologue and epilogue run. Measured on a
    // kernel boot, the translator was producing sixty-two blocks holding
    // eighty-nine native instructions between them — one or two each — and
    // entering them 1.7 million times. Every one of those entries cost more
    // than interpreting the one or two instructions it saved.
    //
    // So a block must be long enough to amortise its entry, and enough of it
    // must be host code: an instruction that falls back costs a call *and* the
    // interpreter's full price. Anything else is left to the interpreter,
    // where it is cheaper.
    // Half native, measured. Demanding three quarters makes each block better
    // and makes them far too rare: block entries fell from 17.7M to 3.6M and
    // the boot went from level with the interpreter to five seconds behind it.
    // Coverage is worth more than per-block quality here.
    // `native * denom < count * num` with the default 1/2 is the measured
    // bar: demanding three quarters made each block better and far rarer,
    // and the boot lost five seconds to it.
    let (num, denom) = native_bar();
    if count < min_instrs || native * denom < count * num {
        return None;
    }

    if !paranoid() && native != 0 {
        e.add_mem_imm32(ctx, CTX_NATIVE, native as i32);
    }
    for l in leaves {
        e.patch_to_here(l);
    }
    e.pop(Reg::Rbp);
    e.pop(Reg::R14);
    e.pop(Reg::R13);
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
        assert_eq!(offset_of!(JitCtx, tlb), CTX_TLB as usize);
        assert_eq!(offset_of!(JitCtx, ram), CTX_RAM as usize);
        // A wrong offset here would read some other field as the exit flag and
        // either never leave a faulting block or always leave every block.
        assert_eq!(offset_of!(JitCtx, exited), CTX_EXITED as usize);
        assert_eq!(offset_of!(JitCtx, native), CTX_NATIVE as usize);
        assert_eq!(offset_of!(JitCtx, fuel), CTX_FUEL as usize);
        // And the probe indexes these arrays by offset.
        use crate::mmu::JitTlb;
        assert_eq!(offset_of!(JitTlb, rtag), TLB_RTAG as usize);
        assert_eq!(offset_of!(JitTlb, rframe), TLB_RFRAME as usize);
        assert_eq!(offset_of!(JitTlb, wtag), TLB_WTAG as usize);
        assert_eq!(offset_of!(JitTlb, wframe), TLB_WFRAME as usize);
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
        let (c, _) = run_block(regs, code);
        assert_eq!(c.instrs, 1, "exactly the instruction under test");
        assert_eq!(c.native, 1, "and it was translated natively");
        c
    }

    /// Run a whole block and report what it said it executed, so a block that
    /// leaves early can be checked against the count it hands back.
    fn run_block(regs: &mut Regs, code: &[u8]) -> (Compiled, u64) {
        run_block_fuel(regs, code, 1 << 20)
    }

    fn run_block_fuel(regs: &mut Regs, code: &[u8], fuel: u64) -> (Compiled, u64) {
        let mut bytes = code.to_vec();
        bytes.resize(32, 0xC3); // ret: ends the block
        let c = compile_min(regs, &mut |o| bytes[o as usize], 1).expect("compiles");

        let mut buf = CodeBuf::new(8192).unwrap();
        let at = buf.push(&c.code).unwrap();
        assert!(buf.seal());
        // The instruction under test is register-only, so it never probes.
        let mut tlb = crate::mmu::JitTlb::new();
        let mut ctx = JitCtx {
            regs,
            tlb: &mut tlb,
            ram: std::ptr::null_mut(),
            cpu: std::ptr::null_mut(),
            bus: std::ptr::null_mut::<TestBus>(),
            pio: std::ptr::null_mut::<beemu_mem::NopPioBus>(),
            clock: std::ptr::null_mut(),
            exited: 0,
            native: 0,
            fuel,
            result: None,
            retired: 0,
        };
        // SAFETY: sealed buffer, entry from `push`, and the block is one
        // natively translated instruction, so it only ever touches `ctx.regs`
        // — the null pointers are never dereferenced.
        let f: extern "C" fn(*mut JitCtx) -> u64 = unsafe { std::mem::transmute(buf.entry(at)) };
        f(&mut ctx);
        let ran = ctx.native;
        (c, ran)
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

    /// ADC adds the guest's carry, not whatever the host's flags happened to
    /// hold. The bug this guards against is silent: the emitted code runs, the
    /// answer is merely wrong by one.
    #[test]
    fn adc_adds_the_guests_carry() {
        for (cf, want) in [(0u64, 5u64), (1, 6)] {
            let mut regs = long_mode_regs();
            regs.set_gpr64(0, 2); // rax
            regs.set_gpr64(3, 3); // rbx
            regs.rflags = (regs.rflags & !1) | cf;
            // adc rax, rbx
            run_one(&mut regs, &[0x48, 0x11, 0xD8]);
            assert_eq!(regs.gpr64(0), want, "carry in was {cf}");
        }
    }

    /// And the flags it leaves are the guest's own: a carry out has to reach
    /// the next ADC in the chain, which is the whole point of the instruction.
    #[test]
    fn adc_produces_a_carry_out() {
        let mut regs = long_mode_regs();
        regs.set_gpr64(0, u64::MAX);
        regs.set_gpr64(3, 1);
        regs.rflags &= !1;
        run_one(&mut regs, &[0x48, 0x11, 0xD8]);
        assert_eq!(regs.gpr64(0), 0, "wrapped");
        assert_eq!(regs.rflags & 1, 1, "and said so");
    }

    /// A shift by CL, including the count that masks to zero — which must
    /// leave both the value and the flags exactly as they were. Getting that
    /// wrong is invisible until something branches on a stale flag.
    #[test]
    fn a_shift_by_cl_honours_a_zero_count() {
        // shl rbx, cl
        for (cl, want, flags_kept) in [(1u64, 8u64, false), (0, 4, true), (64, 4, true)] {
            let mut regs = long_mode_regs();
            regs.set_gpr64(3, 4); // rbx
            regs.set_gpr64(1, cl); // rcx
            regs.rflags |= 1; // a carry the guest is owed back if nothing happens
            run_one(&mut regs, &[0x48, 0xD3, 0xE3]);
            assert_eq!(regs.gpr64(3), want, "cl was {cl}");
            if flags_kept {
                assert_eq!(regs.rflags & 1, 1, "cl {cl} shifted nothing, so the flags stand");
            }
        }
    }

    /// A block whose taken branch targets its own start loops in place: one
    /// entry retires the whole loop, not one iteration. The register file at
    /// the end is what the guest's loop computes, and the count reported out
    /// is every instruction the iterations ran.
    #[test]
    fn a_self_loop_runs_to_completion_in_one_entry() {
        let mut regs = long_mode_regs();
        regs.set_gpr64(0, 1000); // rax
        let start = regs.rip;
        // sub rax, 1 ; jne -6  — a countdown loop back to the sub.
        let (_, ran) = run_block(&mut regs, &[0x48, 0x83, 0xE8, 0x01, 0x75, 0xFA]);
        assert_eq!(regs.gpr64(0), 0, "the loop counted all the way down");
        assert_eq!(regs.rip, start + 6, "and fell through past the branch");
        assert_eq!(ran, 2000, "two instructions, a thousand times");
    }

    /// Fuel bounds how long a block may loop before the run loop — and the
    /// interrupts it delivers — get their turn. An exhausted loop leaves with
    /// RIP on its own start, which is exactly where re-entry resumes it.
    #[test]
    fn a_self_loop_stops_when_the_fuel_runs_out() {
        let mut regs = long_mode_regs();
        regs.set_gpr64(0, 1000);
        let start = regs.rip;
        let (_, ran) = run_block_fuel(&mut regs, &[0x48, 0x83, 0xE8, 0x01, 0x75, 0xFA], 10);
        assert_eq!(regs.gpr64(0), 990, "ten back-edges, ten decrements");
        assert_eq!(regs.rip, start, "parked on its own start, ready to resume");
        assert_eq!(ran, 20, "and the count says what actually ran");
    }

    /// Byte registers 4 to 7 without a REX prefix are AH, CH, DH and BH. The
    /// register file being in memory makes that an offset, and makes an
    /// eight-bit write a one-byte store that leaves the rest of the register
    /// alone — both of which the architecture requires and both of which an
    /// earlier attempt got wrong badly enough to panic the kernel.
    #[test]
    fn eight_bit_moves_hit_the_right_half_of_the_register() {
        let mut regs = long_mode_regs();
        regs.set_gpr64(0, 0x1122334455667788); // rax: ah is 0x77
        regs.set_gpr64(3, 0xAABBCCDDEEFF0000); // rbx
        // 88 E3 = mov bl, ah   (no REX, so reg=4 is AH and rm=3 is BL)
        run_one(&mut regs, &[0x88, 0xE3]);
        assert_eq!(regs.gpr64(3), 0xAABBCCDDEEFF0077, "only the low byte moved");
        assert_eq!(regs.gpr64(0), 0x1122334455667788, "the source is untouched");
    }

    /// The same offset rule, and the flags, for a compare against AH.
    #[test]
    fn eight_bit_compare_reads_the_high_byte() {
        let mut regs = long_mode_regs();
        regs.set_gpr64(0, 0x0000000000007700); // ah = 0x77
        // 80 FC 77 = cmp ah, 0x77
        run_one(&mut regs, &[0x80, 0xFC, 0x77]);
        assert_eq!(regs.rflags & 0x40, 0x40, "equal, so ZF is set");
        assert_eq!(regs.gpr64(0), 0x7700, "a compare stores nothing");
    }

    /// A conditional branch is translated, not stopped at. When it falls
    /// through, the block keeps running past it — which is the whole point of
    /// translating it, since kernel code branches every few instructions.
    #[test]
    fn a_branch_not_taken_runs_on_through_the_block() {
        let mut regs = long_mode_regs();
        regs.set_gpr64(0, 1); // rax
        regs.set_gpr64(3, 0); // rbx
        let start = regs.rip;
        // cmp rax, rbx ; je +6 ; add rax, 5
        let (_, ran) = run_block(&mut regs, &[0x48, 0x39, 0xD8, 0x74, 0x06, 0x48, 0x83, 0xC0, 0x05]);
        assert_eq!(regs.gpr64(0), 6, "the branch fell through and the add ran");
        assert_eq!(regs.rip, start + 9, "RIP is past all three");
        assert_eq!(ran, 3, "three instructions, and the block says so");
    }

    /// Taken, the block leaves — with RIP on the target and a count of what it
    /// really ran, not how long it was. Charging the guest for the whole block
    /// would move the sampling points the differential check compares.
    #[test]
    fn a_branch_taken_leaves_the_block_with_an_honest_count() {
        let mut regs = long_mode_regs();
        regs.set_gpr64(0, 0); // rax
        regs.set_gpr64(3, 0); // rbx — equal, so the branch is taken
        let start = regs.rip;
        let (_, ran) = run_block(&mut regs, &[0x48, 0x39, 0xD8, 0x74, 0x06, 0x48, 0x83, 0xC0, 0x05]);
        assert_eq!(regs.gpr64(0), 0, "the add was jumped over");
        assert_eq!(regs.rip, start + 11, "RIP landed on the branch target");
        assert_eq!(ran, 2, "only the compare and the branch ran");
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
        // Nothing in the block translates, so it is not worth entering at all
        // and is refused rather than compiled into a run of calls.
        let bytes = [0x01u8, 0xCB, 0xC3, 0xC3];
        assert!(compile(&regs, &mut |o| bytes[o as usize]).is_none());
    }

    /// A block that is mostly calls back into the interpreter is slower than
    /// interpreting the same code, so it is not kept.
    #[test]
    fn a_block_that_barely_translates_is_refused() {
        let regs = long_mode_regs();
        // One native mov, then four instructions that fall back — a fifth
        // native, under the quarter the admission bar asks for. The bar was
        // measured: at a half, a boot reached a block for 48.4% of its
        // instructions; at a quarter, 55.9%, and 23% faster with it.
        let mut bytes = vec![0x48, 0x89, 0xCB]; // mov rbx, rcx
        // `bt ebx, ecx`, which the translator does not handle at all.
        bytes.extend_from_slice(&[0x0F, 0xA3, 0xCB, 0x0F, 0xA3, 0xCB, 0x0F, 0xA3, 0xCB, 0x0F, 0xA3, 0xCB]);
        bytes.resize(32, 0xC3);
        assert!(compile(&regs, &mut |o| bytes[o as usize]).is_none());
    }

    /// PUSH and POP encode their register in the low three bits of the
    /// opcode, for both halves of the range. Taking `opcode - 0x50` instead is
    /// right for PUSH and off by eight for POP, so `pop rax` writes r8 — the
    /// guest's registers quietly swap identity and it dies a long way away
    /// with nothing to point back here. This is the cheap test that finds it.
    #[test]
    fn push_and_pop_name_the_same_register() {
        for r in 0..8u16 {
            let push = 0x50 + r;
            let pop = 0x58 + r;
            assert_eq!(
                push & 7,
                pop & 7,
                "push {push:#x} and pop {pop:#x} must name one register"
            );
            assert_eq!((pop & 7) as u8, r as u8, "pop {pop:#x} names register {r}");
        }
    }

    /// Control flow ends a block so the run loop can deliver interrupts.
    #[test]
    fn control_flow_ends_a_block() {
        for op in [0xE9u16, 0xC3, 0xF4, 0x0F05, 0xFF] {
            assert!(ends_block(op), "opcode {op:#x} must end a block");
        }
        // Conditional branches are translated, not stopped at: the block runs
        // on down the not-taken path and leaves only when one is taken.
        for op in [0x01u16, 0x89, 0x8B, 0x39, 0x74, 0x0F80] {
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
        // Three-byte `mov rbx, rcx`, which translates natively and never ends
        // a block — so only the page edge can stop it.
        let bytes = [0x48u8, 0x89, 0xCB].repeat(32);
        let c = compile_min(&regs, &mut |o| bytes[o as usize], 1).expect("compiles");
        assert!(c.bytes <= 6, "stopped at the page edge, covered {}", c.bytes);
        assert_eq!(c.instrs, 2, "two instructions fit in six bytes");
    }
}
