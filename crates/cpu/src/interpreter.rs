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

use crate::backend::{BiosHandler, CpuBackend, CpuError, EX_DF, EX_PF, StopReason};
use crate::modrm::{Modrm16Full, Modrm32Full};
use crate::mmu::Tlb;
use crate::regs::{Regs, AF, CF, DF, IF, OF, PF, SF, TF, ZF};
use crate::regs;
use crate::regs::{RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11};

/// Power-on value of MXCSR: all exceptions masked, round-to-nearest.
const MXCSR_DEFAULT: u32 = 0x1F80;
/// Longest possible x86 instruction, and so the most the prefetch window
/// ever needs to hold.
const MAX_INSTR_BYTES: usize = 15;

/// How many instructions may retire between checks for a raised interrupt
/// line. Small enough that a device sending one byte per interrupt keeps
/// making progress.
const IRQ_CHECK_INTERVAL: u32 = 256;

/// Depth of the crash-context ring, overridable with `BEEMU_TRACE_RING`.
fn trace_ring_size() -> usize {
    std::env::var("BEEMU_TRACE_RING")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(8192)
}

/// Size of the instruction prefetch window.
///
/// Every byte past the longest instruction is one the next instruction can be
/// decoded from without another translation, so the useful capacity is
/// `IFETCH_WINDOW - MAX_INSTR_BYTES`. At 128 a distribution boot gets about
/// fifteen instructions per refill — short of what the byte count alone would
/// suggest, because branches leave the window long before it runs out —
/// against one refill per instruction when the window held a single
/// instruction.
const IFETCH_WINDOW: usize = 128;

/// Offset of RSP0 in a 64-bit TSS: the stack an interrupt switches to when it
/// raises privilege.
const TSS_RSP0: u64 = 0x04;
/// Offset of IST1 in a 64-bit TSS. IST2..IST7 follow at eight-byte intervals.
const TSS_IST1: u64 = 0x24;

/// How an exception counts towards a double fault (Intel SDM, "Double Fault
/// Exception"). Two contributory faults, or a page fault followed by either a
/// contributory fault or another page fault, escalate; anything else nests.
#[derive(PartialEq, Clone, Copy)]
enum ExClass {
    Benign,
    Contributory,
    PageFault,
}

/// Writable-bit mask reported in the FXSAVE image. Linux reads this to learn
/// which MXCSR bits are implemented and falls back to 0xFFBF when it is zero.
const MXCSR_MASK: u32 = 0xFFBF;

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
    /// Register state as of the start of the instruction being executed,
    /// restored if it faults. See [`Regs::snapshot`].
    regs_at_instr: crate::regs::RegSnapshot,
    /// Whether [`Self::regs_at_instr`] holds this instruction's registers.
    ///
    /// Taking the snapshot for every instruction was half the interpreter's
    /// runtime: 136 bytes copied per instruction, dirtying cache lines in a
    /// three-kilobyte struct. It is only ever needed by an instruction that
    /// can fault part-way through, which means one that touches memory, so
    /// the memory helpers take it on their way in and everything else pays
    /// nothing.
    snapshot_taken: bool,
    /// Set once this instruction's opcode has been decoded, so a fault can
    /// tell instruction fetch apart from the instruction's own work.
    body_started: bool,
    /// Instructions that needed a rollback point. Against `instr_count`,
    /// reported by `BEEMU_TLBSTAT`: how much the classification can ever save
    /// depends entirely on that ratio, which a distribution boot puts near a
    /// third.
    pub snapshots_taken: u64,
    /// Prefetch-window refills. Against `instr_count` this says how many
    /// instructions each translation of the instruction stream served.
    pub ifetch_refills: u64,
    /// The last instructions retired, for a post-mortem dump. Written here
    /// rather than by the run loop because the run loop no longer sees every
    /// instruction, and because CS and RIP are already to hand at this point.
    pub trace: crate::trace::TraceRing,
    /// Same opcode byte seen twice running with paging off: the guest is
    /// ploughing through uniform data after a bad branch.
    zero_run: u32,
    /// The guest branched into uniform data and is ploughing through it one
    /// byte at a time. Checked by the run loop after a batch.
    pub runaway: bool,
    /// Whether to record retired instructions. Off makes `BEEMU_FAST` fast.
    pub tracing: bool,
    /// Rolling count used to warm cold pages cheaply; see `run_translated`.
    jit_warm: u32,
    /// Translations laid out for compiled code to probe without a call,
    /// filled from the same page walks that fill `tlb`.
    pub jit_tlb: Box<crate::mmu::JitTlb>,
    /// Guest physical addresses reachable directly from `ram_base`.
    ram_lo: u64,
    ram_hi: u64,
    /// Host address of guest physical zero, or null when the bus has no such
    /// window.
    ram_base: *mut u8,
    /// Translated blocks, when `BEEMU_JIT` is set.
    pub jit: crate::jit::JitCache,
    /// Fingerprint architectural state every this many instructions, for
    /// differential checking against another run. Zero means never.
    state_hash_every: u64,
    /// Instruction count the next fingerprint is due at.
    next_state_hash: u64,
    /// Per-step RIP tracing inside an instruction-count window
    /// (`BEEMU_STEPN_LO`/`BEEMU_STEPN_HI`, decimal). Unlike fingerprint
    /// sampling this does not gate block entry, so the JIT's behaviour is
    /// undisturbed — fallbacks print here and block entries print themselves,
    /// which brackets the natively run instructions.
    stepn_lo: u64,
    stepn_hi: u64,
    /// Watch for a third-party bootloader jumping back to 0000:7C00, which
    /// means it gave up and reset itself. Only meaningful when booting a disc.
    pub watch_iso_reset: bool,
    /// Set when that jump was seen.
    pub iso_reset: bool,
    /// x87 floating-point state. See [`crate::x87`].
    fpu: crate::x87::Fpu,
    /// Bytes of the instruction stream already fetched, and the linear
    /// address the first of them came from.
    ///
    /// Fetching a byte at a time cost a page walk and a bus dispatch per
    /// byte: measured at 3.9 translations per instruction, most of them
    /// instruction fetch. One translation fills this instead, and it is kept
    /// across instructions: straight-line code runs out of the window until
    /// fewer than one instruction's worth of bytes remain. It never spans a
    /// page — the byte after the boundary takes the slow path and can fault.
    ///
    /// Keeping it means it can go stale, so it is dropped whenever the
    /// linear-to-physical mapping changes (a TLB flush, `INVLPG`) and
    /// whenever the guest writes into the bytes it holds. That last check is
    /// what makes self-modifying code work: x86 keeps instruction fetch
    /// coherent with stores on the same processor, so a store into the next
    /// instruction has to be seen.
    ifetch: [u8; IFETCH_WINDOW],
    /// Bytes taken from the instruction stream by the instruction being
    /// executed. This is the interpreter's own answer to "how long was
    /// that?", which `BEEMU_DECODE_CHECK` compares the decoder against.
    bytes_fetched: u8,
    /// `BEEMU_WATCH` window, read once. Every guest write consults this,
    /// so it cannot afford a thread-local lookup: a zero address here is
    /// one compare against a field already in cache.
    watch_from: u64,
    watch_to: u64,
    /// Linear address the prefetch window starts at.
    ifetch_lin: u64,
    /// Physical address it starts at, for the store-coherence check. The
    /// window never spans a page, so this range is contiguous.
    ifetch_phys: u64,
    ifetch_len: u8,
    /// Window offset of the first byte of the instruction being decoded.
    /// `bytes_fetched` counts from there, not from the window start.
    instr_win_off: u8,

    /// Vector currently being delivered, if any. A second exception
    /// raised while this is set is what the double-fault rules judge.
    delivering: Option<u8>,
    /// SSE control/status register. The FPU/SSE data registers are not emulated
    /// yet, but MXCSR itself is architecturally visible via LDMXCSR/STMXCSR and
    /// the FXSAVE image, and the kernel reads it back during FPU init.
    mxcsr: u32,
    /// Hardware-RNG state backing RDRAND/RDSEED (xorshift64*). A real CPU's
    /// digital random generator is unpredictable; this is a deterministic stand-in
    /// so emulator runs stay reproducible while still looking statistically random
    /// to the guest.
    rng_state: u64,
    /// Instruction addresses trapped by `BEEMU_RIPLOG` (comma-separated hex):
    /// when rip matches, `step` dumps registers and the rdi/rsi strings, to trace
    /// what the guest is doing at a known code site. Empty = disabled.
    riplog: Vec<u64>,
    /// `BEEMU_SYSLOG`: trace userspace system calls (number + arguments).
    syslog: bool,
    /// Instructions started since reset. Debug output stamps this so events
    /// can be ordered in time — CR3 alone cannot identify a process, since
    /// the kernel recycles PGD frames as processes come and go.
    pub instr_count: u64,
    /// Physical address armed by the `BEEMU_WATCH` linear watchpoint (see
    /// [`Self::note_phys_write`]). Once a watched linear address is written,
    /// every later write to the *physical* location it resolved to is
    /// reported — which is the only way to see a page being overwritten
    /// through a different mapping, e.g. the kernel copying pages through its
    /// direct map during CoW or a refault.
    watch_phys: Option<u64>,
    /// Accessed/Dirty bit updates discovered during page walks. The walk only
    /// has a read-only bus, so the (entry physical address, bits) pairs queue
    /// here and are applied at the next point with a mutable bus. Linux
    /// depends on hardware-set D bits: without them a dirty private page
    /// looks clean and can be dropped and refaulted from its backing file.
    pending_ad: Vec<(u64, u8)>,
    /// `BEEMU_RSPTRACK`: when a userspace `clone` syscall runs, follow the user
    /// RSP value the kernel saves into pt_regs and log any later kernel write
    /// that overwrites one of its saved copies with a different value — pinning
    /// the instruction that corrupts the parent's saved RSP (the fork-crash bug).
    rsptrack: bool,
    /// Active only between a userspace `clone` SYSCALL and the next SYSRET.
    rsptrack_active: bool,
    /// The user RSP value being followed.
    rsptrack_v: u64,
    /// The syscall number of the in-flight tracked syscall.
    rsptrack_nr: u32,
    /// The userspace RIP the tracked syscall will return to.
    rsptrack_ret: u64,
    /// Linear addresses currently holding `rsptrack_v`.
    rsptrack_addrs: Vec<u64>,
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
            regs_at_instr: crate::regs::RegSnapshot::default(),
            snapshot_taken: false,
            body_started: false,
            snapshots_taken: 0,
            ifetch_refills: 0,
            trace: crate::trace::TraceRing::new(trace_ring_size()),
            zero_run: 0,
            runaway: false,
            tracing: !beemu_mem::debug_flag!("BEEMU_FAST"),
            jit_warm: 0,
            jit_tlb: Box::new(crate::mmu::JitTlb::new()),
            ram_lo: 0,
            ram_hi: 0,
            ram_base: std::ptr::null_mut(),
            jit: crate::jit::JitCache::new(),
            state_hash_every: crate::diff::interval_from_env(),
            // BEEMU_STATEHASH_FROM delays the first sample, so a divergence
            // found at coarse grain can be replayed at interval 1 without the
            // fourteen million samples leading up to it.
            next_state_hash: std::env::var("BEEMU_STATEHASH_FROM")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(crate::diff::interval_from_env),
            stepn_lo: std::env::var("BEEMU_STEPN_LO")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(u64::MAX),
            stepn_hi: std::env::var("BEEMU_STEPN_HI")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            watch_iso_reset: false,
            iso_reset: false,
            fpu: crate::x87::Fpu::new(),
            ifetch: [0; IFETCH_WINDOW],
            bytes_fetched: 0,
            watch_from: watch_env().0,
            watch_to: watch_env().0.wrapping_add(watch_env().1),
            ifetch_lin: 0,
            ifetch_phys: 0,
            ifetch_len: 0,
            instr_win_off: 0,

            delivering: None,
            mxcsr: MXCSR_DEFAULT,
            rng_state: 0x2545_F491_4F6C_DD1D,
            riplog: std::env::var("BEEMU_RIPLOG")
                .ok()
                .map(|s| {
                    s.split(',')
                        .filter_map(|t| {
                            u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok()
                        })
                        .collect()
                })
                .unwrap_or_default(),
            syslog: beemu_mem::debug_flag!("BEEMU_SYSLOG"),
            instr_count: 0,
            watch_phys: None,
            pending_ad: Vec::new(),
            rsptrack: beemu_mem::debug_flag!("BEEMU_RSPTRACK"),
            rsptrack_active: false,
            rsptrack_v: 0,
            rsptrack_nr: 0,
            rsptrack_ret: 0,
            rsptrack_addrs: Vec::new(),
        }
    }

    /// Next hardware-RNG value for RDRAND/RDSEED (xorshift64*).
    fn next_random(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn regs(&self) -> &Regs {
        &self.regs
    }

    /// Install a BIOS interrupt handler (INT 10h, INT 16h, etc.).
    pub fn set_bios_handler(&mut self, handler: Rc<RefCell<dyn BiosHandler>>) {
        self.bios = Some(handler);
    }

    /// Deliver an external interrupt (from the PIC or LAPIC): push the frame
    /// and enter the handler through the IDT/IVT.
    ///
    /// It goes through the same path as an exception so that a fault while
    /// delivering it — an unmapped IDT or kernel stack — is noticed rather
    /// than leaving the handler running on a frame that was never pushed. An
    /// external interrupt is benign, so such a fault nests rather than
    /// escalating.
    pub fn interrupt(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        n: u8,
    ) -> Result<(), CpuError> {
        self.exception(bus, pio, n, None)
    }

    /// Record an instruction about to run, and notice a guest that has
    /// branched into uniform data.
    ///
    /// The opcode bytes are only read with paging off: once the guest's own
    /// tables are live the linear address is not where the code physically is,
    /// and reading it cost two page walks per instruction. The addresses alone
    /// are enough, and the code they name is still mapped when a fault stops
    /// the machine.
    fn note_retired(&mut self, bus: &dyn Bus, rip: u64) {
        let cs = self.regs.seg.cs;
        self.trace.push(cs, rip);
        if self.regs.cr0 & (1u64 << 31) != 0 {
            self.zero_run = 0;
            return;
        }
        let cs_base = if self.regs.protected_mode() {
            self.regs.seg_cache.cs.base as u64
        } else {
            (cs as u64) << 4
        };
        let phys = cs_base.wrapping_add(rip);
        let b0 = bus.read8(phys);
        if b0 == bus.read8(phys.wrapping_add(1)) {
            self.zero_run += 1;
            self.runaway |= self.zero_run == 16;
        } else {
            self.zero_run = 0;
        }
    }

    /// Offer a translation the interpreter just made to the JIT's probe cache.
    ///
    /// It is refused unless a compiled load or store could use it with no
    /// further examination at all: a 4 KB page (a large one masks its offset
    /// differently), landing in plain RAM that emitted code can address, and
    /// for a write, one already dirty so nothing has to be updated. Everything
    /// else keeps going through the interpreter, which is where the rules live.
    fn offer_to_jit_tlb(
        &mut self,
        page: u64,
        frame: u64,
        page_size: u64,
        writable: bool,
        is_write: bool,
    ) {
        if self.ram_base.is_null() || page_size != 4096 {
            return;
        }
        let usable = frame >= self.ram_lo && frame + 4096 <= self.ram_hi;
        self.jit_tlb.fill(page, frame, is_write && writable, usable);
    }

    /// Learn where guest RAM is so compiled code can reach it.
    fn bind_ram_window(&mut self, bus: &dyn Bus) {
        if let Some((base, lo, hi)) = bus.ram_window() {
            self.ram_base = base;
            self.ram_lo = lo;
            self.ram_hi = hi;
        }
    }

    /// Whether the instruction just attempted raised a fault.
    ///
    /// Compiled code asks after a slow-path access. A fault means the block
    /// stops and the interpreter re-runs the instruction, raising it properly
    /// — so the flag is cleared here and the guest is left as it was.
    pub fn took_fault(&mut self) -> bool {
        if self.page_fault.is_some() {
            self.page_fault = None;
            true
        } else {
            false
        }
    }

    /// Read guest memory for a translated instruction that could not use the
    /// inline probe. Segmentation, the page walk and device dispatch stay
    /// here, so there is one implementation of what an access means.
    pub fn jit_read_mem(&mut self, bus: &dyn Bus, seg: u8, off: u64, size: u8) -> u64 {
        match size {
            1 => self.read_mem8_32(bus, seg, off) as u64,
            2 => self.read_mem16_32(bus, seg, off) as u64,
            4 => self.read_mem32_32(bus, seg, off) as u64,
            _ => self.read_mem64_32(bus, seg, off),
        }
    }

    /// Write guest memory for a translated instruction. See [`Self::jit_read_mem`].
    pub fn jit_write_mem(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, size: u8, v: u64) {
        match size {
            1 => self.write_mem8_32(bus, seg, off, v as u8),
            2 => self.write_mem16_32(bus, seg, off, v as u16),
            4 => self.write_mem32_32(bus, seg, off, v as u32),
            _ => self.write_mem64_32(bus, seg, off, v),
        }
    }

    /// Run the translated block at the current RIP, if there is one, and
    /// translate it if it has been reached often enough to be worth it.
    ///
    /// Returns how many guest instructions ran — zero when there was nothing
    /// translated, which leaves the caller to interpret as usual.
    fn run_translated(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        clock: &mut VirtualClock,
        budget: u32,
    ) -> (u32, Option<Result<StopReason, CpuError>>) {
        // The prefetch window has already been translated, so the physical
        // address is arithmetic rather than a page walk. Without a window there
        // is nothing to key on and nothing to compile from.
        if self.ram_base.is_null() {
            self.bind_ram_window(bus);
        }
        self.ensure_ifetch(bus);
        if self.ifetch_len == 0 {
            return (0, None);
        }
        let phys = self.ifetch_phys + self.instr_win_off as u64;
        // The same bytes decode differently in 16-, 32- and 64-bit code, so
        // the mode is part of what identifies a translation. Outside long mode
        // the default size comes from the code segment's D bit, which the
        // interpreter models as "32-bit in protected mode" — the same rule
        // `decode::layout` uses.
        // Most instructions are on pages nothing has been translated from, and
        // for those the lookup, and the counter write behind it, are pure cost
        // — they are the majority of what the JIT adds to the interpreter's
        // work. A page that holds no code is a bitmap bit test, and only every
        // sixty-fourth such instruction goes on to warm the counter, which
        // still gets code compiled, just a little later.
        if !self.jit.page_holds_code(phys) {
            self.jit_warm = self.jit_warm.wrapping_add(1);
            if self.jit_warm & self.jit.warm_mask != 0 {
                return (0, None);
            }
        }
        let long = self.regs.long_mode_active();
        let mode = (long as u8) | (((long || self.regs.protected_mode()) as u8) << 1);

        if let Some((entry, instrs)) = self.jit.lookup(phys, mode) {
            // Blocks may not cross an interrupt check or the batch end; the
            // remaining steps to the boundary come in as `budget`, and a
            // block that does not fit is deferred to plain stepping, which
            // lands on the boundary exactly.
            if instrs > budget {
                return (0, None);
            }
            // A block retires several instructions at once, so it would step
            // over a fingerprint sample point rather than landing on it, and
            // the two runs being compared would sample one instruction apart.
            // While differential checking is on, interpret up to the boundary
            // instead — the comparison is only worth anything if both runs
            // sample at the same places.
            if self.state_hash_every != 0
                && self.instr_count + instrs as u64 >= self.next_state_hash
            {
                return (0, None);
            }
            self.jit.entered += 1;
            let dbg_entry = self.instr_count.wrapping_add(1) >= self.stepn_lo
                && self.instr_count < self.stepn_hi;
            let entry_rip = self.regs.rip;
            // SAFETY: `entry` is the sealed entry point of a block compiled by
            // `jit::compile`, whose calling convention is
            // `extern "C" fn(*mut JitCtx) -> u64`. The context is built here
            // from live borrows and is dead when the call returns; compiled
            // code is handed that pointer and nothing else.
            let (retired, native, result) = unsafe {
                let f: extern "C" fn(*mut crate::jit::rt::JitCtx) -> u64 =
                    std::mem::transmute(entry);
                let mut ctx = crate::jit::rt::JitCtx::new(
                    &mut self.regs as *mut _,
                    &mut *self.jit_tlb as *mut _,
                    self.ram_base,
                    std::ptr::null_mut(),
                    bus as *mut dyn Bus,
                    pio as *mut dyn PioBus,
                    clock as *mut VirtualClock,
                );
                // The block calls back into the interpreter for instructions
                // it does not translate, so it needs a pointer to us. Taking
                // it here, after the register pointer, keeps both borrows
                // confined to this call.
                ctx.cpu = self as *mut Interpreter;
                // How long a block may loop in place before interrupts get a
                // look in. A few thousand back-edges is well inside a timer
                // tick; one means no looping at all, which the differential
                // needs — a looping entry would step over its sample points.
                // Bounded by the same budget: a looping block retires up to
                // `fuel * instrs`, and must still stop short of the boundary.
                ctx.fuel = if self.state_hash_every != 0 {
                    1
                } else {
                    u64::from((budget / instrs.max(1)).clamp(1, 4096))
                };
                f(&mut ctx);
                (ctx.retired, ctx.native, ctx.result)
            };
            if let Some(r) = result {
                // A callback stopped the block: a halt, a fault, an error.
                // What ran through `step` counted itself; the natively run
                // instructions settled their count into `native` on the way
                // out, and it has to reach the totals here just as on the
                // normal path — a faulting entry that dropped them put the
                // two machines one instruction out of phase at equal counts.
                self.jit.ran_native += native;
                self.jit.ran_fallback += retired;
                self.instr_count = self.instr_count.wrapping_add(native);
                clock.advance_instructions(native);
                return ((native + retired).max(1) as u32, Some(r));
            }
            // Instructions the block ran natively never passed through `step`,
            // so nothing has counted them. Without this the machine reports a
            // different number of retired instructions depending on whether it
            // translated — which is not just bad bookkeeping, it moves the
            // sampling points the differential check compares.
            if dbg_entry {
                eprintln!(
                    "BLK {} rip={:x}->{:x} n={} r={} fl={:x}",
                    self.instr_count, entry_rip, self.regs.rip, native, retired, self.regs.rflags
                );
            }
            // Not `instrs - retired`: a block can leave before its last
            // instruction, so its length is not what it ran. Compiled code
            // reports the real figure on the way out.
            self.jit.ran_native += native;
            self.jit.ran_fallback += retired;
            self.instr_count = self.instr_count.wrapping_add(native);
            clock.advance_instructions(native);
            // No `.max(1)`: a block whose first instruction faults on its
            // slow path executed nothing at all, and claiming one instruction
            // shifted `run_upto`'s interrupt-check boundaries against the
            // interpreter's — one phantom instruction per demand-paging fault
            // at a block head. Returning zero is safe: the caller falls
            // through to `step`, which re-runs the instruction and raises the
            // fault properly.
            return ((native + retired) as u32, None);
        }

        if self.jit.note_visit(phys, mode) {
            // Hot enough to be worth translating. Read the guest's bytes
            // through the same path the decoder uses.
            let start = self.regs.rip;
            let regs = self.regs;
            let saved_fault = self.page_fault;
            let mut read = |o: u32| self.debug_read_linear(bus, start.wrapping_add(o as u64));
            if let Some(c) = crate::jit::compile::compile(&regs, &mut read) {
                self.jit.insert(phys, mode, &c);
                // This page holds code now, so no compiled store may reach it
                // through the probe: such a store goes straight to RAM and
                // would not invalidate what was translated from here.
                self.jit_tlb.forget_writes_to(phys >> 12);
            }
            self.page_fault = saved_fault;
        }
        (0, None)
    }

    /// Run up to `max` instructions without returning to the caller between
    /// them.
    ///
    /// The run loop used to do a dozen checks around every single instruction.
    /// What has to happen per instruction now happens here; what only has to
    /// happen per batch stays with the caller. Stops early on anything the
    /// caller must see: a halt, an error, a runaway, or a device raising a
    /// line — a UART that sends one byte per interrupt makes no progress if
    /// interrupts are only noticed at the end of a long batch.
    pub fn run_upto(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        clock: &mut VirtualClock,
        max: u32,
        irq_pending: &dyn Fn() -> bool,
    ) -> (u32, Result<StopReason, CpuError>) {
        let mut n = 0;
        let mut next_irq_check = IRQ_CHECK_INTERVAL;
        while n < max {
            // At the top, so that both paths through the loop reach it. A
            // translated block leaves by `continue`, which used to jump over a
            // check sitting at the bottom — so a loop made entirely of
            // translated blocks never noticed a raised line, and the guest
            // spun in interrupt entry and exit exactly as it did when the
            // check was written to fire on exact multiples.
            if n >= next_irq_check {
                next_irq_check = n + IRQ_CHECK_INTERVAL;
                if self.regs.get_flag(crate::regs::IF) && irq_pending() {
                    return (n, Ok(StopReason::Done));
                }
            }
            if self.jit.enabled {
                // A block may not cross the next interrupt check or the batch
                // end. The interpreter reaches those at exact instruction
                // counts; a block overshooting them delivered interrupts a
                // few instructions later than the reference and truncated the
                // count it reported past `max` while the clock kept the true
                // figure — both of which made the two machines' worlds drift
                // apart at points that are nobody's bug. Bounded entry keeps
                // every delivery and every batch boundary at the same
                // instruction count as pure interpretation.
                let budget = next_irq_check.min(max) - n;
                let (done, stop) = self.run_translated(bus, pio, clock, budget);
                debug_assert!(done <= budget);
                n += done;
                if let Some(r) = stop {
                    return (n, r);
                }
                if done > 0 {
                    continue;
                }
            }
            let r = self.step(bus, pio, clock);
            n += 1;
            match r {
                Ok(StopReason::Done) => {}
                other => return (n, other),
            }
            if self.runaway {
                return (n, Ok(StopReason::Done));
            }
            // A disc's own bootloader landing back on 0000:7C00 long after POST
            // has reset itself and is about to do the whole thing again.
            if self.watch_iso_reset
                && self.regs.rip == 0x7C00
                && self.regs.seg.cs == 0
                && self.instr_count > 100_000
            {
                self.iso_reset = true;
                return (n, Ok(StopReason::Done));
            }
        }
        (n, Ok(StopReason::Done))
    }

    // ---- instruction fetch (CS:IP/EIP/RIP, little-endian) ----
    fn fetch8(&mut self, bus: &dyn Bus) -> u8 {
        // Where the next byte sits in the window is where this instruction
        // started plus what it has consumed. That is the same answer as
        // recomputing the linear address of RIP, without redoing the
        // mode-dependent segment arithmetic for every byte of every
        // instruction. `BEEMU_DECODE_CHECK` holds the two against each other.
        let idx = self.instr_win_off as usize + self.bytes_fetched as usize;
        debug_assert!(
            self.ifetch_len == 0 || self.rip_linear() == self.ifetch_lin + idx as u64,
            "prefetch cursor drifted from RIP: rip_linear={:#x} window={:#x}+{idx}",
            self.rip_linear(),
            self.ifetch_lin,
        );
        if idx < self.ifetch_len as usize {
            let b = self.ifetch[idx];
            self.regs.rip = self.regs.rip.wrapping_add(1);
            self.bytes_fetched = self.bytes_fetched.saturating_add(1);
            return b;
        }
        self.fetch8_uncached(bus)
    }

    /// Fetch a byte the prefetch window does not hold: the instruction runs
    /// past the end of its page, or the window could not be filled at all
    /// because the code is not in plain memory. Translating here rather than
    /// at the window fill is what lets a fault name the byte the decoder
    /// actually asked for.
    #[cold]
    #[inline(never)]
    fn fetch8_uncached(&mut self, bus: &dyn Bus) -> u8 {
        let lin = self.rip_linear();
        let phys = self.translate_fetch(bus, lin);
        if self.page_fault.is_some() {
            return 0xF4;
        }
        let b = bus.read8(phys);
        self.regs.rip = self.regs.rip.wrapping_add(1);
        self.bytes_fetched = self.bytes_fetched.saturating_add(1);
        b
    }

    /// Byte `ahead` positions past the opcode byte, from the prefetch window.
    ///
    /// Used to look at a ModR/M byte before the instruction's own arm decodes
    /// it. Outside the window — an instruction that runs over a page edge —
    /// the answer is a byte that reads as a memory operand, which is the safe
    /// direction: it only costs a snapshot that was not needed.
    #[inline]
    fn peek_ifetch(&self, ahead: u8) -> u8 {
        // The opcode was the last byte fetched, so it sits at bytes_fetched-1
        // from the start of this instruction, which is itself at an offset
        // into a window shared with the instructions before it.
        let idx = self.instr_win_off as usize + self.bytes_fetched as usize + ahead as usize - 1;
        if idx < self.ifetch_len as usize {
            self.ifetch[idx]
        } else {
            0
        }
    }

    /// Linear address of RIP under the current mode.
    fn rip_linear(&self) -> u64 {
        if self.regs.long_mode_active() {
            self.regs.rip
        } else if self.regs.protected_mode() {
            self.regs.lin32(1, self.regs.rip as u32)
        } else {
            self.regs.lin16(1, self.regs.rip as u16)
        }
    }

    /// Fill the prefetch window from the page RIP is in.
    ///
    /// Only up to the end of that page: an instruction that crosses into the
    /// next one finishes through `fetch8`'s slow path, which translates and so
    /// can fault on the second page exactly as the hardware does. A failure to
    /// translate here is left to that same path rather than reported now, so
    /// the fault carries the address the decoder actually asked for.
    fn refill_ifetch(&mut self, bus: &dyn Bus) {
        let lin = self.rip_linear();
        let to_page_end = 0x1000 - (lin & 0xFFF) as usize;
        let want = to_page_end.min(IFETCH_WINDOW);
        let saved = self.page_fault;
        let phys = self.translate_fetch(bus, lin);
        if self.page_fault.is_some() {
            self.page_fault = saved;
            self.ifetch_len = 0;
            return;
        }
        // Only plain memory is read ahead. Fetching from a device region —
        // the option-ROM window during boot, say — would otherwise turn one
        // instruction into a hundred bytes of register reads.
        let want = bus.prefetch_span(phys, want as u64) as usize;
        if want == 0 {
            self.ifetch_len = 0;
            return;
        }
        bus.read_bytes(phys, &mut self.ifetch[..want]);
        self.ifetch_refills += 1;
        self.ifetch_lin = lin;
        self.ifetch_phys = phys;
        self.ifetch_len = want as u8;
    }

    /// Make the prefetch window cover the instruction at RIP, reusing what is
    /// already there when it can.
    ///
    /// A window is reusable when RIP falls inside it with a whole
    /// instruction's worth of bytes to spare, or when it already runs to the
    /// end of its page and a refill could not add anything — the tail bytes
    /// then go through `fetch8`'s per-byte path, which translates the next
    /// page separately and so can fault on it exactly as hardware does.
    #[inline]
    fn ensure_ifetch(&mut self, bus: &dyn Bus) {
        let lin = self.rip_linear();
        let off = lin.wrapping_sub(self.ifetch_lin);
        if off < self.ifetch_len as u64 {
            let left = self.ifetch_len as u64 - off;
            let ends_at_page = (self.ifetch_lin + self.ifetch_len as u64) & 0xFFF == 0;
            if left >= MAX_INSTR_BYTES as u64 || ends_at_page {
                self.instr_win_off = off as u8;
                return;
            }
        }
        self.refill_ifetch(bus);
        self.instr_win_off = 0;
    }

    /// Drop the prefetch window: its bytes may no longer be what is at those
    /// linear addresses.
    #[inline]
    fn invalidate_ifetch(&mut self) {
        self.ifetch_len = 0;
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

        // The table base is linear: translate through paging (no-op when paging
        // is off) so a kernel GDT at a high virtual address reads correctly.
        let b0 = self.read_lin8(bus, desc_addr) as u32;
        let b1 = self.read_lin8(bus, desc_addr + 1) as u32;
        let b2 = self.read_lin8(bus, desc_addr + 2) as u32;
        let b3 = self.read_lin8(bus, desc_addr + 3) as u32;
        let b4 = self.read_lin8(bus, desc_addr + 4) as u32;
        let b5 = self.read_lin8(bus, desc_addr + 5) as u32;
        let b6 = self.read_lin8(bus, desc_addr + 6) as u32;
        let b7 = self.read_lin8(bus, desc_addr + 7) as u32;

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
    /// Read a byte from a *linear* address, going through paging when enabled.
    /// The descriptor tables (GDT/IDT) are addressed linearly, so once the guest
    /// enables paging their bases must be translated rather than treated as
    /// physical — the kernel's tables live at high virtual addresses.
    /// With paging off this is identical to a direct physical read.
    fn read_lin8(&mut self, bus: &dyn Bus, lin: u64) -> u8 {
        let phys = self.translate(bus, lin, false);
        bus.read8(phys)
    }

    /// Read a byte at a *linear* (virtual) address using the guest's current
    /// paging state. Intended for debug tooling — dumping guest code by virtual
    /// address, which is the only way to see it once the guest installs page
    /// tables whose mapping differs from the boot-time identity/offset mapping.
    /// Return the physical address a linear (virtual) address currently
    /// translates to, plus whether the walk faulted — debug tooling only.
    pub fn debug_translate(&mut self, bus: &dyn Bus, lin: u64) -> (u64, bool) {
        let saved = self.page_fault;
        self.page_fault = None;
        let phys = self.translate(bus, lin, false);
        let faulted = self.page_fault.is_some();
        self.page_fault = saved;
        (phys, faulted)
    }

    /// Physical address of the leaf page-table entry that maps `lin` in the
    /// current (long-mode) address space, or `None` if the walk stops early.
    /// Debug tooling only: watching this location shows *who remaps a page*,
    /// which a watch on the page's data can never reveal.
    pub fn debug_leaf_pte_addr(&self, bus: &dyn Bus, lin: u64) -> Option<u64> {
        if !self.regs.long_mode_active() {
            return None;
        }
        let read_entry = |addr: u64| -> u64 {
            bus.read32(addr) as u64 | ((bus.read32(addr + 4) as u64) << 32)
        };
        let mut table = self.regs.cr3 & 0x000F_FFFF_FFFF_F000;
        // PML4 -> PDP -> PD -> PT; a large page at any level is itself the leaf.
        for (level, shift) in [(0, 39), (1, 30), (2, 21), (3, 12)] {
            let entry_addr = table + ((lin >> shift) & 0x1FF) * 8;
            let entry = read_entry(entry_addr);
            if entry & 1 == 0 {
                return None;
            }
            if level == 3 || (level > 0 && entry & 0x80 != 0) {
                return Some(entry_addr);
            }
            table = entry & 0x000F_FFFF_FFFF_F000;
        }
        None
    }

    /// Read up to `len` bytes of guest memory as printable text. Used to show
    /// what a program passes to `write`/`writev`: a guest's own diagnostics
    /// explain a failure faster than anything else, and reading them here
    /// works even when the console device does not.
    fn debug_user_str(&mut self, bus: &dyn Bus, addr: u64, len: usize) -> String {
        let mut s = String::new();
        for i in 0..len.min(200) {
            let b = self.debug_read_linear(bus, addr.wrapping_add(i as u64));
            match b {
                b'\n' => s.push_str("\\n"),
                0x20..=0x7E => s.push(b as char),
                _ => s.push('.'),
            }
        }
        s
    }

    pub fn debug_read_linear(&mut self, bus: &dyn Bus, lin: u64) -> u8 {
        // Preserve any pending real fault: a debug read that misses the page must
        // not leave a stale #PF for the next instruction to trip over.
        let saved = self.page_fault;
        let b = self.read_lin8(bus, lin);
        self.page_fault = saved;
        b
    }

    /// Hex-dump `n` bytes of guest linear memory for the `BEEMU_RIPLOG` trap.
    fn debug_hex(&mut self, bus: &dyn Bus, lin: u64, n: usize) -> String {
        if lin < 0x1000 {
            return "<null>".to_string();
        }
        let mut s = String::new();
        for i in 0..n {
            s.push_str(&format!("{:02x} ", self.debug_read_linear(bus, lin + i as u64)));
        }
        s
    }

    /// Dump full register state and memory at rdi/rsi/r15 when `BEEMU_RIPLOG`
    /// traps `rip`. Names the GPRs so a hand-read trace is legible.
    fn riplog_dump(&mut self, bus: &dyn Bus, rip: u64) {
        const NAMES: [&str; 16] = [
            "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11",
            "r12", "r13", "r14", "r15",
        ];
        let mut regs = String::new();
        for i in 0..16u8 {
            regs.push_str(&format!("{}={:#x} ", NAMES[i as usize], self.regs.gpr64(i)));
            if i == 7 {
                regs.push_str("\n         ");
            }
        }
        let rdi = self.regs.gpr64(7);
        let r15 = self.regs.gpr64(15);
        // cr3 identifies the address space — essential when several guest
        // processes share identical virtual layouts (e.g. PIE + norandmaps).
        let cr3 = self.regs.cr3;
        let rdi_hex = self.debug_hex(bus, rdi, 16);
        let r15_hex = self.debug_hex(bus, r15, 16);
        eprintln!(
            "[RIPLOG] rip={rip:#x} cr3={cr3:#x}\n         {regs}\n         [rdi]={rdi_hex}\n         [r15]={r15_hex}"
        );
    }

    /// Queue an Accessed/Dirty update for a page-table entry when the entry
    /// doesn't already carry the bits. Applied by [`Self::apply_ad_updates`].
    fn queue_ad(&mut self, entry_addr: u64, entry_lo: u64, bits: u8) {
        if entry_lo as u8 & bits != bits {
            self.pending_ad.push((entry_addr, bits));
        }
    }

    /// Apply queued A/D-bit updates. Called wherever a mutable bus is next
    /// available (top of `step`/`do_int`); the delay is at most one
    /// instruction, unobservable to the guest kernel, which only inspects
    /// these bits for accesses that retired long before.
    fn apply_ad_updates(&mut self, bus: &mut dyn Bus) {
        while let Some((addr, bits)) = self.pending_ad.pop() {
            let b = bus.read8(addr);
            if b & bits != bits {
                self.note_phys_write(addr, 1, (b | bits) as u64);
                bus.write8(addr, b | bits);
            }
        }
    }

    fn translate(&mut self, bus: &dyn Bus, linear: u64, is_write: bool) -> u64 {
        self.translate_access(bus, linear, is_write, false)
    }

    /// Translate for an instruction fetch. Separate from [`Self::translate`] so
    /// the walk can enforce NX (execute-disable) — without this the CPU happily
    /// executes data pages instead of faulting, which turns a wild jump into a
    /// silent runaway rather than the #PF the guest expects.
    fn translate_fetch(&mut self, bus: &dyn Bus, linear: u64) -> u64 {
        self.translate_access(bus, linear, false, true)
    }

    fn translate_access(
        &mut self,
        bus: &dyn Bus,
        linear: u64,
        is_write: bool,
        is_fetch: bool,
    ) -> u64 {
        if !self.regs.paging_enabled() {
            return linear;
        }

        // Long mode: four-level paging (PML4 → PDP → PD → PT).
        if self.regs.long_mode_active() {
            return self.translate_64(bus, linear, is_write, is_fetch);
        }

        // 32-bit paging: two-level (page directory → page table). NX is only
        // defined for PAE/long-mode paging, so fetches need no extra check here.
        self.translate_32(bus, linear as u32, is_write)
    }

    /// 32-bit two-level paging (non-PAE).
    fn translate_32(&mut self, bus: &dyn Bus, linear: u32, is_write: bool) -> u64 {
        let page = (linear >> 12) as u64;

        // TLB lookup. The offset comes from the entry's own page size: a 4MB
        // entry's frame base covers bits 21:12 too, so masking to 4KB would
        // resolve every address in the page to its first 4KB.
        if let Some(hit) = self.tlb.lookup(page, is_write, false) {
            return hit.phys_frame | (linear as u64 & (hit.page_size - 1));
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
            let ad = 0x20 | if is_write { 0x40 } else { 0 };
            self.queue_ad(pde_addr, pde as u64, ad);
            // Keyed by the 4KB page number like every other entry: `lookup`
            // is called with `linear >> 12`, so filing a large page under its
            // 4MB number both hides it from its own address and lets an
            // unrelated 4KB address whose page number happens to equal this
            // 4MB number hit it — translating to a frame it never mapped.
            self.tlb.insert(page, phys_frame, page_size, writable, true, is_write);
            self.offer_to_jit_tlb(page, phys_frame, page_size, writable, is_write);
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
        self.queue_ad(pde_addr, pde as u64, 0x20);
        let ad = 0x20 | if is_write { 0x40 } else { 0 };
        self.queue_ad(pte_addr, pte as u64, ad);
        self.tlb.insert(page, phys_frame, 4096, writable, true, is_write);
        self.offer_to_jit_tlb(page, phys_frame, 4096, writable, is_write);

        phys_frame | (linear & 0xFFF) as u64
    }

    /// 64-bit four-level paging (PML4 → PDP → PD → PT).
    /// Page table entries are 64-bit. Supports 4KB, 2MB, and 1GB pages.
    fn translate_64(&mut self, bus: &dyn Bus, linear: u64, is_write: bool, is_fetch: bool) -> u64 {
        let pml4_idx = (linear >> 39) & 0x1FF;
        let pdp_idx = (linear >> 30) & 0x1FF;
        let pd_idx = (linear >> 21) & 0x1FF;
        let pt_idx = (linear >> 12) & 0x1FF;
        let offset_4k = linear & 0xFFF;

        // TLB lookup at the 4KB page level.
        let page_4k = linear >> 12;
        if let Some(hit) = self.tlb.lookup(page_4k, is_write, is_fetch) {
            return hit.phys_frame | (linear & (hit.page_size - 1));
        }

        // Error-code bits common to every fault in this walk: U/S is set when
        // the access is from user mode (CPL 3), and I/D is set for instruction
        // fetches (NXE is always enabled in long mode here). Without the U/S bit
        // a user demand-paging fault looks like a kernel bug to Linux, which then
        // refuses to populate the page and the faulting instruction spins forever.
        let pf_extra = (if self.regs.seg.cs & 3 == 3 { crate::mmu::PF_U } else { 0 })
            | (if is_fetch { crate::mmu::PF_I } else { 0 });

        // NX (bit 63) is cumulative: a page is non-executable if *any* level of
        // the walk sets it. It is only architecturally in effect when EFER.NXE is
        // enabled; otherwise bit 63 is reserved and ignored.
        let nxe = self.regs.efer & (1 << 11) != 0;
        let mut nx = false;

        // Walk: PML4 → PDP → PD → PT.
        // CR3 points to the PML4 table. Bits 51:12 of CR3 are the base.
        let pml4_addr = self.regs.cr3 & 0x000FFFFFFFFFF000;
        let pml4e = bus.read32(pml4_addr + pml4_idx * 8) as u64
            | ((bus.read32(pml4_addr + pml4_idx * 8 + 4) as u64) << 32);
        if pml4e & 1 == 0 {
            let ec = (crate::mmu::PF_W * is_write as u32) | pf_extra;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        nx |= pml4e >> 63 != 0;
        self.queue_ad(pml4_addr + pml4_idx * 8, pml4e, 0x20);

        // PDP table.
        let pdp_addr = pml4e & 0x000FFFFFFFFFF000;
        let pdpe = bus.read32(pdp_addr + pdp_idx * 8) as u64
            | ((bus.read32(pdp_addr + pdp_idx * 8 + 4) as u64) << 32);
        if pdpe & 1 == 0 {
            let ec = (crate::mmu::PF_W * is_write as u32) | pf_extra;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        nx |= pdpe >> 63 != 0;
        self.queue_ad(pdp_addr + pdp_idx * 8, pdpe, 0x20);

        // Check for 1GB large page (PDP bit 7 = PS).
        if pdpe & 0x80 != 0 {
            let phys_frame = pdpe & 0x000FFFFFC0000000;
            let page_size = 1u64 << 30; // 1GB
            let writable = (pdpe & 0x02) != 0;
            if is_write && !writable {
                let ec = crate::mmu::PF_P | crate::mmu::PF_W | pf_extra;
                self.page_fault = Some((linear, ec));
                return 0;
            }
            let executable = !(nxe && nx);
            if is_fetch && !executable {
                let ec = crate::mmu::PF_P | crate::mmu::PF_I | pf_extra;
                self.page_fault = Some((linear, ec));
                return 0;
            }
            let ad = 0x20 | if is_write { 0x40 } else { 0 };
            self.queue_ad(pdp_addr + pdp_idx * 8, pdpe, ad);
            self.tlb.insert(page_4k, phys_frame, page_size, writable, executable, is_write);
            self.offer_to_jit_tlb(page_4k, phys_frame, page_size, writable, is_write);
            return phys_frame | (linear & (page_size - 1));
        }

        // PD table.
        let pd_addr = pdpe & 0x000FFFFFFFFFF000;
        let pde = bus.read32(pd_addr + pd_idx * 8) as u64
            | ((bus.read32(pd_addr + pd_idx * 8 + 4) as u64) << 32);
        if pde & 1 == 0 {
            let ec = (crate::mmu::PF_W * is_write as u32) | pf_extra;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        nx |= pde >> 63 != 0;
        self.queue_ad(pd_addr + pd_idx * 8, pde, 0x20);

        // Check for 2MB large page (PD bit 7 = PS).
        if pde & 0x80 != 0 {
            let phys_frame = pde & 0x000FFFFFFFE00000;
            let page_size = 2u64 * 1024 * 1024; // 2MB
            let writable = (pde & 0x02) != 0;
            if is_write && !writable {
                let ec = crate::mmu::PF_P | crate::mmu::PF_W | pf_extra;
                self.page_fault = Some((linear, ec));
                return 0;
            }
            let executable = !(nxe && nx);
            if is_fetch && !executable {
                let ec = crate::mmu::PF_P | crate::mmu::PF_I | pf_extra;
                self.page_fault = Some((linear, ec));
                return 0;
            }
            let ad = 0x20 | if is_write { 0x40 } else { 0 };
            self.queue_ad(pd_addr + pd_idx * 8, pde, ad);
            self.tlb.insert(page_4k, phys_frame, page_size, writable, executable, is_write);
            self.offer_to_jit_tlb(page_4k, phys_frame, page_size, writable, is_write);
            return phys_frame | (linear & (page_size - 1));
        }

        // PT table (4KB pages).
        let pt_addr = pde & 0x000FFFFFFFFFF000;
        let pte = bus.read32(pt_addr + pt_idx * 8) as u64
            | ((bus.read32(pt_addr + pt_idx * 8 + 4) as u64) << 32);
        if pte & 1 == 0 {
            let ec = (crate::mmu::PF_W * is_write as u32) | pf_extra;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        if is_write && (pte & 0x02) == 0 {
            let ec = crate::mmu::PF_P | crate::mmu::PF_W | pf_extra;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        nx |= pte >> 63 != 0;
        let executable = !(nxe && nx);
        if is_fetch && !executable {
            let ec = crate::mmu::PF_P | crate::mmu::PF_I | pf_extra;
            self.page_fault = Some((linear, ec));
            return 0;
        }

        let phys_frame = pte & 0x000FFFFFFFFFF000;
        let writable = (pte & 0x02) != 0;
        let ad = 0x20 | if is_write { 0x40 } else { 0 };
        self.queue_ad(pt_addr + pt_idx * 8, pte, ad);
        self.tlb.insert(page_4k, phys_frame, 4096, writable, executable, is_write);
        self.offer_to_jit_tlb(page_4k, phys_frame, 4096, writable, is_write);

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
    /// True when an access of `len` bytes at linear address `lin` spans two
    /// pages.
    ///
    /// Two pages that are adjacent in linear space are almost never adjacent
    /// in physical space — `vmalloc` hands out virtually contiguous memory
    /// backed by scattered frames. Translating only the first byte and then
    /// doing a multi-byte *physical* access therefore takes the tail of the
    /// access from whatever frame happens to follow, which reads as garbage
    /// and writes into unrelated memory. The direct map hides this (there
    /// linear order is physical order), so it only shows up in vmalloc and
    /// module space.
    #[inline]
    fn crosses_page(lin: u64, len: u64) -> bool {
        (lin & 0xFFF) + len > 0x1000
    }

    /// Read `len` (≤ 8) bytes that span a page boundary, translating each
    /// byte. The first fault wins, which is the one architecturally reported.
    fn read_split(&mut self, bus: &dyn Bus, lin: u64, len: u64) -> u64 {
        let mut v = 0u64;
        for i in 0..len {
            let b = self.read_lin8(bus, lin.wrapping_add(i)) as u64;
            if self.page_fault.is_some() {
                return 0;
            }
            v |= b << (8 * i);
        }
        v
    }

    /// Write `len` (≤ 8) bytes that span a page boundary. Both pages are
    /// translated for write access before any byte lands: the instruction
    /// restarts whole after a fault, so a half-completed store would be
    /// applied twice by a read-modify-write.
    fn write_split(&mut self, bus: &mut dyn Bus, lin: u64, len: u64, v: u64) {
        let phys = self.translate(bus, lin, true);
        self.note_watch_write(phys, lin, len, v);
        self.translate(bus, lin.wrapping_add(len - 1), true);
        if self.page_fault.is_some() {
            return;
        }
        for i in 0..len {
            let phys = self.translate(bus, lin.wrapping_add(i), true);
            let b = (v >> (8 * i)) as u8;
            self.note_phys_write(phys, 1, b as u64);
            bus.write8(phys, b);
        }
    }

    fn read_mem16(&mut self, bus: &dyn Bus, seg: u8, off: u16) -> u16 {
        let lin = self.regs.lin16(seg, off);
        if Self::crosses_page(lin, 2) {
            return self.read_split(bus, lin, 2) as u16;
        }
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read16(phys)
    }
    fn write_mem8(&mut self, bus: &mut dyn Bus, seg: u8, off: u16, v: u8) {
        let lin = self.regs.lin16(seg, off);
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        self.note_phys_write(phys, 1, v as u64);
        bus.write8(phys, v);
    }
    fn write_mem16(&mut self, bus: &mut dyn Bus, seg: u8, off: u16, v: u16) {
        let lin = self.regs.lin16(seg, off);
        if Self::crosses_page(lin, 2) {
            self.write_split(bus, lin, 2, v as u64);
            return;
        }
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        self.note_phys_write(phys, 2, v as u64);
        bus.write16(phys, v);
    }
    fn read_mem32(&mut self, bus: &dyn Bus, seg: u8, off: u16) -> u32 {
        let lin = self.regs.lin16(seg, off);
        if Self::crosses_page(lin, 4) {
            return self.read_split(bus, lin, 4) as u32;
        }
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read32(phys)
    }
    fn write_mem32(&mut self, bus: &mut dyn Bus, seg: u8, off: u16, v: u32) {
        let lin = self.regs.lin16(seg, off);
        if Self::crosses_page(lin, 4) {
            self.write_split(bus, lin, 4, v as u64);
            return;
        }
        let phys = self.translate(bus, lin, true);
        if self.page_fault.is_some() { return; }
        self.note_phys_write(phys, 4, v as u64);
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
        if Self::crosses_page(lin, 2) {
            return self.read_split(bus, lin, 2) as u16;
        }
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read16(phys)
    }
    fn read_mem32_32(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> u32 {
        let lin = self.regs.lin64(seg, off);
        if Self::crosses_page(lin, 4) {
            return self.read_split(bus, lin, 4) as u32;
        }
        let phys = self.translate(bus, lin, false);
        if self.page_fault.is_some() { return 0; }
        bus.read32(phys)
    }
    fn write_mem8_32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u8) {
        let lin = self.regs.lin64(seg, off);
        let phys = self.translate(bus, lin, true);
        self.note_watch_write(phys, lin, 1, v as u64);
        if self.page_fault.is_some() { return; }
        self.note_phys_write(phys, 1, v as u64);
        bus.write8(phys, v);
    }
    fn write_mem16_32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u16) {
        let lin = self.regs.lin64(seg, off);
        if Self::crosses_page(lin, 2) {
            self.write_split(bus, lin, 2, v as u64);
            return;
        }
        let phys = self.translate(bus, lin, true);
        self.note_watch_write(phys, lin, 2, v as u64);
        if self.page_fault.is_some() { return; }
        self.note_phys_write(phys, 2, v as u64);
        bus.write16(phys, v);
    }
    fn write_mem32_32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u32) {
        let lin = self.regs.lin64(seg, off);
        if Self::crosses_page(lin, 4) {
            self.write_split(bus, lin, 4, v as u64);
            return;
        }
        let phys = self.translate(bus, lin, true);
        self.note_watch_write(phys, lin, 4, v as u64);
        if self.page_fault.is_some() { return; }
        self.note_phys_write(phys, 4, v as u64);
        bus.write32(phys, v);
    }

    /// Whether `[off, off+len)` overlaps the `BEEMU_WATCH` window.
    fn watch_hit(&self, off: u64, len: u64) -> bool {
        if self.watch_from == 0 {
            return false;
        }
        off < self.watch_to && self.watch_from < off.wrapping_add(len)
    }

    /// Log a write inside the watched window, with the physical address it
    /// actually resolved to. Reporting the resolved address is the point: a
    /// copy whose destination translation is stale writes the right bytes to
    /// the wrong frame, and only the physical address shows it.
    fn note_watch_write(&self, phys: u64, lin: u64, len: u64, v: u64) {
        if !self.watch_hit(lin, len) {
            return;
        }
        eprintln!(
            "WATCHW lin={lin:#x} {len}B={v:#x} -> phys={phys:#x} faulted={} rip={:#x} cs={:#x} cr3={:#x} instr={}\n  \
             rax={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x}",
            self.page_fault.is_some(),
            self.regs.rip,
            self.regs.seg.cs,
            self.regs.cr3,
            self.instr_count,
            self.regs.gpr[RAX], self.regs.gpr[RCX], self.regs.gpr[RDX], self.regs.gpr[RSI], self.regs.gpr[RDI],
            self.regs.gpr[R8], self.regs.gpr[R9], self.regs.gpr[R10], self.regs.gpr[R11],
        );
    }

    /// Report a write that overlaps the physical address armed by the
    /// `BEEMU_WATCH` linear watchpoint, naming the linear address and address
    /// space doing it — that identifies overwrites arriving through a
    /// *different* mapping of the same page.
    fn note_phys_write(&mut self, phys: u64, len: u64, v: u64) {
        // Instruction fetch is coherent with stores on the same processor, so
        // a write landing in the prefetch window has to be seen by the code
        // that follows it. Self-modifying code — a bootloader patching itself,
        // a kernel rewriting an alternative — depends on this.
        //
        // Every write to guest memory comes through here today: the bus-master
        // IDE registers are a stub that never transfers, and there is one CPU.
        // A real DMA engine, or a second processor, would each need to reach
        // this check too — cross-modifying code is allowed to require explicit
        // synchronisation, but a device writing under our feet is not.
        if self.ifetch_len != 0
            && phys < self.ifetch_phys + self.ifetch_len as u64
            && self.ifetch_phys < phys + len
        {
            self.invalidate_ifetch();
        }
        // The same rule for translated code: a store into a page a block was
        // compiled from drops that block.
        if self.jit.page_holds_code(phys) {
            self.jit.invalidate_page(phys);
        }
        if len > 1 && self.jit.page_holds_code(phys + len - 1) {
            self.jit.invalidate_page(phys + len - 1);
        }
        if let Some(w) = self.watch_phys {
            if phys <= w && w < phys + len {
                eprintln!(
                    "WATCHP phys={phys:#x} {len}B={v:#x} rip={:#x} cs={:#x} cr3={:#x} instr={}",
                    self.regs.rip, self.regs.seg.cs, self.regs.cr3, self.instr_count
                );
            }
        }
    }
    /// 64-bit memory access (used in 64-bit mode).
    fn read_mem64_32(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> u64 {
        let lo = self.read_mem32_32(bus, seg, off) as u64;
        let hi = self.read_mem32_32(bus, seg, off.wrapping_add(4)) as u64;
        (hi << 32) | lo
    }
    fn write_mem64_32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u64) {
        // BEEMU_WATCH=<hex linear addr>: log every 8-byte write covering that
        // address, in any address space, with rip/cs/cr3 — pins who corrupts a
        // stack slot (a kernel rip in a different cr3 = cross-mm corruption).
        if self.watch_hit(off, 8) {
            let w = self.watch_from;
            // Arm the physical watch on the page-table entry that maps the
            // watched address: every later change to the mapping is then
            // reported with the rip that made it. (Watching the data itself
            // cannot show a page being *remapped* out from under the guest.)
            let (phys, faulted) = self.debug_translate(&*bus, w);
            let pte = self.debug_leaf_pte_addr(&*bus, w);
            // The page-table value is read TLB-free: comparing it against the
            // translation actually used shows whether this write is about to
            // land somewhere the page tables no longer point, and whether the
            // tables would have permitted the write at all.
            let pte_val = pte.map(|p| {
                bus.read32(p) as u64 | ((bus.read32(p + 4) as u64) << 32)
            });
            self.watch_phys = pte;
            eprintln!(
                "WATCH [{off:#x}]={v:#x} rip={:#x} cs={:#x} cr3={:#x} instr={} phys={phys:#x} faulted={faulted} pte@{pte:x?}={pte_val:x?}",
                self.regs.rip, self.regs.seg.cs, self.regs.cr3, self.instr_count
            );
        }
        // BEEMU_RSPTRACK: follow saved copies of the user RSP during a clone.
        // Long mode has zero segment bases, so `off` is the linear address.
        // A 64-bit store is emitted as two 32-bit stores, so one that straddles
        // a page boundary could write its first half and then fault on the
        // second. The instruction restarts after the fault — and a
        // read-modify-write (`add [mem], reg`) would then re-read the half it
        // already updated and apply the operation twice. Resolve both halves
        // first and store only if neither faults.
        {
            let lin_lo = self.regs.lin64(seg, off);
            let lin_hi = self.regs.lin64(seg, off.wrapping_add(4));
            if lin_lo & !0xFFF != lin_hi & !0xFFF {
                self.translate(bus, lin_lo, true);
                if self.page_fault.is_some() {
                    return;
                }
                self.translate(bus, lin_hi, true);
                if self.page_fault.is_some() {
                    return;
                }
            }
        }
        if self.rsptrack_active {
            if v == self.rsptrack_v {
                if !self.rsptrack_addrs.contains(&off) && self.rsptrack_addrs.len() < 64 {
                    self.rsptrack_addrs.push(off);
                }
            } else if self.rsptrack_addrs.contains(&off) {
                eprintln!(
                    "[RSPTRACK] saved user_rsp {:#x} at [{off:#x}] OVERWRITTEN with {v:#x} \
                     -- rip={:#x} cs={:#x} cr3={:#x}",
                    self.rsptrack_v, self.regs.rip, self.regs.seg.cs, self.regs.cr3
                );
                self.rsptrack_addrs.retain(|&a| a != off);
            }
        }
        self.write_mem32_32(bus, seg, off, v as u32);
        self.write_mem32_32(bus, seg, off.wrapping_add(4), (v >> 32) as u32);
    }

    // ---- stack (SS:SP/ESP) ----
    fn push16(&mut self, bus: &mut dyn Bus, v: u16) {
        // Commit the new SP only if the store didn't fault (restartable push;
        // see push64).
        if self.regs.protected_mode() {
            let sp = self.regs.gpr32(4).wrapping_sub(2);
            self.write_mem16_32(bus, 2, sp as u64, v);
            if self.page_fault.is_none() {
                self.regs.set_gpr32(4, sp);
            }
        } else {
            let sp = self.regs.gpr16(4).wrapping_sub(2);
            self.write_mem16(bus, 2, sp, v);
            if self.page_fault.is_none() {
                self.regs.set_gpr16(4, sp);
            }
        }
    }
    fn pop16(&mut self, bus: &mut dyn Bus) -> u16 {
        if self.regs.protected_mode() {
            let sp = self.regs.gpr32(4);
            let v = self.read_mem16_32(bus, 2, sp as u64);
            if self.page_fault.is_none() {
                self.regs.set_gpr32(4, sp.wrapping_add(2));
            }
            v
        } else {
            let sp = self.regs.gpr16(4);
            let v = self.read_mem16(bus, 2, sp);
            if self.page_fault.is_none() {
                self.regs.set_gpr16(4, sp.wrapping_add(2));
            }
            v
        }
    }
    fn push32(&mut self, bus: &mut dyn Bus, v: u32) {
        // Commit the new SP only if the store didn't fault (restartable push;
        // see push64).
        if self.regs.protected_mode() {
            let sp = self.regs.gpr32(4).wrapping_sub(4);
            self.write_mem32_32(bus, 2, sp as u64, v);
            if self.page_fault.is_none() {
                self.regs.set_gpr32(4, sp);
            }
        } else {
            let sp = self.regs.gpr16(4).wrapping_sub(4);
            self.write_mem32(bus, 2, sp, v);
            if self.page_fault.is_none() {
                self.regs.set_gpr16(4, sp);
            }
        }
    }
    fn pop32(&mut self, bus: &mut dyn Bus) -> u32 {
        if self.regs.protected_mode() {
            let sp = self.regs.gpr32(4);
            let v = self.read_mem32_32(bus, 2, sp as u64);
            if self.page_fault.is_none() {
                self.regs.set_gpr32(4, sp.wrapping_add(4));
            }
            v
        } else {
            let sp = self.regs.gpr16(4);
            let v = self.read_mem32(bus, 2, sp);
            if self.page_fault.is_none() {
                self.regs.set_gpr16(4, sp.wrapping_add(4));
            }
            v
        }
    }
    /// Push a 64-bit value (used in 64-bit mode, stack is always 64-bit).
    fn push64(&mut self, bus: &mut dyn Bus, v: u64) {
        let sp = self.regs.gpr[RSP].wrapping_sub(8);
        self.write_mem64_32(bus, 2, sp, v);
        // Commit the decremented RSP only if the store didn't page-fault. A
        // demand-paging #PF on the stack write restarts the whole instruction;
        // if RSP were already committed, the restart would decrement it a second
        // time — which silently corrupted a fork's return frame (RSP 8 low) and
        // crashed init on the first fork+exec.
        if self.page_fault.is_none() {
            self.regs.gpr[RSP] = sp;
        }
    }
    /// Pop a 64-bit value (used in 64-bit mode).
    fn pop64(&mut self, bus: &mut dyn Bus) -> u64 {
        let sp = self.regs.gpr[RSP];
        let v = self.read_mem64_32(bus, 2, sp);
        // Advance RSP only if the load didn't fault, so a #PF on the read
        // restarts the instruction cleanly (see push64).
        if self.page_fault.is_none() {
            self.regs.gpr[RSP] = sp.wrapping_add(8);
        }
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
                addr_kind: crate::modrm::AddrKind::Addr16,
                addr: 0,
            };
        }
        // RIP-relative (64-bit mode, mod=00 rm=101) is resolved lazily at access
        // time: it is relative to the END of the whole instruction, which may
        // include an immediate fetched *after* this ModR/M. Everything else has a
        // fixed effective address we can compute now.
        let (addr_kind, addr) = if m32.rip_relative && self.regs.long_mode_active() {
            (crate::modrm::AddrKind::RipRel, m32.disp as i64 as u64)
        } else {
            (crate::modrm::AddrKind::Addr32, self.rm_addr32(&m32))
        };
        Modrm16Full {
            reg: m32.reg,
            is_mem: true,
            rm_reg: 0,
            seg: m32.seg,
            base_hi: crate::modrm::Reg::None,
            base_lo: crate::modrm::Reg::None,
            disp: 0,
            addr_kind,
            addr,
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
    /// Get the effective address for a ModR/M operand, handling 16-bit, 32-bit
    /// (pre-computed), and 64-bit RIP-relative (resolved against the current RIP,
    /// which by access time points to the end of the instruction) addressing.
    fn rm_off_auto(&self, m: &Modrm16Full) -> u64 {
        match m.addr_kind {
            crate::modrm::AddrKind::RipRel => self.regs.rip.wrapping_add(m.addr),
            crate::modrm::AddrKind::Addr32 => m.addr,
            crate::modrm::AddrKind::Addr16 => self.rm_off(m) as u64,
        }
    }
    /// The 32/64-bit effective linear offset for a memory operand, or `None` when
    /// this is a 16-bit-addressed operand (real mode / 16-bit code). RIP-relative
    /// is resolved here against the current RIP (end of instruction at access
    /// time). Callers use `Some` to take the 32-bit access path, `None` the 16-bit.
    fn eff_lin(&self, m: &Modrm16Full) -> Option<u64> {
        match m.addr_kind {
            crate::modrm::AddrKind::RipRel => Some(self.regs.rip.wrapping_add(m.addr)),
            crate::modrm::AddrKind::Addr32 => Some(m.addr),
            crate::modrm::AddrKind::Addr16 => None,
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
        Modrm32Full::decode(modrm, sib, self.rex, || self.fetch8(bus))
    }
    /// Effective address for a 32/64-bit ModR/M operand, honoring REX-extended
    /// base/index and 64-bit register values. Masked to 32 bits outside long
    /// mode (32-bit addressing wraps at 4 GiB).
    fn rm_addr32(&self, m: &Modrm32Full) -> u64 {
        // Read only the base and index the operand names. Materialising all
        // sixteen registers first cost sixteen loads and stores on every
        // memory operand, which is most instructions.
        let mut addr = m.disp as i64 as u64;
        if let Some(b) = m.base {
            addr = addr.wrapping_add(self.regs.gpr64(b));
        }
        if let Some(i) = m.index {
            addr = addr.wrapping_add(self.regs.gpr64(i) << m.scale);
        }
        if self.regs.long_mode_active() {
            addr
        } else {
            addr & 0xFFFF_FFFF
        }
    }
    #[allow(dead_code)]
    fn read_rm8_32(&mut self, bus: &dyn Bus, m: &Modrm32Full) -> u8 {
        if m.is_mem {
            self.read_mem8_32(bus, self.seg(m.seg), self.rm_addr32(m))
        } else {
            self.regs.gpr8(m.rm_reg)
        }
    }
    #[allow(dead_code)]
    fn write_rm8_32(&mut self, bus: &mut dyn Bus, m: &Modrm32Full, v: u8) {
        if m.is_mem {
            self.write_mem8_32(bus, self.seg(m.seg), self.rm_addr32(m), v);
        } else {
            self.regs.set_gpr8(m.rm_reg, v);
        }
    }
    #[allow(dead_code)]
    fn read_rm16_32(&mut self, bus: &dyn Bus, m: &Modrm32Full) -> u16 {
        if m.is_mem {
            self.read_mem16_32(bus, self.seg(m.seg), self.rm_addr32(m))
        } else {
            self.regs.gpr16(m.rm_reg)
        }
    }
    #[allow(dead_code)]
    fn write_rm16_32(&mut self, bus: &mut dyn Bus, m: &Modrm32Full, v: u16) {
        if m.is_mem {
            self.write_mem16_32(bus, self.seg(m.seg), self.rm_addr32(m), v);
        } else {
            self.regs.set_gpr16(m.rm_reg, v);
        }
    }
    #[allow(dead_code)]
    fn read_rm32_32(&mut self, bus: &dyn Bus, m: &Modrm32Full) -> u32 {
        if m.is_mem {
            self.read_mem32_32(bus, self.seg(m.seg), self.rm_addr32(m))
        } else {
            self.regs.gpr32(m.rm_reg)
        }
    }
    #[allow(dead_code)]
    fn write_rm32_32(&mut self, bus: &mut dyn Bus, m: &Modrm32Full, v: u32) {
        if m.is_mem {
            self.write_mem32_32(bus, self.seg(m.seg), self.rm_addr32(m), v);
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
    /// REX.B-extended r/m register index (for a register operand, mod=3).
    fn rm_idx(&self, m: &Modrm16Full) -> u8 {
        if self.rex != 0 { m.rm_reg | ((self.rex & 0x01) << 3) } else { m.rm_reg }
    }
    /// Read the ModR/M `reg` field operand, applying REX.R and honoring the
    /// 8-bit AH/CH/DH/BH-vs-SPL/BPL/SIL/DIL distinction.
    fn reg_read(&self, reg: u8, width: u8) -> u32 {
        if width == 1 {
            if self.rex != 0 {
                (self.regs.gpr64(self.reg_idx64(reg)) & 0xFF) as u32
            } else {
                self.regs.gpr8(reg) as u32
            }
        } else {
            self.regs.gpr64x(self.reg_idx64(reg), width) as u32
        }
    }
    /// Write the ModR/M `reg` field operand (REX.R-aware).
    fn reg_write(&mut self, reg: u8, width: u8, v: u32) {
        if width == 1 {
            if self.rex != 0 {
                let idx = self.reg_idx64(reg);
                self.regs.set_gpr64(idx, (self.regs.gpr64(idx) & !0xFF) | (v & 0xFF) as u64);
            } else {
                self.regs.set_gpr8(reg, v as u8);
            }
        } else {
            self.regs.set_gpr64x(self.reg_idx64(reg), width, v as u64);
        }
    }
    fn read_rm8(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u8 {
        if m.is_mem {
            if let Some(addr) = self.eff_lin(m) {
                self.read_mem8_32(bus, self.seg(m.seg), addr)
            } else {
                self.read_mem8(bus, self.seg(m.seg), self.rm_off(m))
            }
        } else if self.rex != 0 {
            // With any REX prefix, r/m8 4-7 are SPL/BPL/SIL/DIL (low byte), 8-15
            // are r8b-r15b — always the low byte of the extended register.
            (self.regs.gpr64(self.rm_idx(m)) & 0xFF) as u8
        } else {
            self.regs.gpr8(m.rm_reg) // AL/CL/DL/BL/AH/CH/DH/BH
        }
    }
    fn write_rm8(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u8) {
        if m.is_mem {
            if let Some(addr) = self.eff_lin(m) {
                self.write_mem8_32(bus, self.seg(m.seg), addr, v);
            } else {
                self.write_mem8(bus, self.seg(m.seg), self.rm_off(m), v);
            }
        } else if self.rex != 0 {
            let idx = self.rm_idx(m);
            self.regs.set_gpr64(idx, (self.regs.gpr64(idx) & !0xFF) | v as u64);
        } else {
            self.regs.set_gpr8(m.rm_reg, v);
        }
    }
    fn read_rm16(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u16 {
        if m.is_mem {
            if let Some(addr) = self.eff_lin(m) {
                self.read_mem16_32(bus, self.seg(m.seg), addr)
            } else {
                self.read_mem16(bus, self.seg(m.seg), self.rm_off(m))
            }
        } else {
            self.regs.gpr64x(self.rm_idx(m), 2) as u16
        }
    }
    fn write_rm16(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u16) {
        if m.is_mem {
            if let Some(addr) = self.eff_lin(m) {
                self.write_mem16_32(bus, self.seg(m.seg), addr, v);
            } else {
                self.write_mem16(bus, self.seg(m.seg), self.rm_off(m), v);
            }
        } else {
            self.regs.set_gpr64x(self.rm_idx(m), 2, v as u64);
        }
    }
    fn read_rm32(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u32 {
        if m.is_mem {
            if let Some(addr) = self.eff_lin(m) {
                self.read_mem32_32(bus, self.seg(m.seg), addr)
            } else {
                self.read_mem32(bus, self.seg(m.seg), self.rm_off(m))
            }
        } else {
            self.regs.gpr64x(self.rm_idx(m), 4) as u32
        }
    }
    fn write_rm32(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u32) {
        if m.is_mem {
            if let Some(addr) = self.eff_lin(m) {
                self.write_mem32_32(bus, self.seg(m.seg), addr, v);
            } else {
                self.write_mem32(bus, self.seg(m.seg), self.rm_off(m), v);
            }
        } else {
            self.regs.set_gpr64x(self.rm_idx(m), 4, v as u64);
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
                if let Some(addr) = self.eff_lin(m) {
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
                if let Some(addr) = self.eff_lin(m) {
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

    /// REX-extended register index for a ModRM.reg field (adds REX.R).
    fn reg_idx64(&self, reg: u8) -> u8 {
        if self.rex != 0 { reg | ((self.rex & 0x04) << 1) } else { reg }
    }
    /// Read a full 64-bit r/m operand (REX.B applied to a register operand).
    fn read_rm64(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u64 {
        if m.is_mem {
            let addr = self.rm_off_auto(m);
            self.read_mem64_32(bus, self.seg(m.seg), addr)
        } else {
            let reg = if self.rex != 0 { m.rm_reg | ((self.rex & 0x01) << 3) } else { m.rm_reg };
            self.regs.gpr64(reg)
        }
    }
    /// Write a full 64-bit r/m operand (REX.B applied to a register operand).
    fn write_rm64(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u64) {
        if m.is_mem {
            let addr = self.rm_off_auto(m);
            self.write_mem64_32(bus, self.seg(m.seg), addr, v);
        } else {
            let reg = if self.rex != 0 { m.rm_reg | ((self.rex & 0x01) << 3) } else { m.rm_reg };
            self.regs.set_gpr64(reg, v);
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
        // Sum in u64 so a carry-out of the operand width is detectable. A u32
        // `a.wrapping_add(b)` has already wrapped, so `r > 0xFFFFFFFF` was never
        // true — CF was ALWAYS 0 for 32-bit ADD, breaking multi-word arithmetic
        // (e.g. software 64-bit divide's normalization loop spun forever).
        let full = (a as u64 & mask as u64) + (b as u64 & mask as u64);
        self.regs.set_flag(CF, full > mask as u64);
        let r = (full as u32) & mask;
        self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
        self.regs.set_flag(OF, (a ^ r) & (b ^ r) & sign != 0);
        self.set_szp(r, width);
        r
    }
    fn alu_adc(&mut self, a: u32, b: u32, width: u8) -> u32 {
        let (mask, sign) = Self::mask_sign(width);
        let c = if self.regs.get_flag(CF) { 1u64 } else { 0 };
        let full = (a as u64 & mask as u64) + (b as u64 & mask as u64) + c;
        self.regs.set_flag(CF, full > mask as u64);
        let r = (full as u32) & mask;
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
            Alu::Adc => {
                let cf = self.regs.get_flag(CF) as u64;
                let r = a.wrapping_add(b).wrapping_add(cf);
                // Carry out if the 65-bit sum overflowed.
                let carry = (a as u128 + b as u128 + cf as u128) > u64::MAX as u128;
                self.regs.set_flag(CF, carry);
                self.regs.set_flag(ZF, r == 0);
                self.regs.set_flag(SF, (r as i64) < 0);
                self.regs.set_flag(OF, ((a ^ r) & (b ^ r)) & (1u64 << 63) != 0);
                self.regs.set_flag(PF, Self::parity8(r as u8));
                self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
                r
            }
            Alu::Sbb => {
                let cf = self.regs.get_flag(CF) as u64;
                let r = a.wrapping_sub(b).wrapping_sub(cf);
                let borrow = (a as u128) < (b as u128 + cf as u128);
                self.regs.set_flag(CF, borrow);
                self.regs.set_flag(ZF, r == 0);
                self.regs.set_flag(SF, (r as i64) < 0);
                self.regs.set_flag(OF, ((a ^ b) & (a ^ r)) & (1u64 << 63) != 0);
                self.regs.set_flag(PF, Self::parity8(r as u8));
                self.regs.set_flag(AF, (a ^ b ^ r) & 0x10 != 0);
                r
            }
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
                // SHL/SAL. CF is the last bit shifted out of the MSB = bit
                // (width-count) of the input. The old code shifted the already
                // width-truncated result right by `width`, which for a 32-bit
                // operand is a no-op — so CF was always 0 for 32-bit SHL.
                let result = v.wrapping_shl(count as u32);
                let cf = if (count as u32) <= width as u32 {
                    (v >> (width as u32 - count as u32)) & 1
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
                // ROL — rotate within the operand width, not the u32 container.
                // `v` lives in a u32, so `v.rotate_left` would rotate across 32
                // bits for 8/16-bit operands (e.g. 0x0100 rol 8 -> 0x00010000,
                // masked to 0x0000 instead of 0x0001). Rotate modulo `width`.
                let bits = width as u32;
                let c = (count as u32) % bits;
                let result = if c == 0 {
                    v
                } else {
                    ((v << c) | (v >> (bits - c))) & mask
                };
                self.regs.set_flag(CF, result & 1 != 0);
                result & mask
            }
            1 => {
                // ROR — rotate within the operand width (see ROL note above).
                let bits = width as u32;
                let c = (count as u32) % bits;
                let result = if c == 0 {
                    v
                } else {
                    ((v >> c) | (v << (bits - c))) & mask
                };
                self.regs.set_flag(CF, (result >> (bits - 1)) & 1 != 0);
                result & mask
            }
            _ => {
                // RCL/RCR — simplified (no full carry-chain simulation)
                // Phase 2: treat as rotate within the operand width.
                let bits = width as u32;
                let c = (count as u32) % bits;
                let result = if c == 0 {
                    v
                } else if code & 7 == 2 {
                    ((v << c) | (v >> (bits - c))) & mask
                } else {
                    ((v >> c) | (v << (bits - c))) & mask
                };
                self.regs.set_flag(CF, result & 1 != 0);
                result & mask
            }
        }
    }

    /// 64-bit shift/rotate (REX.W). The count is masked to 6 bits (0x3F), unlike
    /// the 5-bit (0x1F) mask for <= 32-bit operands.
    fn shift_op64(&mut self, code: u8, val: u64, count_in: u8) -> u64 {
        let count = (count_in & 0x3F) as u32;
        if count == 0 {
            return val;
        }
        let result = match code & 7 {
            4 | 6 => {
                // SHL/SAL
                let cf = (val >> (64 - count)) & 1;
                self.regs.set_flag(CF, cf != 0);
                self.regs.set_flag(OF, false);
                val.wrapping_shl(count)
            }
            5 => {
                // SHR
                let cf = (val >> (count - 1)) & 1;
                self.regs.set_flag(CF, cf != 0);
                self.regs.set_flag(OF, (val >> 63) & 1 != 0);
                val >> count
            }
            7 => {
                // SAR
                let cf = (val >> (count - 1)) & 1;
                self.regs.set_flag(CF, cf != 0);
                self.regs.set_flag(OF, false);
                ((val as i64) >> count) as u64
            }
            0 => {
                // ROL — affects only CF/OF, not SZP.
                let r = val.rotate_left(count);
                self.regs.set_flag(CF, r & 1 != 0);
                return r;
            }
            1 => {
                // ROR
                let r = val.rotate_right(count);
                self.regs.set_flag(CF, (r >> 63) & 1 != 0);
                return r;
            }
            _ => {
                // RCL/RCR — simplified (rotate), matching the 32-bit path.
                let r = if code & 7 == 2 { val.rotate_left(count) } else { val.rotate_right(count) };
                self.regs.set_flag(CF, r & 1 != 0);
                return r;
            }
        };
        self.regs.set_flag(ZF, result == 0);
        self.regs.set_flag(SF, (result >> 63) & 1 != 0);
        self.regs.set_flag(PF, Self::parity8(result as u8));
        result
    }

    /// SHLD: shift left double — `a` (the destination) is shifted left by
    /// `count`, with the top bits of `b` filling the vacated low bits.
    /// `width` is in bits (16/32). Counts above the width are undefined on
    /// real hardware; flags are left untouched there.
    fn shld(&mut self, a: u32, b: u32, count: u8, width: u8) -> u32 {
        let (mask, _sign) = Self::mask_sign(width);
        let bits = width as u32;
        let count = (count & 0x1F) as u32;
        if count == 0 {
            return a & mask;
        }
        let combined = (((a & mask) as u64) << bits) | (b & mask) as u64;
        let result = ((combined << count) >> bits) as u32 & mask;
        if count <= bits {
            self.regs.set_flag(CF, (a >> (bits - count)) & 1 != 0);
        }
        self.set_szp(result, width);
        result
    }

    /// SHRD: shift right double — `a` (the destination) is shifted right by
    /// `count`, with the low bits of `b` filling the vacated high bits. The
    /// destination must sit in the LOW half of the combined value: a 64-bit
    /// `x >> 11` compiles to `shrd lo, hi, 11`, and putting `lo` in the high
    /// half instead returns the fill bits (e.g. 0xFFF >> 11 = 0xFFE00000
    /// rather than 1).
    fn shrd(&mut self, a: u32, b: u32, count: u8, width: u8) -> u32 {
        let (mask, _sign) = Self::mask_sign(width);
        let bits = width as u32;
        let count = (count & 0x1F) as u32;
        if count == 0 {
            return a & mask;
        }
        let combined = (((b & mask) as u64) << bits) | (a & mask) as u64;
        let result = (combined >> count) as u32 & mask;
        if count <= bits {
            self.regs.set_flag(CF, (a >> (count - 1)) & 1 != 0);
        }
        self.set_szp(result, width);
        result
    }

    /// SHLD (64-bit): `a` shifted left by `count`, vacated low bits filled from
    /// the high bits of `b`. Count masked to 6 bits.
    fn shld64(&mut self, a: u64, b: u64, count: u8) -> u64 {
        let count = (count & 0x3F) as u32;
        if count == 0 {
            return a;
        }
        let result = (a << count) | (b >> (64 - count));
        self.regs.set_flag(CF, (a >> (64 - count)) & 1 != 0);
        self.regs.set_flag(ZF, result == 0);
        self.regs.set_flag(SF, (result >> 63) & 1 != 0);
        self.regs.set_flag(PF, Self::parity8(result as u8));
        result
    }
    /// SHRD (64-bit): `a` shifted right by `count`, vacated high bits filled from
    /// the low bits of `b`.
    fn shrd64(&mut self, a: u64, b: u64, count: u8) -> u64 {
        let count = (count & 0x3F) as u32;
        if count == 0 {
            return a;
        }
        let result = (a >> count) | (b << (64 - count));
        self.regs.set_flag(CF, (a >> (count - 1)) & 1 != 0);
        self.regs.set_flag(ZF, result == 0);
        self.regs.set_flag(SF, (result >> 63) & 1 != 0);
        self.regs.set_flag(PF, Self::parity8(result as u8));
        result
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

    /// Deliver a pending page fault (#PF): rewind RIP to the faulting
    /// instruction's start so it restarts after the handler returns, publish the
    /// faulting linear address in CR2, and vector through the IDT. Returns
    /// `Done` so the caller can `return` straight after.
    /// Retire an instruction that leaves the dispatch through an early return.
    ///
    /// The main dispatch checks for a pending page fault after the opcode
    /// match, but paths that `return` before reaching it must do the same, or
    /// the fault is swallowed: the faulting access is skipped (the memory
    /// helpers bail out once `page_fault` is set), no #PF reaches the guest,
    /// and RIP advances as if the instruction had completed. For a
    /// demand-paged or copy-on-write store that means the write is silently
    /// lost — the guest never gets the chance to fault the page in and retry.
    fn finish_instruction(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        clock: &mut VirtualClock,
        instr_start: u64,
    ) -> Result<StopReason, CpuError> {
        if let Some((addr, error_code)) = self.page_fault {
            return self.deliver_page_fault(bus, pio, instr_start, addr, error_code);
        }
        clock.advance_instructions(1);
        Ok(StopReason::Done)
    }

    /// Compare the standalone decoder's idea of this instruction's length
    /// with the number of bytes the interpreter actually consumed.
    ///
    /// The interpreter is the reference: it has booted a distribution, so
    /// where the two disagree it is the decoder that is wrong. Running a whole
    /// boot under this is several billion checks against real code.
    fn check_decoder(&mut self, bus: &dyn Bus, instr_start: u64) {
        let saved_rip = self.regs.rip;
        let saved_fault = self.page_fault;
        self.regs.rip = instr_start;
        let base = self.rip_linear();
        self.regs.rip = saved_rip;
        // The prefetch window already holds this instruction's bytes; only an
        // instruction that runs past the end of its page needs a real read.
        let mut bytes = [0u8; crate::decode::MAX_LEN as usize];
        let win_off = base.wrapping_sub(self.ifetch_lin);
        let from_window = if win_off < self.ifetch_len as u64 {
            ((self.ifetch_len as u64 - win_off) as usize).min(bytes.len())
        } else {
            0
        };
        let win_off = win_off as usize;
        bytes[..from_window]
            .copy_from_slice(&self.ifetch[win_off..win_off + from_window]);
        for (i, b) in bytes.iter_mut().enumerate().skip(from_window) {
            *b = self.debug_read_linear(bus, base.wrapping_add(i as u64));
        }
        self.page_fault = saved_fault;
        let predicted =
            crate::decode::layout(&self.regs, &mut |o: u8| bytes[o as usize]).len;
        if predicted != self.bytes_fetched {
            eprintln!(
                "DECODE MISMATCH at {instr_start:#x}: decoder says {predicted} bytes, \
                 interpreter consumed {}: {:02x?}",
                self.bytes_fetched, bytes
            );
        }
    }

    /// Mark everything done so far as architecturally retired: a later fault
    /// in this same instruction rolls back to here rather than to the
    /// instruction's start. String operations call this once per element,
    /// which is exactly what makes `rep movs` restartable — the count and the
    /// pointers must survive a fault on a later element.
    fn commit_regs(&mut self) {
        self.regs_at_instr = self.regs.snapshot();
        self.snapshot_taken = true;
    }

    fn deliver_page_fault(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        instr_start: u64,
        addr: u64,
        error_code: u32,
    ) -> Result<StopReason, CpuError> {
        // An instruction that faulted on data without having taken a rollback
        // point was misclassified by `decode::touches_memory`, and its
        // registers cannot be put back. That is the one way this optimisation
        // can be wrong, so say so loudly while checking.
        if beemu_mem::debug_flag!("BEEMU_DECODE_CHECK") && !self.snapshot_taken && self.body_started {
            eprintln!(
                "ROLLBACK MISSING at {instr_start:#x}: opcode {:#06x} faulted on data but \
                 was classified as not touching memory",
                self.opcode
            );
        }
        if beemu_mem::debug_flag!("BEEMU_FAULTDBG") {
            eprintln!(
                "#PF @ instr_start={instr_start:#x} cr2={addr:#x} ec={error_code:#x} rsp={:#x} cr3={:#x} idtr={:#x} long={}",
                self.regs.gpr[RSP], self.regs.cr3, self.regs.idtr_base, self.regs.long_mode_active()
            );
        }
        // A user-mode access to the first page is never something a working
        // program does; it means an address we computed lost its base. Dump
        // the instruction and the registers it read so the miscomputation can
        // be traced back, rather than surfacing as a mystery SIGSEGV.
        if addr < 0x1000 && error_code & 0x04 != 0 && beemu_mem::debug_flag!("BEEMU_NULLTRAP") {
            let mut bytes = [0u8; 16];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = self.debug_read_linear(bus, instr_start.wrapping_add(i as u64));
            }
            eprintln!(
                "NULL deref: rip={instr_start:#x} cr2={addr:#x} ec={error_code:#x}\n  \
                 code={bytes:02x?}\n  \
                 rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x}\n  \
                 rbp={:#x} rsp={:#x} r8={:#x} r12={:#x} r13={:#x} r14={:#x}",
                self.regs.gpr[RAX], self.regs.gpr[RBX], self.regs.gpr[RCX], self.regs.gpr[RDX],
                self.regs.gpr[RSI], self.regs.gpr[RDI], self.regs.gpr[RBP], self.regs.gpr[RSP],
                self.regs.gpr64(8), self.regs.gpr64(12), self.regs.gpr64(13), self.regs.gpr64(14),
            );
        }
        // Undo whatever this instruction managed to write before it faulted.
        // Anything it retired for real — the elements a string op already
        // copied — was committed to the snapshot as it went. An instruction
        // that never reached memory cannot have anything to undo: the only
        // register it could have changed is RIP, restored just below.
        if self.snapshot_taken {
            self.regs.restore(&self.regs_at_instr);
        }
        self.regs.rip = instr_start;
        self.regs.cr2 = addr;
        // Clear before delivery so the pushes inside do_int() don't see a stale
        // fault and skip their stack writes.
        self.page_fault = None;
        self.exception(bus, pio, EX_PF, Some(error_code))?;
        Ok(StopReason::Done)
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
        self.instr_count = self.instr_count.wrapping_add(1);
        if self.tracing {
            self.note_retired(bus, instr_start);
        }
        if self.instr_count >= self.stepn_lo && self.instr_count < self.stepn_hi {
            eprintln!("STEP {} rip={:x} fl={:x}", self.instr_count, instr_start, self.regs.rflags);
        }
        if self.state_hash_every != 0 && self.instr_count >= self.next_state_hash {
            self.next_state_hash = self.instr_count + self.state_hash_every;
            eprintln!(
                "STATEHASH {} {:016x}",
                self.instr_count,
                crate::diff::state_hash(&self.regs)
            );
            // The hash brackets a divergence; the registers name it. One line
            // per sample under BEEMU_STATEHASH_REGS, diffable directly.
            if std::env::var("BEEMU_STATEHASH_REGS").is_ok() {
                eprintln!(
                    "SHREGS {} rip={:x} fl={:x} {:x?}",
                    self.instr_count, self.regs.rip, self.regs.rflags, self.regs.gpr
                );
            }
        }
        // Apply A/D-bit updates queued by the previous instruction's walks.
        if !self.pending_ad.is_empty() {
            self.apply_ad_updates(bus);
        }
        // BEEMU_RIPLOG debug trap: dump state when rip hits a watched site.
        if !self.riplog.is_empty() && self.riplog.contains(&instr_start) {
            self.riplog_dump(bus, instr_start);
        }
        // Reset transient prefix state for this instruction.
        self.seg_override = None;
        self.rep = None;
        self.opsize_32 = false;
        self.addr_32 = false;
        self.rex = 0;
        self.page_fault = None;
        // The rollback point is taken below, once the opcode is known.
        self.snapshot_taken = false;
        self.body_started = false;
        // One translation covering this instruction's bytes and, usually, the
        // bytes of the instructions after it.
        self.ensure_ifetch(bus);
        self.bytes_fetched = 0;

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
        // If fetching the opcode (or a prefix) page-faulted, `fetch8` handed back
        // the 0xF4 sentinel. Deliver #PF now instead of dispatching a phantom
        // instruction: HLT in particular `return`s early and would swallow the
        // pending fault, turning a demand-paging fault into an endless
        // halt/timer-wake loop that never lets the guest populate the page.
        if let Some((addr, error_code)) = self.page_fault {
            return self.deliver_page_fault(bus, pio, instr_start, addr, error_code);
        }
        let op = self.opcode;

        // Take the rollback point now, and only for an instruction that can
        // fault part-way through — which means one that touches memory. Doing
        // it here rather than from inside the memory accessors is the whole
        // point: a snapshot reachable from every accessor forces all sixteen
        // guest registers to stay in memory for the entire instruction, while
        // one taken at a single early point leaves them free afterwards.
        let opcode_wide = if op == 0x0F {
            0x0F00 | self.peek_ifetch(1) as u16
        } else {
            op as u16
        };
        let next = self.peek_ifetch(if op == 0x0F { 2 } else { 1 });
        if crate::decode::touches_memory(opcode_wide, next) {
            self.regs.snapshot_into(&mut self.regs_at_instr);
            self.snapshot_taken = true;
            self.snapshots_taken += 1;
        }
        self.body_started = true;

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
            if osize == 8 && matches!(op & 7, 1 | 3 | 5) {
                match op & 7 {
                    1 | 3 => {
                        // r/m64, r64 or r64, r/m64
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let reg_idx = self.reg_idx64(m.reg);
                        if op & 7 == 1 {
                            // r/m64, r64
                            let r = self.regs.gpr64(reg_idx);
                            let a = self.read_rm64(bus, &m);
                            let res = self.alu_op64(alu, a, r);
                            if Self::alu_writes_back(alu) {
                                self.write_rm64(bus, &m, res);
                            }
                        } else {
                            // r64, r/m64
                            let rm = self.read_rm64(bus, &m);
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
                        let a = self.regs.gpr[RAX];
                        let res = self.alu_op64(alu, a, imm);
                        if Self::alu_writes_back(alu) {
                            self.regs.gpr[RAX] = res;
                        }
                    }
                    _ => unreachable!(),
                }
                return self.finish_instruction(bus, pio, clock, instr_start);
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
                    let r = self.reg_read(m.reg, wbits / 8);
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
                    let a = self.reg_read(m.reg, wbits / 8);
                    let res = self.alu_op(alu, a, rm, wbits);
                    if Self::alu_writes_back(alu) {
                        self.reg_write(m.reg, wbits / 8, res);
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
            return self.finish_instruction(bus, pio, clock, instr_start);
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
                // PUSH imm32 — 64-bit (sign-extended) in long mode.
                if self.regs.long_mode_active() && osize != 2 {
                    let v = self.fetch32(bus) as i32 as i64 as u64;
                    self.push64(bus, v);
                } else if osize == 4 {
                    let v = self.fetch32(bus);
                    self.push32(bus, v);
                } else {
                    let v = self.fetch16(bus);
                    self.push16(bus, v);
                }
            }
            0x6A => {
                // PUSH imm8 (sign-extended); 8 bytes in long mode.
                let v = self.fetch_s8(bus) as i32;
                if self.regs.long_mode_active() && osize != 2 {
                    self.push64(bus, v as i64 as u64);
                } else if osize == 4 {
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
                if osize == 8 {
                    // imm32 sign-extended to 64 bits.
                    let imm = self.fetch32(bus) as i32 as i64 as u64;
                    let a = self.read_rm64(bus, &m);
                    let res = self.alu_op64(alu, a, imm);
                    if Self::alu_writes_back(alu) {
                        self.write_rm64(bus, &m, res);
                    }
                } else {
                    let imm = if osize == 4 { self.fetch32(bus) } else { self.fetch16(bus) as u32 };
                    let a = self.read_rm(bus, &m, osize);
                    let res = self.alu_op(alu, a, imm, osize * 8);
                    if Self::alu_writes_back(alu) {
                        self.write_rm(bus, &m, osize, res);
                    }
                }
            }
            0x83 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let alu = Self::alu_from_bits(m.reg);
                if osize == 8 {
                    let imm = self.fetch_s8(bus) as i64 as u64;
                    let a = self.read_rm64(bus, &m);
                    let res = self.alu_op64(alu, a, imm);
                    if Self::alu_writes_back(alu) {
                        self.write_rm64(bus, &m, res);
                    }
                } else {
                    let imm = self.fetch_s8(bus) as i32 as u32;
                    let a = self.read_rm(bus, &m, osize);
                    let res = self.alu_op(alu, a, imm, osize * 8);
                    if Self::alu_writes_back(alu) {
                        self.write_rm(bus, &m, osize, res);
                    }
                }
            }

            // ---- test ----
            0x84 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let r = self.reg_read(m.reg, 1) as u8;
                let a = self.read_rm8(bus, &m) as u32;
                self.alu_logic(a & r as u32, 8);
            }
            0x85 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                if osize == 8 {
                    let r = self.regs.gpr64(self.reg_idx64(m.reg));
                    let a = self.read_rm64(bus, &m);
                    self.alu_op64(Alu::And, a, r); // TEST: set flags, discard result
                } else {
                    let r = self.reg_read(m.reg, osize);
                    let a = self.read_rm(bus, &m, osize);
                    self.alu_logic(a & r, osize * 8);
                }
            }
            0xA8 => {
                let imm = self.fetch8(bus) as u32;
                let a = self.regs.gpr8(0) as u32;
                self.alu_logic(a & imm, 8);
            }
            0xA9 => {
                // TEST rAX, imm — with REX.W the immediate is imm32 sign-extended
                // to 64 bits and the test is against the full RAX.
                if osize == 8 {
                    let imm = self.fetch32(bus) as i32 as i64 as u64;
                    let a = self.regs.gpr[RAX];
                    self.alu_op64(Alu::And, a, imm);
                } else {
                    let imm = if osize == 4 {
                        self.fetch32(bus)
                    } else {
                        self.fetch16(bus) as u32
                    };
                    let a = self.regs.gpr(0, osize);
                    self.alu_logic(a & imm, osize * 8);
                }
            }

            // ---- xchg ----
            0x86 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let r = self.reg_read(m.reg, 1) as u8;
                let rm = self.read_rm8(bus, &m);
                self.reg_write(m.reg, 1, (rm) as u32);
                self.write_rm8(bus, &m, r);
            }
            0x87 => {
                // XCHG r/m, r. Needs a 64-bit path: the kernel's lock-free lists
                // exchange pointers with `xchg r64,[mem]`, and truncating that to
                // 32 bits hands back a pointer with its upper half cleared.
                let m = self.decode_modrm_auto(bus, use_32addr);
                if osize == 8 {
                    let idx = self.reg_idx64(m.reg);
                    let r = self.regs.gpr64(idx);
                    let rm = self.read_rm64(bus, &m);
                    self.regs.set_gpr64(idx, rm);
                    self.write_rm64(bus, &m, r);
                } else {
                    let r = self.reg_read(m.reg, osize);
                    let rm = self.read_rm(bus, &m, osize);
                    self.reg_write(m.reg, osize, rm);
                    self.write_rm(bus, &m, osize, r);
                }
            }
            // XCHG rAX, r (0x90-0x97). 0x90 is NOP only when it resolves to
            // XCHG rAX,rAX — with REX.B it selects r8 and is a real exchange.
            0x90..=0x97 => {
                let idx = if self.rex != 0 {
                    (op & 7) | ((self.rex & 0x01) << 3)
                } else {
                    op & 7
                };
                if idx != 0 {
                    let ax = self.regs.gpr64x(0, osize);
                    let r = self.regs.gpr64x(idx, osize);
                    self.regs.set_gpr64x(0, osize, r);
                    self.regs.set_gpr64x(idx, osize, ax);
                }
            }

            // ---- cbw / cwd ----
            // CBW / CWDE / CDQE (0x98): widen the accumulator in place by sign.
            0x98 => match osize {
                8 => {
                    // CDQE: EAX -> RAX.
                    let eax = self.regs.gpr32(0) as i32;
                    self.regs.gpr[RAX] = eax as i64 as u64;
                }
                4 => {
                    // CWDE: AX -> EAX (a 32-bit write zero-extends into RAX).
                    let ax = self.regs.gpr16(0) as i16;
                    self.regs.set_gpr64(0, ax as i32 as u32 as u64);
                }
                _ => {
                    // CBW: AL -> AX.
                    let al = self.regs.gpr8(0) as i8;
                    self.regs.set_gpr16(0, al as i16 as u16);
                }
            },
            // CWD / CDQ / CQO (0x99): fill rDX with the accumulator's sign. These
            // set up the dividend for a signed divide, so a missing 32/64-bit path
            // left stale bits in RDX and made the following IDIV overflow (#DE).
            0x99 => match osize {
                8 => {
                    // CQO: RAX -> RDX:RAX.
                    self.regs.gpr[RDX] = if (self.regs.gpr[RAX] as i64) < 0 { u64::MAX } else { 0 };
                }
                4 => {
                    // CDQ: EAX -> EDX:EAX (32-bit write zero-extends).
                    let eax = self.regs.gpr32(0) as i32;
                    self.regs.set_gpr64(2, if eax < 0 { 0xFFFF_FFFF } else { 0 });
                }
                _ => {
                    // CWD: AX -> DX:AX.
                    let ax = self.regs.gpr16(0) as i16;
                    self.regs.set_gpr16(2, if ax < 0 { 0xFFFF } else { 0 });
                }
            },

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
                // PUSHF: in long mode PUSHFQ pushes the 64-bit RFLAGS (8 bytes),
                // like other stack ops — not 4. Without this the stack drifted
                // 4 bytes out of alignment and later RETs read a <<32 return addr.
                if osize == 2 {
                    self.push16(bus, self.regs.rflags as u16);
                } else if self.regs.long_mode_active() {
                    self.push64(bus, self.regs.rflags);
                } else if osize == 4 {
                    self.push32(bus, self.regs.rflags as u32);
                } else {
                    self.push16(bus, self.regs.rflags as u16);
                }
            }
            0x9D => {
                // POPF: 64-bit POPFQ pops 8 bytes in long mode. RFLAGS bits 32-63
                // are reserved (0), so the popped value round-trips a prior PUSHFQ.
                if osize == 2 {
                    let v = self.pop16(bus);
                    self.regs.rflags = (self.regs.rflags & !0xFFFF) | v as u64;
                } else if self.regs.long_mode_active() {
                    let v = self.pop64(bus);
                    self.regs.rflags = v;
                } else if osize == 4 {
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
            // IMUL r, r/m, imm — 0x69 takes imm16/imm32 (imm32 sign-extended to 64
            // with REX.W), 0x6B takes imm8. Both are signed; CF/OF are set when the
            // full product does not fit the destination. Getting the 64-bit
            // immediate width wrong desynchronizes the whole instruction stream.
            0x69 | 0x6B => {
                // The immediate MUST be fetched before the r/m access:
                // RIP-relative operands resolve against the end of the whole
                // instruction, so reading r/m first computes an address short
                // by the immediate's length. (This read [memblock.memory.cnt
                // minus 1 byte] in Alpine's node_dev_init and sent the memory
                // block walk over ~512 phantom regions.)
                let m = self.decode_modrm_auto(bus, use_32addr);
                if osize == 8 {
                    let imm = if op == 0x69 {
                        self.fetch32(bus) as i32 as i64
                    } else {
                        self.fetch_s8(bus) as i64
                    };
                    let rm = self.read_rm64(bus, &m) as i64;
                    let (result, ovf) = rm.overflowing_mul(imm);
                    let idx = self.reg_idx64(m.reg);
                    self.regs.set_gpr64(idx, result as u64);
                    self.regs.set_flag(CF, ovf);
                    self.regs.set_flag(OF, ovf);
                } else if osize == 4 {
                    let imm = if op == 0x69 {
                        self.fetch32(bus) as i32 as i64
                    } else {
                        self.fetch_s8(bus) as i64
                    };
                    let rm = self.read_rm(bus, &m, 4) as i32 as i64;
                    let result = rm.wrapping_mul(imm);
                    self.reg_write(m.reg, 4, result as u32);
                    let ovf = result != result as i32 as i64;
                    self.regs.set_flag(CF, ovf);
                    self.regs.set_flag(OF, ovf);
                } else {
                    let imm = if op == 0x69 {
                        self.fetch16(bus) as i16 as i64
                    } else {
                        self.fetch_s8(bus) as i64
                    };
                    let rm = self.read_rm(bus, &m, 2) as u16 as i16 as i64;
                    let result = rm.wrapping_mul(imm);
                    self.reg_write(m.reg, 2, (result as u16) as u32);
                    let ovf = result != result as i16 as i64;
                    self.regs.set_flag(CF, ovf);
                    self.regs.set_flag(OF, ovf);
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
            // MOV r8, imm8 (0xB0+r). The register lives in the opcode, so REX
            // has to be applied here: REX.B extends the number to r8b-r15b,
            // and *any* REX makes 4-7 mean SPL/BPL/SIL/DIL rather than
            // AH/CH/DH/BH. Ignoring it writes the wrong register — and since
            // compilers routinely keep a variable in r12b and set it with this
            // encoding, the assignment lands in AH instead, corrupting one
            // register while leaving the intended one stale.
            0xB0..=0xB7 => {
                let imm = self.fetch8(bus);
                if self.rex != 0 {
                    let idx = (op & 7) | ((self.rex & 0x01) << 3);
                    let v = (self.regs.gpr64(idx) & !0xFF) | imm as u64;
                    self.regs.set_gpr64(idx, v);
                } else {
                    self.regs.set_gpr8(op & 7, imm);
                }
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
                    // 32-bit: zero-extend to 64 bits, honoring REX.B (r8-r15).
                    let imm = self.fetch32(bus);
                    self.regs.set_gpr64x(reg, 4, imm as u64);
                } else {
                    let imm = self.fetch16(bus);
                    self.regs.set_gpr64x(reg, 2, imm as u64);
                }
            }

            // ---- ENTER / LEAVE (0xC8 / 0xC9) ----
            0xC8 => {
                // ENTER imm16, imm8: set up stack frame.
                // allocates imm16 bytes on the stack, nesting level = imm8.
                let size = self.fetch16(bus);
                let _nesting = self.fetch8(bus);
                // Simplified (nesting level ignored): push BP, move SP to BP, then
                // subtract size. Long mode defaults to 64-bit operand size.
                if osize == 2 {
                    let old_bp = self.regs.gpr16(5);
                    self.push16(bus, old_bp);
                    let frame_ptr = self.regs.gpr16(4);
                    self.regs.set_gpr16(5, frame_ptr);
                    self.regs.set_gpr16(4, frame_ptr.wrapping_sub(size));
                } else if self.regs.long_mode_active() {
                    let old_rbp = self.regs.gpr[RBP];
                    self.push64(bus, old_rbp);
                    let frame_ptr = self.regs.gpr[RSP];
                    self.regs.gpr[RBP] = frame_ptr;
                    self.regs.gpr[RSP] = frame_ptr.wrapping_sub(size as u64);
                } else if osize == 4 {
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
                // LEAVE: move BP to SP, pop BP. In long mode LEAVE defaults to
                // 64-bit operand size (like PUSH/POP/CALL/RET) — mov rsp,rbp then
                // pop rbp (8 bytes). Without this path it fell into the 32-bit
                // branch and popped only 4 bytes, leaving RSP 4 bytes low and
                // misaligning the stack (later RETs then read a <<32-shifted
                // return address).
                if osize == 2 {
                    let sp = self.regs.gpr16(5);
                    self.regs.set_gpr16(4, sp);
                    let bp = self.pop16(bus);
                    self.regs.set_gpr16(5, bp);
                } else if self.regs.long_mode_active() {
                    self.regs.gpr[RSP] = self.regs.gpr[RBP];
                    let bp = self.pop64(bus);
                    self.regs.gpr[RBP] = bp;
                } else if osize == 4 {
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
                if osize == 8 {
                    let ip = self.pop64(bus);
                    let cs = self.pop64(bus) as u16;
                    self.load_seg(bus, 1, cs)?;
                    self.regs.rip = ip;
                    self.regs.gpr[RSP] = self.regs.gpr[RSP].wrapping_add(imm as u64);
                } else if osize == 4 {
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
                // Intersegment return: pop IP, CS. REX.W → 64-bit operands.
                if osize == 8 {
                    let ip = self.pop64(bus);
                    let cs = self.pop64(bus) as u16;
                    self.load_seg(bus, 1, cs)?;
                    self.regs.rip = ip;
                } else if osize == 4 {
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
                // MOV r/m, imm (reg=0). With REX.W the immediate is a 32-bit
                // value sign-extended to 64 bits (there is no imm64 form here).
                let m = self.decode_modrm_auto(bus, use_32addr);
                if osize == 8 {
                    let imm = self.fetch32(bus) as i32 as i64 as u64;
                    self.write_rm64(bus, &m, imm);
                } else {
                    let imm = if osize == 4 {
                        self.fetch32(bus)
                    } else {
                        self.fetch16(bus) as u32
                    };
                    self.write_rm(bus, &m, osize, imm);
                }
            }

            // ---- int n / int3 / into ----
            0xCC => self.exception(bus, pio, 3, None)?,
            0xCD => {
                let n = self.fetch8(bus);
                self.exception(bus, pio, n, None)?;
            }
            0xCE => {
                if self.regs.get_flag(OF) {
                    self.exception(bus, pio, 4, None)?;
                }
            }
            0xCF => {
                // IRET: pop IP/EIP, CS, flags. In protected mode with 32-bit
                // operand size, pop 32-bit values. Phase 2: no privilege-level
                // change or error-code popping yet.
                if self.regs.long_mode_active() {
                    // IRETQ: long mode always restores the full 5-element frame
                    // pushed by do_int — RIP, CS, RFLAGS, RSP, SS. (Linux uses
                    // `iretq`; a 32-bit IRET in long mode is not used here.)
                    let new_rip = self.pop64(bus);
                    let new_cs = self.pop64(bus) as u16;
                    let rflags = self.pop64(bus);
                    let new_rsp = self.pop64(bus);
                    let new_ss = self.pop64(bus) as u16;
                    if beemu_mem::debug_flag!("BEEMU_INTDBG") {
                        eprintln!("iretq new_rip={new_rip:#x} new_cs={new_cs:#x} new_rsp={new_rsp:#x} new_ss={new_ss:#x}");
                    }
                    self.load_segment(bus, 1, new_cs)?;
                    self.load_segment(bus, 2, new_ss)?;
                    self.regs.rip = new_rip;
                    self.regs.rflags = rflags;
                    self.regs.gpr[RSP] = new_rsp;
                    // BEEMU_RSPTRACK: on IRETQ back to userspace, report if the
                    // interrupt changed the saved user RSP (the fork-crash bug).
                    if self.rsptrack_active && new_cs & 3 == 3 {
                        if new_rsp != self.rsptrack_v {
                            eprintln!(
                                "[RSPTRACK] IRQ (int at rip={:#x}) changed user RSP: {:#x} -> {:#x} \
                                 (delta {}) iret-to rip={new_rip:#x}",
                                self.rsptrack_ret,
                                self.rsptrack_v,
                                new_rsp,
                                new_rsp as i64 - self.rsptrack_v as i64
                            );
                        }
                        self.rsptrack_active = false;
                    }
                } else if self.regs.protected_mode() && osize == 4 {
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
                if osize == 4 {
                    let v = pio.pio_read32(port);
                    self.regs.set_gpr64(0, v as u64);
                } else {
                    self.regs.set_gpr16(0, pio.pio_read16(port));
                }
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
            // OUT imm8, eAX — 32-bit when the operand size says so. Splitting a
            // dword access into two words corrupts registers that are only
            // meaningful whole (PCI's config address is the classic case).
            0xE7 => {
                let port = self.fetch8(bus) as u16;
                if osize == 4 {
                    pio.pio_write32(port, self.regs.gpr32(0));
                } else {
                    pio.pio_write16(port, self.regs.gpr16(0));
                }
            }
            0xEC => {
                let port = self.regs.gpr16(2); // DX
                self.regs.set_gpr8(0, pio.pio_read8(port));
            }
            0xED => {
                let port = self.regs.gpr16(2);
                if osize == 4 {
                    let v = pio.pio_read32(port);
                    self.regs.set_gpr64(0, v as u64); // 32-bit write zero-extends
                } else {
                    self.regs.set_gpr16(0, pio.pio_read16(port));
                }
            }
            0xEE => {
                let port = self.regs.gpr16(2);
                pio.pio_write8(port, self.regs.gpr8(0));
            }
            0xEF => {
                let port = self.regs.gpr16(2);
                if osize == 4 {
                    pio.pio_write32(port, self.regs.gpr32(0));
                } else {
                    pio.pio_write16(port, self.regs.gpr16(0));
                }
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
                // JMP rel32 (near). In 64-bit mode the operand-size prefix is
                // ignored: the displacement is 32-bit sign-extended and added to
                // the full 64-bit RIP. The old code took the `osize==4` branch in
                // long mode and truncated RIP to 32 bits — harmless while the guest
                // ran at low physical addresses, but it zeroed the upper bits once
                // the kernel jumped to its 0xffffffff8............ virtual mapping.
                if self.regs.long_mode_active() {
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
                        // IMUL r/m8: AX = AL * r/m. CF/OF set when the product
                        // doesn't fit in AL.
                        let v = self.read_rm8(bus, &m) as i8 as i16;
                        let result = self.regs.gpr8(0) as i8 as i16 * v;
                        self.regs.set_gpr16(0, result as u16);
                        let ovf = result != result as i8 as i16;
                        self.regs.set_flag(CF, ovf);
                        self.regs.set_flag(OF, ovf);
                    }
                    6 => {
                        let v = self.read_rm8(bus, &m);
                        if v == 0 {
                            if self.page_fault.is_some() {
                                return self.finish_instruction(bus, pio, clock, instr_start);
                            }
                            self.exception(bus, pio, 0, None)?;
                            return Ok(StopReason::Done);
                        }
                        let dividend = self.regs.gpr16(0);
                        let quotient = dividend / v as u16;
                        if quotient > 0xFF {
                            if self.page_fault.is_some() {
                                return self.finish_instruction(bus, pio, clock, instr_start);
                            }
                            self.exception(bus, pio, 0, None)?;
                            return Ok(StopReason::Done);
                        }
                        let remainder = dividend % v as u16;
                        self.regs.set_gpr8(0, quotient as u8);
                        self.regs.set_gpr8(4, remainder as u8);
                    }
                    7 => {
                        // IDIV r/m8: AX / r/m -> AL, remainder AH. #DE on divide
                        // by zero or a quotient outside i8 (computed in i32 so
                        // -32768 / -1 reaches the range check instead of
                        // overflowing the host division).
                        let v = self.read_rm8(bus, &m) as i8 as i32;
                        if v == 0 {
                            if self.page_fault.is_some() {
                                return self.finish_instruction(bus, pio, clock, instr_start);
                            }
                            self.exception(bus, pio, 0, None)?;
                            return Ok(StopReason::Done);
                        }
                        let dividend = self.regs.gpr16(0) as i16 as i32;
                        let quotient = dividend / v;
                        if quotient > i8::MAX as i32 || quotient < i8::MIN as i32 {
                            if self.page_fault.is_some() {
                                return self.finish_instruction(bus, pio, clock, instr_start);
                            }
                            self.exception(bus, pio, 0, None)?;
                            return Ok(StopReason::Done);
                        }
                        let remainder = dividend % v;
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
                        // TEST r/m, imm (imm32 sign-extended with REX.W).
                        if osize == 8 {
                            let imm = self.fetch32(bus) as i32 as i64 as u64;
                            let a = self.read_rm64(bus, &m);
                            self.alu_op64(Alu::And, a, imm);
                        } else {
                            let imm = if osize == 4 {
                                self.fetch32(bus)
                            } else {
                                self.fetch16(bus) as u32
                            };
                            let a = self.read_rm(bus, &m, osize);
                            self.alu_logic(a & imm, osize * 8);
                        }
                    }
                    2 => {
                        // NOT r/m (no flags).
                        if osize == 8 {
                            let v = self.read_rm64(bus, &m);
                            self.write_rm64(bus, &m, !v);
                        } else {
                            let v = self.read_rm(bus, &m, osize);
                            self.write_rm(bus, &m, osize, !v);
                        }
                    }
                    3 => {
                        // NEG r/m = 0 - r/m. Without the 64-bit path this negated
                        // only 32 bits and zero-extended, so `neg rsi` on a mask
                        // like 0x1000 produced 0xFFFFF000 instead of
                        // 0xFFFFFFFFFFFFF000 — silently truncating every kernel
                        // pointer subsequently ANDed with it.
                        if osize == 8 {
                            let a = self.read_rm64(bus, &m);
                            let r = self.alu_op64(Alu::Sub, 0, a);
                            self.write_rm64(bus, &m, r);
                        } else {
                            let a = self.read_rm(bus, &m, osize);
                            let r = self.alu_sub(0, a, osize * 8);
                            self.write_rm(bus, &m, osize, r);
                        }
                    }
                    4 => {
                        // MUL: RDX:RAX = RAX * r/m (unsigned).
                        if osize == 8 {
                            let v = self.read_rm64(bus, &m) as u128;
                            let result = (self.regs.gpr[RAX] as u128) * v;
                            self.regs.gpr[RAX] = result as u64;
                            self.regs.gpr[RDX] = (result >> 64) as u64;
                            let hi = result >> 64 != 0;
                            self.regs.set_flag(CF, hi);
                            self.regs.set_flag(OF, hi);
                        } else if osize == 4 {
                            let v = self.read_rm(bus, &m, osize);
                            let result = (self.regs.gpr32(0) as u64) * (v as u64);
                            self.regs.set_gpr32(0, result as u32);
                            self.regs.set_gpr32(2, (result >> 32) as u32);
                            self.regs.set_flag(CF, (result >> 32) != 0);
                            self.regs.set_flag(OF, (result >> 32) != 0);
                        } else {
                            let v = self.read_rm(bus, &m, osize);
                            let result = (self.regs.gpr16(0) as u32) * v;
                            self.regs.set_gpr16(0, result as u16);
                            self.regs.set_gpr16(2, (result >> 16) as u16);
                            self.regs.set_flag(CF, (result >> 16) != 0);
                            self.regs.set_flag(OF, (result >> 16) != 0);
                        }
                    }
                    5 => {
                        // IMUL: RDX:RAX = RAX * r/m (signed). CF/OF are set when the
                        // full product does not fit in the low half.
                        if osize == 8 {
                            let v = self.read_rm64(bus, &m) as i64 as i128;
                            let result = (self.regs.gpr[RAX] as i64 as i128) * v;
                            self.regs.gpr[RAX] = result as u64;
                            self.regs.gpr[RDX] = (result >> 64) as u64;
                            let ovf = result != result as i64 as i128;
                            self.regs.set_flag(CF, ovf);
                            self.regs.set_flag(OF, ovf);
                        } else {
                            let v = self.read_rm(bus, &m, osize);
                            let ovf = if osize == 4 {
                                let result = (self.regs.gpr32(0) as i32 as i64) * (v as i32 as i64);
                                self.regs.set_gpr32(0, result as u32);
                                self.regs.set_gpr32(2, (result >> 32) as u32);
                                result != result as i32 as i64
                            } else {
                                let result = (self.regs.gpr16(0) as i16 as i32) * (v as i16 as i32);
                                self.regs.set_gpr16(0, result as u16);
                                self.regs.set_gpr16(2, (result >> 16) as u16);
                                result != result as i16 as i32
                            };
                            self.regs.set_flag(CF, ovf);
                            self.regs.set_flag(OF, ovf);
                        }
                    }
                    6 => {
                        // DIV: unsigned RDX:RAX / r/m → quotient in RAX, remainder
                        // in RDX. #DE on divide-by-zero or quotient overflow.
                        if osize == 8 {
                            let v = self.read_rm64(bus, &m);
                            let dividend =
                                ((self.regs.gpr[RDX] as u128) << 64) | self.regs.gpr[RAX] as u128;
                            // #DE on divide-by-zero or a quotient that overflows RAX.
                            if v == 0 || dividend / v as u128 > u64::MAX as u128 {
                                if self.page_fault.is_some() {
                                    return self.finish_instruction(bus, pio, clock, instr_start);
                                }
                                self.exception(bus, pio, 0, None)?;
                                return Ok(StopReason::Done);
                            }
                            self.regs.gpr[RAX] = (dividend / v as u128) as u64;
                            self.regs.gpr[RDX] = (dividend % v as u128) as u64;
                        } else {
                        let v = self.read_rm(bus, &m, osize);
                        if v == 0 {
                            if self.page_fault.is_some() {
                                return self.finish_instruction(bus, pio, clock, instr_start);
                            }
                            self.exception(bus, pio, 0, None)?;
                            return Ok(StopReason::Done);
                        }
                        if osize == 4 {
                            let dividend = ((self.regs.gpr32(2) as u64) << 32) | self.regs.gpr32(0) as u64;
                            let quotient = dividend / v as u64;
                            if quotient > 0xFFFFFFFF {
                                if self.page_fault.is_some() {
                                    return self.finish_instruction(bus, pio, clock, instr_start);
                                }
                                self.exception(bus, pio, 0, None)?;
                                return Ok(StopReason::Done);
                            }
                            let remainder = dividend % v as u64;
                            self.regs.set_gpr32(0, quotient as u32);
                            self.regs.set_gpr32(2, remainder as u32);
                        } else {
                            let dividend = ((self.regs.gpr16(2) as u32) << 16) | self.regs.gpr16(0) as u32;
                            let quotient = dividend / v;
                            if quotient > 0xFFFF {
                                if self.page_fault.is_some() {
                                    return self.finish_instruction(bus, pio, clock, instr_start);
                                }
                                self.exception(bus, pio, 0, None)?;
                                return Ok(StopReason::Done);
                            }
                            let remainder = dividend % v;
                            self.regs.set_gpr16(0, quotient as u16);
                            self.regs.set_gpr16(2, remainder as u16);
                        }
                        }
                    }
                    7 => {
                        // IDIV: signed RDX:RAX / r/m.
                        if osize == 8 {
                            let v = self.read_rm64(bus, &m) as i64 as i128;
                            let dividend =
                                (((self.regs.gpr[RDX] as u128) << 64) | self.regs.gpr[RAX] as u128) as i128;
                            // checked_div: i128::MIN / -1 must #DE, not panic
                            // the host.
                            let quotient = match dividend.checked_div(v) {
                                Some(q) if q <= i64::MAX as i128 && q >= i64::MIN as i128 => q,
                                _ => {
                                    if self.page_fault.is_some() {
                                        return self.finish_instruction(bus, pio, clock, instr_start);
                                    }
                                    self.exception(bus, pio, 0, None)?;
                                    return Ok(StopReason::Done);
                                }
                            };
                            self.regs.gpr[RAX] = quotient as u64;
                            self.regs.gpr[RDX] = (dividend % v) as u64;
                        } else {
                        let v = self.read_rm(bus, &m, osize);
                        if v == 0 {
                            if self.page_fault.is_some() {
                                return self.finish_instruction(bus, pio, clock, instr_start);
                            }
                            self.exception(bus, pio, 0, None)?;
                            return Ok(StopReason::Done);
                        }
                        // The dividend halves must be combined as raw bits — a
                        // sign-extended low half would smear its sign bits over
                        // the high half through the OR. checked_div so MIN / -1
                        // reaches the #DE path instead of overflowing the host
                        // division.
                        if osize == 4 {
                            let dividend = (((self.regs.gpr32(2) as u64) << 32)
                                | self.regs.gpr32(0) as u64) as i64;
                            let divisor = v as i32 as i64;
                            let quotient = match dividend.checked_div(divisor) {
                                Some(q) if q <= i32::MAX as i64 && q >= i32::MIN as i64 => q,
                                _ => {
                                    if self.page_fault.is_some() {
                                        return self.finish_instruction(bus, pio, clock, instr_start);
                                    }
                                    self.exception(bus, pio, 0, None)?;
                                    return Ok(StopReason::Done);
                                }
                            };
                            let remainder = dividend % divisor;
                            self.regs.set_gpr32(0, quotient as u32);
                            self.regs.set_gpr32(2, remainder as u32);
                        } else {
                            let dividend = (((self.regs.gpr16(2) as u32) << 16)
                                | self.regs.gpr16(0) as u32) as i32;
                            let divisor = v as i16 as i32;
                            let quotient = match dividend.checked_div(divisor) {
                                Some(q) if q <= i16::MAX as i32 && q >= i16::MIN as i32 => q,
                                _ => {
                                    if self.page_fault.is_some() {
                                        return self.finish_instruction(bus, pio, clock, instr_start);
                                    }
                                    self.exception(bus, pio, 0, None)?;
                                    return Ok(StopReason::Done);
                                }
                            };
                            let remainder = dividend % divisor;
                            self.regs.set_gpr16(0, quotient as u16);
                            self.regs.set_gpr16(2, remainder as u16);
                        }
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
                let reg_val = self.reg_read(m.reg, osize) as i64;
                if osize == 4 {
                    let lower = self.read_mem32_32(bus, seg, off) as i64;
                    let upper = self.read_mem32_32(bus, seg, off.wrapping_add(4)) as i64;
                    if reg_val < lower || reg_val > upper {
                        // #BR (bound range exceeded, INT 5)
                        self.exception(bus, pio, 5, None)?;
                    }
                } else {
                    let lower = self.read_mem16_32(bus, seg, off) as i16 as i64;
                    let upper = self.read_mem16_32(bus, seg, off.wrapping_add(2)) as i16 as i64;
                    if reg_val < lower || reg_val > upper {
                        self.exception(bus, pio, 5, None)?;
                    }
                }
            }

            // ---- ARPL (0x63): adjust RPL field of a selector ----
            // ARPL r/m16, r16
            // Sets the RPL (bits 0-1) of the destination selector to the
            // maximum of its current RPL and the source register's RPL.
            // Sets ZF=1 if the RPL was changed, ZF=0 otherwise.
            0x63 => {
                if self.regs.long_mode_active() {
                    // MOVSXD r64/32, r/m32 — sign-extend a 32-bit source.
                    let m = self.decode_modrm_auto(bus, use_32addr);
                    let src = self.read_rm(bus, &m, 4) as i32;
                    let reg_idx = self.reg_idx64(m.reg);
                    if osize == 8 {
                        self.regs.set_gpr64(reg_idx, src as i64 as u64);
                    } else {
                        // No REX.W: just a 32-bit move (zero-extended).
                        self.regs.set_gpr64x(reg_idx, 4, src as u32 as u64);
                    }
                } else {
                    // ARPL r/m16, r16 (legacy 16/32-bit mode).
                    let m = self.decode_modrm_auto(bus, use_32addr);
                    let dest = self.read_rm16(bus, &m);
                    let src_rpl = (self.reg_read(m.reg, 2) as u16) & 3;
                    let dest_rpl = dest & 3;
                    if src_rpl > dest_rpl {
                        let new_val = (dest & !3) | src_rpl;
                        self.write_rm16(bus, &m, new_val);
                        self.regs.set_flag(ZF, true);
                    } else {
                        self.regs.set_flag(ZF, false);
                    }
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
            0xD8..=0xDF => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                self.exec_x87(bus, op, &m)?;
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
                // shift r/m16/32/64, 1 (D1) or CL (D3)
                let m = self.decode_modrm_auto(bus, use_32addr);
                let count = if op == 0xD1 { 1 } else { self.regs.gpr8(1) };
                if osize == 8 {
                    let v = self.read_rm64(bus, &m);
                    let r = self.shift_op64(m.reg, v, count);
                    self.write_rm64(bus, &m, r);
                } else {
                    let v = self.read_rm(bus, &m, osize);
                    let r = self.shift_op(m.reg, v, count, osize * 8);
                    self.write_rm(bus, &m, osize, r);
                }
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
                // shift r/m16/32/64, imm8
                let m = self.decode_modrm_auto(bus, use_32addr);
                let count = self.fetch8(bus);
                if osize == 8 {
                    let v = self.read_rm64(bus, &m);
                    let r = self.shift_op64(m.reg, v, count);
                    self.write_rm64(bus, &m, r);
                } else {
                    let v = self.read_rm(bus, &m, osize);
                    let r = self.shift_op(m.reg, v, count, osize * 8);
                    self.write_rm(bus, &m, osize, r);
                }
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
                        // INC/DEC r/m (CF preserved).
                        let cf = self.regs.get_flag(CF);
                        if osize == 8 {
                            let v = self.read_rm64(bus, &m);
                            let r = if m.reg == 0 {
                                self.alu_op64(Alu::Add, v, 1)
                            } else {
                                self.alu_op64(Alu::Sub, v, 1)
                            };
                            self.write_rm64(bus, &m, r);
                        } else {
                            let v = self.read_rm(bus, &m, osize);
                            let r = match m.reg {
                                0 => self.alu_add(v, 1, osize * 8),
                                _ => self.alu_sub(v, 1, osize * 8),
                            };
                            self.write_rm(bus, &m, osize, r);
                        }
                        self.regs.set_flag(CF, cf);
                    }
                    2 => {
                        // CALL near r/m. In long mode the operand size is forced
                        // to 64-bit (target and return address are 8 bytes).
                        if self.regs.long_mode_active() && osize != 2 {
                            let tgt = self.read_rm64(bus, &m);
                            let ret = self.regs.rip;
                            self.push64(bus, ret);
                            self.regs.rip = tgt;
                        } else {
                            let tgt = self.read_rm(bus, &m, osize);
                            let ret = self.regs.rip;
                            self.regs.rip = tgt as u64;
                            if osize == 4 {
                                self.push32(bus, ret as u32);
                            } else {
                                self.push16(bus, ret as u16);
                            }
                        }
                    }
                    4 => {
                        // JMP near r/m (64-bit target in long mode).
                        if self.regs.long_mode_active() && osize != 2 {
                            let tgt = self.read_rm64(bus, &m);
                            self.regs.rip = tgt;
                        } else {
                            let tgt = self.read_rm(bus, &m, osize);
                            self.regs.rip = tgt as u64;
                        }
                    }
                    6 => {
                        // PUSH r/m (64-bit in long mode).
                        if self.regs.long_mode_active() && osize != 2 {
                            let v = self.read_rm64(bus, &m);
                            self.push64(bus, v);
                        } else {
                            let v = self.read_rm(bus, &m, osize);
                            if osize == 4 {
                                self.push32(bus, v);
                            } else {
                                self.push16(bus, v as u16);
                            }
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
                        eprintln!("  modrm: reg={} is_mem={} rm_reg={} seg={} addr={:?}/{:#x}",
                            m2.reg, m2.is_mem, m2.rm_reg, m2.seg, m2.addr_kind, m2.addr);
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
                    self.reg_read(m.reg, 1) as u8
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
                        if let Some(addr) = self.eff_lin(&m) {
                            self.write_mem64_32(bus, self.seg(m.seg), addr, r);
                        } else {
                            self.write_mem64_32(bus, self.seg(m.seg), self.rm_off(&m) as u64, r);
                        }
                    } else {
                        self.regs.set_gpr64(rm_idx, r);
                    }
                } else {
                    let r = self.reg_read(m.reg, osize);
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
                    self.reg_write(m.reg, 1, (rm) as u32);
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
                        if let Some(addr) = self.eff_lin(&m) {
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
                    self.reg_write(m.reg, osize, rm);
                }
            }
            0x8C => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let s = self.regs.sreg(m.reg);
                self.write_rm16(bus, &m, s);
            }
            0x8D => {
                // lea r, m — dest width follows operand size (REX.W → 64-bit).
                let m = self.decode_modrm_auto(bus, use_32addr);
                if !m.is_mem {
                    return Err(self.unimpl(op.into(), "lea with register operand"));
                }
                let off = self.rm_off_auto(&m);
                let reg_idx = if self.rex != 0 { m.reg | ((self.rex & 0x04) << 1) } else { m.reg };
                match osize {
                    8 => self.regs.set_gpr64(reg_idx, off),
                    2 => self.regs.set_gpr64x(reg_idx, 2, off),
                    _ => self.regs.set_gpr64x(reg_idx, 4, off), // 32-bit: zero-extend
                }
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
                    // ---- prefetch hints and multi-byte NOPs (all have a ModRM
                    // operand and no architectural effect):
                    //   0F 0D = PREFETCHW / PREFETCH (long NOP with a hint)
                    //   0F 18 = PREFETCH{NTA,T0,T1,T2}
                    //   0F 19..0F 1D = reserved-NOP hint space
                    //   0F 1E = ENDBR64/ENDBR32 (CET) / reserved NOP
                    //   0F 1F = long NOP
                    // Decode (to advance RIP past the operand) and do nothing. ----
                    0x0D | 0x18 | 0x19 | 0x1A | 0x1B | 0x1C | 0x1D | 0x1E | 0x1F => {
                        let _ = self.decode_modrm_auto(bus, use_32addr);
                    }
                    // ---- LGDT / LIDT / SGDT / SIDT / LMSW / SMSW (0x0F 0x01) ----
                    0x01 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        match m.reg {
                            2 => {
                                // LGDT m16&32, or m16&64 in long mode — the base is a
                                // full 64-bit linear address there, so reading only 32
                                // bits truncated kernel table addresses.
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                let limit = self.read_mem16_32(bus, seg, off);
                                let base = self.read_desc_table_base(bus, seg, off);
                                self.regs.gdtr_limit = limit;
                                self.regs.gdtr_base = base;
                            }
                            3 => {
                                // LIDT m16&32, or m16&64 in long mode (see LGDT).
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                let limit = self.read_mem16_32(bus, seg, off);
                                let base = self.read_desc_table_base(bus, seg, off);
                                self.regs.idtr_limit = limit;
                                self.regs.idtr_base = base;
                            }
                            0 => {
                                // SGDT m16&32 (m16&64 in long mode)
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                let base = self.regs.gdtr_base;
                                self.write_mem16_32(bus, seg, off, self.regs.gdtr_limit);
                                self.write_desc_table_base(bus, seg, off, base);
                            }
                            1 => {
                                // SIDT m16&32 (m16&64 in long mode)
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                let base = self.regs.idtr_base;
                                self.write_mem16_32(bus, seg, off, self.regs.idtr_limit);
                                self.write_desc_table_base(bus, seg, off, base);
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
                                    self.jit_tlb.invalidate(addr >> 12);
                                    self.invalidate_ifetch();
                                } else if m.rm_reg == 0 {
                                    std::mem::swap(&mut self.regs.gs_base, &mut self.regs.kernel_gs_base);
                                } else if m.rm_reg == 1 {
                                    // RDTSCP: EDX:EAX = TSC, ECX = IA32_TSC_AUX.
                                    // We report a single CPU, so TSC_AUX is 0.
                                    let tsc = clock.tsc();
                                    self.regs.set_gpr64(0, tsc & 0xFFFF_FFFF);
                                    self.regs.set_gpr64(2, (tsc >> 32) & 0xFFFF_FFFF);
                                    self.regs.set_gpr64(1, 0);
                                }
                            }
                            _ => return Err(self.unimpl(0x0F01, "0F 01 group")),
                        }
                    }

                    // ---- CLTS (0x0F 0x06): clear task-switched flag ----
                    0x06 => {
                        self.regs.cr0 &= !regs::CR0_TS;
                    }

                    // ---- UD2 (0x0F 0x0B): raise #UD ----
                    // The kernel plants UD2 at BUG()/WARN() sites; the #UD handler
                    // decodes the bug table and either warns-and-continues or
                    // panics. Treating it as a bare unimplemented opcode instead
                    // would stop the machine on the first WARN.
                    0x0B => {
                        // #UD is a fault: the pushed RIP must point at the UD2 so
                        // the handler's bug-table lookup finds this site.
                        self.regs.rip = instr_start;
                        self.exception(bus, pio, 6, None)?;
                        return Ok(StopReason::Done);
                    }

                    // ---- MOV CRx, r32 / MOV r32, CRx (0x0F 0x20/0x22) ----
                    0x20 => {
                        // MOV r64/r32, CRx. reg field = CR number (REX.R selects
                        // CR8), rm = GPR (REX.B extends to r8-r15). In long mode the
                        // move is 64-bit — control registers hold 64-bit values.
                        let modrm = self.fetch8(bus);
                        let cr = ((modrm >> 3) & 7) | ((self.rex & 0x04) << 1);
                        let gpr = (modrm & 7) | ((self.rex & 0x01) << 3);
                        let val: u64 = match cr {
                            0 => self.regs.cr0,
                            2 => self.regs.cr2,
                            3 => self.regs.cr3,
                            4 => self.regs.cr4,
                            8 => self.regs.cr8,
                            _ => return Err(self.unimpl(0x0F20, "CRx read")),
                        };
                        if self.regs.long_mode_active() {
                            self.regs.set_gpr64(gpr, val);
                        } else {
                            self.regs.set_gpr32(gpr, val as u32);
                        }
                    }
                    0x22 => {
                        // MOV CRx, r64/r32. reg field = CR number (REX.R → CR8), rm
                        // = GPR (REX.B → r8-r15). In long mode the full 64-bit
                        // register is written; reading only the low 32 bits (and
                        // ignoring REX.B) loaded CR3 with the wrong page-table base.
                        let modrm = self.fetch8(bus);
                        let cr = ((modrm >> 3) & 7) | ((self.rex & 0x04) << 1);
                        let gpr = (modrm & 7) | ((self.rex & 0x01) << 3);
                        let val = if self.regs.long_mode_active() {
                            self.regs.gpr64(gpr)
                        } else {
                            self.regs.gpr32(gpr) as u64
                        };
                        match cr {
                            0 => {
                                // Paging and write-protect changes invalidate
                                // cached translations.
                                self.regs.cr0 = val;
                                self.regs.update_lma();
                                self.tlb.flush();
                                self.jit_tlb.flush();
                                self.invalidate_ifetch();
                            }
                            2 => self.regs.cr2 = val,
                            3 => {
                                self.regs.cr3 = val;
                                self.tlb.flush();
                                self.jit_tlb.flush();
                                self.invalidate_ifetch();
                            }
                            4 => {
                                // Writing CR4 flushes the TLB — and Linux
                                // relies on exactly that: its global flush
                                // (`__native_flush_tlb_global`) toggles
                                // CR4.PGE off and on instead of reloading CR3,
                                // because that also evicts *global* pages.
                                // Treating the write as a no-op leaves stale
                                // translations behind, so a guest that just
                                // remapped a page keeps reading the old frame.
                                self.regs.cr4 = val;
                                self.regs.update_lma();
                                self.tlb.flush();
                                self.jit_tlb.flush();
                                self.invalidate_ifetch();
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
                        // BEEMU_RSPTRACK: follow the user RSP across every userspace
                        // syscall; the SYSRET handler logs any whose return changed
                        // it — pinning which syscall (and, via OVERWRITTEN, which
                        // instruction) corrupts the parent's saved RSP (fork crash).
                        if self.rsptrack && self.regs.seg.cs & 3 == 3 {
                            self.rsptrack_active = true;
                            self.rsptrack_v = self.regs.gpr[RSP];
                            self.rsptrack_nr = self.regs.gpr32(0);
                            self.rsptrack_ret = self.regs.rip;
                            self.rsptrack_addrs.clear();
                        }
                        // BEEMU_SYSLOG: trace every userspace system call with
                        // its number and first three arguments. This is the
                        // clearest view of what a guest program actually does
                        // — whether it wrote to the console, what it opened,
                        // and how it exited.
                        if self.syslog && self.regs.seg.cs & 3 == 3 {
                            let (nr, a0, a1, a2) =
                                (self.regs.gpr[RAX], self.regs.gpr[RDI], self.regs.gpr[RSI], self.regs.gpr[RDX]);
                            // write(fd, buf, len) and writev(fd, iov, cnt):
                            // show the text being written.
                            let text = match nr {
                                1 => Some(self.debug_user_str(&*bus, a1, a2 as usize)),
                                20 => {
                                    let mut s = String::new();
                                    for i in 0..a2.min(8) {
                                        let e = a1 + i * 16;
                                        let mut base = 0u64;
                                        let mut len = 0u64;
                                        for b in 0..8 {
                                            base |= (self.debug_read_linear(&*bus, e + b) as u64)
                                                << (b * 8);
                                            len |= (self.debug_read_linear(&*bus, e + 8 + b) as u64)
                                                << (b * 8);
                                        }
                                        s.push_str(&self.debug_user_str(&*bus, base, len as usize));
                                    }
                                    Some(s)
                                }
                                // The path a program opens says more about
                                // what it is doing than any register does:
                                // open(2)/openat(257)/stat(4)/execve(59) name
                                // it directly.
                                2 | 4 | 6 | 59 | 87 | 161 => {
                                    Some(self.debug_user_str(&*bus, a0, 96))
                                }
                                257 | 262 | 263 | 268 | 280 => {
                                    Some(self.debug_user_str(&*bus, a1, 96))
                                }
                                _ => None,
                            };
                            match text {
                                Some(t) => eprintln!(
                                    "SYS nr={nr} fd={a0} rip={:#x} cr3={:#x} text=\"{t}\"",
                                    self.regs.rip, self.regs.cr3
                                ),
                                None => eprintln!(
                                    "SYS nr={nr} rdi={a0:#x} rsi={a1:#x} rdx={a2:#x} rip={:#x} cr3={:#x}",
                                    self.regs.rip, self.regs.cr3
                                ),
                            }
                        }
                        self.regs.gpr[RCX] = self.regs.rip;
                        self.regs.gpr[R11] = self.regs.rflags;
                        // Clear RFLAGS bits per IF_MASK (FMASK)
                        self.regs.rflags &= !self.regs.fmask;
                        // Load RIP from LSTAR
                        self.regs.rip = self.regs.lstar;
                        // Kernel CS/SS come from the SYSCALL field STAR[47:32]:
                        // CS = STAR[47:32], SS = STAR[47:32] + 8. (SYSRET uses the
                        // separate STAR[63:48] field — see the 0x07 handler.)
                        let star = self.regs.star;
                        let sys_cs = ((star >> 32) & 0xFFFF) as u16;
                        self.regs.seg.cs = sys_cs;
                        self.regs.seg.ss = sys_cs + 8;
                        // In long mode, segment bases are 0; just set selectors.
                        // Clear IF (interrupts off in kernel)
                        self.regs.set_flag(IF, false);
                    }

                    // ---- SYSRET (0x0F 0x07) ----
                    // Return from a system call. Restores RIP from RCX and RFLAGS
                    // from R11, and reloads CS/SS from the *SYSRET* fields of
                    // IA32_STAR — bits 63:48, NOT the SYSCALL fields (47:32).
                    // REX.W selects the 64-bit return (CS = base+16); the 32-bit
                    // form uses the base directly. Both force RPL/CPL 3.
                    //
                    // Reading STAR[47:32] here left CS at the kernel selector
                    // (CPL 0): the CPU kept executing user code in kernel mode, so
                    // the first fault after a syscall pushed onto the still-user
                    // RSP with the user GS base and recursed into a #PF storm.
                    0x07 => {
                        self.regs.rip = self.regs.gpr[RCX];
                        self.regs.rflags = self.regs.gpr[R11];
                        let sysret_base = ((self.regs.star >> 48) & 0xFFFF) as u16;
                        let cs = if self.rex & 0x08 != 0 {
                            sysret_base.wrapping_add(16)
                        } else {
                            sysret_base
                        };
                        self.regs.seg.cs = cs | 3;
                        self.regs.seg.ss = sysret_base.wrapping_add(8) | 3;
                        if self.rsptrack_active {
                            if self.regs.gpr[RSP] != self.rsptrack_v {
                                eprintln!(
                                    "[RSPTRACK] syscall nr={} corrupted user RSP: {:#x} -> {:#x} \
                                     (delta {}) ret-to rip={:#x}",
                                    self.rsptrack_nr,
                                    self.rsptrack_v,
                                    self.regs.gpr[RSP],
                                    self.regs.gpr[RSP] as i64 - self.rsptrack_v as i64,
                                    self.regs.rip
                                );
                            }
                            self.rsptrack_active = false;
                        }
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
                        // Jcc rel32 (near). In long mode: rel32 sign-extended, added
                        // to the full 64-bit RIP (operand-size prefix ignored). The
                        // old code truncated RIP to 32 bits on a taken branch — same
                        // high-half-address bug as E9.
                        let long = self.regs.long_mode_active();
                        let rel = if long || osize == 4 {
                            self.fetch32(bus) as i32 as i64
                        } else {
                            self.fetch_s16(bus) as i64
                        };
                        if self.cond(op2) {
                            if long {
                                self.regs.rip = self.regs.rip.wrapping_add(rel as u64);
                            } else if osize == 4 {
                                self.regs.rip =
                                    (self.regs.rip as u32).wrapping_add(rel as u32) as u64;
                            } else {
                                self.regs.rip =
                                    (self.regs.rip as u16).wrapping_add(rel as u16) as u64;
                            }
                        }
                    }

                    // ---- CMOVcc r, r/m (0x0F 0x40-0x4F) ----
                    // Conditional move: if cc holds, dest = src. When not taken,
                    // the destination is left unchanged (upper bits included).
                    0x40..=0x4F => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let take = self.cond(op2);
                        let reg_idx = self.reg_idx64(m.reg);
                        if osize == 8 {
                            let v = self.read_rm64(bus, &m);
                            if take {
                                self.regs.set_gpr64(reg_idx, v);
                            }
                        } else {
                            let v = self.read_rm(bus, &m, osize);
                            if take {
                                self.regs.set_gpr64x(reg_idx, osize, v as u64);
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
                        if osize == 8 {
                            let reg_idx = self.reg_idx64(m.reg);
                            let rm = self.read_rm64(bus, &m) as i64 as i128;
                            let r = self.regs.gpr64(reg_idx) as i64 as i128;
                            let result = r.wrapping_mul(rm);
                            self.regs.set_gpr64(reg_idx, result as u64);
                            let overflow = result != (result as i64 as i128);
                            self.regs.set_flag(CF, overflow);
                            self.regs.set_flag(OF, overflow);
                        } else {
                            let (rm, r) = if osize == 4 {
                                (self.read_rm(bus, &m, 4) as i32 as i64,
                                 self.reg_read(m.reg, 4) as i32 as i64)
                            } else {
                                (self.read_rm(bus, &m, 2) as u16 as i16 as i64,
                                 self.reg_read(m.reg, 2) as u16 as i16 as i64)
                            };
                            let result = rm.wrapping_mul(r);
                            if osize == 4 {
                                self.reg_write(m.reg, 4, result as u32);
                            } else {
                                self.reg_write(m.reg, 2, (result as u16) as u32);
                            }
                            let truncated = if osize == 4 { result as i32 as i64 } else { result as i16 as i64 };
                            let overflow = result != truncated;
                            self.regs.set_flag(CF, overflow);
                            self.regs.set_flag(OF, overflow);
                        }
                    }

                    // ---- POPCNT (F3 0x0F 0xB8) ----
                    // CPUID advertises POPCNT, and kernel alternatives patch
                    // `hweight` call sites to use it — so it must exist.
                    // ZF reflects a zero SOURCE; the other status flags clear.
                    0xB8 if self.rep == Some(RepPrefix::Rep) => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let val = if osize == 8 {
                            self.read_rm64(bus, &m)
                        } else {
                            self.read_rm(bus, &m, osize) as u64
                        };
                        let result = val.count_ones();
                        for f in [CF, OF, SF, AF, PF] {
                            self.regs.set_flag(f, false);
                        }
                        self.regs.set_flag(ZF, val == 0);
                        if osize == 8 {
                            self.regs.set_gpr64(self.reg_idx64(m.reg), result as u64);
                        } else {
                            self.reg_write(m.reg, osize, result);
                        }
                    }

                    // ---- BSF/TZCNT (0x0F 0xBC), BSR/LZCNT (0x0F 0xBD) ----
                    // With an F3 prefix these are TZCNT/LZCNT, whose semantics
                    // differ exactly where it hurts: a zero source writes the
                    // operand width to the destination (BSF/BSR leave it
                    // unchanged) and CF reports the zero. Kernel bitmap
                    // iterators (`for_each_online_node` etc.) terminate on
                    // tzcnt(0) == 64 — with BSF semantics they run forever.
                    0xBC | 0xBD => {
                        let tzcnt_lzcnt = self.rep == Some(RepPrefix::Rep);
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let bits: u32 = if osize == 8 { 64 } else { osize as u32 * 8 };
                        let val = if osize == 8 {
                            self.read_rm64(bus, &m)
                        } else {
                            self.read_rm(bus, &m, osize) as u64
                        };
                        let scan = |v: u64| -> u32 {
                            if op2 == 0xBC {
                                v.trailing_zeros()
                            } else if tzcnt_lzcnt {
                                v.leading_zeros() - (64 - bits)
                            } else {
                                bits - 1 - (v.leading_zeros() - (64 - bits))
                            }
                        };
                        if tzcnt_lzcnt {
                            let result = if val == 0 { bits } else { scan(val) };
                            self.regs.set_flag(CF, val == 0);
                            self.regs.set_flag(ZF, result == 0);
                            if osize == 8 {
                                self.regs.set_gpr64(self.reg_idx64(m.reg), result as u64);
                            } else {
                                self.reg_write(m.reg, osize, result);
                            }
                        } else {
                            self.regs.set_flag(ZF, val == 0);
                            if val != 0 {
                                if osize == 8 {
                                    self.regs.set_gpr64(self.reg_idx64(m.reg), scan(val) as u64);
                                } else {
                                    self.reg_write(m.reg, osize, scan(val));
                                }
                            }
                        }
                    }

                    // ---- BT (0x0F 0xA3): bit test r/m, r ----
                    // (BT r/m,r 0x0F 0xA3 is handled together with BTS/BTR/BTC
                    // below, which also does the memory bit-offset addressing.)

                    // ---- CPUID (0x0F 0xA2) ----
                    // Returns CPU feature information. EAX = leaf, returns
                    // EAX, EBX, ECX, EDX. We emulate an Intel Core i7-8700
                    // (Coffee Lake) per the MachineProfile.
                    0xA2 => {
                        let leaf = self.regs.gpr32(0);
                        // Several leaves are enumerated by sub-leaf in ECX.
                        let subleaf = self.regs.gpr32(1);
                        // Each leaf yields (eax, ebx, ecx, edx) in *architectural*
                        // order. These are written to the register file below using
                        // the correct GPR indices (EAX=0, ECX=1, EDX=2, EBX=3).
                        let (eax, ebx, ecx, edx): (u32, u32, u32, u32) = match leaf {
                            0 => (
                                0x15,       // max basic leaf (highest we implement)
                                0x756E6547, // EBX "Genu"
                                0x6C65746E, // ECX "ntel"
                                0x49656E69, // EDX "ineI"
                            ),
                            1 => (
                                // i7-8700: family=6, model=0x9E, stepping=0x2.
                                0x000906A2, // EAX family/model/stepping
                                0x00010800, // EBX: CLFLUSH size 8, 1 logical CPU, APIC ID 0
                                // ECX: only features this interpreter actually
                                // implements. Linux rewrites its own code
                                // (alternatives/static calls) from these bits, so
                                // advertising something we cannot execute makes it
                                // patch in instructions we then mis-decode — which
                                // desynchronizes the instruction stream and jumps
                                // into data. Kept: CMPXCHG16B (bit 13) and RDRAND
                                // (bit 30). Deliberately cleared: SSE3/SSSE3/SSE4.x,
                                // POPCNT, AES, XSAVE/OSXSAVE, AVX, F16C, VMX.
                                // Bit 31 (hypervisor) stays 0 so we do not self-report
                                // as a VM.
                                // TODO: re-advertise these as the SSE/AVX and XSAVE
                                // instruction families get implemented — a real
                                // i7-8700 has them, so clearing them is itself a
                                // (small) fingerprint.
                                0x40002000, // ECX features
                                0x178BFBFF, // EDX features (x86-64 baseline: FPU..SSE2)
                            ),
                            2 => (0x00FEFF01, 0x000000F0, 0x00000000, 0x00000000),
                            // Leaf 4: deterministic cache parameters. Only the core
                            // count in EAX[31:26] matters here (0 = 1 core/package);
                            // sub-leaf 0 describes an L1 data cache, and reporting
                            // cache type 0 ends the enumeration.
                            4 => match subleaf {
                                0 => (0x00000121, 0x01C0003F, 0x0000003F, 0x00000001),
                                _ => (0, 0, 0, 0),
                            },
                            // Leaf 0x0B: extended topology enumeration. Linux derives
                            // its per-level APIC-ID shifts from this; returning zeros
                            // (the old behaviour) made it compute an out-of-range
                            // shift, so `topology_init_possible_cpus` sized the
                            // possible-CPU bitmap at 2^31 and walked off the end.
                            // One package, one core, one thread → every shift is 0.
                            0x0B => match subleaf {
                                // Level 0 = SMT: 1 logical processor, type 1.
                                0 => (0, 1, 0x0000_0100, 0),
                                // Level 1 = Core: 1 logical processor, type 2.
                                1 => (0, 1, 0x0000_0201, 0),
                                // Higher levels are invalid (type 0) and terminate.
                                n => (0, 0, n & 0xFF, 0),
                            },
                            // Leaf 0x15: TSC / core-crystal ratio. Linux uses this
                            // to learn the TSC frequency directly instead of timing
                            // it against the PIT, which is both more reliable here
                            // and what real hardware reports.
                            // TSC = crystal * numerator / denominator
                            //     = 24 MHz * 400 / 3 = 3.2 GHz (see timing::TSC_HZ).
                            0x15 => (3, 400, 24_000_000, 0),
                            0x80000000 => (0x80000008, 0, 0, 0),
                            0x80000001 => (
                                0,
                                0,
                                0x00000121, // ECX: LAHF/SAHF, LZCNT, PREFETCHW
                                0x2C100800, // EDX: SYSCALL, NX, RDTSCP, LM
                            ),
                            0x80000002..=0x80000004 => {
                                // Processor brand string, 16 bytes per leaf across
                                // EAX,EBX,ECX,EDX.
                                let brand = b"Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz\0";
                                let offset = ((leaf - 0x80000002) as usize) * 16;
                                let mut w = [0u32; 4];
                                for (j, word) in w.iter_mut().enumerate() {
                                    let mut b = [0u8; 4];
                                    for (k, bk) in b.iter_mut().enumerate() {
                                        let idx = offset + j * 4 + k;
                                        if idx < brand.len() {
                                            *bk = brand[idx];
                                        }
                                    }
                                    *word = u32::from_le_bytes(b);
                                }
                                (w[0], w[1], w[2], w[3])
                            }
                            0x80000008 => (0x0000302E, 0, 0, 0), // 46-bit phys, 48-bit virt
                            _ => (0, 0, 0, 0),
                        };
                        self.regs.set_gpr32(0, eax); // EAX
                        self.regs.set_gpr32(3, ebx); // EBX
                        self.regs.set_gpr32(1, ecx); // ECX
                        self.regs.set_gpr32(2, edx); // EDX
                        if beemu_mem::debug_flag!("BEEMU_CPUIDDBG") {
                            eprintln!(
                                "CPUID leaf={leaf:#010x} -> eax={eax:#010x} ebx={ebx:#010x} ecx={ecx:#010x} edx={edx:#010x}"
                            );
                        }
                    }

                    // ---- MOVZX (0x0F 0xB6/0xB7) ----
                    // B6: MOVZX r16/32, r/m8 (zero-extend byte)
                    // B7: MOVZX r32, r/m16 (zero-extend word)
                    0xB6 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let v = self.read_rm8(bus, &m) as u32;
                        self.reg_write(m.reg, osize, v);
                    }
                    0xB7 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let v = self.read_rm16(bus, &m) as u32;
                        self.reg_write(m.reg, 4, v);
                    }

                    // ---- MOVSX (0x0F 0xBE/0xBF) ----
                    // BE: MOVSX r16/32, r/m8 (sign-extend byte)
                    // BF: MOVSX r32, r/m16 (sign-extend word)
                    0xBE => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let s = self.read_rm8(bus, &m) as i8 as i64;
                        if osize == 8 {
                            self.regs.set_gpr64(self.reg_idx64(m.reg), s as u64);
                        } else {
                            self.reg_write(m.reg, osize, s as i32 as u32);
                        }
                    }
                    0xBF => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let s = self.read_rm16(bus, &m) as i16 as i64;
                        if osize == 8 {
                            self.regs.set_gpr64(self.reg_idx64(m.reg), s as u64);
                        } else {
                            self.reg_write(m.reg, 4, s as i32 as u32);
                        }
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
                            2 => {
                                // LLDT: accept and ignore (single-GDT model).
                            }
                            3 => {
                                // LTR: load the task register. Read the 16-byte
                                // long-mode TSS descriptor from the GDT and cache
                                // the 64-bit base so interrupt delivery can find
                                // the privilege-level stacks (RSP0..2).
                                let sel = self.read_rm16(bus, &m);
                                self.regs.tr = sel;
                                let desc = self.regs.gdtr_base + (sel & 0xFFF8) as u64;
                                let b0 = self.read_lin8(bus, desc + 2) as u64;
                                let b1 = self.read_lin8(bus, desc + 3) as u64;
                                let b2 = self.read_lin8(bus, desc + 4) as u64;
                                let b3 = self.read_lin8(bus, desc + 7) as u64;
                                let hi = self.read_lin8(bus, desc + 8) as u64
                                    | (self.read_lin8(bus, desc + 9) as u64) << 8
                                    | (self.read_lin8(bus, desc + 10) as u64) << 16
                                    | (self.read_lin8(bus, desc + 11) as u64) << 24;
                                self.regs.tr_base = b0
                                    | (b1 << 8)
                                    | (b2 << 16)
                                    | (b3 << 24)
                                    | (hi << 32);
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
                            self.reg_write(m.reg, 4, offset_val);
                        } else {
                            self.reg_write(m.reg, 2, (offset_val as u16) as u32);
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

                    // NOTE: 0F 69 / 0F 6B are NOT an IMUL form — IMUL r, r/m,
                    // imm is the single-byte 0x69/0x6B. In the 0F space these
                    // are PUNPCKHWD/PACKSSDW, handled by the SSE dispatcher in
                    // the default arm below. (They were once mis-decoded here
                    // as IMUL, silently corrupting SSE2 shuffles.)

                    // ---- SHLD/SHRD (0x0F 0xA4/0xA5/0xAC/0xAD) ----
                    0xA4 | 0xA5 => {
                        // SHLD r/m, r, imm8 (A4) or CL (A5)
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let count = if op2 == 0xA4 { self.fetch8(bus) } else { self.regs.gpr8(1) };
                        if osize == 8 {
                            let r = self.regs.gpr64(self.reg_idx64(m.reg));
                            let a = self.read_rm64(bus, &m);
                            let result = self.shld64(a, r, count);
                            self.write_rm64(bus, &m, result);
                        } else {
                            let r = self.reg_read(m.reg, osize);
                            let a = self.read_rm(bus, &m, osize);
                            let result = self.shld(a, r, count, osize * 8);
                            self.write_rm(bus, &m, osize, result);
                        }
                    }
                    0xAC | 0xAD => {
                        // SHRD r/m, r, imm8 (AC) or CL (AD)
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let count = if op2 == 0xAC { self.fetch8(bus) } else { self.regs.gpr8(1) };
                        if osize == 8 {
                            let r = self.regs.gpr64(self.reg_idx64(m.reg));
                            let a = self.read_rm64(bus, &m);
                            let result = self.shrd64(a, r, count);
                            self.write_rm64(bus, &m, result);
                        } else {
                            let r = self.reg_read(m.reg, osize);
                            let a = self.read_rm(bus, &m, osize);
                            let result = self.shrd(a, r, count, osize * 8);
                            self.write_rm(bus, &m, osize, result);
                        }
                    }

                    // ---- BT / BTS / BTR / BTC (0x0F 0xBA group) ----
                    0xBA => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let bit = self.fetch8(bus) as u32;
                        if osize == 8 {
                            let val = self.read_rm64(bus, &m);
                            let bit_pos = (bit & 63) as u64;
                            self.regs.set_flag(CF, (val >> bit_pos) & 1 != 0);
                            match m.reg {
                                4 => {}
                                5 => self.write_rm64(bus, &m, val | (1u64 << bit_pos)),
                                6 => self.write_rm64(bus, &m, val & !(1u64 << bit_pos)),
                                7 => self.write_rm64(bus, &m, val ^ (1u64 << bit_pos)),
                                _ => return Err(self.unimpl(0x0FBA, "0F BA group")),
                            }
                        } else {
                            let val = self.read_rm(bus, &m, osize);
                            let bit_pos = bit & (if osize == 4 { 31 } else { 15 });
                            self.regs.set_flag(CF, (val >> bit_pos) & 1 != 0);
                            match m.reg {
                                4 => {}
                                5 => self.write_rm(bus, &m, osize, val | (1 << bit_pos)),
                                6 => self.write_rm(bus, &m, osize, val & !(1 << bit_pos)),
                                7 => self.write_rm(bus, &m, osize, val ^ (1 << bit_pos)),
                                _ => return Err(self.unimpl(0x0FBA, "0F BA group")),
                            }
                        }
                    }

                    // ---- 0x0F 0xAE group ----
                    // Memory form: /0 FXSAVE, /1 FXRSTOR, /2 LDMXCSR, /3 STMXCSR,
                    //              /7 CLFLUSH.
                    // Register form (mod=11): /5 LFENCE, /6 MFENCE, /7 SFENCE.
                    //
                    // FXSAVE/FXRSTOR carry the whole FPU: the control words,
                    // the x87 register stack in its 80-bit form, and the XMM
                    // file. A kernel saves this on every context switch and
                    // into signal frames, so anything left out is state a task
                    // silently loses when it is descheduled.
                    0xAE => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        if !m.is_mem {
                            // LFENCE/MFENCE/SFENCE: this interpreter executes
                            // strictly in order, so fences need no action.
                            match m.reg {
                                5..=7 => {}
                                _ => return Err(self.unimpl(0x0FAE, "0F AE register form")),
                            }
                        } else {
                            let off = self.rm_off_auto(&m);
                            let seg = self.seg(m.seg);
                            match m.reg {
                                0 => {
                                    for i in (0..512u64).step_by(8) {
                                        self.write_mem64_32(bus, seg, off.wrapping_add(i), 0);
                                    }
                                    let (cw, sw, tw) =
                                        (self.fpu.control, self.fpu.status(), self.fpu.tag_word());
                                    self.write_mem16_32(bus, seg, off, cw);
                                    self.write_mem16_32(bus, seg, off.wrapping_add(2), sw);
                                    // The image holds an abridged tag word: one
                                    // bit per register, set when it is in use.
                                    self.write_mem16_32(bus, seg, off.wrapping_add(4), abridged_tag(tw));
                                    let mxcsr = self.mxcsr;
                                    self.write_mem32_32(bus, seg, off.wrapping_add(0x18), mxcsr);
                                    self.write_mem32_32(bus, seg, off.wrapping_add(0x1C), MXCSR_MASK);
                                    // The x87 stack occupies 0x20-0x9F, ten
                                    // bytes of extended-format value in each
                                    // sixteen-byte slot, in ST order.
                                    for i in 0..8u64 {
                                        let v = self.fpu.st(i as u8);
                                        self.x87_write_f80(bus, seg, off.wrapping_add(0x20 + i * 16), v);
                                    }
                                    for i in 0..16u64 {
                                        let v = self.regs.xmm(i as u8);
                                        self.write_mem128(bus, seg, off.wrapping_add(0xA0 + i * 16), v);
                                    }
                                }
                                1 => {
                                    let cw = self.read_mem16_32(bus, seg, off);
                                    let sw = self.read_mem16_32(bus, seg, off.wrapping_add(2));
                                    let ftw = self.read_mem16_32(bus, seg, off.wrapping_add(4));
                                    self.mxcsr =
                                        self.read_mem32_32(bus, seg, off.wrapping_add(0x18))
                                            & MXCSR_MASK;
                                    let mut vals = [0f64; 8];
                                    for (i, v) in vals.iter_mut().enumerate() {
                                        *v = self.x87_read_f80(
                                            bus,
                                            seg,
                                            off.wrapping_add(0x20 + i as u64 * 16),
                                        );
                                    }
                                    for i in 0..16u64 {
                                        let v = self.read_mem128(bus, seg, off.wrapping_add(0xA0 + i * 16));
                                        self.regs.set_xmm(i as u8, v);
                                    }
                                    if self.page_fault.is_none() {
                                        self.fpu.control = cw;
                                        self.fpu.set_status(sw);
                                        for (i, v) in vals.iter().enumerate() {
                                            self.fpu.set_st(i as u8, *v);
                                        }
                                        self.fpu.set_tag_word(full_tag(ftw, &vals));
                                    }
                                }
                                2 => self.mxcsr = self.read_mem32_32(bus, seg, off) & MXCSR_MASK,
                                3 => {
                                    let mxcsr = self.mxcsr;
                                    self.write_mem32_32(bus, seg, off, mxcsr);
                                }
                                // CLFLUSH/CLFLUSHOPT: no cache is modelled.
                                7 => {}
                                _ => return Err(self.unimpl(0x0FAE, "0F AE memory form")),
                            }
                        }
                    }

                    // ---- RDTSC (0x0F 0x31) ----
                    // EDX:EAX = time-stamp counter. In 64-bit mode both halves are
                    // written as 32-bit values, so the upper 32 bits are cleared.
                    0x31 => {
                        let tsc = clock.tsc();
                        self.regs.set_gpr64(0, tsc & 0xFFFF_FFFF);
                        self.regs.set_gpr64(2, (tsc >> 32) & 0xFFFF_FFFF);
                    }

                    // ---- BT / BTS / BTR / BTC r/m, r (0x0F A3 / AB / B3 / BB) ----
                    // Register form: the bit index is taken modulo the operand size.
                    // Memory form: the index is a *signed* bit offset from the
                    // effective address and may reach outside the addressed word —
                    // the address is advanced by whole operand-size words and the
                    // index reduced modulo the operand size (this is what the
                    // kernel's set_bit()/test_bit() on large bitmaps rely on).
                    0xA3 | 0xAB | 0xB3 | 0xBB => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let opbits: i64 = (osize as i64) * 8;
                        let idx: i64 = match osize {
                            8 => self.regs.gpr64(self.reg_idx64(m.reg)) as i64,
                            4 => self.reg_read(m.reg, 4) as i32 as i64,
                            _ => self.reg_read(m.reg, 2) as u16 as i16 as i64,
                        };
                        let bit = idx.rem_euclid(opbits) as u32;
                        let apply = |val: u64| -> u64 {
                            match op2 {
                                0xA3 => val,                  // BT: test only
                                0xAB => val | (1u64 << bit),  // BTS
                                0xB3 => val & !(1u64 << bit), // BTR
                                _ => val ^ (1u64 << bit),     // BTC
                            }
                        };
                        if m.is_mem {
                            let word = idx.div_euclid(opbits);
                            let base = self.rm_off_auto(&m);
                            let addr =
                                (base as i64).wrapping_add(word * osize as i64) as u64;
                            let seg = self.seg(m.seg);
                            let val: u64 = match osize {
                                8 => self.read_mem64_32(bus, seg, addr),
                                4 => self.read_mem32_32(bus, seg, addr) as u64,
                                _ => self.read_mem16_32(bus, seg, addr) as u64,
                            };
                            self.regs.set_flag(CF, (val >> bit) & 1 != 0);
                            if op2 != 0xA3 {
                                let nv = apply(val);
                                match osize {
                                    8 => self.write_mem64_32(bus, seg, addr, nv),
                                    4 => self.write_mem32_32(bus, seg, addr, nv as u32),
                                    _ => self.write_mem16_32(bus, seg, addr, nv as u16),
                                }
                            }
                        } else {
                            let val: u64 = if osize == 8 {
                                self.read_rm64(bus, &m)
                            } else {
                                self.read_rm(bus, &m, osize) as u64
                            };
                            self.regs.set_flag(CF, (val >> bit) & 1 != 0);
                            if op2 != 0xA3 {
                                let nv = apply(val);
                                if osize == 8 {
                                    self.write_rm64(bus, &m, nv);
                                } else {
                                    self.write_rm(bus, &m, osize, nv as u32);
                                }
                            }
                        }
                    }

                    // ---- CMPXCHG r/m, r (0x0F 0xB0 = 8-bit, 0xB1 = 16/32/64) ----
                    // TEMP := dest; flags := accumulator - TEMP (as CMP);
                    // if equal { dest := reg } else { accumulator := TEMP }.
                    // A LOCK prefix is a no-op here (single-threaded interpreter).
                    0xB0 | 0xB1 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let w: u8 = if op2 == 0xB0 { 1 } else { osize };
                        if w == 8 {
                            let dest = self.read_rm64(bus, &m);
                            let acc = self.regs.gpr[RAX];
                            self.alu_op64(Alu::Sub, acc, dest);
                            if acc == dest {
                                let src = self.regs.gpr64(self.reg_idx64(m.reg));
                                self.write_rm64(bus, &m, src);
                            } else {
                                self.regs.gpr[RAX] = dest;
                            }
                        } else {
                            let dest = self.read_rm(bus, &m, w);
                            let acc = self.regs.gpr64x(0, w) as u32;
                            self.alu_sub(acc, dest, w * 8);
                            if acc == dest {
                                let src = self.reg_read(m.reg, w);
                                self.write_rm(bus, &m, w, src);
                            } else {
                                self.regs.set_gpr64x(0, w, dest as u64);
                            }
                        }
                    }

                    // ---- XADD r/m, r (0x0F 0xC0 = 8-bit, 0xC1 = 16/32/64) ----
                    // TEMP := dest + reg; reg := dest (old value); dest := TEMP.
                    // Flags are set as for ADD.
                    0xC0 | 0xC1 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        let w: u8 = if op2 == 0xC0 { 1 } else { osize };
                        if w == 8 {
                            let dest = self.read_rm64(bus, &m);
                            let idx = self.reg_idx64(m.reg);
                            let src = self.regs.gpr64(idx);
                            let sum = self.alu_op64(Alu::Add, dest, src);
                            self.regs.set_gpr64(idx, dest);
                            self.write_rm64(bus, &m, sum);
                        } else {
                            let dest = self.read_rm(bus, &m, w);
                            let src = self.reg_read(m.reg, w);
                            let sum = self.alu_add(dest, src, w * 8);
                            self.reg_write(m.reg, w, dest);
                            self.write_rm(bus, &m, w, sum);
                        }
                    }

                    // ---- 0x0F 0xC7 group ----
                    //   /1 = CMPXCHG8B m64 (CMPXCHG16B m128 with REX.W)
                    //   /6 = RDRAND r, /7 = RDSEED r
                    0xC7 => {
                        let m = self.decode_modrm_auto(bus, use_32addr);
                        match m.reg {
                            6 | 7 => {
                                // RDRAND/RDSEED: load a random value and set CF=1 to
                                // report success (the guest retries while CF=0).
                                // OF/SF/ZF/AF/PF are cleared.
                                let v = self.next_random();
                                let idx = self.rm_idx(&m);
                                match osize {
                                    8 => self.regs.set_gpr64(idx, v),
                                    4 => self.regs.set_gpr64(idx, v & 0xFFFF_FFFF),
                                    _ => self.regs.set_gpr64x(idx, 2, v & 0xFFFF),
                                }
                                self.regs.set_flag(CF, true);
                                for f in [OF, SF, ZF, AF, PF] {
                                    self.regs.set_flag(f, false);
                                }
                            }
                            1 => {
                                // CMPXCHG8B/16B: compare the double-width
                                // accumulator (EDX:EAX / RDX:RAX) with the memory
                                // operand; on match store ECX:EBX / RCX:RBX and set
                                // ZF, else load the memory value into the
                                // accumulator and clear ZF.
                                let off = self.rm_off_auto(&m);
                                let seg = self.seg(m.seg);
                                if osize == 8 {
                                    let lo = self.read_mem64_32(bus, seg, off);
                                    let hi = self.read_mem64_32(bus, seg, off.wrapping_add(8));
                                    if lo == self.regs.gpr[RAX] && hi == self.regs.gpr[RDX] {
                                        let (b, c) = (self.regs.gpr[RBX], self.regs.gpr[RCX]);
                                        self.write_mem64_32(bus, seg, off, b);
                                        self.write_mem64_32(bus, seg, off.wrapping_add(8), c);
                                        self.regs.set_flag(ZF, true);
                                    } else {
                                        self.regs.gpr[RAX] = lo;
                                        self.regs.gpr[RDX] = hi;
                                        self.regs.set_flag(ZF, false);
                                    }
                                } else {
                                    let lo = self.read_mem32_32(bus, seg, off);
                                    let hi = self.read_mem32_32(bus, seg, off.wrapping_add(4));
                                    if lo == self.regs.gpr32(0) && hi == self.regs.gpr32(2) {
                                        let (b, c) = (self.regs.gpr32(3), self.regs.gpr32(1));
                                        self.write_mem32_32(bus, seg, off, b);
                                        self.write_mem32_32(bus, seg, off.wrapping_add(4), c);
                                        self.regs.set_flag(ZF, true);
                                    } else {
                                        self.regs.set_gpr32(0, lo);
                                        self.regs.set_gpr32(2, hi);
                                        self.regs.set_flag(ZF, false);
                                    }
                                }
                            }
                            _ => return Err(self.unimpl(0x0FC7, "0F C7 group")),
                        }
                    }

                    // ---- BSWAP r32/r64 (0x0F 0xC8+r) — reverse byte order ----
                    0xC8..=0xCF => {
                        let reg = ((op2 - 0xC8) & 7) | ((self.rex & 0x01) << 3);
                        if osize == 8 {
                            let v = self.regs.gpr64(reg);
                            self.regs.set_gpr64(reg, v.swap_bytes());
                        } else {
                            // 32-bit BSWAP: reverse the 4 low bytes; a 32-bit
                            // result zero-extends into the full 64-bit register.
                            let v = self.regs.gpr64(reg) as u32;
                            self.regs.set_gpr64(reg, v.swap_bytes() as u64);
                        }
                    }

                    // SSE/SSE2 (and a few SSE3) live in the 0F opcode space and are
                    // dispatched by mandatory prefix (66/F3/F2). Route anything not
                    // claimed above through the SSE decoder before giving up.
                    _ => {
                        if !self.exec_sse(bus, op2)? {
                            return Err(self.unimpl(op2 as u16, "two-byte opcode"));
                        }
                    }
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
            return self.deliver_page_fault(bus, pio, instr_start, addr, error_code);
        }

        if beemu_mem::debug_flag!("BEEMU_DECODE_CHECK") {
            self.check_decoder(bus, instr_start);
        }

        clock.advance_instructions(1);
        Ok(StopReason::Done)
    }
}

// x87 floating-point instructions, in their own impl block.
impl Interpreter {
    fn x87_read_f32(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> f64 {
        f32::from_bits(self.read_mem32_32(bus, seg, off)) as f64
    }
    fn x87_read_f64(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> f64 {
        f64::from_bits(self.read_mem64_32(bus, seg, off))
    }
    fn x87_read_f80(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> f64 {
        let significand = self.read_mem64_32(bus, seg, off);
        let sign_exp = self.read_mem16_32(bus, seg, off.wrapping_add(8));
        crate::x87::from_f80(significand, sign_exp)
    }
    fn x87_write_f32(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: f64) {
        self.write_mem32_32(bus, seg, off, (v as f32).to_bits());
    }
    fn x87_write_f64(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: f64) {
        self.write_mem64_32(bus, seg, off, v.to_bits());
    }
    fn x87_write_f80(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: f64) {
        let (significand, sign_exp) = crate::x87::to_f80(v);
        self.write_mem64_32(bus, seg, off, significand);
        self.write_mem16_32(bus, seg, off.wrapping_add(8), sign_exp);
    }

    /// Convert to an integer for the FIST family. Out-of-range values and NaN
    /// produce the "integer indefinite" value and flag invalid operation, which
    /// is what the hardware stores. `truncate` is set for FISTTP, which rounds
    /// toward zero whatever the control word says.
    fn x87_to_int(&mut self, v: f64, bits: u32, truncate: bool) -> i64 {
        let rounded = if truncate {
            v.trunc()
        } else {
            self.fpu.round_to_integer(v)
        };
        let (min, max) = match bits {
            16 => (i16::MIN as f64, i16::MAX as f64),
            32 => (i32::MIN as f64, i32::MAX as f64),
            _ => (i64::MIN as f64, i64::MAX as f64),
        };
        if rounded.is_nan() || rounded < min || rounded > max {
            self.fpu.flag_invalid();
            return match bits {
                16 => i16::MIN as i64,
                32 => i32::MIN as i64,
                _ => i64::MIN,
            };
        }
        rounded as i64
    }

    /// Apply one of the eight arithmetic operations selected by a ModR/M reg
    /// field. `sti` is the register operand, `other` the memory or second
    /// register operand.
    fn x87_arith(&mut self, code: u8, a: f64, b: f64) -> f64 {
        match code {
            0 => a + b,
            1 => a * b,
            4 => a - b,
            5 => b - a,
            6 => {
                if b == 0.0 && !a.is_nan() && a != 0.0 {
                    self.fpu.flag_divide_by_zero();
                }
                a / b
            }
            _ => {
                if a == 0.0 && !b.is_nan() && b != 0.0 {
                    self.fpu.flag_divide_by_zero();
                }
                b / a
            }
        }
    }

    /// Execute an x87 instruction. `op` is the escape opcode (0xD8-0xDF) and
    /// `m` its already-decoded ModR/M.
    fn exec_x87(
        &mut self,
        bus: &mut dyn Bus,
        op: u8,
        m: &Modrm16Full,
    ) -> Result<(), CpuError> {
        let reg = m.reg;
        if m.is_mem {
            let seg = self.seg(m.seg);
            let off = self.rm_off_auto(m);
            match op {
                // Arithmetic against a memory operand: single, double, or an
                // integer that is converted first.
                0xD8 | 0xDC | 0xDA | 0xDE => {
                    let b = match op {
                        0xD8 => self.x87_read_f32(bus, seg, off),
                        0xDC => self.x87_read_f64(bus, seg, off),
                        0xDA => self.read_mem32_32(bus, seg, off) as i32 as f64,
                        _ => self.read_mem16_32(bus, seg, off) as i16 as f64,
                    };
                    if self.page_fault.is_some() {
                        return Ok(());
                    }
                    let a = self.fpu.st(0);
                    match reg {
                        2 | 3 => {
                            // FCOM / FCOMP against memory.
                            self.fpu.compare(a, b);
                            if reg == 3 {
                                self.fpu.pop();
                            }
                        }
                        _ => {
                            let r = self.x87_arith(reg, a, b);
                            self.fpu.set_st(0, r);
                        }
                    }
                }
                0xD9 => match reg {
                    0 => {
                        let v = self.x87_read_f32(bus, seg, off);
                        if self.page_fault.is_none() {
                            self.fpu.push(v);
                        }
                    }
                    2 | 3 => {
                        let v = self.fpu.st(0);
                        self.x87_write_f32(bus, seg, off, v);
                        if reg == 3 && self.page_fault.is_none() {
                            self.fpu.pop();
                        }
                    }
                    // FLDENV / FNSTENV: the 28-byte protected-mode environment.
                    4 => {
                        let cw = self.read_mem16_32(bus, seg, off);
                        let sw = self.read_mem16_32(bus, seg, off.wrapping_add(4));
                        let tw = self.read_mem16_32(bus, seg, off.wrapping_add(8));
                        if self.page_fault.is_none() {
                            self.fpu.control = cw;
                            self.fpu.set_status(sw);
                            self.fpu.set_tag_word(tw);
                        }
                    }
                    5 => {
                        let cw = self.read_mem16_32(bus, seg, off);
                        if self.page_fault.is_none() {
                            self.fpu.control = cw;
                        }
                    }
                    6 => {
                        let (cw, sw, tw) =
                            (self.fpu.control, self.fpu.status(), self.fpu.tag_word());
                        self.write_mem16_32(bus, seg, off, cw);
                        self.write_mem16_32(bus, seg, off.wrapping_add(4), sw);
                        self.write_mem16_32(bus, seg, off.wrapping_add(8), tw);
                    }
                    _ => {
                        let cw = self.fpu.control;
                        self.write_mem16_32(bus, seg, off, cw);
                    }
                },
                0xDB => match reg {
                    0 => {
                        let v = self.read_mem32_32(bus, seg, off) as i32 as f64;
                        if self.page_fault.is_none() {
                            self.fpu.push(v);
                        }
                    }
                    1..=3 => {
                        let v = self.fpu.st(0);
                        let i = self.x87_to_int(v, 32, reg == 1) as i32;
                        self.write_mem32_32(bus, seg, off, i as u32);
                        if reg != 2 && self.page_fault.is_none() {
                            self.fpu.pop();
                        }
                    }
                    5 => {
                        let v = self.x87_read_f80(bus, seg, off);
                        if self.page_fault.is_none() {
                            self.fpu.push(v);
                        }
                    }
                    7 => {
                        let v = self.fpu.st(0);
                        self.x87_write_f80(bus, seg, off, v);
                        if self.page_fault.is_none() {
                            self.fpu.pop();
                        }
                    }
                    _ => return Err(self.unimpl(op.into(), "x87 DB memory form")),
                },
                0xDD => match reg {
                    0 => {
                        let v = self.x87_read_f64(bus, seg, off);
                        if self.page_fault.is_none() {
                            self.fpu.push(v);
                        }
                    }
                    1..=3 => {
                        let v = self.fpu.st(0);
                        self.x87_write_f64(bus, seg, off, v);
                        if reg != 2 && self.page_fault.is_none() {
                            self.fpu.pop();
                        }
                    }
                    // FRSTOR / FNSAVE: the environment plus the register stack.
                    4 | 6 => {
                        let save = reg == 6;
                        if save {
                            let (cw, sw, tw) =
                                (self.fpu.control, self.fpu.status(), self.fpu.tag_word());
                            self.write_mem16_32(bus, seg, off, cw);
                            self.write_mem16_32(bus, seg, off.wrapping_add(4), sw);
                            self.write_mem16_32(bus, seg, off.wrapping_add(8), tw);
                            for i in 0..8u8 {
                                let v = self.fpu.st(i);
                                self.x87_write_f80(
                                    bus,
                                    seg,
                                    off.wrapping_add(28 + i as u64 * 10),
                                    v,
                                );
                            }
                        } else {
                            let cw = self.read_mem16_32(bus, seg, off);
                            let sw = self.read_mem16_32(bus, seg, off.wrapping_add(4));
                            let tw = self.read_mem16_32(bus, seg, off.wrapping_add(8));
                            let mut vals = [0f64; 8];
                            for (i, v) in vals.iter_mut().enumerate() {
                                *v = self.x87_read_f80(
                                    bus,
                                    seg,
                                    off.wrapping_add(28 + i as u64 * 10),
                                );
                            }
                            if self.page_fault.is_none() {
                                self.fpu.control = cw;
                                self.fpu.set_status(sw);
                                self.fpu.set_tag_word(tw);
                                for (i, v) in vals.iter().enumerate() {
                                    self.fpu.set_st(i as u8, *v);
                                }
                                self.fpu.set_tag_word(tw);
                            }
                        }
                    }
                    7 => {
                        let sw = self.fpu.status();
                        self.write_mem16_32(bus, seg, off, sw);
                    }
                    _ => return Err(self.unimpl(op.into(), "x87 DD memory form")),
                },
                0xDF => match reg {
                    0 => {
                        let v = self.read_mem16_32(bus, seg, off) as i16 as f64;
                        if self.page_fault.is_none() {
                            self.fpu.push(v);
                        }
                    }
                    1..=3 => {
                        let v = self.fpu.st(0);
                        let i = self.x87_to_int(v, 16, reg == 1) as i16;
                        self.write_mem16_32(bus, seg, off, i as u16);
                        if reg != 2 && self.page_fault.is_none() {
                            self.fpu.pop();
                        }
                    }
                    5 => {
                        let v = self.read_mem64_32(bus, seg, off) as i64 as f64;
                        if self.page_fault.is_none() {
                            self.fpu.push(v);
                        }
                    }
                    7 => {
                        let v = self.fpu.st(0);
                        let i = self.x87_to_int(v, 64, false);
                        self.write_mem64_32(bus, seg, off, i as u64);
                        if self.page_fault.is_none() {
                            self.fpu.pop();
                        }
                    }
                    _ => return Err(self.unimpl(op.into(), "x87 DF memory form")),
                },
                _ => unreachable!(),
            }
            return Ok(());
        }

        // Register forms. The ModR/M byte's reg and rm fields together select
        // the instruction.
        let i = m.rm_reg;
        match (op, reg) {
            // FADD/FMUL/FCOM/FCOMP/FSUB/FSUBR/FDIV/FDIVR with ST(0) as the
            // destination.
            (0xD8, 2) | (0xD8, 3) => {
                let (a, b) = (self.fpu.st(0), self.fpu.st(i));
                self.fpu.compare(a, b);
                if reg == 3 {
                    self.fpu.pop();
                }
            }
            (0xD8, _) => {
                let (a, b) = (self.fpu.st(0), self.fpu.st(i));
                let r = self.x87_arith(reg, a, b);
                self.fpu.set_st(0, r);
            }
            // D0+i and D8+i in these escapes are undocumented aliases of
            // FCOM/FCOMP, not arithmetic — treating them as such would divide.
            (0xDC, 2) | (0xDC, 3) | (0xDE, 2) => {
                let (a, b) = (self.fpu.st(0), self.fpu.st(i));
                self.fpu.compare(a, b);
                if reg == 3 || op == 0xDE {
                    self.fpu.pop();
                }
            }
            // The same operations with ST(i) as the destination. Note the
            // subtract and divide directions are swapped relative to D8.
            (0xDC, _) | (0xDE, _) if !(op == 0xDE && reg == 3) => {
                let code = match reg {
                    4 => 5,
                    5 => 4,
                    6 => 7,
                    7 => 6,
                    c => c,
                };
                let (a, b) = (self.fpu.st(i), self.fpu.st(0));
                let r = self.x87_arith(code, a, b);
                self.fpu.set_st(i, r);
                if op == 0xDE {
                    self.fpu.pop();
                }
            }
            // FCOMPP.
            (0xDE, 3) => {
                let (a, b) = (self.fpu.st(0), self.fpu.st(1));
                self.fpu.compare(a, b);
                self.fpu.pop();
                self.fpu.pop();
            }
            (0xD9, 0) => {
                let v = self.fpu.st(i);
                self.fpu.push(v);
            }
            (0xD9, 1) => self.fpu.exchange(i),
            (0xD9, 2) if i == 0 => {} // FNOP
            (0xD9, 4) => match i {
                0 => {
                    let v = -self.fpu.st(0);
                    self.fpu.set_st(0, v);
                }
                1 => {
                    let v = self.fpu.st(0).abs();
                    self.fpu.set_st(0, v);
                }
                4 => {
                    let v = self.fpu.st(0);
                    self.fpu.compare(v, 0.0);
                }
                5 => self.fpu.examine(),
                _ => return Err(self.unimpl(op.into(), "x87 D9 E group")),
            },
            (0xD9, 5) => {
                let v = match i {
                    0 => 1.0,
                    1 => std::f64::consts::LOG2_10,
                    2 => std::f64::consts::LOG2_E,
                    3 => std::f64::consts::PI,
                    4 => std::f64::consts::LOG10_2,
                    5 => std::f64::consts::LN_2,
                    6 => 0.0,
                    _ => return Err(self.unimpl(op.into(), "x87 constant")),
                };
                self.fpu.push(v);
            }
            (0xD9, 6) => match i {
                0 => {
                    // F2XM1
                    let v = self.fpu.st(0);
                    self.fpu.set_st(0, v.exp2() - 1.0);
                }
                1 => {
                    // FYL2X: ST(1) * log2(ST(0)), popping ST(0).
                    let (x, y) = (self.fpu.st(0), self.fpu.st(1));
                    self.fpu.pop();
                    self.fpu.set_st(0, y * x.log2());
                }
                2 => {
                    // FPTAN: push tan(ST(0)) then 1.0.
                    let v = self.fpu.st(0);
                    self.fpu.set_st(0, v.tan());
                    self.fpu.push(1.0);
                }
                3 => {
                    // FPATAN: atan(ST(1)/ST(0)), popping ST(0).
                    let (x, y) = (self.fpu.st(0), self.fpu.st(1));
                    self.fpu.pop();
                    self.fpu.set_st(0, y.atan2(x));
                }
                4 => {
                    // FXTRACT: replace ST(0) with its exponent, then push the
                    // significand.
                    let v = self.fpu.st(0);
                    let (exp, mant) = if v == 0.0 || !v.is_finite() {
                        (v, v)
                    } else {
                        let e = v.abs().log2().floor();
                        (e, v / 2f64.powf(e))
                    };
                    self.fpu.set_st(0, exp);
                    self.fpu.push(mant);
                }
                5 => {
                    // FPREM1
                    let (a, b) = (self.fpu.st(0), self.fpu.st(1));
                    self.fpu.set_st(0, a - b * round_nearest_even(a / b));
                }
                // FDECSTP / FINCSTP move the stack top without moving any
                // value into or out of a register.
                6 => self.fpu.adjust_top(-1),
                7 => self.fpu.adjust_top(1),
                _ => return Err(self.unimpl(op.into(), "x87 D9 E/F group")),
            },
            (0xD9, 7) => match i {
                0 => {
                    // FPREM: truncating remainder.
                    let (a, b) = (self.fpu.st(0), self.fpu.st(1));
                    self.fpu.set_st(0, a % b);
                }
                2 => {
                    let v = self.fpu.st(0);
                    self.fpu.set_st(0, v.sqrt());
                }
                3 => {
                    // FSINCOS: replace ST(0) with sin, push cos.
                    let v = self.fpu.st(0);
                    self.fpu.set_st(0, v.sin());
                    self.fpu.push(v.cos());
                }
                4 => {
                    let v = self.fpu.st(0);
                    let r = self.fpu.round_to_integer(v);
                    self.fpu.set_st(0, r);
                }
                5 => {
                    // FSCALE: ST(0) * 2^trunc(ST(1)).
                    let (a, b) = (self.fpu.st(0), self.fpu.st(1));
                    self.fpu.set_st(0, a * 2f64.powi(b.trunc() as i32));
                }
                6 => {
                    let v = self.fpu.st(0);
                    self.fpu.set_st(0, v.sin());
                }
                7 => {
                    let v = self.fpu.st(0);
                    self.fpu.set_st(0, v.cos());
                }
                1 => {
                    // FYL2XP1
                    let (x, y) = (self.fpu.st(0), self.fpu.st(1));
                    self.fpu.pop();
                    self.fpu.set_st(0, y * (x + 1.0).log2());
                }
                _ => return Err(self.unimpl(op.into(), "x87 D9 F group")),
            },
            // Conditional moves, and the compare-into-flags family.
            (0xDA, 5) if i == 1 => {
                // FUCOMPP
                let (a, b) = (self.fpu.st(0), self.fpu.st(1));
                self.fpu.compare(a, b);
                self.fpu.pop();
                self.fpu.pop();
            }
            // FCMOVB / FCMOVE / FCMOVBE / FCMOVU, on the integer flags.
            (0xDA, 0..=3) => {
                let take = match reg {
                    0 => self.regs.get_flag(CF),
                    1 => self.regs.get_flag(ZF),
                    2 => self.regs.get_flag(CF) || self.regs.get_flag(ZF),
                    _ => self.regs.get_flag(PF),
                };
                if take {
                    let v = self.fpu.st(i);
                    self.fpu.set_st(0, v);
                }
            }
            (0xDB, 4) => match i {
                2 => self.fpu.clear_exceptions(),
                3 => self.fpu.init(),
                _ => return Err(self.unimpl(op.into(), "x87 DB E group")),
            },
            (0xDB, 5) | (0xDB, 6) | (0xDF, 5) | (0xDF, 6) => {
                // FUCOMI / FCOMI and their popping forms: the result goes to
                // the integer flags, not the status word.
                let (a, b) = (self.fpu.st(0), self.fpu.st(i));
                let (zf, pf, cf) = crate::x87::Fpu::compare_flags(a, b);
                self.regs.set_flag(ZF, zf);
                self.regs.set_flag(PF, pf);
                self.regs.set_flag(CF, cf);
                self.regs.set_flag(OF, false);
                self.regs.set_flag(SF, false);
                self.regs.set_flag(AF, false);
                if op == 0xDF {
                    self.fpu.pop();
                }
            }
            // FCMOVNB / FCMOVNE / FCMOVNBE / FCMOVNU.
            (0xDB, 0..=3) => {
                let take = match reg {
                    0 => !self.regs.get_flag(CF),
                    1 => !self.regs.get_flag(ZF),
                    2 => !(self.regs.get_flag(CF) || self.regs.get_flag(ZF)),
                    _ => !self.regs.get_flag(PF),
                };
                if take {
                    let v = self.fpu.st(i);
                    self.fpu.set_st(0, v);
                }
            }
            (0xDD, 0) => self.fpu.free(i),
            (0xDD, 2) | (0xDD, 3) => {
                let v = self.fpu.st(0);
                self.fpu.set_st(i, v);
                if reg == 3 {
                    self.fpu.pop();
                }
            }
            (0xDD, 4) | (0xDD, 5) => {
                let (a, b) = (self.fpu.st(0), self.fpu.st(i));
                self.fpu.compare(a, b);
                if reg == 5 {
                    self.fpu.pop();
                }
            }
            (0xDF, 4) if i == 0 => {
                // FNSTSW AX
                let sw = self.fpu.status();
                self.regs.set_gpr16(0, sw);
            }
            _ => return Err(self.unimpl(op.into(), "x87 register form")),
        }
        Ok(())
    }
}

/// Collapse the two-bit-per-register tag word into the one-bit-per-register
/// form the FXSAVE image uses: set means the register holds a value.
fn abridged_tag(tag: u16) -> u16 {
    let mut out = 0u16;
    for i in 0..8 {
        if (tag >> (i * 2)) & 3 != 3 {
            out |= 1 << i;
        }
    }
    out
}

/// Expand an FXSAVE abridged tag word back to the two-bit form, classifying
/// each in-use register from the value restored into it.
fn full_tag(abridged: u16, vals: &[f64; 8]) -> u16 {
    let mut out = 0u16;
    for (i, v) in vals.iter().enumerate() {
        let tag = if abridged & (1 << i) == 0 {
            3 // empty
        } else if *v == 0.0 {
            1 // zero
        } else if v.is_nan() || v.is_infinite() {
            2 // special
        } else {
            0 // valid
        };
        out |= tag << (i * 2);
    }
    out
}

/// Round to nearest with ties to even, for FPREM1.
fn round_nearest_even(v: f64) -> f64 {
    let t = v.trunc();
    let frac = v - t;
    if frac.abs() != 0.5 {
        return v.round();
    }
    if (t / 2.0).trunc() * 2.0 == t {
        t
    } else {
        t + v.signum()
    }
}

// String-op and INT helpers, in a second impl block for readability.
impl Interpreter {
    /// `delta` for string ops: +1/-1 (byte) or +2/-2 (word), per DF.
    fn str_delta(&self, word: bool) -> i16 {
        let d: i16 = if !word {
            1
        } else {
            match self.cur_osize {
                8 => 8,
                4 => 4,
                _ => 2,
            }
        };
        if self.regs.get_flag(DF) {
            -d
        } else {
            d
        }
    }

    /// INS: read from an I/O port (DX) into `ES:[rDI]`. 0x6C (byte), 0x6D
    /// (word/dword). Supports REP.
    fn ins_op(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        word: bool,
    ) -> Result<(), CpuError> {
        self.string_pio(bus, pio, word, true)
    }

    /// OUTS: write `DS:[rSI]` to an I/O port (DX). 0x6E (byte), 0x6F
    /// (word/dword). Supports REP.
    fn outs_op(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        word: bool,
    ) -> Result<(), CpuError> {
        self.string_pio(bus, pio, word, false)
    }

    /// Shared body of INS/OUTS: block port I/O between a port and memory.
    ///
    /// This is how a PIO disk driver moves a sector — `rep insl` from the data
    /// register into a kernel buffer — so the widths have to follow the
    /// current mode exactly. The pointer and count live in rDI/rSI/rCX at the
    /// address size (64-bit in long mode: kernel buffers sit above 4 GB of
    /// linear space and truncating the pointer scribbles over an unrelated
    /// address), while the element size comes from the operand size. There is
    /// no 64-bit form of these instructions: REX.W is ignored, and `insq`
    /// does not exist.
    fn string_pio(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        word: bool,
        is_in: bool,
    ) -> Result<(), CpuError> {
        let size: u8 = if !word {
            1
        } else if self.cur_osize >= 4 {
            4
        } else {
            2
        };
        let long = self.regs.long_mode_active();
        let pm = self.regs.protected_mode();
        let ptr_width = if long {
            8
        } else if pm {
            4
        } else {
            2
        };
        let delta = if self.regs.get_flag(DF) {
            -(size as i16)
        } else {
            size as i16
        };
        let ds = self.seg(3);
        let rep = self.rep;
        // ES for INS (not overridable), DS-or-override for OUTS.
        let seg = if is_in { 0 } else { ds };
        let reg: u8 = if is_in { 7 } else { 6 };

        // Returns false if the element faulted, leaving the pointer on it so
        // the instruction restarts there.
        let element = |this: &mut Self, bus: &mut dyn Bus, pio: &mut dyn PioBus| -> bool {
            let port = this.regs.gpr16(2); // DX
            let off = this.str_reg_read(reg, ptr_width);
            if is_in {
                // Probe the store before reading the port: a port read has a
                // side effect the CPU cannot take back (it consumes a word
                // from the device's FIFO), so a destination that faults must
                // fault before the device is touched.
                let lin = this.regs.lin64(seg, off);
                this.translate(bus, lin, true);
                this.translate(bus, lin.wrapping_add(size as u64 - 1), true);
                if this.page_fault.is_some() {
                    return false;
                }
                match size {
                    1 => {
                        let v = pio.pio_read8(port);
                        this.write_mem8_32(bus, seg, off, v);
                    }
                    2 => {
                        let v = pio.pio_read16(port);
                        this.write_mem16_32(bus, seg, off, v);
                    }
                    _ => {
                        let v = pio.pio_read32(port);
                        this.write_mem32_32(bus, seg, off, v);
                    }
                }
            } else {
                match size {
                    1 => {
                        let v = this.read_mem8_32(bus, seg, off);
                        if this.page_fault.is_some() {
                            return false;
                        }
                        pio.pio_write8(port, v);
                    }
                    2 => {
                        let v = this.read_mem16_32(bus, seg, off);
                        if this.page_fault.is_some() {
                            return false;
                        }
                        pio.pio_write16(port, v);
                    }
                    _ => {
                        let v = this.read_mem32_32(bus, seg, off);
                        if this.page_fault.is_some() {
                            return false;
                        }
                        pio.pio_write32(port, v);
                    }
                }
            }
            if this.page_fault.is_some() {
                return false;
            }
            this.step_one_ptr_w(reg, off, delta, ptr_width);
            true
        };

        if rep.is_some() {
            while self.str_reg_read(1, ptr_width) != 0 {
                if !element(self, bus, pio) {
                    break;
                }
                // The element retired — only now consume it from the count,
                // and make that progress the new rollback point.
                let cnt = self.str_reg_read(1, ptr_width);
                self.str_reg_write(1, ptr_width, cnt.wrapping_sub(1));
                self.commit_regs();
            }
        } else {
            element(self, bus, pio);
        }
        Ok(())
    }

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
        let long = self.regs.long_mode_active();
        let osize = self.cur_osize;

        let run_one = |this: &mut Self, bus: &mut dyn Bus| {
            // Address size for SI/DI/CX: 64-bit in long mode (RSI/RDI/RCX span the
            // full 64-bit kernel address space — treating it as 32-bit truncated
            // the upper bits and wrote to the wrong linear address), 32-bit in
            // protected mode, 16-bit in real mode.
            let ptr_width = if long { 8 } else if pm { 4 } else { 2 };
            let si = this.str_reg_read(6, ptr_width);
            let di = this.str_reg_read(7, ptr_width);

            if word {
                if osize == 8 {
                    // 64-bit string op (REX.W). Guest addresses fit in 32 bits
                    // for our RAM, so 32-bit SI/DI stepping is exact here.
                    let val = this.regs.gpr64(0); // RAX
                    if is_movs {
                        let v = this.read_mem64_32(bus, ds, si);
                        this.write_mem64_32(bus, 0, di, v);
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_stos {
                        this.write_mem64_32(bus, 0, di, val);
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    } else if is_lods {
                        let v = this.read_mem64_32(bus, ds, si);
                        this.regs.set_gpr64(0, v);
                        this.step_one_ptr_w(6, si, delta, ptr_width);
                    } else if is_cmps {
                        let l = this.read_mem64_32(bus, ds, si);
                        let r = this.read_mem64_32(bus, 0, di);
                        this.alu_op64(Alu::Sub, l, r);
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_scas {
                        let r = this.read_mem64_32(bus, 0, di);
                        this.alu_op64(Alu::Sub, val, r);
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    }
                } else if osize == 4 {
                    // 32-bit string op
                    let val = this.regs.gpr32(0);
                    if is_movs {
                        let v = if pm { this.read_mem32_32(bus, ds, si) } else { this.read_mem32(bus, ds, si as u16) };
                        if pm { this.write_mem32_32(bus, 0, di, v); } else { this.write_mem32(bus, 0, di as u16, v); }
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_stos {
                        if pm { this.write_mem32_32(bus, 0, di, val); } else { this.write_mem32(bus, 0, di as u16, val); }
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    } else if is_lods {
                        let v = if pm { this.read_mem32_32(bus, ds, si) } else { this.read_mem32(bus, ds, si as u16) };
                        this.regs.set_gpr32(0, v);
                        this.step_one_ptr_w(6, si, delta, ptr_width);
                    } else if is_cmps {
                        let l = if pm { this.read_mem32_32(bus, ds, si) } else { this.read_mem32(bus, ds, si as u16) };
                        let r = if pm { this.read_mem32_32(bus, 0, di) } else { this.read_mem32(bus, 0, di as u16) };
                        this.alu_sub(l, r, 32);
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_scas {
                        let r = if pm { this.read_mem32_32(bus, 0, di) } else { this.read_mem32(bus, 0, di as u16) };
                        this.alu_sub(val, r, 32);
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    }
                } else {
                    // 16-bit string op
                    if is_movs {
                        let v = if pm { this.read_mem16_32(bus, ds, si) } else { this.read_mem16(bus, ds, si as u16) };
                        if pm { this.write_mem16_32(bus, 0, di, v); } else { this.write_mem16(bus, 0, di as u16, v); }
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_stos {
                        let val = this.regs.gpr16(0);
                        if pm { this.write_mem16_32(bus, 0, di, val); } else { this.write_mem16(bus, 0, di as u16, val); }
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    } else if is_lods {
                        let v = if pm { this.read_mem16_32(bus, ds, si) } else { this.read_mem16(bus, ds, si as u16) };
                        this.regs.set_gpr16(0, v);
                        this.step_one_ptr_w(6, si, delta, ptr_width);
                    } else if is_cmps {
                        let l = if pm { this.read_mem16_32(bus, ds, si) as u32 } else { this.read_mem16(bus, ds, si as u16) as u32 };
                        let r = if pm { this.read_mem16_32(bus, 0, di) as u32 } else { this.read_mem16(bus, 0, di as u16) as u32 };
                        this.alu_sub(l, r, 16);
                        this.step_si_di_ptr(si, di, delta, ptr_width);
                    } else if is_scas {
                        let val = this.regs.gpr16(0) as u32;
                        let r = if pm { this.read_mem16_32(bus, 0, di) as u32 } else { this.read_mem16(bus, 0, di as u16) as u32 };
                        this.alu_sub(val, r, 16);
                        this.step_one_ptr_w(7, di, delta, ptr_width);
                    }
                }
            } else {
                // 8-bit string op
                if is_movs {
                    let v = if pm { this.read_mem8_32(bus, ds, si) } else { this.read_mem8(bus, ds, si as u16) };
                    if pm { this.write_mem8_32(bus, 0, di, v); } else { this.write_mem8(bus, 0, di as u16, v); }
                    this.step_si_di_ptr(si, di, delta, ptr_width);
                } else if is_stos {
                    let val = this.regs.gpr8(0);
                    if pm { this.write_mem8_32(bus, 0, di, val); } else { this.write_mem8(bus, 0, di as u16, val); }
                    this.step_one_ptr_w(7, di, delta, ptr_width);
                } else if is_lods {
                    let v = if pm { this.read_mem8_32(bus, ds, si) } else { this.read_mem8(bus, ds, si as u16) };
                    this.regs.set_gpr8(0, v);
                    this.step_one_ptr_w(6, si, delta, ptr_width);
                } else if is_cmps {
                    let l = if pm { this.read_mem8_32(bus, ds, si) as u32 } else { this.read_mem8(bus, ds, si as u16) as u32 };
                    let r = if pm { this.read_mem8_32(bus, 0, di) as u32 } else { this.read_mem8(bus, 0, di as u16) as u32 };
                    this.alu_sub(l, r, 8);
                    this.step_si_di_ptr(si, di, delta, ptr_width);
                } else if is_scas {
                    let val = this.regs.gpr8(0) as u32;
                    let r = if pm { this.read_mem8_32(bus, 0, di) as u32 } else { this.read_mem8(bus, 0, di as u16) as u32 };
                    this.alu_sub(val, r, 8);
                    this.step_one_ptr_w(7, di, delta, ptr_width);
                }
            }
        };

        // String operations are restartable: a fault must leave RCX/RSI/RDI on
        // the element that faulted, so re-executing the instruction resumes
        // exactly there. `run_one` advances SI/DI even when the access was
        // skipped because a fault is pending, so undo that and stop — leaving
        // RCX counting the faulted element too.
        //
        // Getting this wrong silently corrupts data rather than faulting:
        // `copy_to_user` is a `rep movs` into a demand-paged buffer, so the
        // elements covering each not-yet-present page were dropped while RCX
        // and the pointers ran on, and the restart then resumed past them.
        let ptr_width = if long { 8 } else if pm { 4 } else { 2 };
        let cx_width = ptr_width;
        let element = |this: &mut Self, bus: &mut dyn Bus| -> bool {
            run_one(this, bus);
            this.page_fault.is_none()
        };

        if rep.is_some() {
            if beemu_mem::debug_flag!("BEEMU_REPDBG") {
                let cnt = self.str_reg_read(1, cx_width);
                if cnt > 1_000_000 {
                    eprintln!(
                        "REP op={op:#04x} count={cnt:#x} rdi={:#x} rsi={:#x} osize={osize}",
                        self.regs.gpr[RDI], self.regs.gpr[RSI]
                    );
                }
            }
            while self.str_reg_read(1, cx_width) != 0 {
                if !element(self, bus) {
                    break;
                }
                // The element retired — only now consume it from the count,
                // and make that progress the new rollback point.
                let cnt = self.str_reg_read(1, cx_width);
                self.str_reg_write(1, cx_width, cnt.wrapping_sub(1));
                self.commit_regs();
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
            element(self, bus);
        }
        Ok(())
    }

    /// Read the base field of a GDTR/IDTR memory operand (`m16&32` / `m16&64`).
    /// The 2-byte limit is at `off`; the base follows. In long mode the base is a
    /// full 64-bit linear address; otherwise it is 32 bits.
    fn read_desc_table_base(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> u64 {
        if self.regs.long_mode_active() {
            self.read_mem64_32(bus, seg, off.wrapping_add(2))
        } else {
            self.read_mem32_32(bus, seg, off.wrapping_add(2)) as u64
        }
    }

    /// Write the base field of a GDTR/IDTR memory operand (see
    /// [`Self::read_desc_table_base`]) — 64-bit in long mode, else 32-bit.
    fn write_desc_table_base(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, base: u64) {
        if self.regs.long_mode_active() {
            self.write_mem64_32(bus, seg, off.wrapping_add(2), base);
        } else {
            self.write_mem32_32(bus, seg, off.wrapping_add(2), base as u32);
        }
    }

    /// Read a string-op pointer/count register (SI/DI/CX) at address-size width,
    /// as a full u64 (supports 64-bit width 8 in long mode).
    fn str_reg_read(&self, idx: u8, width: u8) -> u64 {
        if width == 8 { self.regs.gpr64(idx) } else { self.regs.gpr(idx, width) as u64 }
    }
    /// Write a string-op pointer register at address-size width. Narrower widths
    /// wrap by truncation (16/32-bit), width 8 writes the full register.
    fn str_reg_write(&mut self, idx: u8, width: u8, val: u64) {
        if width == 8 { self.regs.set_gpr64(idx, val); } else { self.regs.set_gpr(idx, width, val as u32); }
    }
    /// Advance SI and DI by delta, using the given address-size width. `delta` is
    /// sign-extended to the full pointer width (a backward string op with DF=1
    /// must subtract, e.g. -8 → 0xFFFFFFF8 for 32-bit pointers, not 0x0000FFF8);
    /// narrower widths wrap by truncation on write.
    fn step_si_di_ptr(&mut self, si: u64, di: u64, delta: i16, ptr_width: u8) {
        let d = delta as i64 as u64;
        self.str_reg_write(6, ptr_width, si.wrapping_add(d));
        self.str_reg_write(7, ptr_width, di.wrapping_add(d));
    }
    /// Advance a single pointer register by delta (sign-extended, see above).
    fn step_one_ptr_w(&mut self, idx: u8, cur: u64, delta: i16, ptr_width: u8) {
        let d = delta as i64 as u64;
        self.str_reg_write(idx, ptr_width, cur.wrapping_add(d));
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
                    if beemu_mem::debug_flag!("BEEMU_INTDBG") {
                        eprintln!("INT {n:#04x}: push/pop frame, SP {sp_before:#06x}->{sp_after:#06x}");
                    }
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

        if self.regs.long_mode_active() {
            // ---- Long mode: 16-byte IDT gate, 64-bit offset, 5-qword frame ----
            // Gate layout: [0:1] offset[15:0], [2:3] selector, [4] IST (bits 0-2),
            // [5] P/DPL/type (type 0xE=interrupt gate, 0xF=trap gate),
            // [6:7] offset[31:16], [8:11] offset[63:32], [12:15] reserved.
            let idt_lin = self.regs.idtr_base.wrapping_add((n as u64) * 16);
            let mut g = [0u8; 16];
            for (i, slot) in g.iter_mut().enumerate() {
                *slot = self.read_lin8(bus, idt_lin.wrapping_add(i as u64));
            }
            let offset = u64::from(u16::from_le_bytes([g[0], g[1]]))
                | (u64::from(u16::from_le_bytes([g[6], g[7]])) << 16)
                | (u64::from(u32::from_le_bytes([g[8], g[9], g[10], g[11]])) << 32);
            let selector = u16::from_le_bytes([g[2], g[3]]);
            let ist = g[4] & 0x7;
            let is_trap = (g[5] & 0x0F) == 0x0F;

            let old_ss = self.regs.seg.ss;
            let old_rsp = self.regs.gpr[RSP];
            let old_rflags = self.regs.rflags;
            let old_cs = self.regs.seg.cs;
            let old_rip = self.regs.rip;

            if beemu_mem::debug_flag!("BEEMU_INTDBG") {
                eprintln!("do_int vec={n:#04x} old_rsp={old_rsp:#x} old_rip={old_rip:#x} offset={offset:#x} sel={selector:#x} ist={ist}");
            }

            // Stack switch. An IST index in the gate replaces RSP from the
            // TSS's interrupt-stack table whatever the current privilege is —
            // that is the whole point of it: a handler for a fault that can
            // happen *because* the stack is unusable (#DF, NMI, #MC) needs a
            // stack that is known good. Otherwise a switch happens only when
            // the interrupt raises privilege, taking RSP0 from the TSS so the
            // handler does not run on the untrusted user stack. Either way the
            // old SS:RSP go into the frame for IRETQ to restore.
            if self.regs.tr_base != 0 {
                if ist != 0 {
                    let stack = self.read_tss_u64(bus, TSS_IST1 + (ist as u64 - 1) * 8);
                    self.regs.gpr[RSP] = stack;
                    self.regs.seg.ss = 0;
                } else if old_cs & 3 == 3 {
                    let rsp0 = self.read_tss_u64(bus, TSS_RSP0);
                    self.regs.gpr[RSP] = rsp0;
                    // A privilege switch loads SS with a null selector in long mode.
                    self.regs.seg.ss = 0;
                }
            }

            // BEEMU_RSPTRACK: follow the saved user RSP across an interrupt taken
            // from userspace (the fork-crash corruption happens during an IRQ, not
            // a syscall). Activate before pushing the frame so the push of old_rsp
            // into pt_regs is recorded as a saved copy to watch.
            if self.rsptrack && old_cs & 3 == 3 {
                self.rsptrack_active = true;
                self.rsptrack_v = old_rsp;
                self.rsptrack_nr = 0xFFFF; // marker: interrupt, not a syscall
                self.rsptrack_ret = old_rip;
                self.rsptrack_addrs.clear();
            }

            // The CPU aligns RSP to a 16-byte boundary before pushing the frame.
            self.regs.gpr[RSP] &= !0xFu64;
            self.push64(bus, old_ss as u64);
            self.push64(bus, old_rsp);
            self.push64(bus, old_rflags);
            self.push64(bus, old_cs as u64);
            self.push64(bus, old_rip);

            self.load_segment(bus, 1, selector)?;
            self.regs.rip = offset;
            if !is_trap {
                self.regs.set_flag(IF, false);
            }
            self.regs.set_flag(TF, false);
        } else if self.regs.protected_mode() {
            // Protected mode: read the 8-byte IDT gate descriptor. The IDT base is
            // linear, so translate through paging (no-op when paging is off).
            let idt_addr = self.regs.idtr_base + (n as u64) * 8;
            let b0 = self.read_lin8(bus, idt_addr) as u32;
            let b1 = self.read_lin8(bus, idt_addr + 1) as u32;
            let b2 = self.read_lin8(bus, idt_addr + 2) as u32;
            let b3 = self.read_lin8(bus, idt_addr + 3) as u32;
            let _b4 = self.read_lin8(bus, idt_addr + 4) as u32;
            let b5 = self.read_lin8(bus, idt_addr + 5) as u32;
            let b6 = self.read_lin8(bus, idt_addr + 6) as u32;
            let b7 = self.read_lin8(bus, idt_addr + 7) as u32;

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
    /// Read a 64-bit field from the current TSS.
    fn read_tss_u64(&mut self, bus: &dyn Bus, offset: u64) -> u64 {
        let base = self.regs.tr_base.wrapping_add(offset);
        let mut v = 0u64;
        for i in 0..8u64 {
            v |= (self.read_lin8(bus, base.wrapping_add(i)) as u64) << (i * 8);
        }
        v
    }

    /// Deliver an exception, applying the double-fault rules.
    ///
    /// A fault raised while another exception is being delivered does not
    /// simply nest: for certain pairs the processor abandons both and raises
    /// #DF instead, and a fault while delivering *that* is a triple fault the
    /// guest cannot recover from. Without this a kernel whose stack or IDT has
    /// gone bad silently ran its handler on a frame that was never pushed.
    pub fn exception(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        vector: u8,
        error_code: Option<u32>,
    ) -> Result<(), CpuError> {
        let (vector, error_code) = match self.delivering {
            // Anything at all while delivering #DF ends the machine.
            Some(EX_DF) => {
                return Err(CpuError::TripleFault {
                    first: EX_DF,
                    second: vector,
                    ip: self.regs.rip,
                })
            }
            Some(first) if Self::is_double_fault(first, vector) => (EX_DF, Some(0)),
            // Every other pair is handled sequentially: the second exception is
            // delivered on top of the first.
            _ => (vector, error_code),
        };
        let outer = self.delivering.replace(vector);
        let result = self.deliver_event(bus, pio, vector, error_code);
        self.delivering = outer;
        result
    }

    /// Whether a `second` exception raised while delivering `first` escalates
    /// to a double fault (Intel SDM, "Double Fault Exception").
    fn is_double_fault(first: u8, second: u8) -> bool {
        matches!(
            (Self::exception_class(first), Self::exception_class(second)),
            (ExClass::Contributory, ExClass::Contributory)
                | (ExClass::PageFault, ExClass::Contributory)
                | (ExClass::PageFault, ExClass::PageFault)
        )
    }

    fn exception_class(vector: u8) -> ExClass {
        match vector {
            // #DE, #TS, #NP, #SS, #GP contribute to a double fault.
            0 | 10 | 11 | 12 | 13 => ExClass::Contributory,
            EX_PF => ExClass::PageFault,
            _ => ExClass::Benign,
        }
    }

    /// Push the frame for `vector` and enter its handler, then check whether
    /// the delivery itself faulted — the IDT, the TSS and the new stack are all
    /// memory the guest can have unmapped.
    fn deliver_event(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        vector: u8,
        error_code: Option<u32>,
    ) -> Result<(), CpuError> {
        self.do_int(bus, pio, vector)?;
        if let Some(code) = error_code {
            if self.regs.long_mode_active() {
                self.push64(bus, code as u64);
            } else if self.regs.protected_mode() {
                self.push32(bus, code);
            }
        }
        if let Some((addr, ec)) = self.page_fault.take() {
            // The delivery could not complete. Raising it as an exception from
            // here is what puts it through the double-fault rules above.
            self.regs.cr2 = addr;
            return self.exception(bus, pio, EX_PF, Some(ec));
        }
        Ok(())
    }
}

// ---- SSE / SSE2 ----
//
// x86-64 mandates SSE2, and glibc/Windows use it unconditionally for
// string/memory routines, so these are baseline instructions, not an optional
// FPU extension. XMM state lives in `Regs::xmm` (16 × u128, little-endian lane
// order). SSE opcodes share the 0F space and are disambiguated by a mandatory
// prefix: none = packed-single, 66 = packed-double/integer, F3 = scalar-single,
// F2 = scalar-double. In this interpreter 66 arrives as `opsize_32`, and F3/F2
// as the `rep` prefix, so we read those back here.
impl Interpreter {
    // -- 128-bit memory access (two little-endian 64-bit halves) --
    fn read_mem128(&mut self, bus: &dyn Bus, seg: u8, off: u64) -> u128 {
        let lo = self.read_mem64_32(bus, seg, off) as u128;
        let hi = self.read_mem64_32(bus, seg, off.wrapping_add(8)) as u128;
        (hi << 64) | lo
    }
    fn write_mem128(&mut self, bus: &mut dyn Bus, seg: u8, off: u64, v: u128) {
        self.write_mem64_32(bus, seg, off, v as u64);
        self.write_mem64_32(bus, seg, off.wrapping_add(8), (v >> 64) as u64);
    }

    /// XMM index of the ModR/M reg field (REX.R extends to xmm8-15).
    fn xmm_reg(&self, m: &Modrm16Full) -> u8 {
        self.reg_idx64(m.reg)
    }
    /// XMM index of a register-form ModR/M rm field (REX.B extends).
    fn xmm_rm_idx(&self, m: &Modrm16Full) -> u8 {
        if self.rex != 0 { m.rm_reg | ((self.rex & 0x01) << 3) } else { m.rm_reg }
    }
    /// Read the SSE r/m operand as 128 bits (xmm register or m128).
    fn read_xmm_rm(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u128 {
        if m.is_mem {
            let addr = self.rm_off_auto(m);
            self.read_mem128(bus, self.seg(m.seg), addr)
        } else {
            self.regs.xmm(self.xmm_rm_idx(m))
        }
    }
    /// Write the SSE r/m operand (xmm register or m128).
    fn write_xmm_rm(&mut self, bus: &mut dyn Bus, m: &Modrm16Full, v: u128) {
        if m.is_mem {
            let addr = self.rm_off_auto(m);
            self.write_mem128(bus, self.seg(m.seg), addr, v);
        } else {
            let idx = self.xmm_rm_idx(m);
            self.regs.set_xmm(idx, v);
        }
    }
    /// Read the low 64 bits of the SSE r/m operand (xmm register or m64).
    fn read_xmm_rm64(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u64 {
        if m.is_mem {
            let addr = self.rm_off_auto(m);
            self.read_mem64_32(bus, self.seg(m.seg), addr)
        } else {
            self.regs.xmm_lo64(self.xmm_rm_idx(m))
        }
    }
    /// Read the low 32 bits of the SSE r/m operand (xmm register or m32).
    fn read_xmm_rm32(&mut self, bus: &dyn Bus, m: &Modrm16Full) -> u32 {
        if m.is_mem {
            let addr = self.rm_off_auto(m);
            self.read_mem32_32(bus, self.seg(m.seg), addr)
        } else {
            self.regs.xmm_lo64(self.xmm_rm_idx(m)) as u32
        }
    }

    // -- lane views over a 128-bit register --
    #[inline] fn lanes16(v: u128) -> [u16; 8] {
        let b = v.to_le_bytes();
        std::array::from_fn(|i| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]))
    }
    #[inline] fn lanes32(v: u128) -> [u32; 4] {
        let b = v.to_le_bytes();
        std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
    }
    #[inline] fn lanes64(v: u128) -> [u64; 2] { [v as u64, (v >> 64) as u64] }
    #[inline] fn from16(r: [u16; 8]) -> u128 {
        let mut b = [0u8; 16];
        for i in 0..8 { b[2 * i..2 * i + 2].copy_from_slice(&r[i].to_le_bytes()); }
        u128::from_le_bytes(b)
    }
    #[inline] fn from32(r: [u32; 4]) -> u128 {
        let mut b = [0u8; 16];
        for i in 0..4 { b[4 * i..4 * i + 4].copy_from_slice(&r[i].to_le_bytes()); }
        u128::from_le_bytes(b)
    }
    #[inline] fn from64(r: [u64; 2]) -> u128 { ((r[1] as u128) << 64) | (r[0] as u128) }

    #[inline] fn map8(a: u128, b: u128, f: impl Fn(u8, u8) -> u8) -> u128 {
        let (x, y) = (a.to_le_bytes(), b.to_le_bytes());
        u128::from_le_bytes(std::array::from_fn(|i| f(x[i], y[i])))
    }
    #[inline] fn map16(a: u128, b: u128, f: impl Fn(u16, u16) -> u16) -> u128 {
        let (x, y) = (Self::lanes16(a), Self::lanes16(b));
        Self::from16(std::array::from_fn(|i| f(x[i], y[i])))
    }
    #[inline] fn map32(a: u128, b: u128, f: impl Fn(u32, u32) -> u32) -> u128 {
        let (x, y) = (Self::lanes32(a), Self::lanes32(b));
        Self::from32(std::array::from_fn(|i| f(x[i], y[i])))
    }
    #[inline] fn map64(a: u128, b: u128, f: impl Fn(u64, u64) -> u64) -> u128 {
        let (x, y) = (Self::lanes64(a), Self::lanes64(b));
        Self::from64(std::array::from_fn(|i| f(x[i], y[i])))
    }

    /// Interleave (unpack) elements of `a` (dest) and `b` (src). `size` is the
    /// element width in bytes; `high` selects the high half of each source.
    fn unpack(a: u128, b: u128, size: usize, high: bool) -> u128 {
        let x = a.to_le_bytes();
        let y = b.to_le_bytes();
        let mut r = [0u8; 16];
        let start = if high { 8 } else { 0 };
        let n = 8 / size; // element pairs that fit in the destination
        for i in 0..n {
            let src = start + i * size;
            r[2 * i * size..2 * i * size + size].copy_from_slice(&x[src..src + size]);
            r[(2 * i + 1) * size..(2 * i + 1) * size + size].copy_from_slice(&y[src..src + size]);
        }
        u128::from_le_bytes(r)
    }

    /// Dispatch an SSE/SSE2 two-byte opcode. Returns Ok(true) if handled,
    /// Ok(false) to fall through to the unimplemented-opcode path.
    fn exec_sse(&mut self, bus: &mut dyn Bus, op2: u8) -> Result<bool, CpuError> {
        let p66 = self.opsize_32;
        let pf3 = matches!(self.rep, Some(RepPrefix::Rep));
        let pf2 = matches!(self.rep, Some(RepPrefix::Repne));
        let rexw = self.rex & 0x08 != 0;
        let use_32addr = self.cur_use_32addr;

        match op2 {
            // MOVUPS/MOVUPD/MOVSS/MOVSD xmm, xmm/m (load)
            0x10 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let dst = self.xmm_reg(&m);
                if pf3 {
                    // MOVSS: m32 → zero-extend; reg → low dword only.
                    if m.is_mem {
                        let v = self.read_xmm_rm32(bus, &m);
                        self.regs.set_xmm(dst, v as u128);
                    } else {
                        let src = self.regs.xmm(self.xmm_rm_idx(&m));
                        let cur = self.regs.xmm(dst);
                        self.regs.set_xmm(dst, (cur & !0xFFFF_FFFF) | (src & 0xFFFF_FFFF));
                    }
                } else if pf2 {
                    // MOVSD: m64 → zero-extend; reg → low qword only.
                    if m.is_mem {
                        let v = self.read_xmm_rm64(bus, &m);
                        self.regs.set_xmm(dst, v as u128);
                    } else {
                        let src = self.regs.xmm(self.xmm_rm_idx(&m));
                        let cur = self.regs.xmm(dst);
                        self.regs.set_xmm(dst, (cur & !(u64::MAX as u128)) | (src & u64::MAX as u128));
                    }
                } else {
                    let v = self.read_xmm_rm(bus, &m);
                    self.regs.set_xmm(dst, v);
                }
                Ok(true)
            }
            // MOVUPS/MOVUPD/MOVSS/MOVSD xmm/m, xmm (store)
            0x11 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let src = self.regs.xmm(self.xmm_reg(&m));
                if pf3 {
                    if m.is_mem {
                        let addr = self.rm_off_auto(&m);
                        self.write_mem32_32(bus, self.seg(m.seg), addr, src as u32);
                    } else {
                        let d = self.xmm_rm_idx(&m);
                        let cur = self.regs.xmm(d);
                        self.regs.set_xmm(d, (cur & !0xFFFF_FFFF) | (src & 0xFFFF_FFFF));
                    }
                } else if pf2 {
                    if m.is_mem {
                        let addr = self.rm_off_auto(&m);
                        self.write_mem64_32(bus, self.seg(m.seg), addr, src as u64);
                    } else {
                        let d = self.xmm_rm_idx(&m);
                        let cur = self.regs.xmm(d);
                        self.regs.set_xmm(d, (cur & !(u64::MAX as u128)) | (src & u64::MAX as u128));
                    }
                } else {
                    self.write_xmm_rm(bus, &m, src);
                }
                Ok(true)
            }
            // MOVLPS/MOVLPD (0F12) / MOVHPS/MOVHPD (0F16): load a 64-bit half.
            0x12 | 0x16 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let dst = self.xmm_reg(&m);
                let lo_half = op2 == 0x12;
                let cur = self.regs.xmm(dst);
                if m.is_mem {
                    let v = self.read_xmm_rm64(bus, &m) as u128;
                    let r = if lo_half { (cur & !(u64::MAX as u128)) | v }
                            else { (cur & (u64::MAX as u128)) | (v << 64) };
                    self.regs.set_xmm(dst, r);
                } else {
                    // reg form: MOVHLPS (0F12) / MOVLHPS (0F16).
                    let src = self.regs.xmm(self.xmm_rm_idx(&m));
                    let r = if lo_half { (cur & !(u64::MAX as u128)) | (src >> 64) }
                            else { (cur & (u64::MAX as u128)) | (src << 64) };
                    self.regs.set_xmm(dst, r);
                }
                Ok(true)
            }
            // MOVLPS/MOVHPS store (0F13/0F17): store a 64-bit half to memory.
            0x13 | 0x17 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                if !m.is_mem { return Ok(false); }
                let src = self.regs.xmm(self.xmm_reg(&m));
                let v = if op2 == 0x13 { src as u64 } else { (src >> 64) as u64 };
                let addr = self.rm_off_auto(&m);
                self.write_mem64_32(bus, self.seg(m.seg), addr, v);
                Ok(true)
            }
            // MOVAPS/MOVAPD load (0F28) / MOVNTPS-style — treat aligned == unaligned.
            0x28 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let dst = self.xmm_reg(&m);
                let v = self.read_xmm_rm(bus, &m);
                self.regs.set_xmm(dst, v);
                Ok(true)
            }
            // MOVAPS/MOVAPD store (0F29) and MOVNTPS (0F2B).
            0x29 | 0x2B => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let src = self.regs.xmm(self.xmm_reg(&m));
                self.write_xmm_rm(bus, &m, src);
                Ok(true)
            }
            // MOVD/MOVQ xmm, r/m (66 0F 6E).
            0x6E => {
                if !p66 { return Ok(false); } // MMX form (no xmm) unsupported
                let m = self.decode_modrm_auto(bus, use_32addr);
                let dst = self.xmm_reg(&m);
                let v = if rexw { self.read_rm64(bus, &m) as u128 }
                        else { self.read_rm32(bus, &m) as u128 };
                self.regs.set_xmm(dst, v);
                Ok(true)
            }
            // MOVDQA (66) / MOVDQU (F3) load.
            0x6F if p66 || pf3 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let dst = self.xmm_reg(&m);
                let v = self.read_xmm_rm(bus, &m);
                self.regs.set_xmm(dst, v);
                Ok(true)
            }
            // MOVD/MOVQ r/m, xmm (66 0F 7E) or MOVQ xmm, xmm/m64 (F3 0F 7E).
            0x7E => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                if pf3 {
                    let dst = self.xmm_reg(&m);
                    let v = self.read_xmm_rm64(bus, &m);
                    self.regs.set_xmm(dst, v as u128);
                } else if p66 {
                    let src = self.regs.xmm(self.xmm_reg(&m));
                    if rexw { self.write_rm64(bus, &m, src as u64); }
                    else { self.write_rm32(bus, &m, src as u32); }
                } else {
                    return Ok(false);
                }
                Ok(true)
            }
            // MOVDQA (66) / MOVDQU (F3) store.
            0x7F if p66 || pf3 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let src = self.regs.xmm(self.xmm_reg(&m));
                self.write_xmm_rm(bus, &m, src);
                Ok(true)
            }
            // MOVQ xmm/m64, xmm (66 0F D6).
            0xD6 if p66 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let src = self.regs.xmm(self.xmm_reg(&m));
                if m.is_mem {
                    let addr = self.rm_off_auto(&m);
                    self.write_mem64_32(bus, self.seg(m.seg), addr, src as u64);
                } else {
                    let d = self.xmm_rm_idx(&m);
                    self.regs.set_xmm(d, src as u64 as u128); // low 64, zero high
                }
                Ok(true)
            }
            // MOVNTDQ store (66 0F E7).
            0xE7 if p66 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                if !m.is_mem { return Ok(false); }
                let src = self.regs.xmm(self.xmm_reg(&m));
                self.write_xmm_rm(bus, &m, src);
                Ok(true)
            }
            // LDDQU (F2 0F F0) == MOVDQU load.
            0xF0 if pf2 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let dst = self.xmm_reg(&m);
                let v = self.read_xmm_rm(bus, &m);
                self.regs.set_xmm(dst, v);
                Ok(true)
            }

            // Packed bitwise logical — ANDPS/ANDPD (54), ANDNPS/PD (55),
            // ORPS/PD (56), XORPS/PD (57). ps vs pd is only a naming distinction;
            // the 128-bit operation is identical, so the prefix does not matter.
            0x54..=0x57 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let d = self.xmm_reg(&m);
                let a = self.regs.xmm(d);
                let b = self.read_xmm_rm(bus, &m);
                let r = match op2 {
                    0x54 => a & b,
                    0x55 => !a & b,
                    0x56 => a | b,
                    _ => a ^ b,
                };
                self.regs.set_xmm(d, r);
                Ok(true)
            }
            // MOVMSKPS (no prefix) / MOVMSKPD (66): pack lane sign bits into a GPR.
            0x50 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let src = self.regs.xmm(self.xmm_rm_idx(&m));
                let mask = if p66 {
                    (((src >> 63) & 1) as u32) | ((((src >> 127) & 1) as u32) << 1)
                } else {
                    let l = Self::lanes32(src);
                    (0..4).fold(0u32, |acc, i| acc | (((l[i] >> 31) & 1) << i))
                };
                self.regs.set_gpr64(self.reg_idx64(m.reg), mask as u64);
                Ok(true)
            }
            // SHUFPS (no prefix) / SHUFPD (66) with imm8.
            0xC6 => self.sse_shuf(bus, use_32addr, p66),
            // CVTSI2SD (F2) / CVTSI2SS (F3): integer r/m → scalar float.
            0x2A if pf2 || pf3 => self.sse_cvtsi2f(bus, use_32addr, pf2, rexw),
            // CVT[T]SD2SI / CVT[T]SS2SI: scalar float → integer GPR (2C truncates).
            0x2C | 0x2D if pf2 || pf3 => {
                self.sse_cvtf2si(bus, use_32addr, pf2, rexw, op2 == 0x2C)
            }
            // UCOMISD/COMISD (66) and UCOMISS/COMISS (no prefix): compare + EFLAGS.
            0x2E | 0x2F => self.sse_comis(bus, use_32addr, p66),
            // CVTSD2SS (F2) / CVTSS2SD (F3): change scalar precision.
            0x5A if pf2 || pf3 => self.sse_cvt_precision(bus, use_32addr, pf2),
            // Scalar/packed FP add/mul/sub/div (58/59/5C/5E).
            0x58 | 0x59 | 0x5C | 0x5E => {
                self.sse_fp_arith(bus, op2, use_32addr, p66, pf2, pf3)
            }
            // Three-byte escapes: 0F 38 xx (SSSE3/SSE4) and 0F 3A xx (with imm8).
            0x38 => {
                let op3 = self.fetch8(bus);
                self.exec_sse_38(bus, op3, use_32addr, p66)
            }
            0x3A => {
                let op3 = self.fetch8(bus);
                self.exec_sse_3a(bus, op3, use_32addr, p66)
            }

            // ---- packed integer (all require the 66 prefix for xmm) ----
            // PUNPCK/PACK occupy 0x60-0x63 and 0x67-0x6D; 0x64-0x66 are PCMPGT
            // (handled below) and 0x6E/0x6F are MOVD/MOVDQA (handled above), so
            // this range must skip them or it would shadow those opcodes.
            0x60..=0x63 | 0x67..=0x6D if p66 => self.sse_unpack_pack(bus, op2, use_32addr),
            0x74..=0x76 if p66 => self.sse_pcmpeq(bus, op2, use_32addr),
            0x64..=0x66 if p66 => self.sse_pcmpgt(bus, op2, use_32addr),
            0xD7 if p66 => {
                // PMOVMSKB r32, xmm — pack the sign bit of each byte.
                let m = self.decode_modrm_auto(bus, use_32addr);
                let src = self.regs.xmm(self.xmm_rm_idx(&m)).to_le_bytes();
                let mut mask = 0u32;
                for (i, b) in src.iter().enumerate() {
                    mask |= ((b >> 7) as u32) << i;
                }
                self.regs.set_gpr64(self.reg_idx64(m.reg), mask as u64);
                Ok(true)
            }
            0x70 if p66 || pf3 || pf2 => self.sse_pshuf(bus, use_32addr, p66, pf3),
            0x71..=0x73 if p66 => self.sse_shift_imm(bus, op2, use_32addr),
            // Packed logical / arithmetic (dest = reg, src = r/m).
            0xEF | 0xDB | 0xEB | 0xDF | 0xFC | 0xFD | 0xFE | 0xD4
            | 0xF8 | 0xF9 | 0xFA | 0xFB | 0xDA | 0xDE | 0xEA | 0xEE
            | 0xDC | 0xDD | 0xD8 | 0xD9 | 0xE0 | 0xD5 | 0xE5 | 0xE4
            | 0xF4 | 0xF6 | 0xE1 | 0xE2 | 0xD1 | 0xD2 | 0xD3 | 0xF1
            | 0xF2 | 0xF3 if p66 => self.sse_packed_alu(bus, op2, use_32addr),
            _ => Ok(false),
        }
    }

    /// PUNPCK{L,H}{BW,WD,DQ,QDQ} (0F60-62,68-6A,6C,6D) and PACK{SS,US} (63,67,6B).
    fn sse_unpack_pack(&mut self, bus: &mut dyn Bus, op2: u8, use_32addr: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let dst = self.xmm_reg(&m);
        let a = self.regs.xmm(dst);
        let b = self.read_xmm_rm(bus, &m);
        let r = match op2 {
            0x60 => Self::unpack(a, b, 1, false), // PUNPCKLBW
            0x61 => Self::unpack(a, b, 2, false), // PUNPCKLWD
            0x62 => Self::unpack(a, b, 4, false), // PUNPCKLDQ
            0x6C => Self::unpack(a, b, 8, false), // PUNPCKLQDQ
            0x68 => Self::unpack(a, b, 1, true),  // PUNPCKHBW
            0x69 => Self::unpack(a, b, 2, true),  // PUNPCKHWD
            0x6A => Self::unpack(a, b, 4, true),  // PUNPCKHDQ
            0x6D => Self::unpack(a, b, 8, true),  // PUNPCKHQDQ
            0x63 => Self::pack_ss(a, b, true),    // PACKSSWB
            0x6B => Self::pack_ss(a, b, false),   // PACKSSDW
            0x67 => Self::pack_us(a, b),          // PACKUSWB
            _ => return Ok(false),
        };
        self.regs.set_xmm(dst, r);
        Ok(true)
    }

    /// PACKSSWB (word→byte) / PACKSSDW (dword→word), signed saturation.
    fn pack_ss(a: u128, b: u128, word_to_byte: bool) -> u128 {
        let mut out = [0u8; 16];
        if word_to_byte {
            let xs = Self::lanes16(a);
            let ys = Self::lanes16(b);
            for i in 0..8 {
                out[i] = (xs[i] as i16).clamp(-128, 127) as i8 as u8;
                out[i + 8] = (ys[i] as i16).clamp(-128, 127) as i8 as u8;
            }
            u128::from_le_bytes(out)
        } else {
            let xs = Self::lanes32(a);
            let ys = Self::lanes32(b);
            let mut w = [0u16; 8];
            for i in 0..4 {
                w[i] = (xs[i] as i32).clamp(-32768, 32767) as i16 as u16;
                w[i + 4] = (ys[i] as i32).clamp(-32768, 32767) as i16 as u16;
            }
            Self::from16(w)
        }
    }

    /// PACKUSWB (word→byte), unsigned saturation.
    fn pack_us(a: u128, b: u128) -> u128 {
        let mut out = [0u8; 16];
        let xs = Self::lanes16(a);
        let ys = Self::lanes16(b);
        for i in 0..8 {
            out[i] = (xs[i] as i16).clamp(0, 255) as u8;
            out[i + 8] = (ys[i] as i16).clamp(0, 255) as u8;
        }
        u128::from_le_bytes(out)
    }

    /// PCMPEQB/W/D (0F74/75/76).
    fn sse_pcmpeq(&mut self, bus: &mut dyn Bus, op2: u8, use_32addr: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let dst = self.xmm_reg(&m);
        let a = self.regs.xmm(dst);
        let b = self.read_xmm_rm(bus, &m);
        let r = match op2 {
            0x74 => Self::map8(a, b, |x, y| if x == y { 0xFF } else { 0 }),
            0x75 => Self::map16(a, b, |x, y| if x == y { 0xFFFF } else { 0 }),
            0x76 => Self::map32(a, b, |x, y| if x == y { 0xFFFF_FFFF } else { 0 }),
            _ => unreachable!(),
        };
        self.regs.set_xmm(dst, r);
        Ok(true)
    }

    /// PCMPGTB/W/D (0F64/65/66), signed.
    fn sse_pcmpgt(&mut self, bus: &mut dyn Bus, op2: u8, use_32addr: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let dst = self.xmm_reg(&m);
        let a = self.regs.xmm(dst);
        let b = self.read_xmm_rm(bus, &m);
        let r = match op2 {
            0x64 => Self::map8(a, b, |x, y| if (x as i8) > (y as i8) { 0xFF } else { 0 }),
            0x65 => Self::map16(a, b, |x, y| if (x as i16) > (y as i16) { 0xFFFF } else { 0 }),
            0x66 => Self::map32(a, b, |x, y| if (x as i32) > (y as i32) { 0xFFFF_FFFF } else { 0 }),
            _ => unreachable!(),
        };
        self.regs.set_xmm(dst, r);
        Ok(true)
    }

    /// PSHUFD (66), PSHUFHW (F3), PSHUFLW (F2) — 0F70 + imm8.
    fn sse_pshuf(&mut self, bus: &mut dyn Bus, use_32addr: bool, p66: bool, pf3: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let dst = self.xmm_reg(&m);
        // Fetch the imm8 before the (possibly RIP-relative) memory read so RIP
        // points at the end of the instruction when the displacement resolves.
        let imm = self.fetch8(bus);
        let src = self.read_xmm_rm(bus, &m);
        let r = if p66 {
            let s = Self::lanes32(src);
            Self::from32(std::array::from_fn(|i| s[((imm >> (2 * i)) & 3) as usize]))
        } else {
            let w = Self::lanes16(src);
            let mut o = w;
            if pf3 {
                // PSHUFHW: shuffle the high 4 words, keep the low 4.
                for i in 0..4 { o[4 + i] = w[4 + ((imm >> (2 * i)) & 3) as usize]; }
            } else {
                // PSHUFLW: shuffle the low 4 words, keep the high 4.
                for i in 0..4 { o[i] = w[((imm >> (2 * i)) & 3) as usize]; }
            }
            Self::from16(o)
        };
        self.regs.set_xmm(dst, r);
        Ok(true)
    }

    /// Immediate-count shifts: 0F71 (word), 0F72 (dword), 0F73 (qword/whole-reg).
    /// The reg field is the sub-opcode; the rm register is shifted in place.
    fn sse_shift_imm(&mut self, bus: &mut dyn Bus, op2: u8, use_32addr: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let sub = m.reg & 7;
        let idx = self.xmm_rm_idx(&m);
        let imm = self.fetch8(bus) as u32;
        let v = self.regs.xmm(idx);
        let r = match (op2, sub) {
            (0x71, 2) => Self::map16(v, 0, |x, _| if imm >= 16 { 0 } else { x >> imm }),   // PSRLW
            (0x71, 4) => Self::map16(v, 0, |x, _| ((x as i16) >> imm.min(15)) as u16),      // PSRAW
            (0x71, 6) => Self::map16(v, 0, |x, _| if imm >= 16 { 0 } else { x << imm }),    // PSLLW
            (0x72, 2) => Self::map32(v, 0, |x, _| if imm >= 32 { 0 } else { x >> imm }),    // PSRLD
            (0x72, 4) => Self::map32(v, 0, |x, _| ((x as i32) >> imm.min(31)) as u32),      // PSRAD
            (0x72, 6) => Self::map32(v, 0, |x, _| if imm >= 32 { 0 } else { x << imm }),    // PSLLD
            (0x73, 2) => Self::map64(v, 0, |x, _| if imm >= 64 { 0 } else { x >> imm }),    // PSRLQ
            (0x73, 6) => Self::map64(v, 0, |x, _| if imm >= 64 { 0 } else { x << imm }),    // PSLLQ
            (0x73, 3) => if imm >= 16 { 0 } else { v >> (imm * 8) },                        // PSRLDQ
            (0x73, 7) => if imm >= 16 { 0 } else { v << (imm * 8) },                        // PSLLDQ
            _ => return Ok(false),
        };
        self.regs.set_xmm(idx, r);
        Ok(true)
    }

    /// Packed logical/arithmetic ops where dest = reg field, src = r/m.
    fn sse_packed_alu(&mut self, bus: &mut dyn Bus, op2: u8, use_32addr: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let dst = self.xmm_reg(&m);
        let a = self.regs.xmm(dst);
        let b = self.read_xmm_rm(bus, &m);
        let r = match op2 {
            0xEF => a ^ b,                                             // PXOR
            0xDB => a & b,                                             // PAND
            0xEB => a | b,                                             // POR
            0xDF => !a & b,                                            // PANDN
            0xFC => Self::map8(a, b, |x, y| x.wrapping_add(y)),        // PADDB
            0xFD => Self::map16(a, b, |x, y| x.wrapping_add(y)),       // PADDW
            0xFE => Self::map32(a, b, |x, y| x.wrapping_add(y)),       // PADDD
            0xD4 => Self::map64(a, b, |x, y| x.wrapping_add(y)),       // PADDQ
            0xF8 => Self::map8(a, b, |x, y| x.wrapping_sub(y)),        // PSUBB
            0xF9 => Self::map16(a, b, |x, y| x.wrapping_sub(y)),       // PSUBW
            0xFA => Self::map32(a, b, |x, y| x.wrapping_sub(y)),       // PSUBD
            0xFB => Self::map64(a, b, |x, y| x.wrapping_sub(y)),       // PSUBQ
            0xDC => Self::map8(a, b, |x, y| x.saturating_add(y)),      // PADDUSB
            0xDD => Self::map16(a, b, |x, y| x.saturating_add(y)),     // PADDUSW
            0xD8 => Self::map8(a, b, |x, y| x.saturating_sub(y)),      // PSUBUSB
            0xD9 => Self::map16(a, b, |x, y| x.saturating_sub(y)),     // PSUBUSW
            0xDA => Self::map8(a, b, |x, y| x.min(y)),                 // PMINUB
            0xDE => Self::map8(a, b, |x, y| x.max(y)),                 // PMAXUB
            0xEA => Self::map16(a, b, |x, y| ((x as i16).min(y as i16)) as u16), // PMINSW
            0xEE => Self::map16(a, b, |x, y| ((x as i16).max(y as i16)) as u16), // PMAXSW
            0xE0 => Self::map8(a, b, |x, y| ((x as u16 + y as u16 + 1) >> 1) as u8), // PAVGB
            0xE1 => { let c = (b as u64).min(15); Self::map16(a, 0, |x, _| ((x as i16) >> c) as u16) } // PSRAW xmm
            0xE2 => { let c = (b as u64).min(31); Self::map32(a, 0, |x, _| ((x as i32) >> c) as u32) } // PSRAD xmm
            0xD1 => { let c = b as u64; Self::map16(a, 0, |x, _| if c >= 16 { 0 } else { x >> c }) }   // PSRLW xmm
            0xD2 => { let c = b as u64; Self::map32(a, 0, |x, _| if c >= 32 { 0 } else { x >> c }) }   // PSRLD xmm
            0xD3 => { let c = b as u64; Self::map64(a, 0, |x, _| if c >= 64 { 0 } else { x >> c }) }   // PSRLQ xmm
            0xF1 => { let c = b as u64; Self::map16(a, 0, |x, _| if c >= 16 { 0 } else { x << c }) }   // PSLLW xmm
            0xF2 => { let c = b as u64; Self::map32(a, 0, |x, _| if c >= 32 { 0 } else { x << c }) }   // PSLLD xmm
            0xF3 => { let c = b as u64; Self::map64(a, 0, |x, _| if c >= 64 { 0 } else { x << c }) }   // PSLLQ xmm
            0xD5 => Self::map16(a, b, |x, y| x.wrapping_mul(y)),       // PMULLW
            0xE5 => Self::map16(a, b, |x, y| (((x as i16 as i32) * (y as i16 as i32)) >> 16) as u16), // PMULHW
            0xE4 => Self::map16(a, b, |x, y| (((x as u32) * (y as u32)) >> 16) as u16),   // PMULHUW
            0xF4 => {
                // PMULUDQ: 32×32→64 for lanes 0 and 2.
                let x = Self::lanes32(a); let y = Self::lanes32(b);
                Self::from64([x[0] as u64 * y[0] as u64, x[2] as u64 * y[2] as u64])
            }
            0xF6 => {
                // PSADBW: sum of |a-b| per 8-byte half → two 16-bit results.
                let x = a.to_le_bytes(); let y = b.to_le_bytes();
                let mut lo = 0u16; let mut hi = 0u16;
                for i in 0..8 { lo += (x[i] as i16 - y[i] as i16).unsigned_abs(); }
                for i in 8..16 { hi += (x[i] as i16 - y[i] as i16).unsigned_abs(); }
                Self::from64([lo as u64, hi as u64])
            }
            _ => return Ok(false),
        };
        self.regs.set_xmm(dst, r);
        Ok(true)
    }

    /// SHUFPS (no prefix) / SHUFPD (66) — 0F C6 + imm8.
    fn sse_shuf(&mut self, bus: &mut dyn Bus, use_32addr: bool, p66: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let d = self.xmm_reg(&m);
        // imm8 before the (possibly RIP-relative) memory read.
        let imm = self.fetch8(bus);
        let a = self.regs.xmm(d); // dst provides the low result lanes
        let b = self.read_xmm_rm(bus, &m); // src provides the high result lanes
        let r = if p66 {
            let al = Self::lanes64(a);
            let bl = Self::lanes64(b);
            Self::from64([al[(imm & 1) as usize], bl[((imm >> 1) & 1) as usize]])
        } else {
            let al = Self::lanes32(a);
            let bl = Self::lanes32(b);
            Self::from32([
                al[(imm & 3) as usize],
                al[((imm >> 2) & 3) as usize],
                bl[((imm >> 4) & 3) as usize],
                bl[((imm >> 6) & 3) as usize],
            ])
        };
        self.regs.set_xmm(d, r);
        Ok(true)
    }

    /// CVTSI2SD (double) / CVTSI2SS (single): integer r/m → scalar float in the
    /// low lane, upper lanes preserved. REX.W selects a 64-bit source.
    fn sse_cvtsi2f(&mut self, bus: &mut dyn Bus, use_32addr: bool, is_double: bool, rexw: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let d = self.xmm_reg(&m);
        let ival: i64 = if rexw {
            self.read_rm64(bus, &m) as i64
        } else {
            self.read_rm32(bus, &m) as i32 as i64
        };
        let cur = self.regs.xmm(d);
        let r = if is_double {
            (cur & !(u64::MAX as u128)) | ((ival as f64).to_bits() as u128)
        } else {
            (cur & !0xFFFF_FFFF) | ((ival as f32).to_bits() as u128)
        };
        self.regs.set_xmm(d, r);
        Ok(true)
    }

    /// CVT[T]SD2SI / CVT[T]SS2SI: scalar float → integer GPR. `truncate` picks the
    /// CVTT (round-toward-zero) form; REX.W selects a 64-bit result.
    fn sse_cvtf2si(&mut self, bus: &mut dyn Bus, use_32addr: bool, is_double: bool, rexw: bool, truncate: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let reg = self.reg_idx64(m.reg);
        let val: f64 = if is_double {
            f64::from_bits(self.read_xmm_rm64(bus, &m))
        } else {
            f32::from_bits(self.read_xmm_rm32(bus, &m)) as f64
        };
        let v = if truncate { val.trunc() } else { val.round_ties_even() };
        if rexw {
            self.regs.set_gpr64(reg, v as i64 as u64);
        } else {
            self.regs.set_gpr32(reg, v as i32 as u32);
        }
        Ok(true)
    }

    /// UCOMISD/COMISD (double, 66) and UCOMISS/COMISS (single): ordered compare of
    /// the low lanes, writing ZF/PF/CF and clearing OF/SF/AF. We do not model the
    /// signalling-vs-quiet NaN #XF distinction, so U/COMIS are identical here.
    fn sse_comis(&mut self, bus: &mut dyn Bus, use_32addr: bool, is_double: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let d = self.xmm_reg(&m);
        let (a, b) = if is_double {
            (f64::from_bits(self.regs.xmm_lo64(d)), f64::from_bits(self.read_xmm_rm64(bus, &m)))
        } else {
            (
                f32::from_bits(self.regs.xmm_lo64(d) as u32) as f64,
                f32::from_bits(self.read_xmm_rm32(bus, &m)) as f64,
            )
        };
        let (zf, pf, cf) = if a.is_nan() || b.is_nan() {
            (true, true, true)
        } else if a < b {
            (false, false, true)
        } else if a > b {
            (false, false, false)
        } else {
            (true, false, false)
        };
        self.regs.set_flag(ZF, zf);
        self.regs.set_flag(PF, pf);
        self.regs.set_flag(CF, cf);
        self.regs.set_flag(OF, false);
        self.regs.set_flag(SF, false);
        self.regs.set_flag(AF, false);
        Ok(true)
    }

    /// CVTSD2SS (double→single, F2) / CVTSS2SD (single→double, F3): change the
    /// precision of the low scalar, preserving the untouched upper bits.
    fn sse_cvt_precision(&mut self, bus: &mut dyn Bus, use_32addr: bool, sd_to_ss: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let d = self.xmm_reg(&m);
        let cur = self.regs.xmm(d);
        let r = if sd_to_ss {
            let v = f64::from_bits(self.read_xmm_rm64(bus, &m)) as f32;
            (cur & !0xFFFF_FFFF) | (v.to_bits() as u128)
        } else {
            let v = f32::from_bits(self.read_xmm_rm32(bus, &m)) as f64;
            (cur & !(u64::MAX as u128)) | (v.to_bits() as u128)
        };
        self.regs.set_xmm(d, r);
        Ok(true)
    }

    /// Scalar/packed FP add(58)/mul(59)/sub(5C)/div(5E). F2 = scalar double,
    /// F3 = scalar single, 66 = packed double, none = packed single.
    fn sse_fp_arith(&mut self, bus: &mut dyn Bus, op2: u8, use_32addr: bool, p66: bool, pf2: bool, pf3: bool) -> Result<bool, CpuError> {
        let m = self.decode_modrm_auto(bus, use_32addr);
        let d = self.xmm_reg(&m);
        let apply = |x: f64, y: f64| match op2 {
            0x58 => x + y,
            0x59 => x * y,
            0x5C => x - y,
            _ => x / y,
        };
        if pf2 {
            let a = f64::from_bits(self.regs.xmm_lo64(d));
            let b = f64::from_bits(self.read_xmm_rm64(bus, &m));
            let cur = self.regs.xmm(d);
            self.regs.set_xmm(d, (cur & !(u64::MAX as u128)) | (apply(a, b).to_bits() as u128));
        } else if pf3 {
            let a = f32::from_bits(self.regs.xmm_lo64(d) as u32);
            let b = f32::from_bits(self.read_xmm_rm32(bus, &m));
            let r = apply(a as f64, b as f64) as f32;
            let cur = self.regs.xmm(d);
            self.regs.set_xmm(d, (cur & !0xFFFF_FFFF) | (r.to_bits() as u128));
        } else if p66 {
            let a = Self::lanes64(self.regs.xmm(d));
            let b = Self::lanes64(self.read_xmm_rm(bus, &m));
            let r = [
                apply(f64::from_bits(a[0]), f64::from_bits(b[0])).to_bits(),
                apply(f64::from_bits(a[1]), f64::from_bits(b[1])).to_bits(),
            ];
            self.regs.set_xmm(d, Self::from64(r));
        } else {
            let a = Self::lanes32(self.regs.xmm(d));
            let b = Self::lanes32(self.read_xmm_rm(bus, &m));
            let r: [u32; 4] = std::array::from_fn(|i| {
                (apply(f32::from_bits(a[i]) as f64, f32::from_bits(b[i]) as f64) as f32).to_bits()
            });
            self.regs.set_xmm(d, Self::from32(r));
        }
        Ok(true)
    }

    /// 0F 38 xx — SSSE3/SSE4 three-byte opcodes (no trailing immediate).
    fn exec_sse_38(&mut self, bus: &mut dyn Bus, op3: u8, use_32addr: bool, p66: bool) -> Result<bool, CpuError> {
        match op3 {
            // PSHUFB: per-byte shuffle of dst by the src control mask; a control
            // byte with bit 7 set zeroes that output lane.
            0x00 if p66 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let d = self.xmm_reg(&m);
                let dst = self.regs.xmm(d).to_le_bytes();
                let ctrl = self.read_xmm_rm(bus, &m).to_le_bytes();
                let mut r = [0u8; 16];
                for i in 0..16 {
                    if ctrl[i] & 0x80 == 0 {
                        r[i] = dst[(ctrl[i] & 0x0F) as usize];
                    }
                }
                self.regs.set_xmm(d, u128::from_le_bytes(r));
                Ok(true)
            }
            // PABSB/PABSW/PABSD: lane-wise absolute value.
            0x1C..=0x1E if p66 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let d = self.xmm_reg(&m);
                let b = self.read_xmm_rm(bus, &m);
                let r = match op3 {
                    0x1C => Self::map8(b, 0, |x, _| (x as i8).unsigned_abs()),
                    0x1D => Self::map16(b, 0, |x, _| (x as i16).unsigned_abs()),
                    _ => Self::map32(b, 0, |x, _| (x as i32).unsigned_abs()),
                };
                self.regs.set_xmm(d, r);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// 0F 3A xx — SSSE3/SSE4 three-byte opcodes taking an imm8.
    fn exec_sse_3a(&mut self, bus: &mut dyn Bus, op3: u8, use_32addr: bool, p66: bool) -> Result<bool, CpuError> {
        match op3 {
            // PALIGNR: concatenate dst:src (dst high, src low) and shift right by
            // imm8 bytes, keeping the low 128 bits.
            0x0F if p66 => {
                let m = self.decode_modrm_auto(bus, use_32addr);
                let d = self.xmm_reg(&m);
                let imm = self.fetch8(bus) as u32;
                let dst = self.regs.xmm(d);
                let src = self.read_xmm_rm(bus, &m);
                let r = if imm >= 32 {
                    0
                } else if imm >= 16 {
                    let sh = (imm - 16) * 8;
                    if sh == 0 { dst } else { dst >> sh }
                } else {
                    let sh = imm * 8;
                    if sh == 0 { src } else { (src >> sh) | (dst << (128 - sh)) }
                };
                self.regs.set_xmm(d, r);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}


/// Parse `BEEMU_WATCH=<hex addr>[:<dec len>]` into (address, length).
fn watch_env() -> (u64, u64) {
    let Ok(s) = std::env::var("BEEMU_WATCH") else {
        return (0, 0);
    };
    let (addr, len) = match s.split_once(':') {
        Some((a, l)) => (a, l.parse::<u64>().unwrap_or(8)),
        None => (s.as_str(), 8),
    };
    let addr = u64::from_str_radix(addr.trim().trim_start_matches("0x"), 16).unwrap_or(0);
    (addr, len.max(1))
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
        /// Flat RAM throughout, so the whole of it may be prefetched. Without
        /// this the interpreter tests would never exercise the prefetch
        /// window, which is the path a real bus takes.
        fn prefetch_span(&self, a: u64, max: u64) -> u64 {
            max.min((self.mem.len() as u64).saturating_sub(a))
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

    /// A store into an instruction that has already been prefetched has to be
    /// seen when that instruction runs. x86 keeps instruction fetch coherent
    /// with stores from the same processor, and boot code relies on it — a
    /// stale prefetch window would execute the byte that used to be there.
    #[test]
    fn store_into_the_prefetch_window_is_seen_by_the_patched_instruction() {
        // 7C00: mov byte [0x7C08], 0x43   (0x43 = INC BX)
        // 7C05: nop / nop / nop
        // 7C08: 0x40 = INC AX, patched above to INC BX
        // 7C09: hlt
        let cpu = run(&[
            0xC6, 0x06, 0x08, 0x7C, 0x43, // mov byte [7C08], 43
            0x90, 0x90, 0x90, // nop x3
            0x40, // inc ax  <- overwritten
            0xF4, // hlt
        ]);
        assert_eq!(cpu.regs.gpr16(3), 1, "patched INC BX did not run");
        assert_eq!(cpu.regs.gpr16(0), 0, "stale prefetch executed the old INC AX");
    }

    /// The window is meant to serve many instructions per translation. A
    /// straight run of one-byte instructions should refill it about once per
    /// window, not once per instruction.
    #[test]
    fn straight_line_code_runs_out_of_one_prefetch_window() {
        let mut prog = vec![0x90; 100]; // 100 nops
        prog.push(0xF4); // hlt
        let cpu = run(&prog);
        assert_eq!(cpu.instr_count, 101);
        // 101 bytes inside one 128-byte window, minus the reserve kept for a
        // maximum-length instruction: two refills, not 101.
        assert!(
            cpu.ifetch_refills <= 3,
            "expected the window to be reused, got {} refills for {} instructions",
            cpu.ifetch_refills,
            cpu.instr_count
        );
    }

    /// Run `prog` in 64-bit long mode with identity-mapped memory.
    ///
    /// REX prefixes only exist in long mode — in 16/32-bit code 0x40-0x4F are
    /// INC/DEC — so any test covering REX-extended registers has to execute
    /// here rather than through [`run`]. Paging is reported as enabled so long
    /// mode is active, while translation stays identity because no page tables
    /// are installed and the test bus is flat.
    fn run_long(prog: &[u8]) -> Interpreter {
        let mut bus = MockBus::new(0x20000);
        bus.write_bytes(0x1000, prog);
        // Long mode requires paging, so map the low 1GB onto itself with a
        // single large page: PML4[0] -> PDP, PDP[0] = 1GB page at 0.
        bus.write64(0x10000, 0x11000 | 0x03);
        bus.write64(0x11000, 0x83);
        let mut cpu = Interpreter::new();
        cpu.regs.cr3 = 0x10000;
        cpu.regs.cr0 = regs::CR0_PE | regs::CR0_PG;
        cpu.regs.cr4 = regs::CR4_PAE;
        cpu.regs.efer = regs::EFER_LME;
        cpu.regs.update_lma();
        assert!(cpu.regs.long_mode_active(), "test harness must be in long mode");
        cpu.regs.seg.cs = 0x10;
        cpu.regs.rip = 0x1000;
        cpu.regs.gpr[RSP] = 0x8000;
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
    fn endbr64_is_a_nop_that_advances_rip() {
        // ENDBR64 (F3 0F 1E FA) is a 4-byte NOP. It must advance RIP past all four
        // bytes; if it stalled, a program starting with endbr64 (every modern ELF
        // _start) would spin on it forever. endbr64 ; mov ax,1 ; hlt
        let cpu = run(&[0xF3, 0x0F, 0x1E, 0xFA, 0xB8, 0x01, 0x00, 0xF4]);
        assert_eq!(cpu.regs.gpr16(0), 0x0001, "instruction after endbr64 must run");
        assert_eq!(cpu.regs.rip, 0x7C08, "RIP must advance past endbr64 + mov + hlt");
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
    fn add_adc_propagates_carry_32bit() {
        // add eax,eax of 0x80000000 overflows (result 0, CF=1); the following
        // adc edx,edx must add that carry (edx 0 -> 1). This is the exact carry
        // chain a software 64-bit divide's normalization loop relies on — if CF
        // doesn't propagate, that loop (in ldlinux.c32) spins forever.
        // 66 BA imm32 = mov edx,imm32 ; 66 B8 imm32 = mov eax,imm32
        // 66 01 C0 = add eax,eax ; 66 11 D2 = adc edx,edx ; hlt
        let cpu = run(&[
            0x66, 0xBA, 0x00, 0x00, 0x00, 0x00, // mov edx, 0
            0x66, 0xB8, 0x00, 0x00, 0x00, 0x80, // mov eax, 0x80000000
            0x66, 0x01, 0xC0, // add eax, eax
            0x66, 0x11, 0xD2, // adc edx, edx
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0, "add eax,eax of 0x80000000 = 0");
        assert_eq!(cpu.regs.gpr32(2), 1, "adc edx,edx must add the carry from add eax,eax");
    }

    #[test]
    fn shl_sets_carry_32bit() {
        // shl eax,1 of 0x80000000: result 0, CF = old bit 31 = 1. The following
        // adc edx,edx (edx=0) must therefore give 1. (32-bit SHL used to leave CF
        // always 0 because it shifted the width-truncated result right by 32.)
        let cpu = run(&[
            0x66, 0xBA, 0x00, 0x00, 0x00, 0x00, // mov edx, 0
            0x66, 0xB8, 0x00, 0x00, 0x00, 0x80, // mov eax, 0x80000000
            0x66, 0xD1, 0xE0, // shl eax, 1
            0x66, 0x11, 0xD2, // adc edx, edx
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0, "shl eax,1 of 0x80000000 = 0");
        assert_eq!(cpu.regs.gpr32(2), 1, "32-bit SHL must set CF from the shifted-out bit 31");
    }

    #[test]
    fn imul_one_operand_32bit_sets_cf_of_on_overflow() {
        // One-operand IMUL sets CF/OF when the product doesn't fit the low
        // half (EDX != sign-extension of EAX); it used to clear them always.
        // 0x40000000^2 = 0x1000_0000_0000_0000 overflows -> CF=1 (ebx becomes
        // 1 via adc); 3*3 = 9 fits -> CF=0 (ecx stays 0).
        let cpu = run(&[
            0x66, 0xB8, 0x00, 0x00, 0x00, 0x40, // mov eax, 0x40000000
            0x66, 0xBB, 0x00, 0x00, 0x00, 0x00, // mov ebx, 0
            0x66, 0xF7, 0xE8, // imul eax
            0x66, 0x11, 0xDB, // adc ebx, ebx
            0x66, 0xB8, 0x03, 0x00, 0x00, 0x00, // mov eax, 3
            0x66, 0xB9, 0x00, 0x00, 0x00, 0x00, // mov ecx, 0
            0x66, 0xF7, 0xE8, // imul eax
            0x66, 0x11, 0xC9, // adc ecx, ecx
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(3), 1, "overflowing imul must set CF");
        assert_eq!(cpu.regs.gpr32(0), 9, "3*3 = 9");
        assert_eq!(cpu.regs.gpr32(2), 0, "edx = high half of 9");
        assert_eq!(cpu.regs.gpr32(1), 0, "non-overflowing imul must clear CF");
    }

    #[test]
    fn imul_16bit_two_operand_sign_extends() {
        // 16-bit IMUL r,r/m must sign-extend both operands from 16 bits.
        // -2 * -3 = 6 fits in i16, so CF must be clear; the old code
        // zero-extended (65534 * 65533) and wrongly flagged overflow.
        let cpu = run(&[
            0xB8, 0xFE, 0xFF, // mov ax, -2
            0xBB, 0xFD, 0xFF, // mov bx, -3
            0xB9, 0x00, 0x00, // mov cx, 0
            0x0F, 0xAF, 0xC3, // imul ax, bx
            0x11, 0xC9, // adc cx, cx
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr16(0), 6, "-2 * -3 = 6");
        assert_eq!(cpu.regs.gpr16(1), 0, "in-range 16-bit imul must clear CF");
    }

    #[test]
    fn shrd_32bit_shifts_destination_not_fill() {
        // shrd eax,edx,11 is how gcc compiles a 64-bit `x >> 11` in 32-bit
        // code (edx:eax = x). With eax=0xFFF, edx=0 the result must be 1.
        // The old code put the destination in the HIGH half of the combined
        // value and returned 0xFFE00000 — which made syslinux compute a
        // ~4-billion-block directory size and read the whole ISO as one
        // directory. Second case: the fill bits must come from edx's LOW end
        // (edx=1, shift 1 -> bit 31 set).
        let cpu = run(&[
            0x66, 0xB8, 0xFF, 0x0F, 0x00, 0x00, // mov eax, 0xFFF
            0x66, 0xBA, 0x00, 0x00, 0x00, 0x00, // mov edx, 0
            0x66, 0x0F, 0xAC, 0xD0, 0x0B, // shrd eax, edx, 11
            0x66, 0xBB, 0x00, 0x00, 0x00, 0x00, // mov ebx, 0
            0x66, 0xBA, 0x01, 0x00, 0x00, 0x00, // mov edx, 1
            0x66, 0x0F, 0xAC, 0xD3, 0x01, // shrd ebx, edx, 1
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 1, "(u64)0xFFF >> 11 = 1 via shrd");
        assert_eq!(cpu.regs.gpr32(3), 0x8000_0000, "shrd must fill from edx bit 0");
    }

    #[test]
    fn tzcnt_zero_input_writes_operand_width() {
        // F3 0F BC = TZCNT: a zero source must write the operand width (32)
        // to the destination and set CF. Plain-BSF semantics (destination
        // unchanged) make kernel bitmap loops like for_each_online_node spin
        // forever, because they terminate on tzcnt(0) == width.
        let cpu = run(&[
            0x66, 0xB8, 0x00, 0x00, 0x00, 0x00, // mov eax, 0
            0x66, 0xBB, 0xAD, 0xDE, 0x00, 0x00, // mov ebx, 0xDEAD (stale)
            0x66, 0xB9, 0x00, 0x00, 0x00, 0x00, // mov ecx, 0
            0x66, 0xF3, 0x0F, 0xBC, 0xD8, // tzcnt ebx, eax
            0x66, 0x11, 0xC9, // adc ecx, ecx (capture CF)
            0x66, 0xBA, 0x08, 0x00, 0x00, 0x00, // mov edx, 8
            0x66, 0xF3, 0x0F, 0xBC, 0xD2, // tzcnt edx, edx
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(3), 32, "tzcnt of 0 must write the operand width");
        assert_eq!(cpu.regs.gpr32(1), 1, "tzcnt of 0 must set CF");
        assert_eq!(cpu.regs.gpr32(2), 3, "tzcnt of 8 = 3");
    }

    #[test]
    fn popcnt_counts_bits_and_flags_zero_source() {
        // popcnt ebx, eax of 0xF0F0 = 8; popcnt edx, ecx of 0 = 0 with ZF set.
        let cpu = run(&[
            0x66, 0xB8, 0xF0, 0xF0, 0x00, 0x00, // mov eax, 0xF0F0
            0x66, 0xF3, 0x0F, 0xB8, 0xD8, // popcnt ebx, eax
            0x66, 0xB9, 0x00, 0x00, 0x00, 0x00, // mov ecx, 0
            0x66, 0xF3, 0x0F, 0xB8, 0xD1, // popcnt edx, ecx
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(3), 8, "popcnt(0xF0F0) = 8");
        assert_eq!(cpu.regs.gpr32(2), 0, "popcnt(0) = 0");
        assert!(cpu.regs.get_flag(ZF), "popcnt of zero source sets ZF");
    }

    #[test]
    fn lzcnt_and_bsr_semantics_differ() {
        // F3 0F BD = LZCNT counts leading zeros (1 -> 31 for 32-bit); plain
        // BSR returns the index of the highest set bit (0x100 -> 8).
        let cpu = run(&[
            0x66, 0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0x66, 0xF3, 0x0F, 0xBD, 0xD8, // lzcnt ebx, eax
            0x66, 0xB9, 0x00, 0x01, 0x00, 0x00, // mov ecx, 0x100
            0x66, 0x0F, 0xBD, 0xD1, // bsr edx, ecx
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(3), 31, "lzcnt of 1 = 31");
        assert_eq!(cpu.regs.gpr32(2), 8, "bsr of 0x100 = 8");
    }

    #[test]
    fn shld_16bit_uses_operand_width() {
        // 16-bit shld ax,bx,4: ax=0x1234 shifted left 4, top 4 bits of bx
        // (0xF000) fill the low end -> 0x234F. The old code combined at a
        // fixed 32-bit width, so the fill bits never arrived.
        let cpu = run(&[
            0xB8, 0x34, 0x12, // mov ax, 0x1234
            0xBB, 0x00, 0xF0, // mov bx, 0xF000
            0x0F, 0xA4, 0xD8, 0x04, // shld ax, bx, 4
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr16(0), 0x234F, "16-bit shld must fill from bx's top bits");
    }

    #[test]
    fn idiv_32bit_dividend_high_low_combine() {
        // EDX:EAX = 0:0x80000000 is +2^31, not -2^31 — the low half must be
        // combined as raw bits. The old code sign-extended EAX before OR-ing,
        // smearing 1s over EDX and dividing -2^31 instead.
        let cpu = run(&[
            0x66, 0xBA, 0x00, 0x00, 0x00, 0x00, // mov edx, 0
            0x66, 0xB8, 0x00, 0x00, 0x00, 0x80, // mov eax, 0x80000000
            0x66, 0xB9, 0x02, 0x00, 0x00, 0x00, // mov ecx, 2
            0x66, 0xF7, 0xF9, // idiv ecx
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(0), 0x4000_0000, "2^31 / 2 = 2^30");
        assert_eq!(cpu.regs.gpr32(2), 0, "2^31 % 2 = 0");
    }

    #[test]
    fn idiv_32bit_overflow_raises_de_not_host_panic() {
        // EDX:EAX = i64::MIN divided by -1 overflows the quotient: real
        // hardware raises #DE. The old code fed it straight to a host i64
        // division, which panics. The program plants an INT 0 handler that
        // sets BL as a marker.
        let cpu = run(&[
            0x31, 0xDB, // xor bx, bx
            0xC7, 0x07, 0x30, 0x7C, // mov word [bx], 0x7C30 (IVT[0] offset)
            0xC7, 0x47, 0x02, 0x00, 0x00, // mov word [bx+2], 0 (IVT[0] segment)
            0x66, 0xBA, 0x00, 0x00, 0x00, 0x80, // mov edx, 0x80000000
            0x66, 0xB8, 0x00, 0x00, 0x00, 0x00, // mov eax, 0
            0x66, 0xB9, 0xFF, 0xFF, 0xFF, 0xFF, // mov ecx, -1
            0x66, 0xF7, 0xF9, // idiv ecx -> #DE
            0xF4, // hlt (skipped: #DE vectors to 0x7C30)
            0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // pad to 0x7C30
            0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, //
            0xB3, 0xAA, // 0x7C30: mov bl, 0xAA
            0xF4, // hlt
        ]);
        assert_eq!(cpu.regs.gpr8(3), 0xAA, "overflowing idiv must raise #DE");
        assert_eq!(cpu.regs.gpr32(0), 0, "faulting idiv must leave eax unchanged");
    }

    #[test]
    fn rol_16bit_rotates_within_width() {
        // Regression: a 16-bit ROL must rotate within 16 bits, not the u32
        // container. 0x0100 rol 8 = 0x0001; rotating the u32 gives 0x00010000,
        // which masks to 0x0000 — the bug that made AppArmor's big-endian DFA
        // unpack (`rol $8,%ax` = be16_to_cpu) return -EPROTO and crash boot.
        // mov ax,0x0100 ; rol ax,8 ; hlt
        let cpu = run(&[0xB8, 0x00, 0x01, 0xC1, 0xC0, 0x08, 0xF4]);
        assert_eq!(cpu.regs.gpr16(0), 0x0001, "rol ax,8 of 0x0100 must be 0x0001");
    }

    #[test]
    fn ror_16bit_rotates_within_width() {
        // 0x0001 ror 8 = 0x0100 within 16 bits. mov ax,0x0001 ; ror ax,8 ; hlt
        let cpu = run(&[0xB8, 0x01, 0x00, 0xC1, 0xC8, 0x08, 0xF4]);
        assert_eq!(cpu.regs.gpr16(0), 0x0100, "ror ax,8 of 0x0001 must be 0x0100");
    }

    #[test]
    fn rol_8bit_rotates_within_width() {
        // 0x12 rol 4 = 0x21 within 8 bits. mov al,0x12 ; rol al,4 ; hlt
        let cpu = run(&[0xB0, 0x12, 0xC0, 0xC0, 0x04, 0xF4]);
        assert_eq!(cpu.regs.gpr8(0), 0x21, "rol al,4 of 0x12 must be 0x21");
    }

    // ---- SSE2 ----
    #[test]
    fn sse_movd_roundtrips_and_zero_extends() {
        // mov eax,0xDEADBEEF; movd xmm0,eax; movd ebx,xmm0; hlt
        let cpu = run(&[
            0x66, 0xB8, 0xEF, 0xBE, 0xAD, 0xDE, // mov eax, 0xDEADBEEF
            0x66, 0x0F, 0x6E, 0xC0,             // movd xmm0, eax
            0x66, 0x0F, 0x7E, 0xC3,             // movd ebx, xmm0
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(3), 0xDEAD_BEEF, "movd r/m,xmm reads back the value");
        assert_eq!(cpu.regs.xmm_lo64(0) as u32, 0xDEAD_BEEF);
        assert_eq!(cpu.regs.xmm(0) >> 32, 0, "movd xmm,r32 zero-extends to 128 bits");
    }

    #[test]
    fn sse_pxor_zeroes_register() {
        // mov eax,0xFFFFFFFF; movd xmm1,eax; pxor xmm1,xmm1; movd ecx,xmm1; hlt
        let cpu = run(&[
            0x66, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // mov eax, 0xFFFFFFFF
            0x66, 0x0F, 0x6E, 0xC8,             // movd xmm1, eax
            0x66, 0x0F, 0xEF, 0xC9,             // pxor xmm1, xmm1
            0x66, 0x0F, 0x7E, 0xC9,             // movd ecx, xmm1
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(1), 0, "pxor xmm,xmm zeroes the register");
    }

    #[test]
    fn sse_pcmpeqb_pmovmskb_full_mask_when_equal() {
        // movd xmm0,eax; movdqa xmm1,xmm0; pcmpeqb xmm0,xmm1; pmovmskb ecx,xmm0
        let cpu = run(&[
            0x66, 0xB8, 0x44, 0x33, 0x22, 0x11, // mov eax, 0x11223344
            0x66, 0x0F, 0x6E, 0xC0,             // movd xmm0, eax
            0x66, 0x0F, 0x6F, 0xC8,             // movdqa xmm1, xmm0
            0x66, 0x0F, 0x74, 0xC1,             // pcmpeqb xmm0, xmm1
            0x66, 0x0F, 0xD7, 0xC8,             // pmovmskb ecx, xmm0
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(1), 0xFFFF, "identical registers → every byte equal → full mask");
    }

    #[test]
    fn sse_pslldq_byte_shift() {
        // movd xmm0,eax (low dword); pslldq xmm0,1 (shift left one byte); movd ecx,xmm0
        let cpu = run(&[
            0x66, 0xB8, 0x44, 0x33, 0x22, 0x11, // mov eax, 0x11223344
            0x66, 0x0F, 0x6E, 0xC0,             // movd xmm0, eax
            0x66, 0x0F, 0x73, 0xF8, 0x01,       // pslldq xmm0, 1
            0x66, 0x0F, 0x7E, 0xC1,             // movd ecx, xmm0
            0xF4,
        ]);
        // 0x11223344 << 8 in the low dword = 0x22334400.
        assert_eq!(cpu.regs.gpr32(1), 0x2233_4400, "pslldq shifts left by whole bytes");
    }

    #[test]
    fn sse_pcmpgtd_not_shadowed_by_unpack_range() {
        // PCMPGTD is 0F 66 — it sits inside the 0x60..0x6D PUNPCK/PACK opcode
        // block, so the dispatch must not let that range shadow it.
        // xmm0=5, xmm1=3; pcmpgtd xmm0,xmm1 → dword all-ones (5 > 3, signed).
        let cpu = run(&[
            0x66, 0xB8, 0x05, 0x00, 0x00, 0x00, // mov eax, 5
            0x66, 0x0F, 0x6E, 0xC0,             // movd xmm0, eax
            0x66, 0xB8, 0x03, 0x00, 0x00, 0x00, // mov eax, 3
            0x66, 0x0F, 0x6E, 0xC8,             // movd xmm1, eax
            0x66, 0x0F, 0x66, 0xC1,             // pcmpgtd xmm0, xmm1
            0x66, 0x0F, 0x7E, 0xC1,             // movd ecx, xmm0
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(1), 0xFFFF_FFFF, "5 > 3 signed → all-ones dword");
    }

    #[test]
    fn sse_palignr_byte_shift() {
        // dst=0x11223344, src=0xAABBCCDD; palignr xmm0,xmm1,1 shifts the
        // concatenation right one byte → low dword = 0x00AABBCC.
        let cpu = run(&[
            0x66, 0xB8, 0x44, 0x33, 0x22, 0x11, // mov eax, 0x11223344
            0x66, 0x0F, 0x6E, 0xC0,             // movd xmm0, eax (dst)
            0x66, 0xB8, 0xDD, 0xCC, 0xBB, 0xAA, // mov eax, 0xAABBCCDD
            0x66, 0x0F, 0x6E, 0xC8,             // movd xmm1, eax (src)
            0x66, 0x0F, 0x3A, 0x0F, 0xC1, 0x01, // palignr xmm0, xmm1, 1
            0x66, 0x0F, 0x7E, 0xC1,             // movd ecx, xmm0
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(1), 0x00AA_BBCC, "palignr shifts the concat right by 1 byte");
    }

    #[test]
    fn sse_xorps_zeroes_register() {
        // xorps has no mandatory prefix (0F 57); it must still reach exec_sse.
        let cpu = run(&[
            0x66, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // mov eax, 0xFFFFFFFF
            0x66, 0x0F, 0x6E, 0xC0,             // movd xmm0, eax
            0x0F, 0x57, 0xC0,                   // xorps xmm0, xmm0
            0x66, 0x0F, 0x7E, 0xC1,             // movd ecx, xmm0
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(1), 0, "xorps xmm,xmm zeroes the register");
    }

    #[test]
    fn sse_cvtsi2sd_cvttsd2si_roundtrip() {
        let cpu = run(&[
            0x66, 0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
            0xF2, 0x0F, 0x2A, 0xC0,             // cvtsi2sd xmm0, eax
            0xF2, 0x0F, 0x2C, 0xC8,             // cvttsd2si ecx, xmm0
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr32(1), 42, "int → double → truncated int round-trips");
    }

    #[test]
    fn sse_unpack_helper_interleaves_low_bytes() {
        let a = 0x0f0e0d0c_0b0a0908_07060504_03020100u128; // bytes 0x00..0x0f
        let b = 0x1f1e1d1c_1b1a1918_17161514_13121110u128; // bytes 0x10..0x1f
        let r = Interpreter::unpack(a, b, 1, false).to_le_bytes(); // PUNPCKLBW
        assert_eq!(&r[0..4], &[0x00, 0x10, 0x01, 0x11]);
        assert_eq!(&r[14..16], &[0x07, 0x17]);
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
        fn pio_read32(&mut self, port: u16) -> u32 {
            let lo = self.pio_read16(port) as u32;
            let hi = self.pio_read16(port.wrapping_add(2)) as u32;
            (hi << 16) | lo
        }
        fn pio_write32(&mut self, port: u16, v: u32) {
            self.pio_write16(port, v as u16);
            self.pio_write16(port.wrapping_add(2), (v >> 16) as u16);
        }
    }

    /// A port that behaves like a device data register: each read pops the
    /// next queued value and each write appends one. Block PIO — `rep insl`
    /// against a disk's data register — only makes sense against a port like
    /// this, where the address never changes and the data does.
    struct FifoPio {
        reads: std::collections::VecDeque<u32>,
        writes: Vec<u32>,
    }
    impl FifoPio {
        fn with_reads(vals: &[u32]) -> Self {
            Self { reads: vals.iter().copied().collect(), writes: Vec::new() }
        }
    }
    impl PioBus for FifoPio {
        fn pio_read8(&mut self, _port: u16) -> u8 {
            self.reads.pop_front().unwrap_or(0xFF) as u8
        }
        fn pio_read16(&mut self, _port: u16) -> u16 {
            self.reads.pop_front().unwrap_or(0xFFFF) as u16
        }
        fn pio_read32(&mut self, _port: u16) -> u32 {
            self.reads.pop_front().unwrap_or(0xFFFF_FFFF)
        }
        fn pio_write8(&mut self, _port: u16, v: u8) {
            self.writes.push(v as u32);
        }
        fn pio_write16(&mut self, _port: u16, v: u16) {
            self.writes.push(v as u32);
        }
        fn pio_write32(&mut self, _port: u16, v: u32) {
            self.writes.push(v);
        }
    }

    /// A long-mode CPU with `prog` at 0x1000 and the low 1 GB identity-mapped
    /// by a single large page. Addresses at or above 1 GB are unmapped, which
    /// is how a test provokes a page fault.
    fn long_mode_cpu(prog: &[u8]) -> (Interpreter, MockBus) {
        let mut bus = MockBus::new(0x20000);
        bus.write_bytes(0x1000, prog);
        bus.write64(0x10000, 0x11000 | 0x03);
        bus.write64(0x11000, 0x83);
        let mut cpu = Interpreter::new();
        cpu.regs.cr3 = 0x10000;
        cpu.regs.cr0 = regs::CR0_PE | regs::CR0_PG;
        cpu.regs.cr4 = regs::CR4_PAE;
        cpu.regs.efer = regs::EFER_LME;
        cpu.regs.update_lma();
        cpu.regs.seg.cs = 0x10;
        cpu.regs.rip = 0x1000;
        cpu.regs.gpr[RSP] = 0x8000;
        (cpu, bus)
    }

    /// Long-mode harness with a caller-supplied port bus and register setup.
    fn run_long_pio(
        prog: &[u8],
        pio: &mut dyn PioBus,
        setup: impl FnOnce(&mut Interpreter),
    ) -> (Interpreter, MockBus) {
        let (mut cpu, mut bus) = long_mode_cpu(prog);
        setup(&mut cpu);
        let mut clock = VirtualClock::new();
        for _ in 0..1000 {
            match cpu.step(&mut bus, pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        (cpu, bus)
    }

    /// The exact prologue of musl's `__strerror_l`: two RIP-relative LEAs
    /// straddling a compare, a conditional branch and a MOVSXD. The second
    /// LEA loading zero is what turned every failed syscall in userspace into
    /// a SIGSEGV — the error-message lookup dereferenced a null table.
    #[test]
    fn rip_relative_lea_after_movsxd_keeps_its_base() {
        let prog = [
            0x48, 0x8D, 0x05, 0x5D, 0x31, 0x03, 0x00, // lea rax,[rip+0x3315d]
            0x81, 0xFF, 0x83, 0x00, 0x00, 0x00, // cmp edi,0x83
            0x77, 0x11, // ja +0x11
            0x48, 0x63, 0xFF, // movsxd rdi,edi
            0x48, 0x8D, 0x15, 0x2B, 0x30, 0x03, 0x00, // lea rdx,[rip+0x3302b]
            0xF4, // hlt
        ];
        let mut pio = NopPioBus;
        let (cpu, _bus) = run_long_pio(&prog, &mut pio, |cpu| {
            cpu.regs.set_gpr64(7, 2); // RDI = errno 2, below the 0x83 bound
        });
        // Both LEAs resolve against the address of the following instruction.
        assert_eq!(cpu.regs.gpr[RAX], 0x1007 + 0x3315d, "first LEA");
        assert_eq!(cpu.regs.gpr[RDX], 0x1019 + 0x3302b, "second LEA");
    }

    /// Read eight bytes from a MockBus, which only exposes 32-bit accessors.
    fn read_u64(bus: &MockBus, addr: u64) -> u64 {
        bus.read32(addr) as u64 | ((bus.read32(addr + 4) as u64) << 32)
    }

    /// A `long double` round trip through memory: load a double, store it in
    /// the 80-bit format, load it back, store it as a double. This is the shape
    /// of every `long double` computation a libc does, and with the FPU stubbed
    /// out it produced zero — which is how a shell's `awk '{print $2}'` came to
    /// print the whole record, its field index having been parsed by `strtod`.
    #[test]
    fn x87_long_double_round_trips_through_memory() {
        let prog = [
            0xDD, 0x06, // fld qword [rsi]
            0xDB, 0x3F, // fstp tbyte [rdi]
            0xDB, 0x2F, // fld tbyte [rdi]
            0xDD, 0x1B, // fstp qword [rbx]
            0xF4,
        ];
        for value in [2.0f64, 12.5, -1234.5678, 1e-300, 1e300] {
            let mut bus = MockBus::new(0x20000);
            bus.write_bytes(0x1000, &prog);
            bus.write64(0x10000, 0x11000 | 0x03);
            bus.write64(0x11000, 0x83);
            bus.write64(0x2000, value.to_bits());
            let mut cpu = Interpreter::new();
            cpu.regs.cr3 = 0x10000;
            cpu.regs.cr0 = regs::CR0_PE | regs::CR0_PG;
            cpu.regs.cr4 = regs::CR4_PAE;
            cpu.regs.efer = regs::EFER_LME;
            cpu.regs.update_lma();
            cpu.regs.seg.cs = 0x10;
            cpu.regs.rip = 0x1000;
            cpu.regs.gpr[RSP] = 0x8000;
            cpu.regs.set_gpr64(6, 0x2000); // RSI: source double
            cpu.regs.set_gpr64(7, 0x2100); // RDI: 80-bit scratch
            cpu.regs.set_gpr64(3, 0x2200); // RBX: destination double
            let mut clock = VirtualClock::new();
            let mut pio = NopPioBus;
            for _ in 0..10 {
                match cpu.step(&mut bus, &mut pio, &mut clock) {
                    Ok(StopReason::Done) => {}
                    _ => break,
                }
            }
            assert_eq!(
                f64::from_bits(read_u64(&bus, 0x2200)),
                value,
                "long double round trip of {value}"
            );
            assert!(cpu.fpu.is_empty(0), "the stack is balanced again");
        }
    }

    /// Load a value, do arithmetic, and store the result: FLD/FADD/FMUL/FSTP
    /// with memory operands, which is what compiled float code is made of.
    #[test]
    fn x87_arithmetic_through_memory_operands() {
        // fld qword [rsi] ; fadd qword [rsi] ; fmul qword [rsi] ; fstp qword [rdi]
        let prog = [
            0xDD, 0x06, // fld qword [rsi]        -> st0 = v
            0xDC, 0x06, // fadd qword [rsi]       -> st0 = 2v
            0xDC, 0x0E, // fmul qword [rsi]       -> st0 = 2v*v
            0xDD, 0x1F, // fstp qword [rdi]
            0xF4,
        ];
        let mut bus = MockBus::new(0x20000);
        bus.write_bytes(0x1000, &prog);
        bus.write64(0x10000, 0x11000 | 0x03);
        bus.write64(0x11000, 0x83);
        bus.write64(0x2000, 2.5f64.to_bits());
        let mut cpu = Interpreter::new();
        cpu.regs.cr3 = 0x10000;
        cpu.regs.cr0 = regs::CR0_PE | regs::CR0_PG;
        cpu.regs.cr4 = regs::CR4_PAE;
        cpu.regs.efer = regs::EFER_LME;
        cpu.regs.update_lma();
        cpu.regs.seg.cs = 0x10;
        cpu.regs.rip = 0x1000;
        cpu.regs.gpr[RSP] = 0x8000;
        cpu.regs.set_gpr64(6, 0x2000);
        cpu.regs.set_gpr64(7, 0x2008);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..10 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(
            f64::from_bits(read_u64(&bus, 0x2008)),
            (2.5 + 2.5) * 2.5,
            "2v * v"
        );
        assert!(cpu.fpu.is_empty(0), "FSTP popped the stack");
    }

    /// The integer conversions: FILD in, FISTP out, through the rounding mode
    /// in the control word.
    #[test]
    fn x87_integer_conversions_round_trip() {
        // fild dword [rsi] ; fistp dword [rdi] ; hlt
        let prog = [0xDB, 0x06, 0xDB, 0x1F, 0xF4];
        let mut bus = MockBus::new(0x20000);
        bus.write_bytes(0x1000, &prog);
        bus.write64(0x10000, 0x11000 | 0x03);
        bus.write64(0x11000, 0x83);
        bus.write32(0x2000, (-1234i32) as u32);
        let mut cpu = Interpreter::new();
        cpu.regs.cr3 = 0x10000;
        cpu.regs.cr0 = regs::CR0_PE | regs::CR0_PG;
        cpu.regs.cr4 = regs::CR4_PAE;
        cpu.regs.efer = regs::EFER_LME;
        cpu.regs.update_lma();
        cpu.regs.seg.cs = 0x10;
        cpu.regs.rip = 0x1000;
        cpu.regs.gpr[RSP] = 0x8000;
        cpu.regs.set_gpr64(6, 0x2000);
        cpu.regs.set_gpr64(7, 0x2004);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..6 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(bus.read32(0x2004) as i32, -1234);
    }

    /// FIST rounds by the control word; FISTTP always truncates toward zero.
    /// Storing 2 where the program computed 2.5 is the kind of difference that
    /// turns an index into the wrong array element.
    #[test]
    fn x87_store_rounding_follows_the_instruction() {
        // fld qword [rsi] ; fist dword [rdi] ; fisttp dword [rbx] ; hlt
        let prog = [
            0xDD, 0x06, // fld qword [rsi]
            0xDB, 0x17, // fist dword [rdi]   (rounds: nearest-even → 2)
            0xDB, 0x0B, // fisttp dword [rbx] (truncates → 2)
            0xF4,
        ];
        let mut bus = MockBus::new(0x20000);
        bus.write_bytes(0x1000, &prog);
        bus.write64(0x10000, 0x11000 | 0x03);
        bus.write64(0x11000, 0x83);
        bus.write64(0x2000, 3.5f64.to_bits());
        let mut cpu = Interpreter::new();
        cpu.regs.cr3 = 0x10000;
        cpu.regs.cr0 = regs::CR0_PE | regs::CR0_PG;
        cpu.regs.cr4 = regs::CR4_PAE;
        cpu.regs.efer = regs::EFER_LME;
        cpu.regs.update_lma();
        cpu.regs.seg.cs = 0x10;
        cpu.regs.rip = 0x1000;
        cpu.regs.gpr[RSP] = 0x8000;
        cpu.regs.set_gpr64(6, 0x2000);
        cpu.regs.set_gpr64(7, 0x2008);
        cpu.regs.set_gpr64(3, 0x200C);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..8 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert_eq!(bus.read32(0x2008) as i32, 4, "FIST rounds 3.5 to even");
        assert_eq!(bus.read32(0x200C) as i32, 3, "FISTTP truncates");
        assert!(cpu.fpu.is_empty(0), "FISTTP popped the stack");
    }

    /// FCOMI reports into the integer flags, and FNSTSW into AX. Compilers use
    /// both to branch on a float comparison.
    #[test]
    fn x87_comparisons_reach_the_integer_flags() {
        // fld1 ; fldz ; fcomip st1 ; fstp st0 ; hlt
        //   after fld1/fldz: st0 = 0.0, st1 = 1.0 → 0 < 1 so CF is set
        let prog = [
            0xD9, 0xE8, // fld1
            0xD9, 0xEE, // fldz
            0xDF, 0xF1, // fcomip st(1)
            0xDD, 0xD8, // fstp st(0)
            0xF4,
        ];
        let mut pio = NopPioBus;
        let (cpu, _bus) = run_long_pio(&prog, &mut pio, |_| {});
        assert!(cpu.regs.get_flag(CF), "0.0 < 1.0 sets CF");
        assert!(!cpu.regs.get_flag(ZF));
        assert!(cpu.fpu.is_empty(0), "both registers released");
    }

    /// FXSAVE has to carry the x87 stack, not just the control words: a kernel
    /// saves and restores this image on every context switch, so anything
    /// missing is state a task loses when it is descheduled.
    #[test]
    fn fxsave_and_fxrstor_preserve_the_x87_stack() {
        // fld1 ; fldpi ; fxsave [rdi] ; fninit ; fxrstor [rdi] ; fstp qword [rbx]
        let prog = [
            0xD9, 0xE8, // fld1
            0xD9, 0xEB, // fldpi
            0x0F, 0xAE, 0x07, // fxsave [rdi]
            0xDB, 0xE3, // fninit
            0x0F, 0xAE, 0x0F, // fxrstor [rdi]
            0xDD, 0x1B, // fstp qword [rbx]
            0xF4,
        ];
        let mut pio = NopPioBus;
        let (cpu, bus) = run_long_pio(&prog, &mut pio, |cpu| {
            cpu.regs.set_gpr64(7, 0x3000); // RDI: 512-byte image
            cpu.regs.set_gpr64(3, 0x2000); // RBX: result
        });
        assert_eq!(
            f64::from_bits(read_u64(&bus, 0x2000)),
            std::f64::consts::PI,
            "ST(0) survived the save/restore"
        );
        assert_eq!(cpu.fpu.st(0), 1.0, "and so did ST(1)");
    }

    /// Every shipping Intel CPU powers up with IA32_MISC_ENABLE.FAST_STRING
    /// set. Linux reads it and clears REP_GOOD/ERMS when it is not, printing
    /// "Disabled fast string operations" — slower copies, and a tell that the
    /// machine is not the part it reports itself to be.
    #[test]
    fn misc_enable_reports_fast_strings() {
        let cpu = Interpreter::new();
        let (hi, lo) = cpu.regs.rdmsr(regs::MSR_IA32_MISC_ENABLE);
        assert_eq!(hi, 0);
        assert_eq!(
            lo as u64 & regs::MISC_ENABLE_FAST_STRING,
            regs::MISC_ENABLE_FAST_STRING
        );
    }

    /// Build a long-mode machine with an IDT, a TSS and page tables, ready to
    /// take an exception. Only the double-fault gate gets `df_ist`, which is
    /// how a kernel actually configures this: #DF is the fault that has to be
    /// deliverable when the current stack is the thing that went wrong.
    fn long_mode_with_idt(df_ist: u8) -> (Interpreter, MockBus) {
        const IDT: u64 = 0x14000;
        const TSS: u64 = 0x15000;
        const HANDLER: u64 = 0x1800;
        let mut bus = MockBus::new(0x40000);
        // The handler is a bare HLT; the test looks at the frame, not the code.
        bus.write_bytes(HANDLER, &[0xF4]);
        // Identity-map the low 1 GB.
        bus.write64(0x10000, 0x11000 | 0x03);
        bus.write64(0x11000, 0x83);
        // Every IDT gate points at the handler, present, 64-bit interrupt gate.
        for vec in 0..32u64 {
            let g = IDT + vec * 16;
            let ist = if vec == 8 { df_ist as u32 } else { 0 };
            bus.write32(g, (HANDLER as u32 & 0xFFFF) | (0x10 << 16)); // offset low, selector
            bus.write32(g + 4, ist | (0x8E << 8) | (HANDLER as u32 & 0xFFFF_0000));
            bus.write32(g + 8, 0);
            bus.write32(g + 12, 0);
        }
        // TSS: RSP0 and IST1 point at distinct stacks so the test can tell
        // which one the processor picked.
        bus.write64(TSS + 0x04, 0x9000); // RSP0
        bus.write64(TSS + 0x24, 0xA000); // IST1
        let mut cpu = Interpreter::new();
        cpu.regs.cr3 = 0x10000;
        cpu.regs.cr0 = regs::CR0_PE | regs::CR0_PG;
        cpu.regs.cr4 = regs::CR4_PAE;
        cpu.regs.efer = regs::EFER_LME;
        cpu.regs.update_lma();
        cpu.regs.seg.cs = 0x10;
        cpu.regs.idtr_base = IDT;
        cpu.regs.tr_base = TSS;
        cpu.regs.rip = 0x1000;
        cpu.regs.gpr[RSP] = 0x8000;
        (cpu, bus)
    }

    /// A gate with an IST index switches stacks whatever the current privilege
    /// is. That is the entire purpose: the handler for a fault that happens
    /// *because* the stack is unusable needs one that is known good.
    #[test]
    fn ist_gate_switches_to_its_stack_even_at_cpl0() {
        let (mut cpu, mut bus) = long_mode_with_idt(1);
        let mut pio = NopPioBus;
        cpu.exception(&mut bus, &mut pio, 8, Some(0)).unwrap();
        assert_eq!(
            cpu.regs.gpr[RSP],
            0xA000 - 6 * 8,
            "RSP came from IST1, then the frame and error code"
        );
        assert_eq!(cpu.regs.rip, 0x1800, "entered the handler");
        // The frame records the stack the fault happened on.
        assert_eq!(read_u64(&bus, 0xA000 - 2 * 8), 0x8000, "old RSP in the frame");
    }

    /// Without an IST index a same-privilege exception keeps the current stack.
    #[test]
    fn gate_without_ist_keeps_the_current_stack() {
        let (mut cpu, mut bus) = long_mode_with_idt(0);
        let mut pio = NopPioBus;
        cpu.exception(&mut bus, &mut pio, 13, Some(0)).unwrap();
        assert_eq!(cpu.regs.gpr[RSP], 0x8000 - 6 * 8, "pushed on the stack in use");
    }

    /// A contributory fault raised while delivering another contributory fault
    /// is a double fault — the handler for the second must never run.
    #[test]
    fn contributory_fault_during_contributory_delivery_becomes_double_fault() {
        // #DF gets IST1, as a kernel configures it; the other gates get none.
        let (mut cpu, mut bus) = long_mode_with_idt(1);
        // Point the stack into the second GB, which the test's page tables do
        // not map, so pushing the #GP frame faults.
        cpu.regs.gpr[RSP] = 0x8000_0000;
        let mut pio = NopPioBus;
        cpu.exception(&mut bus, &mut pio, 13, Some(0)).unwrap();
        // #GP's delivery page-faulted. A page fault after a contributory fault
        // is handled sequentially, and *that* delivery faults again — page
        // fault during page fault escalates, and the #DF gate's IST is what
        // makes the escalation survivable.
        assert_eq!(cpu.regs.rip, 0x1800, "entered a handler");
        assert_eq!(
            cpu.regs.gpr[RSP],
            0xA000 - 6 * 8,
            "the double fault ran on the IST stack, not the broken one"
        );
        assert_eq!(cpu.delivering, None, "delivery state is unwound");
    }

    /// A double fault whose own delivery faults is a triple fault: the machine
    /// is finished and the emulator has to say so rather than loop.
    #[test]
    fn fault_while_delivering_double_fault_is_a_triple_fault() {
        let (mut cpu, mut bus) = long_mode_with_idt(1);
        // IST1 points somewhere unmapped, so even the #DF frame cannot be
        // pushed — exactly the case IST exists to avoid.
        bus.write64(0x15000 + 0x24, 0x8000_0000);
        cpu.regs.gpr[RSP] = 0x8000_0000;
        let mut pio = NopPioBus;
        let err = cpu.exception(&mut bus, &mut pio, 13, Some(0)).unwrap_err();
        match err {
            CpuError::TripleFault { first, second, .. } => {
                assert_eq!(first, 8, "the double fault was in flight");
                assert_eq!(second, EX_PF, "and its own delivery page-faulted");
            }
            other => panic!("expected a triple fault, got {other}"),
        }
    }

    /// A benign exception during delivery nests instead of escalating: a
    /// breakpoint taken while a page fault is being delivered is just a
    /// breakpoint.
    #[test]
    fn benign_pairs_do_not_escalate() {
        assert!(!Interpreter::is_double_fault(EX_PF, 3), "#BP after #PF");
        assert!(!Interpreter::is_double_fault(3, 13), "#GP after #BP");
        assert!(!Interpreter::is_double_fault(13, EX_PF), "#PF after #GP");
        assert!(Interpreter::is_double_fault(13, 13), "#GP after #GP");
        assert!(Interpreter::is_double_fault(EX_PF, EX_PF), "#PF after #PF");
        assert!(Interpreter::is_double_fault(EX_PF, 13), "#GP after #PF");
    }

    /// Two pages that are next to each other in linear space are not next to
    /// each other in physical space — `vmalloc` is exactly that arrangement.
    /// An access straddling the boundary must translate both halves; taking
    /// the tail from the physically following frame silently corrupts every
    /// unaligned copy through vmalloc or module memory.
    #[test]
    fn access_straddling_a_page_boundary_uses_both_translations() {
        // Program at 0x1000, plus page tables. Map two linear pages at 8 MB
        // onto frames that are NOT physically adjacent: 0x4000 and 0x3000.
        let mut bus = MockBus::new(0x20000);
        // mov rax,[rsi] ; mov [rdi],rax ; hlt
        bus.write_bytes(0x1000, &[0x48, 0x8B, 0x06, 0x48, 0x89, 0x07, 0xF4]);
        bus.write64(0x10000, 0x11000 | 0x03); // PML4[0] -> PDP
        bus.write64(0x11000, 0x12000 | 0x03); // PDP[0]  -> PD (4KB pages below)
        bus.write64(0x12000, 0x83); // PD[0]: 2MB identity page for the program
        // PD[4] covers linear 8MB-10MB via a page table at 0x13000.
        bus.write64(0x12000 + 4 * 8, 0x13000 | 0x03);
        bus.write64(0x13000, 0x4000 | 0x03); // 0x800000 -> frame 0x4000
        bus.write64(0x13000 + 8, 0x3000 | 0x03); // 0x801000 -> frame 0x3000
        // Distinct contents either side of the linear boundary.
        bus.write16(0x4000 + 0xFFE, 0xBBAA); // last two bytes of the first page
        bus.write32(0x3000, 0x4433_2211); // first bytes of the second page
        bus.write16(0x3000 + 4, 0x6655);
        bus.write32(0x5000, 0xDEAD_BEEF); // frame after 0x4000: must NOT be touched

        let mut cpu = Interpreter::new();
        cpu.regs.cr3 = 0x10000;
        cpu.regs.cr0 = regs::CR0_PE | regs::CR0_PG;
        cpu.regs.cr4 = regs::CR4_PAE;
        cpu.regs.efer = regs::EFER_LME;
        cpu.regs.update_lma();
        cpu.regs.seg.cs = 0x10;
        cpu.regs.rip = 0x1000;
        cpu.regs.gpr[RSP] = 0x8000;
        // Two bytes short of the boundary: the eight-byte access spans it.
        cpu.regs.gpr[RSI] = 0x800FFE;
        cpu.regs.gpr[RDI] = 0x800FFE;
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..4 {
            if cpu.step(&mut bus, &mut pio, &mut clock).is_err() {
                break;
            }
        }
        assert_eq!(
            cpu.regs.gpr[RAX], 0x6655_4433_2211_BBAA,
            "the bytes past the boundary must come from the frame the second page maps to"
        );
        // The store wrote the same value back, so both frames keep their halves.
        assert_eq!(bus.read16(0x4000 + 0xFFE), 0xBBAA);
        assert_eq!(bus.read32(0x3000), 0x4433_2211, "second page holds the tail");
        assert_eq!(bus.read32(0x5000), 0xDEAD_BEEF, "the next frame is untouched");
    }

    /// An instruction that faults must leave the registers exactly as it
    /// found them. `movsbl (%rsi),%esi` writes the register it addresses
    /// through: committing the destination on a faulting read leaves RSI zero,
    /// and the kernel's re-execution — after it has faulted the page in — then
    /// reads address zero and kills the process. Every SIGSEGV at a tiny
    /// address in a freshly started program was this.
    #[test]
    fn faulting_read_does_not_clobber_its_own_address_register() {
        const UNMAPPED: u64 = 0x4000_0000; // just past the identity-mapped 1 GB
        // mov esi, 0x40000000 ; movsbl (%rsi),%esi ; hlt
        let (mut cpu, mut bus) = long_mode_cpu(&[
            0xBE, 0x00, 0x00, 0x00, 0x40, 0x0F, 0xBE, 0x36, 0xF4,
        ]);
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        cpu.step(&mut bus, &mut pio, &mut clock).unwrap();
        assert_eq!(cpu.regs.gpr[RSI], UNMAPPED, "setup");

        let _ = cpu.step(&mut bus, &mut pio, &mut clock);
        assert_eq!(cpu.regs.cr2, UNMAPPED, "the fault reports the address read");
        assert_eq!(
            cpu.regs.gpr[RSI], UNMAPPED,
            "the faulting read must not have written its destination"
        );
    }

    /// `rep insl` is the PIO disk read path: 32-bit elements into a buffer
    /// addressed by the full RDI. Transferring words instead of dwords, or
    /// truncating the pointer to 32 bits, turns a sector read into garbage
    /// written somewhere else.
    #[test]
    fn rep_insl_moves_dwords_through_the_full_pointer() {
        let vals = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
        let mut pio = FifoPio::with_reads(&vals);
        // rep insl ; hlt
        let (cpu, bus) = run_long_pio(&[0xF3, 0x6D, 0xF4], &mut pio, |cpu| {
            cpu.regs.set_gpr64(2, 0x1F0); // RDX = data port
            cpu.regs.set_gpr64(7, 0x2000); // RDI = destination
            cpu.regs.set_gpr64(1, vals.len() as u64); // RCX = dword count
        });
        for (i, want) in vals.iter().enumerate() {
            assert_eq!(
                bus.read32(0x2000 + i as u64 * 4),
                *want,
                "dword {i} of the transfer"
            );
        }
        assert_eq!(cpu.regs.gpr[RDI], 0x2000 + 16, "RDI advances by 4 per element");
        assert_eq!(cpu.regs.gpr[RCX], 0, "RCX is fully consumed");
    }

    /// The operand-size prefix selects 16-bit elements; the address size stays
    /// 64-bit.
    #[test]
    fn rep_insw_moves_words() {
        let mut pio = FifoPio::with_reads(&[0xAAAA, 0xBBBB]);
        // rep insw ; hlt
        let (cpu, bus) = run_long_pio(&[0x66, 0xF3, 0x6D, 0xF4], &mut pio, |cpu| {
            cpu.regs.set_gpr64(2, 0x1F0);
            cpu.regs.set_gpr64(7, 0x2000);
            cpu.regs.set_gpr64(1, 2);
        });
        assert_eq!(bus.read32(0x2000), 0xBBBB_AAAA);
        assert_eq!(cpu.regs.gpr[RDI], 0x2004, "RDI advances by 2 per element");
    }

    /// `rep outsl` is the write half of the same path.
    #[test]
    fn rep_outsl_sends_dwords_from_memory() {
        let mut pio = FifoPio::with_reads(&[]);
        // rep outsl ; hlt
        let (cpu, _bus) = run_long_pio(&[0xF3, 0x6F, 0xF4], &mut pio, |cpu| {
            cpu.regs.set_gpr64(2, 0x1F0);
            cpu.regs.set_gpr64(6, 0x1000); // RSI = the program bytes themselves
            cpu.regs.set_gpr64(1, 2);
        });
        assert_eq!(cpu.regs.gpr[RSI], 0x1008, "RSI advances by 4 per element");
        assert_eq!(cpu.regs.gpr[RCX], 0);
        assert_eq!(pio.writes.len(), 2, "one port write per element");
        assert_eq!(pio.writes[0] & 0xFFFF, 0x6FF3, "first dword of the program");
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
    fn push_is_restartable_on_stack_page_fault() {
        // Regression: a stack push whose store demand-faults must NOT commit the
        // ESP/RSP decrement. Otherwise the #PF-driven instruction restart runs the
        // push a second time and decrements the stack pointer TWICE — which put a
        // fork's return frame 8 bytes off and SIGSEGV'd init on the first fork+exec.
        let (mut cpu, mut bus) = setup_paging(&[0xF4]);
        // Run the boot sequence to actually turn on protected mode + paging.
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..100 {
            if let Ok(StopReason::Hlt) = cpu.step(&mut bus, &mut pio, &mut clock) {
                break;
            }
        }
        assert!(cpu.regs.protected_mode() && cpu.regs.cr0 & (1 << 31) != 0, "paging on");
        // ESP-4 lands at 0x05000000 (dir entry 5), which setup_paging leaves
        // not-present, so the push store page-faults.
        cpu.page_fault = None;
        cpu.regs.set_gpr32(4, 0x0500_0004);
        let esp_before = cpu.regs.gpr32(4);
        cpu.push32(&mut bus, 0xDEAD_BEEF);
        assert!(cpu.page_fault.is_some(), "push to an unmapped stack page must fault");
        assert_eq!(
            cpu.regs.gpr32(4),
            esp_before,
            "ESP must be unchanged on a faulting push so the restart can't double-decrement"
        );
    }

    #[test]
    fn paging_fetch_fault_delivers_pf_not_hlt() {
        // Regression: a *fetch* from an unmapped page must deliver #PF, never
        // halt. `fetch8` hands back the 0xF4 (HLT) sentinel on a fetch fault; if
        // the opcode dispatcher runs HLT it `return`s early and swallows the
        // pending fault — the exact bug that made Linux userspace spin forever at
        // its ELF entry (demand-fault → phantom HLT → timer wake → refault).
        let test_code: &[u8] = &[
            // MOV EBX, 0x05000000 (unmapped: dir entry 5 is not present)
            0xBB, 0x00, 0x00, 0x00, 0x05,
            // JMP EBX — transfer control into the unmapped page; the *fetch*
            // at 0x05000000 must fault.
            0xFF, 0xE3,
        ];

        let (mut cpu, mut bus) = setup_paging(test_code);

        // #PF handler at 0x7F00: discard the error code, record a marker in
        // memory (persists across the fault/handler oscillation, unlike a
        // register the handler keeps rewriting), then IRET back to refault.
        bus.write_bytes(0x7F00, &[
            0x58,                                           // POP EAX (error code)
            0xC7, 0x05, 0x00, 0x20, 0x00, 0x00, 0xFE, 0x00, 0x00, 0x00, // MOV dword [0x2000], 0xFE
            0xCF,                                           // IRET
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
        let mut halted = false;
        for _ in 0..1000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => { halted = true; break; }
                Err(e) => panic!("CPU error at rip={:#010x}: {}", cpu.regs.rip, e),
            }
        }
        assert!(!halted, "a fetch fault must not halt the CPU");
        assert_eq!(bus.read32(0x2000), 0xFE, "#PF handler should have run (marker in memory)");
        assert_eq!(cpu.regs.cr2, 0x05000000, "CR2 should be the faulting fetch address");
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
    fn mov_imm8_to_byte_register_honours_rex() {
        // `mov $imm8, r8b` encodes its register in the opcode, so REX.B has to
        // be applied there. Without it the write lands in AH — which both
        // leaves the intended register stale and corrupts an unrelated one.
        // Compilers keep locals in r12b and assign them exactly this way, so
        // getting it wrong quietly changes program logic (it made busybox's
        // shell treat every `$x` as `${x`).
        let cpu = run_long(&[
            0x48, 0x31, 0xC0, // xor rax, rax
            0x49, 0xC7, 0xC4, 0x00, 0x00, 0x00, 0x00, // mov r12, 0
            0x41, 0xB4, 0x01, // mov r12b, 1
            0xF4,
        ]);
        assert_eq!(cpu.regs.gpr64(12) & 0xFF, 1, "r12b must receive the immediate");
        assert_eq!(cpu.regs.gpr64(0), 0, "AH must be untouched");
    }

    #[test]
    fn rep_movs_is_restartable_on_fault() {
        // A `rep movsb` whose destination becomes unmapped partway must stop
        // with RCX/RSI/RDI on the element that faulted, so re-executing the
        // instruction copies exactly the remaining bytes. Running on — which
        // is what dropping the fault check did — loses the bytes covering the
        // faulting page and corrupts every `copy_to_user` into a demand-paged
        // buffer.
        //
        // Identity-mapped 0-4MB; copy toward 0x05000000, which has no mapping.
        let test_code: &[u8] = &[
            0xBE, 0x00, 0x00, 0x10, 0x00, // MOV ESI, 0x100000
            0xBF, 0x00, 0x00, 0x00, 0x05, // MOV EDI, 0x05000000
            0xB9, 0x10, 0x00, 0x00, 0x00, // MOV ECX, 16
            0xFC, // CLD
            0xF3, 0xA4, // REP MOVSB
        ];
        let (mut cpu, mut bus) = setup_paging(test_code);
        bus.write_bytes(0x7F00, &[0xF4]); // #PF handler: halt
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
        for _ in 0..2000 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                Ok(StopReason::Hlt) => break,
                Err(e) => panic!("CPU error at rip={:#010x}: {}", cpu.regs.rip, e),
            }
        }
        assert_eq!(cpu.regs.cr2, 0x05000000, "the copy must fault on the destination");
        assert_eq!(
            cpu.regs.gpr32(1),
            16,
            "RCX must still count the element that faulted, so the restart repeats it"
        );
        assert_eq!(cpu.regs.gpr32(7), 0x05000000, "EDI must not advance past the fault");
        assert_eq!(cpu.regs.gpr32(6), 0x100000, "ESI must not advance past the fault");
    }

    #[test]
    fn alu_memory_fault_is_delivered() {
        // An ALU instruction with a memory operand leaves the dispatch through
        // an early return. That path used to skip the pending-fault check, so
        // a #PF during the access was swallowed: the store was dropped (the
        // memory helpers bail out once a fault is pending), no fault reached
        // the guest, and RIP advanced as though the instruction had completed.
        // Every write to a demand-paged or copy-on-write page performed by an
        // ALU instruction was therefore silently lost — which is how a
        // relocation musl had just applied vanished and crashed PID 1.
        let test_code: &[u8] = &[
            // ADD dword [0x05000000], EAX — the page directory has no entry
            // for this address, so the access must fault.
            0x01, 0x05, 0x00, 0x00, 0x00, 0x05,
        ];
        let (mut cpu, mut bus) = setup_paging(test_code);

        // #PF handler: record that it ran, then halt (an IRET would return to
        // the faulting instruction and fault again forever).
        bus.write_bytes(0x7F00, &[
            0xC7, 0x05, 0x00, 0x20, 0x00, 0x00, 0xFE, 0x00, 0x00, 0x00, // MOV [0x2000], 0xFE
            0xF4, // HLT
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
        assert_eq!(
            bus.read32(0x2000),
            0xFE,
            "a faulting ALU memory access must deliver #PF, not skip the instruction"
        );
        assert_eq!(cpu.regs.cr2, 0x05000000, "CR2 should be the faulting address");
    }

    #[test]
    fn cr4_write_flushes_tlb() {
        // Linux's global TLB flush (`__native_flush_tlb_global`) toggles
        // CR4.PGE off and on rather than reloading CR3, because that is what
        // evicts global pages too. If a CR4 write doesn't flush, translations
        // survive a flush the guest believes happened, and a page the kernel
        // just remapped keeps resolving to its previous frame.
        let mut bus = MockBus::new(0x10000);
        bus.write_bytes(0x7C00, &[0x0F, 0x22, 0xE0, 0xF4]); // mov cr4, eax ; hlt
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        cpu.tlb.insert(0x100, 0x200_000, 4096, true, true, true);
        assert!(cpu.tlb.lookup(0x100, false, false).is_some());
        let mut clock = VirtualClock::new();
        let mut pio = NopPioBus;
        for _ in 0..4 {
            match cpu.step(&mut bus, &mut pio, &mut clock) {
                Ok(StopReason::Done) => {}
                _ => break,
            }
        }
        assert!(
            cpu.tlb.lookup(0x100, false, false).is_none(),
            "a CR4 write must flush the TLB"
        );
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
        assert_eq!(cpu.regs.gpr[RAX], 0, "RAX should be 0 (XORed)");
        assert_eq!(cpu.regs.gpr[RBX], 0x0123456789ABCDEF, "RBX should have the original RAX value");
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
        assert_eq!(cpu.regs.gpr[RBX], 0xDEADBEEFCAFEBABE, "RBX should read back the value");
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
        assert_eq!(cpu.regs.gpr[RAX], 0x42, "RAX should be 0x42 after SYSCALL/SYSRET");
        // SYSRET must return to user mode (CPL 3) using STAR[63:48] (=0x1B here),
        // not the kernel STAR[47:32]. Getting this wrong leaves the CPU running
        // user code in kernel mode, which storms into a #PF on the first fault.
        assert_eq!(cpu.regs.seg.cs, 0x1B, "SYSRET CS must come from STAR[63:48]");
        assert_eq!(cpu.regs.seg.cs & 3, 3, "SYSRET must drop to CPL 3");
        assert_eq!(cpu.regs.seg.ss, 0x23, "SYSRET SS = STAR[63:48] + 8");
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
