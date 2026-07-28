//! The runtime side of compiled code: what a block calls back into.
//!
//! A translated block does the guest's arithmetic itself, but anything that
//! needs the rest of the machine — a memory access that must go through the
//! MMU, an instruction the translator does not handle — calls back here. The
//! interpreter stays the reference; the JIT is only allowed to be faster, not
//! to be a second opinion on what an instruction means.
//!
//! # Safety
//!
//! [`JitCtx`] holds raw pointers to state the caller owns for the duration of
//! one call into compiled code. This is the narrow, audited unsafe the design
//! allows, and the rules are:
//!
//! - A `JitCtx` is built by [`super::run`] immediately before entering
//!   compiled code and is dead the moment that returns. It is never stored.
//! - The pointers come from live `&mut` borrows held across that call, so
//!   nothing else can touch the same state while compiled code runs.
//! - Compiled code passes the same `JitCtx` pointer straight back to these
//!   functions and does not synthesise one.

use crate::backend::{CpuBackend, CpuError, StopReason};
use crate::interpreter::Interpreter;
use beemu_mem::{Bus, PioBus};
use beemu_timing::VirtualClock;

/// Everything compiled code may need to reach.
///
/// `repr(C)` because the emitter addresses its fields by offset.
/// The lifetime is the borrow the caller holds across one entry into compiled
/// code: the pointers are only good for that long, and the type says so.
#[repr(C)]
pub struct JitCtx<'a> {
    /// The guest register file. First, and at a fixed offset, because every
    /// natively translated instruction loads it — `Interpreter` is
    /// `repr(Rust)`, so the offset of its `regs` field is not something the
    /// emitter is allowed to guess.
    pub regs: *mut crate::regs::Regs,
    /// The probe cache compiled code indexes directly.
    pub tlb: *mut crate::mmu::JitTlb,
    /// Host address of guest physical zero, for the probe's final load.
    pub ram: *mut u8,
    pub cpu: *mut Interpreter,
    pub bus: *mut (dyn Bus + 'a),
    pub pio: *mut (dyn PioBus + 'a),
    pub clock: *mut VirtualClock,
    /// Set by a callback that could not complete: a fault was raised, or the
    /// instruction stopped the machine. Compiled code checks it and leaves.
    pub exited: u64,
    /// Native guest instructions a block actually completed. A block can leave
    /// before its last instruction — a taken conditional branch does exactly
    /// that — so the count cannot be inferred from how long the block is.
    /// Compiled code stores the real figure here on the way out.
    pub native: u64,
    /// How many times a block may jump back to its own start before it must
    /// return to the run loop. A tight guest loop would otherwise spin
    /// natively forever while interrupts wait; this bounds the latency to a
    /// few thousand instructions, well inside a timer tick.
    pub fuel: u64,
    /// The stop reason or error, when `exited` is set.
    pub result: Option<Result<StopReason, CpuError>>,
    /// Guest instructions retired inside this call.
    pub retired: u64,
}

impl<'a> JitCtx<'a> {
    /// # Safety
    /// The pointers must be derived from live `&mut` borrows that outlive this
    /// context, and no other reference to that state may be used while
    /// compiled code runs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        regs: *mut crate::regs::Regs,
        tlb: *mut crate::mmu::JitTlb,
        ram: *mut u8,
        cpu: *mut Interpreter,
        bus: *mut (dyn Bus + 'a),
        pio: *mut (dyn PioBus + 'a),
        clock: *mut VirtualClock,
    ) -> Self {
        Self {
            regs,
            tlb,
            ram,
            cpu,
            bus,
            pio,
            clock,
            exited: 0,
            native: 0,
            fuel: 0,
            result: None,
            retired: 0,
        }
    }
}

/// Interpret one guest instruction.
///
/// The translator emits a call to this for every instruction it does not
/// handle natively, which is what lets a block cover arbitrary code from the
/// first day: coverage becomes a performance question, never a correctness
/// one.
///
/// # Safety
/// `ctx` must be a pointer to a live [`JitCtx`] built as documented above.
/// `expect_len` is the instruction's length from translation time. Sequential
/// execution advances RIP by exactly that; anything else — an injected page
/// fault leaving RIP at the guest's handler, a REP that suspended partway, a
/// trap — means the instructions translated after this one must not run, and
/// the block is told to leave. Only Hlt and Err set `exited`; a fault is not
/// an error, it is the guest taking its own exception, and the run loop just
/// carries on from wherever the interpreter left RIP.
pub unsafe extern "C" fn interpret_one(ctx: *mut JitCtx<'_>, expect_len: u64) -> u64 {
    // SAFETY: the caller is compiled code that was handed this exact pointer.
    let c = unsafe { &mut *ctx };
    // SAFETY: the pointers came from live &mut borrows; see the type's docs.
    let (cpu, bus, pio, clock) = unsafe {
        (&mut *c.cpu, &mut *c.bus, &mut *c.pio, &mut *c.clock)
    };
    // Which instructions the blocks actually spend their fallbacks on. The
    // compile-time tally of refused opcodes answers a different question and
    // misleads: ADC led it by a factor of three, yet translating ADC moved the
    // executed native fraction not at all, because it is refused often in code
    // that seldom runs. Only what runs is worth translating.
    if super::compile::histogram_on() {
        // SAFETY: same live borrow as below; only read here.
        let rip = unsafe { (*c.regs).rip };
        let mut op: u16 = 0;
        let mut seg = false;
        for i in 0..5u64 {
            let b = cpu.debug_read_linear(bus, rip.wrapping_add(i));
            match b {
                // Prefixes carry no identity of their own.
                0x40..=0x4F | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26
                | 0x64 | 0x65 => {
                    // A segment-prefixed access. Linux reaches its per-CPU
                    // data through GS constantly, and the memory path refuses
                    // an override outright, so this says how much that costs.
                    if b == 0x64 || b == 0x65 {
                        seg = true;
                    }
                    continue;
                }
                0x0F => {
                    op = 0x0F00 | cpu.debug_read_linear(bus, rip.wrapping_add(i + 1)) as u16;
                    break;
                }
                _ => {
                    op = b as u16;
                    break;
                }
            }
        }
        super::compile::note_executed_fallback(op);
        if seg {
            super::compile::note_seg_fallback();
        }
    }
    // SAFETY: same live borrow as the context's other fields.
    let rip_before = unsafe { (*c.regs).rip };
    match cpu.step(bus, pio, clock) {
        Ok(StopReason::Done) => {
            c.retired += 1;
            // SAFETY: as above.
            let rip_after = unsafe { (*c.regs).rip };
            u64::from(rip_after != rip_before.wrapping_add(expect_len))
        }
        other => {
            c.retired += 1;
            c.result = Some(other);
            c.exited = 1;
            1
        }
    }
}

/// Read guest memory when the inline probe missed.
///
/// Segmentation, the page walk, accessed/dirty bookkeeping and device
/// dispatch all stay with the interpreter, so there is exactly one
/// implementation of what a guest memory access means. A fault leaves the
/// guest untouched and asks the block to stop: the instruction has not
/// advanced RIP or written a register yet, so the interpreter simply runs it
/// again and raises the fault properly. The JIT never delivers one.
///
/// # Safety
/// `ctx` must be a live [`JitCtx`].
pub unsafe extern "C" fn mem_read(ctx: *mut JitCtx<'_>, seg: u64, off: u64, size: u64) -> u64 {
    // SAFETY: the caller is compiled code holding this exact pointer.
    let c = unsafe { &mut *ctx };
    // SAFETY: derived from live &mut borrows; see the type's docs.
    let (cpu, bus) = unsafe { (&mut *c.cpu, &*c.bus) };
    let v = cpu.jit_read_mem(bus, seg as u8, off, size as u8);
    if cpu.took_fault() {
        c.exited = 1;
    }
    v
}

/// Write guest memory when the inline probe missed. See [`mem_read`].
///
/// # Safety
/// `ctx` must be a live [`JitCtx`].
pub unsafe extern "C" fn mem_write(
    ctx: *mut JitCtx<'_>,
    seg: u64,
    off: u64,
    size: u64,
    val: u64,
) -> u64 {
    // SAFETY: as `mem_read`.
    let c = unsafe { &mut *ctx };
    // SAFETY: as `mem_read`.
    let (cpu, bus) = unsafe { (&mut *c.cpu, &mut *c.bus) };
    cpu.jit_write_mem(bus, seg as u8, off, size as u8, val);
    if cpu.took_fault() {
        c.exited = 1;
        return 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::NopPioBus;

    /// The fallback has to actually advance the guest, or a block built out of
    /// fallbacks would spin forever.
    #[test]
    fn the_fallback_executes_one_instruction() {
        struct Ram(Vec<u8>);
        impl Bus for Ram {
            fn read8(&self, a: u64) -> u8 {
                self.0.get(a as usize).copied().unwrap_or(0)
            }
            fn read16(&self, a: u64) -> u16 {
                u16::from_le_bytes([self.read8(a), self.read8(a + 1)])
            }
            fn read32(&self, a: u64) -> u32 {
                u32::from_le_bytes([
                    self.read8(a), self.read8(a + 1), self.read8(a + 2), self.read8(a + 3),
                ])
            }
            fn write8(&mut self, a: u64, v: u8) {
                if (a as usize) < self.0.len() {
                    self.0[a as usize] = v;
                }
            }
            fn write16(&mut self, a: u64, v: u16) {
                for (i, b) in v.to_le_bytes().iter().enumerate() {
                    self.write8(a + i as u64, *b);
                }
            }
            fn write32(&mut self, a: u64, v: u32) {
                for (i, b) in v.to_le_bytes().iter().enumerate() {
                    self.write8(a + i as u64, *b);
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
            fn prefetch_span(&self, a: u64, max: u64) -> u64 {
                max.min((self.0.len() as u64).saturating_sub(a))
            }
        }

        let mut bus = Ram(vec![0; 0x10000]);
        // 7C00: nop
        bus.write8(0x7C00, 0x90);
        let mut cpu = Interpreter::new();
        cpu.regs.seg.cs = 0;
        cpu.regs.rip = 0x7C00;
        let mut pio = NopPioBus;
        let mut clock = VirtualClock::new();

        // SAFETY: all four borrows are live for the duration of the call, and
        // nothing else touches them meanwhile.
        let mut ctx = unsafe {
            JitCtx::new(
                &mut cpu.regs,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut cpu,
                &mut bus as *mut dyn Bus,
                &mut pio as *mut dyn PioBus,
                &mut clock,
            )
        };
        // SAFETY: `ctx` is the live context just built.
        let r = unsafe { interpret_one(&mut ctx, 1) };
        assert_eq!(r, 0, "a plain instruction does not exit the block");
        assert_eq!(ctx.retired, 1);
        assert_eq!(cpu.regs.rip, 0x7C01, "the guest advanced");
    }
}
