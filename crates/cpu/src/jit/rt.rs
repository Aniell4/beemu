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
    pub cpu: *mut Interpreter,
    pub bus: *mut (dyn Bus + 'a),
    pub pio: *mut (dyn PioBus + 'a),
    pub clock: *mut VirtualClock,
    /// Set by a callback that could not complete: a fault was raised, or the
    /// instruction stopped the machine. Compiled code checks it and leaves.
    pub exited: u64,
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
    pub unsafe fn new(
        regs: *mut crate::regs::Regs,
        cpu: *mut Interpreter,
        bus: *mut (dyn Bus + 'a),
        pio: *mut (dyn PioBus + 'a),
        clock: *mut VirtualClock,
    ) -> Self {
        Self { regs, cpu, bus, pio, clock, exited: 0, result: None, retired: 0 }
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
pub unsafe extern "C" fn interpret_one(ctx: *mut JitCtx<'_>) -> u64 {
    // SAFETY: the caller is compiled code that was handed this exact pointer.
    let c = unsafe { &mut *ctx };
    // SAFETY: the pointers came from live &mut borrows; see the type's docs.
    let (cpu, bus, pio, clock) = unsafe {
        (&mut *c.cpu, &mut *c.bus, &mut *c.pio, &mut *c.clock)
    };
    match cpu.step(bus, pio, clock) {
        Ok(StopReason::Done) => {
            c.retired += 1;
            0
        }
        other => {
            c.retired += 1;
            c.result = Some(other);
            c.exited = 1;
            1
        }
    }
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
                &mut cpu,
                &mut bus as *mut dyn Bus,
                &mut pio as *mut dyn PioBus,
                &mut clock,
            )
        };
        // SAFETY: `ctx` is the live context just built.
        let r = unsafe { interpret_one(&mut ctx) };
        assert_eq!(r, 0, "a plain instruction does not exit the block");
        assert_eq!(ctx.retired, 1);
        assert_eq!(cpu.regs.rip, 0x7C01, "the guest advanced");
    }
}
