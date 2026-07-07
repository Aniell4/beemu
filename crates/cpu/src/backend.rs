//! The `CpuBackend` trait and shared CPU types.
//!
//! The interpreter (Phase 0) is the reference implementation. A cranelift
//! software JIT (Phase 8) and a VT-x/KVM backend (Phase 8) implement the same
//! trait and must produce identical observable architectural state, verified by
//! differential testing. Phase 0 ships only the interpreter; the trait exists
//! so the seam is in place.

use beemu_mem::Bus;
use beemu_timing::VirtualClock;

/// Why `step` returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Executed one instruction normally.
    Done,
    /// Guest executed `HLT`; the run loop should stop (Phase 0 has no
    /// interrupts to wake it).
    Hlt,
}

/// A CPU execution error. Unknown/unimplemented opcodes halt the machine with a
/// diagnostic rather than panicking, so the run loop can report what happened.
#[derive(Debug, Clone)]
pub enum CpuError {
    /// An opcode or prefix is not yet implemented.
    Unimplemented { ip: u64, opcode: u16, note: &'static str },
    /// A real CPU exception (Phase 0 only surfaces #UD this way).
    Exception { vector: u8, ip: u64 },
    /// Some other fatal condition.
    Other(&'static str),
}

impl std::fmt::Display for CpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CpuError::Unimplemented { ip, opcode, note } => {
                write!(f, "unimplemented @{ip:#06x}: opcode {opcode:#06x} ({note})")
            }
            CpuError::Exception { vector, ip } => {
                write!(f, "exception #{vector:#x} @{ip:#06x}")
            }
            CpuError::Other(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for CpuError {}

/// A pluggable CPU execution backend.
pub trait CpuBackend {
    /// Execute one guest instruction, advancing the virtual clock by the
    /// modeled cycles it retired.
    fn step(&mut self, bus: &mut dyn Bus, clock: &mut VirtualClock) -> Result<StopReason, CpuError>;
}
