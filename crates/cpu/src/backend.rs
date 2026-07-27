//! The `CpuBackend` trait and shared CPU types.
//!
//! The interpreter (Phase 0) is the reference implementation. A cranelift
//! software JIT (Phase 8) and a VT-x/KVM backend (Phase 8) implement the same
//! trait and must produce identical observable architectural state, verified by
//! differential testing. Phase 0 ships only the interpreter; the trait exists
//! so the seam is in place.

use beemu_mem::{Bus, PioBus};
use beemu_timing::VirtualClock;

use crate::regs::Regs;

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
    /// A fault while delivering a double fault. Real hardware asserts its
    /// shutdown signal here and the chipset resets the machine; there is no
    /// way for the guest to recover, so the emulator stops and reports what
    /// the two faults were.
    TripleFault { first: u8, second: u8, ip: u64 },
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
            CpuError::TripleFault { first, second, ip } => write!(
                f,
                "triple fault @{ip:#x}: #{second:#x} raised while delivering the \
                 double fault caused by #{first:#x}"
            ),
            CpuError::Other(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for CpuError {}

/// CPU exception vectors.
pub const EX_DE: u8 = 0; // Divide Error
pub const EX_DB: u8 = 1; // Debug
pub const EX_NMI: u8 = 2; // NMI
pub const EX_BP: u8 = 3; // Breakpoint
pub const EX_OF: u8 = 4; // Overflow
pub const EX_BR: u8 = 5; // BOUND Range Exceeded
pub const EX_UD: u8 = 6; // Undefined Opcode
pub const EX_NM: u8 = 7; // Device Not Available
pub const EX_DF: u8 = 8; // Double Fault
pub const EX_TS: u8 = 10; // Invalid TSS
pub const EX_NP: u8 = 11; // Segment Not Present
pub const EX_SS: u8 = 12; // Stack Segment Fault
pub const EX_GP: u8 = 13; // General Protection
pub const EX_PF: u8 = 14; // Page Fault
pub const EX_AC: u8 = 17; // Alignment Check

/// A pluggable CPU execution backend.
pub trait CpuBackend {
    /// Execute one guest instruction, advancing the virtual clock by the
    /// modeled cycles it retired.
    fn step(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        clock: &mut VirtualClock,
    ) -> Result<StopReason, CpuError>;
}

/// BIOS interrupt handler. When set on the interpreter, `INT n` first asks the
/// handler if it wants to service vector `n`. If it returns `true`, the
/// interrupt is considered handled (no IVT dispatch). If `false`, the
/// interpreter falls through to the real-mode IVT as normal.
///
/// This lets the vmm provide INT 10h (video) and INT 16h (keyboard) services
/// in Rust without a real BIOS ROM. A real BIOS (SeaBIOS) can replace this
/// later.
pub trait BiosHandler {
    fn handle_int(
        &mut self,
        n: u8,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        regs: &mut Regs,
    ) -> bool;
}
