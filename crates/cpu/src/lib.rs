//! x86-64 CPU: register file, decoder, and the reference interpreter.
//!
//! The [`backend::CpuBackend`] trait is the accel-backend seam. The
//! [`interpreter::Interpreter`] is the reference implementation and stays the
//! reference; [`jit`] translates guest basic blocks to host machine code and
//! falls back to the interpreter for anything it does not handle.

pub mod backend;
pub mod decode;
pub mod diff;
pub mod interpreter;
pub mod jit;
pub mod mmu;
pub mod modrm;
pub mod regs;
pub mod trace;
pub mod x87;

pub use backend::{BiosHandler, CpuBackend, CpuError, StopReason};
pub use backend::{
    EX_AC, EX_BP, EX_BR, EX_DB, EX_DE, EX_DF, EX_GP, EX_NM, EX_NMI, EX_NP, EX_OF, EX_PF, EX_SS, EX_TS, EX_UD,
};
pub use interpreter::Interpreter;
pub use modrm::{Modrm16Full, Modrm32Full};
pub use regs::Regs;
