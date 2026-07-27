//! Translating guest basic blocks into host machine code.
//!
//! The interpreter is the reference and stays the reference: anything the JIT
//! does not handle falls back to it, and the two can be run against each other.
//! What the JIT removes is the part that is pure overhead — decoding the same
//! bytes again, dispatching through a match, computing flags nothing reads —
//! none of which is the guest's work.
//!
//! Guest x86-64 onto host x86-64 is the reason this is hand-written rather than
//! handed to a compiler backend: most guest operations have a host instruction
//! that does exactly the same thing, including setting the same flags, so the
//! translation is mostly a re-encoding rather than a compilation.
//!
//! Design decisions this follows, all deliberate:
//!
//! - **Blocks are keyed by guest physical address.** A page mapped into two
//!   address spaces shares its translation and a CR3 switch costs nothing.
//! - **Invalidation is per physical page.** Required, and not only for
//!   literal self-modifying code: Linux rewrites its own text at boot from CPU
//!   features, keeps patching jump labels afterwards, and hands a dead
//!   process's code pages to the next process.
//! - **Interrupts are checked at block boundaries.** Blocks end at control
//!   flow, so the latency is tens of instructions — tighter than the
//!   interpreter's own every-256-instructions check.
//! - **Guest memory goes through a soft MMU** with an inline TLB probe, not
//!   host mapping plus a signal handler: recovering precise guest state from a
//!   signal fights the instruction-restartability rules the interpreter
//!   already gets right, and it does not help MMIO at all.

pub mod buf;
pub mod compile;
pub mod emit;
pub mod rt;
