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

use buf::CodeBuf;
use compile::{Compiled, HOT_THRESHOLD};

/// Translated blocks, found by the guest physical address they start at.
pub struct JitCache {
    /// Whether translation is enabled at all (`BEEMU_JIT`).
    pub enabled: bool,
    buf: Option<CodeBuf>,
    /// Entry offset, guest instruction count and guest byte length, by
    /// physical address and mode.
    blocks: std::collections::HashMap<(u64, u8), Entry>,
    /// How often each address has been reached without a translation yet.
    heat: std::collections::HashMap<(u64, u8), u32>,
    /// Physical pages a translation was made from, so a store can ask cheaply
    /// whether it has invalidated anything.
    code_pages: std::collections::HashSet<u64>,
    pub entered: u64,
    pub compiled: u64,
    pub native_instrs: u64,
    pub invalidations: u64,
}

struct Entry {
    at: usize,
    instrs: u32,
    bytes: u32,
}

impl Default for JitCache {
    fn default() -> Self {
        Self::new()
    }
}

impl JitCache {
    pub fn new() -> Self {
        let enabled = beemu_mem::debug_flag!("BEEMU_JIT");
        Self {
            enabled,
            // A megabyte of host code holds a lot of translated guest.
            buf: if enabled { CodeBuf::new(1 << 20) } else { None },
            blocks: std::collections::HashMap::new(),
            heat: std::collections::HashMap::new(),
            code_pages: std::collections::HashSet::new(),
            entered: 0,
            compiled: 0,
            native_instrs: 0,
            invalidations: 0,
        }
    }

    /// The translation for `phys`, if there is one.
    pub fn lookup(&self, phys: u64, mode: u8) -> Option<(*const u8, u32)> {
        let e = self.blocks.get(&(phys, mode))?;
        let buf = self.buf.as_ref()?;
        // SAFETY: `at` came from `push` on this buffer, which is sealed before
        // any lookup can succeed.
        Some((unsafe { buf.entry(e.at) }, e.instrs))
    }

    /// Count a visit, and say whether this address is now worth translating.
    pub fn note_visit(&mut self, phys: u64, mode: u8) -> bool {
        if !self.enabled {
            return false;
        }
        let h = self.heat.entry((phys, mode)).or_insert(0);
        *h += 1;
        *h == HOT_THRESHOLD
    }

    /// Store a translation.
    pub fn insert(&mut self, phys: u64, mode: u8, c: &Compiled) -> bool {
        let Some(buf) = self.buf.as_mut() else {
            return false;
        };
        if !buf.unseal() {
            return false;
        }
        let Some(at) = buf.push(&c.code) else {
            // Out of room. Everything already translated stays valid; new code
            // just runs interpreted.
            buf.seal();
            return false;
        };
        if !buf.seal() {
            return false;
        }
        self.blocks
            .insert((phys, mode), Entry { at, instrs: c.instrs, bytes: c.bytes });
        self.code_pages.insert(phys >> 12);
        self.compiled += 1;
        self.native_instrs += c.native as u64;
        true
    }

    /// Whether any translation came from the page holding `phys`.
    #[inline]
    pub fn page_holds_code(&self, phys: u64) -> bool {
        !self.code_pages.is_empty() && self.code_pages.contains(&(phys >> 12))
    }

    /// Drop every translation made from the page holding `phys`.
    ///
    /// Required, and not only for literal self-modifying code: Linux rewrites
    /// its own text at boot from CPU features, keeps patching jump labels
    /// afterwards, and hands a dead process's code pages to the next process.
    pub fn invalidate_page(&mut self, phys: u64) {
        let page = phys >> 12;
        if !self.code_pages.remove(&page) {
            return;
        }
        self.invalidations += 1;
        self.blocks.retain(|(p, _), _| p >> 12 != page);
        self.heat.retain(|(p, _), _| p >> 12 != page);
    }

    /// Guest bytes the block starting at `phys` covers, for reporting.
    pub fn block_bytes(&self, phys: u64, mode: u8) -> u32 {
        self.blocks.get(&(phys, mode)).map_or(0, |e| e.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compiled() -> Compiled {
        Compiled { code: vec![0xC3], instrs: 4, bytes: 12, native: 3 }
    }

    /// A store into a page a block was translated from must drop that block.
    #[test]
    fn writing_a_translated_page_drops_its_blocks() {
        let mut c = JitCache::new();
        c.enabled = true;
        c.buf = CodeBuf::new(4096);
        assert!(c.insert(0x8000, 1, &compiled()));
        assert!(c.lookup(0x8000, 1).is_some());
        assert!(c.page_holds_code(0x8ABC));
        c.invalidate_page(0x8ABC);
        assert!(c.lookup(0x8000, 1).is_none(), "translation dropped");
        assert!(!c.page_holds_code(0x8000), "page no longer flagged");
    }

    /// A page never translated from costs a lookup and nothing else.
    #[test]
    fn an_untranslated_page_is_never_flagged() {
        let mut c = JitCache::new();
        c.enabled = true;
        c.buf = CodeBuf::new(4096);
        assert!(c.insert(0x8000, 1, &compiled()));
        assert!(!c.page_holds_code(0x9000));
        c.invalidate_page(0x9000);
        assert_eq!(c.invalidations, 0, "no work for a page with no code");
    }

    /// Translation costs more than interpreting once, so a block has to be
    /// reached repeatedly before it is worth compiling.
    #[test]
    fn a_block_is_only_translated_once_it_is_hot() {
        let mut c = JitCache::new();
        c.enabled = true;
        for i in 1..HOT_THRESHOLD {
            assert!(!c.note_visit(0x1000, 1), "cold at visit {i}");
        }
        assert!(c.note_visit(0x1000, 1), "hot at the threshold");
        assert!(!c.note_visit(0x1000, 1), "and only asks once");
    }

    /// The same bytes in a different mode are a different translation.
    #[test]
    fn mode_is_part_of_the_key() {
        let mut c = JitCache::new();
        c.enabled = true;
        c.buf = CodeBuf::new(4096);
        assert!(c.insert(0x8000, 1, &compiled()));
        assert!(c.lookup(0x8000, 1).is_some());
        assert!(c.lookup(0x8000, 0).is_none());
    }

    /// Running out of code space must not lose what is already translated.
    #[test]
    fn a_full_code_buffer_keeps_what_it_has() {
        let mut c = JitCache::new();
        c.enabled = true;
        c.buf = CodeBuf::new(1);
        assert!(c.insert(0x1000, 1, &compiled()));
        let big = Compiled { code: vec![0x90; 8192], instrs: 1, bytes: 1, native: 1 };
        assert!(!c.insert(0x2000, 1, &big), "does not fit");
        assert!(c.lookup(0x1000, 1).is_some(), "earlier translation survives");
    }
}
