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
use compile::Compiled;

/// Translated blocks, found by the guest physical address they start at.
///
/// Direct-mapped, because this is consulted for *every* guest instruction that
/// is not already inside a block: a hash lookup here costs more than the
/// translation saves, which is the same arithmetic that sank an earlier
/// per-instruction decode cache. A lookup is an index, a load and a compare.
pub struct JitCache {
    /// Whether translation is enabled at all (`BEEMU_JIT`).
    pub enabled: bool,
    buf: Option<CodeBuf>,
    slots: Box<[Slot]>,
    /// One bit per guest physical page a block was translated from. Every
    /// guest store consults this, so it has to be a bit test rather than a
    /// hash.
    code_pages: Box<[u64]>,
    pub entered: u64,
    pub compiled: u64,
    pub native_instrs: u64,
    pub invalidations: u64,
    /// Guest instructions blocks actually ran natively, and how many they ran
    /// through the interpreter. Entries alone say nothing: a block that leaves
    /// on its first instruction costs an entry and saves nothing, and only the
    /// ratio of these to `entered` shows whether that is happening.
    pub ran_native: u64,
    pub ran_fallback: u64,
    /// Mask for the cold-page sampling gate: on a page holding no code, only
    /// every `warm_mask + 1`th instruction counts toward hotness. The gate
    /// keeps the lookup off the interpreter's back on pages that never get
    /// code, but it also multiplies the time to reach the hotness threshold
    /// by its width — at 63, an address needs about `64 * threshold`
    /// executions before it is even considered. Swept via `BEEMU_JIT_WARM`
    /// (a power of two; anything else is rounded up).
    pub warm_mask: u32,
}

/// Entries in the block table.
///
/// Four thousand was far too few, and the code buffer behind it far too small.
/// A boot compiles blocks until the buffer fills and then simply stops
/// translating, which is the ceiling that held block coverage to 12% of a full
/// boot while a profile showed 72% of the time still in the interpreter.
const SLOTS: usize = 1 << 16;
/// Guest physical pages the code-page bitmap covers (4 GiB worth).
const MAX_PAGES: usize = 1 << 20;
/// A tag no real entry can have.
const EMPTY: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct Slot {
    /// Physical address and mode of the block that owns this slot.
    tag: u64,
    /// Offset of its entry point in the code buffer.
    at: u32,
    /// Guest instructions it covers, or zero when only the heat is live.
    instrs: u32,
    /// Times this address has been reached without a translation yet.
    heat: u32,
}

impl Default for JitCache {
    fn default() -> Self {
        Self::new()
    }
}

impl JitCache {
    pub fn new() -> Self {
        // On by default: the JIT is identical to the reference interpreter
        // over two billion deterministic instructions and boots the Alpine
        // ISO in 162-171s against the interpreter's 243-246s. BEEMU_NOJIT
        // opts out; BEEMU_JIT=1 is still accepted and redundant.
        let enabled = std::env::var("BEEMU_NOJIT").is_err();
        Self {
            enabled,
            buf: if enabled { CodeBuf::new(1 << 26) } else { None },
            slots: vec![Slot { tag: EMPTY, at: 0, instrs: 0, heat: 0 }; SLOTS]
                .into_boxed_slice(),
            code_pages: vec![0u64; MAX_PAGES / 64].into_boxed_slice(),
            entered: 0,
            compiled: 0,
            native_instrs: 0,
            invalidations: 0,
            ran_native: 0,
            ran_fallback: 0,
            warm_mask: std::env::var("BEEMU_JIT_WARM")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(64)
                .max(1)
                .next_power_of_two()
                - 1,
        }
    }

    /// Tag identifying a block: its address and the mode it was decoded in.
    #[inline]
    fn tag(phys: u64, mode: u8) -> u64 {
        (phys << 2) | mode as u64
    }

    #[inline]
    fn slot_of(tag: u64) -> usize {
        // Fold the higher bits in so distant regions of code do not all land
        // on the same handful of slots.
        let t = tag ^ (tag >> 12) ^ (tag >> 24);
        (t as usize) & (SLOTS - 1)
    }

    /// The translation for `phys`, if there is one.
    #[inline]
    pub fn lookup(&self, phys: u64, mode: u8) -> Option<(*const u8, u32)> {
        let tag = Self::tag(phys, mode);
        let s = &self.slots[Self::slot_of(tag)];
        if s.tag != tag || s.instrs == 0 {
            return None;
        }
        let buf = self.buf.as_ref()?;
        // SAFETY: `at` came from `push` on this buffer, which is sealed before
        // any lookup can succeed.
        Some((unsafe { buf.entry(s.at as usize) }, s.instrs))
    }

    /// Count a visit, and say whether this address is now worth translating.
    #[inline]
    pub fn note_visit(&mut self, phys: u64, mode: u8) -> bool {
        if !self.enabled {
            return false;
        }
        let tag = Self::tag(phys, mode);
        let s = &mut self.slots[Self::slot_of(tag)];
        if s.tag != tag {
            // A compiled block keeps its slot. Letting any colliding address
            // steal it — which this did, resetting the slot to a heat of one
            // — meant every cold address that happened to share a slot with
            // proven-hot code destroyed its translation on first touch. Early
            // boot has few code addresses and survived it; late boot's
            // process churn made compiled blocks die young, and coverage fell
            // from 78% of instructions at two billion to 21% at six. The
            // challenger simply keeps interpreting; if the block's page is
            // ever written or reused, invalidation frees the slot honestly.
            if s.instrs != 0 {
                return false;
            }
            *s = Slot { tag, at: 0, instrs: 0, heat: 1 };
            return false;
        }
        if s.instrs != 0 {
            return false; // already translated
        }
        s.heat += 1;
        // Swept from the environment: how soon a block is worth translating is
        // the main lever on coverage, and coverage is what decides whether the
        // JIT pays at all over a whole boot.
        s.heat == compile::hot_threshold()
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
            // Out of room. What is already translated stays valid; new code
            // simply runs interpreted.
            buf.seal();
            return false;
        };
        if !buf.seal() {
            return false;
        }
        let tag = Self::tag(phys, mode);
        self.slots[Self::slot_of(tag)] = Slot {
            tag,
            at: at as u32,
            instrs: c.instrs,
            heat: 0,
        };
        let page = (phys >> 12) as usize;
        if page < MAX_PAGES {
            self.code_pages[page / 64] |= 1 << (page % 64);
        }
        self.compiled += 1;
        self.native_instrs += c.native as u64;
        true
    }

    /// Whether any block was translated from the page holding `phys`.
    #[inline]
    pub fn page_holds_code(&self, phys: u64) -> bool {
        let page = (phys >> 12) as usize;
        page < MAX_PAGES && self.code_pages[page / 64] & (1 << (page % 64)) != 0
    }

    /// Drop every block translated from the page holding `phys`.
    ///
    /// Required, and not only for literal self-modifying code: Linux rewrites
    /// its own text at boot from CPU features, keeps patching jump labels
    /// afterwards, and hands a dead process's code pages to the next process.
    pub fn invalidate_page(&mut self, phys: u64) {
        let page = phys >> 12;
        let idx = page as usize;
        if idx >= MAX_PAGES || self.code_pages[idx / 64] & (1 << (idx % 64)) == 0 {
            return;
        }
        self.invalidations += 1;
        for s in self.slots.iter_mut() {
            if s.tag != EMPTY && (s.tag >> 2) >> 12 == page {
                *s = Slot { tag: EMPTY, at: 0, instrs: 0, heat: 0 };
            }
        }
        self.code_pages[idx / 64] &= !(1 << (idx % 64));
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
        for i in 1..compile::hot_threshold() {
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
