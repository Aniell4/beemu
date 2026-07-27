//! Crash-context ring: the last instructions retired, kept so a fault can say
//! what led to it.
//!
//! It lives with the CPU rather than the run loop because it is written once
//! per retired instruction, where the RIP and CS it records are already in
//! registers — and because the run loop no longer visits every instruction.

/// Print the last instructions leading up to a fault (ring-buffer contents).
/// The last few hundred thousand instructions, kept so a crash can say what
/// led to it.
///
/// A fixed buffer with a wrapping write index rather than a queue: this is
/// touched once per retired instruction, and the queue's bookkeeping was a
/// visible share of the outer loop in a profile.
#[derive(Clone)]
pub struct TraceRing {
    entries: Box<[TraceEntry]>,
    /// Where the next entry goes.
    next: usize,
    /// Entries written so far, saturating at the buffer size.
    filled: usize,
    /// Instructions pushed since reset. Entries are numbered from this at
    /// dump time rather than each carrying its own count.
    total: u64,
}

/// One retired instruction. The instruction number is left out — it is the
/// running total minus the entry's distance from the newest — which keeps the
/// record to one 16-byte slot instead of 24.
#[derive(Clone, Copy)]
pub struct TraceEntry {
    rip: u64,
    cs: u16,
}

impl TraceRing {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: vec![TraceEntry { rip: 0, cs: 0 }; capacity].into_boxed_slice(),
            next: 0,
            filled: 0,
            total: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, cs: u16, rip: u64) {
        self.entries[self.next] = TraceEntry { rip, cs };
        self.next += 1;
        if self.next == self.entries.len() {
            self.next = 0;
        }
        if self.filled < self.entries.len() {
            self.filled += 1;
        }
        self.total += 1;
    }

    /// Instructions currently held, up to the ring's capacity.
    pub fn len(&self) -> usize {
        self.filled
    }

    /// True before the first instruction has retired.
    pub fn is_empty(&self) -> bool {
        self.filled == 0
    }

    /// Oldest entry first, each paired with the instruction number it had.
    pub fn iter(&self) -> impl Iterator<Item = (u64, u16, u64)> + '_ {
        let start = if self.filled < self.entries.len() {
            0
        } else {
            self.next
        };
        let first = self.total - self.filled as u64;
        (0..self.filled).map(move |i| {
            let e = self.entries[(start + i) % self.entries.len()];
            (first + i as u64, e.cs, e.rip)
        })
    }
}

