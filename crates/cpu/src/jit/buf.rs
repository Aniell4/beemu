//! Executable memory for compiled blocks.
//!
//! Host code has to live in pages the CPU will fetch from, which no safe Rust
//! API provides. A buffer is mapped read/write, filled, then flipped to
//! read/execute — never both at once, so a bug in the emitter cannot be
//! turned into an arbitrary-code-execution primitive by a guest that manages
//! to influence what we emit.

use std::ptr::NonNull;

/// A page-aligned run of memory that can be made executable.
///
/// Blocks are emitted into `code` and then the whole buffer is sealed. It is
/// never writable and executable at the same time.
pub struct CodeBuf {
    ptr: NonNull<u8>,
    /// Bytes mapped, always a multiple of the page size.
    cap: usize,
    /// Bytes emitted so far.
    len: usize,
    /// Whether the mapping is currently executable rather than writable.
    sealed: bool,
}

// The mapping is owned exclusively by this handle; it is not shared.
unsafe impl Send for CodeBuf {}

impl CodeBuf {
    /// Map `bytes` (rounded up to whole pages) of writable memory.
    pub fn new(bytes: usize) -> Option<Self> {
        let page = page_size();
        let cap = bytes.div_ceil(page) * page;
        // SAFETY: a fresh anonymous mapping, not backed by any file and not
        // aliased by anything else. A null return is the documented failure.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                cap,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return None;
        }
        Some(Self {
            ptr: NonNull::new(p as *mut u8)?,
            cap,
            len: 0,
            sealed: false,
        })
    }

    /// Bytes emitted so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True before anything has been emitted.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Room left for more code.
    pub fn remaining(&self) -> usize {
        self.cap - self.len
    }

    /// Append `code`, returning the offset it landed at, or `None` if the
    /// buffer is full or already sealed.
    pub fn push(&mut self, code: &[u8]) -> Option<usize> {
        if self.sealed || code.len() > self.remaining() {
            return None;
        }
        let at = self.len;
        // SAFETY: `at + code.len() <= cap` was just checked, and the mapping is
        // writable because it is not sealed.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), self.ptr.as_ptr().add(at), code.len());
        }
        self.len += code.len();
        Some(at)
    }

    /// Make the mapping executable and no longer writable.
    pub fn seal(&mut self) -> bool {
        if self.sealed {
            return true;
        }
        // SAFETY: `ptr`/`cap` describe our own mapping.
        let r = unsafe {
            libc::mprotect(
                self.ptr.as_ptr() as *mut libc::c_void,
                self.cap,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
        self.sealed = r == 0;
        self.sealed
    }

    /// Make the mapping writable again so more code can be appended.
    pub fn unseal(&mut self) -> bool {
        if !self.sealed {
            return true;
        }
        // SAFETY: as `seal`.
        let r = unsafe {
            libc::mprotect(
                self.ptr.as_ptr() as *mut libc::c_void,
                self.cap,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        if r == 0 {
            self.sealed = false;
        }
        r == 0
    }

    /// Address of the code at `offset`.
    ///
    /// # Safety
    /// The caller must only call through this once the buffer is sealed, and
    /// only at an offset returned by [`CodeBuf::push`] that begins a complete,
    /// correctly-emitted function.
    pub unsafe fn entry(&self, offset: usize) -> *const u8 {
        unsafe { self.ptr.as_ptr().add(offset) }
    }

    /// Whether the buffer is currently executable.
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }
}

impl Drop for CodeBuf {
    fn drop(&mut self) {
        // SAFETY: unmapping our own mapping exactly once.
        unsafe {
            libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.cap);
        }
    }
}

fn page_size() -> usize {
    // SAFETY: a plain query with no arguments to get wrong.
    let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if n > 0 {
        n as usize
    } else {
        4096
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole point: emit host machine code and run it. Without this the
    /// JIT has no floor to stand on.
    #[test]
    fn emitted_code_actually_runs() {
        let mut buf = CodeBuf::new(4096).expect("map");
        // mov eax, 0x2A ; ret   — returns 42.
        let at = buf.push(&[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3]).expect("push");
        assert!(buf.seal(), "mprotect to executable");
        // SAFETY: sealed, and the offset is a complete function emitted above
        // that follows the C calling convention (no arguments, returns in eax).
        let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(buf.entry(at)) };
        assert_eq!(f(), 42);
    }

    /// A compiled block will be called with a pointer to guest state, so
    /// prove an argument arrives and memory through it is writable.
    #[test]
    fn emitted_code_reads_and_writes_through_its_argument() {
        let mut buf = CodeBuf::new(4096).expect("map");
        // mov rax, [rdi] ; add rax, 1 ; mov [rdi], rax ; ret
        let at = buf
            .push(&[
                0x48, 0x8B, 0x07, // mov rax, [rdi]
                0x48, 0x83, 0xC0, 0x01, // add rax, 1
                0x48, 0x89, 0x07, // mov [rdi], rax
                0xC3, // ret
            ])
            .expect("push");
        assert!(buf.seal());
        let mut cell: u64 = 41;
        // SAFETY: sealed; the emitted function takes one pointer argument in
        // the SysV register and returns in rax.
        let f: extern "C" fn(*mut u64) -> u64 = unsafe { std::mem::transmute(buf.entry(at)) };
        assert_eq!(f(&mut cell), 42);
        assert_eq!(cell, 42, "the store landed");
    }

    /// Writable and executable must never be true at once.
    #[test]
    fn a_sealed_buffer_refuses_further_writes() {
        let mut buf = CodeBuf::new(4096).expect("map");
        buf.push(&[0xC3]).expect("push");
        assert!(buf.seal());
        assert!(buf.is_sealed());
        assert_eq!(buf.push(&[0x90]), None, "sealed buffers are not writable");
        assert!(buf.unseal());
        assert!(buf.push(&[0x90]).is_some(), "writable again after unseal");
    }

    /// Running out of room is reported, not written past.
    #[test]
    fn a_full_buffer_reports_rather_than_overruns() {
        let mut buf = CodeBuf::new(1).expect("map");
        let cap = buf.remaining();
        assert!(buf.push(&vec![0x90; cap]).is_some());
        assert_eq!(buf.remaining(), 0);
        assert_eq!(buf.push(&[0x90]), None);
    }
}
