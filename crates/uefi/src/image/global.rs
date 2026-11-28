//! State with one owner: the firmware runs on one processor with interrupts
//! off, and every entry into it is a call from the image it is running.

use core::cell::UnsafeCell;

pub struct Global<T>(UnsafeCell<T>);

// SAFETY: there is one thread of execution. The only interrupt the firmware
// takes is its own timer, whose handler touches none of these.
unsafe impl<T> Sync for Global<T> {}

impl<T> Global<T> {
    pub const fn new(v: T) -> Self {
        Global(UnsafeCell::new(v))
    }

    /// The state. Callers do not hold the reference across a call out to an
    /// image, which is the only way to get back in while it is held.
    #[allow(clippy::mut_from_ref)]
    pub fn get(&self) -> &mut T {
        // SAFETY: see the type's comment.
        unsafe { &mut *self.0.get() }
    }

    pub fn ptr(&self) -> *mut T {
        self.0.get()
    }
}
