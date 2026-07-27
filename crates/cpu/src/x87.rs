//! x87 floating-point unit: the register stack, its status and control words,
//! and the 80-bit extended format it stores to memory.
//!
//! The unit is still reachable on x86-64 and libraries use it: `long double`
//! is the 80-bit x87 type, and musl's decimal conversion (`strtod` and the
//! `printf` float formats) computes in it. With the FPU stubbed out, every
//! such conversion silently produced garbage — a shell's `awk '{print $2}'`
//! parsed its own field index through `strtod` and got zero, so `$2` read as
//! `$0`.
//!
//! Registers are held as `f64` rather than a software 80-bit type: the memory
//! format is exact, so a `long double` written and read back is unchanged, but
//! arithmetic carries 53 bits of significand instead of 64. That is visible
//! only in the last bits of a hard decimal-to-binary conversion, not in the
//! value of a parsed integer or a printed number.

/// Control word after `FINIT`: all exceptions masked, round to nearest,
/// extended precision.
pub const CONTROL_INIT: u16 = 0x037F;

/// Status word bits.
const SW_IE: u16 = 0x0001; // Invalid operation
const SW_ZE: u16 = 0x0004; // Zero divide
const SW_C0: u16 = 0x0100;
const SW_C1: u16 = 0x0200;
const SW_C2: u16 = 0x0400;
const SW_C3: u16 = 0x4000;
const SW_SF: u16 = 0x0040; // Stack fault
const SW_ES: u16 = 0x0080; // Error summary

/// Tag values, two bits per physical register.
const TAG_VALID: u16 = 0;
const TAG_ZERO: u16 = 1;
const TAG_SPECIAL: u16 = 2;
const TAG_EMPTY: u16 = 3;

/// The x87 register stack and its control state.
#[derive(Clone, Copy)]
pub struct Fpu {
    /// Physical registers. `ST(i)` is `regs[(top + i) & 7]`.
    regs: [f64; 8],
    /// Physical index of `ST(0)`.
    top: u8,
    /// Control word.
    pub control: u16,
    /// Status word, without the top-of-stack field (added by [`Fpu::status`]).
    status: u16,
    /// Tag word.
    tag: u16,
}

impl Default for Fpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Fpu {
    pub fn new() -> Self {
        let mut f = Self {
            regs: [0.0; 8],
            top: 0,
            control: CONTROL_INIT,
            status: 0,
            tag: 0,
        };
        f.init();
        f
    }

    /// `FINIT`: empty the stack and reset the control and status words.
    pub fn init(&mut self) {
        self.regs = [0.0; 8];
        self.top = 0;
        self.control = CONTROL_INIT;
        self.status = 0;
        self.tag = 0xFFFF; // every register empty
    }

    fn phys(&self, i: u8) -> usize {
        ((self.top + i) & 7) as usize
    }

    fn tag_of(&self, phys: usize) -> u16 {
        (self.tag >> (phys * 2)) & 3
    }

    fn set_tag(&mut self, phys: usize, tag: u16) {
        self.tag = (self.tag & !(3 << (phys * 2))) | (tag << (phys * 2));
    }

    fn tag_for(v: f64) -> u16 {
        if v == 0.0 {
            TAG_ZERO
        } else if v.is_nan() || v.is_infinite() {
            TAG_SPECIAL
        } else {
            TAG_VALID
        }
    }

    /// Whether `ST(i)` holds a value.
    pub fn is_empty(&self, i: u8) -> bool {
        let p = self.phys(i);
        self.tag_of(p) == TAG_EMPTY
    }

    /// Read `ST(i)`. An empty register is a stack fault; the caller has
    /// already flagged it, and the indefinite NaN is what the hardware
    /// delivers.
    pub fn st(&self, i: u8) -> f64 {
        self.regs[self.phys(i)]
    }

    pub fn set_st(&mut self, i: u8, v: f64) {
        let p = self.phys(i);
        self.regs[p] = v;
        self.set_tag(p, Self::tag_for(v));
    }

    /// Push a value, decrementing the stack top.
    pub fn push(&mut self, v: f64) {
        if !self.is_empty(7) {
            // Stack overflow: the hardware flags it and pushes anyway.
            self.status |= SW_IE | SW_SF | SW_C1 | SW_ES;
        }
        self.top = (self.top + 7) & 7;
        let p = self.top as usize;
        self.regs[p] = v;
        self.set_tag(p, Self::tag_for(v));
    }

    /// Pop the stack, returning the discarded `ST(0)`.
    pub fn pop(&mut self) -> f64 {
        let p = self.phys(0);
        let v = self.regs[p];
        if self.tag_of(p) == TAG_EMPTY {
            self.status |= SW_IE | SW_SF | SW_ES;
            self.status &= !SW_C1; // C1 = 0 marks underflow rather than overflow
        }
        self.set_tag(p, TAG_EMPTY);
        self.top = (self.top + 1) & 7;
        v
    }

    /// Mark `ST(i)` empty without moving the stack top (`FFREE`).
    pub fn free(&mut self, i: u8) {
        let p = self.phys(i);
        self.set_tag(p, TAG_EMPTY);
    }

    /// Exchange `ST(0)` and `ST(i)`.
    pub fn exchange(&mut self, i: u8) {
        let a = self.phys(0);
        let b = self.phys(i);
        self.regs.swap(a, b);
        let (ta, tb) = (self.tag_of(a), self.tag_of(b));
        self.set_tag(a, tb);
        self.set_tag(b, ta);
    }

    /// Move the stack top by `delta` without touching the registers
    /// (`FINCSTP` / `FDECSTP`).
    pub fn adjust_top(&mut self, delta: i8) {
        self.top = ((self.top as i8 + delta) & 7) as u8;
    }

    /// Status word as software reads it, with the stack top in bits 13:11.
    pub fn status(&self) -> u16 {
        (self.status & !0x3800) | ((self.top as u16 & 7) << 11)
    }

    pub fn set_status(&mut self, v: u16) {
        self.status = v & !0x3800;
        self.top = ((v >> 11) & 7) as u8;
    }

    /// Tag word as software reads it.
    pub fn tag_word(&self) -> u16 {
        self.tag
    }

    pub fn set_tag_word(&mut self, v: u16) {
        self.tag = v;
    }

    /// Clear the exception flags (`FCLEX`).
    pub fn clear_exceptions(&mut self) {
        self.status &= !(0x00FF | SW_ES);
    }

    fn set_condition(&mut self, c0: bool, c2: bool, c3: bool) {
        self.status &= !(SW_C0 | SW_C2 | SW_C3);
        if c0 {
            self.status |= SW_C0;
        }
        if c2 {
            self.status |= SW_C2;
        }
        if c3 {
            self.status |= SW_C3;
        }
    }

    /// Compare `a` against `b`, reporting the result in C0/C2/C3 the way
    /// `FCOM` does. An unordered comparison sets all three.
    pub fn compare(&mut self, a: f64, b: f64) {
        if a.is_nan() || b.is_nan() {
            self.set_condition(true, true, true);
            self.status |= SW_IE | SW_ES;
        } else if a < b {
            self.set_condition(true, false, false);
        } else if a == b {
            self.set_condition(false, false, true);
        } else {
            self.set_condition(false, false, false);
        }
    }

    /// Result of a comparison as (ZF, PF, CF), for the `FCOMI` family which
    /// reports in the integer flags instead of the status word.
    pub fn compare_flags(a: f64, b: f64) -> (bool, bool, bool) {
        if a.is_nan() || b.is_nan() {
            (true, true, true)
        } else if a < b {
            (false, false, true)
        } else if a == b {
            (true, false, false)
        } else {
            (false, false, false)
        }
    }

    /// `FXAM`: classify `ST(0)` into C3/C2/C0, with C1 taking the sign.
    pub fn examine(&mut self) {
        let empty = self.is_empty(0);
        let v = self.st(0);
        let (c3, c2, c0) = if empty {
            (true, false, true) // empty
        } else if v.is_nan() {
            (false, false, true) // NaN
        } else if v.is_infinite() {
            (false, true, true) // infinity
        } else if v == 0.0 {
            (true, false, false) // zero
        } else if v.is_subnormal() {
            (true, true, false) // denormal
        } else {
            (false, true, false) // normal finite
        };
        self.set_condition(c0, c2, c3);
        if v.is_sign_negative() {
            self.status |= SW_C1;
        } else {
            self.status &= !SW_C1;
        }
    }

    /// Flag a divide by zero.
    pub fn flag_divide_by_zero(&mut self) {
        self.status |= SW_ZE | SW_ES;
    }

    /// Flag an invalid operation.
    pub fn flag_invalid(&mut self) {
        self.status |= SW_IE | SW_ES;
    }

    /// Round `ST(0)` to an integer using the control word's rounding mode.
    pub fn round_to_integer(&self, v: f64) -> f64 {
        match (self.control >> 10) & 3 {
            0 => round_half_to_even(v),
            1 => v.floor(),
            2 => v.ceil(),
            _ => v.trunc(),
        }
    }

}

/// Round to nearest, ties to even — the default x87 rounding mode. `f64::round`
/// rounds halves away from zero, which is a different function.
fn round_half_to_even(v: f64) -> f64 {
    let t = v.trunc();
    let frac = v - t;
    if frac.abs() != 0.5 {
        return v.round();
    }
    // Exactly halfway: pick the even neighbour.
    if (t / 2.0).trunc() * 2.0 == t {
        t
    } else {
        t + v.signum()
    }
}

/// Encode `v` in the 80-bit extended format: a 64-bit significand with an
/// explicit integer bit, then a 16-bit sign-and-exponent field.
pub fn to_f80(v: f64) -> (u64, u16) {
    let sign = if v.is_sign_negative() { 0x8000u16 } else { 0 };
    if v == 0.0 {
        return (0, sign);
    }
    if v.is_nan() {
        // Quiet NaN: integer bit and the quiet bit set.
        return (0xC000_0000_0000_0000, sign | 0x7FFF);
    }
    if v.is_infinite() {
        return (0x8000_0000_0000_0000, sign | 0x7FFF);
    }
    let bits = v.abs().to_bits();
    let mut exp = ((bits >> 52) & 0x7FF) as i32;
    let mut frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0 {
        // Subnormal: shift the leading one into the integer bit position.
        let shift = frac.leading_zeros() as i32 - 11;
        frac = (frac << (shift + 1)) & 0x000F_FFFF_FFFF_FFFF;
        exp = -shift;
    }
    let significand = (1u64 << 63) | (frac << 11);
    let biased = (exp - 1023 + 16383) as u16;
    (significand, sign | (biased & 0x7FFF))
}

/// Decode the 80-bit extended format. Scaling by a power of two is exact, so
/// the single rounding of the significand to `f64` is the correctly rounded
/// result.
pub fn from_f80(significand: u64, sign_exp: u16) -> f64 {
    let neg = sign_exp & 0x8000 != 0;
    let exp = (sign_exp & 0x7FFF) as i32;
    let magnitude = if exp == 0x7FFF {
        if significand << 1 == 0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exp == 0 && significand == 0 {
        0.0
    } else {
        // Unbiased exponent of the significand read as an integer.
        let e = if exp == 0 { -16382 } else { exp - 16383 } - 63;
        scale_pow2(significand as f64, e)
    };
    if neg {
        -magnitude
    } else {
        magnitude
    }
}

/// Multiply by 2^`k`, in steps small enough that the intermediate stays
/// representable.
fn scale_pow2(mut x: f64, mut k: i32) -> f64 {
    while k > 500 {
        x *= 2f64.powi(500);
        k -= 500;
    }
    while k < -500 {
        x *= 2f64.powi(-500);
        k += 500;
    }
    x * 2f64.powi(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extended_format_round_trips() {
        for v in [
            0.0,
            1.0,
            -1.0,
            2.0,
            0.5,
            12.5,
            -1234.5678,
            1e-300,
            1e300,
            f64::MIN_POSITIVE,
            f64::MAX,
        ] {
            let (m, se) = to_f80(v);
            let back = from_f80(m, se);
            assert_eq!(back, v, "round trip of {v}");
        }
        let (m, se) = to_f80(f64::INFINITY);
        assert!(from_f80(m, se).is_infinite());
        let (m, se) = to_f80(f64::NAN);
        assert!(from_f80(m, se).is_nan());
        let (m, se) = to_f80(-0.0);
        assert!(from_f80(m, se).is_sign_negative());
    }

    /// The encoding must match the hardware's, not just round-trip through our
    /// own conversion: 1.0 is the integer bit alone with the bias as exponent.
    #[test]
    fn extended_format_matches_hardware_encoding() {
        assert_eq!(to_f80(1.0), (0x8000_0000_0000_0000, 0x3FFF));
        assert_eq!(to_f80(2.0), (0x8000_0000_0000_0000, 0x4000));
        assert_eq!(to_f80(-1.0), (0x8000_0000_0000_0000, 0xBFFF));
        assert_eq!(to_f80(0.5), (0x8000_0000_0000_0000, 0x3FFE));
        // 12.5 = 1.5625 × 2^3
        assert_eq!(to_f80(12.5), (0xC800_0000_0000_0000, 0x4002));
    }

    #[test]
    fn stack_push_and_pop_track_the_top() {
        let mut f = Fpu::new();
        assert!(f.is_empty(0));
        f.push(1.0);
        f.push(2.0);
        assert_eq!(f.st(0), 2.0);
        assert_eq!(f.st(1), 1.0);
        assert_eq!(f.status() >> 11 & 7, 6, "top wrapped down twice");
        assert_eq!(f.pop(), 2.0);
        assert_eq!(f.st(0), 1.0);
        assert!(f.is_empty(1));
    }

    #[test]
    fn exchange_swaps_registers_and_tags() {
        let mut f = Fpu::new();
        f.push(1.0);
        f.push(2.0);
        f.exchange(1);
        assert_eq!(f.st(0), 1.0);
        assert_eq!(f.st(1), 2.0);
    }

    #[test]
    fn compare_reports_the_ordering() {
        let mut f = Fpu::new();
        f.compare(1.0, 2.0);
        assert_eq!(f.status() & (SW_C0 | SW_C2 | SW_C3), SW_C0, "less");
        f.compare(2.0, 2.0);
        assert_eq!(f.status() & (SW_C0 | SW_C2 | SW_C3), SW_C3, "equal");
        f.compare(3.0, 2.0);
        assert_eq!(f.status() & (SW_C0 | SW_C2 | SW_C3), 0, "greater");
        f.compare(f64::NAN, 2.0);
        assert_eq!(
            f.status() & (SW_C0 | SW_C2 | SW_C3),
            SW_C0 | SW_C2 | SW_C3,
            "unordered"
        );
    }

    #[test]
    fn rounding_mode_follows_the_control_word() {
        let mut f = Fpu::new();
        assert_eq!(f.round_to_integer(2.5), 2.0, "nearest, ties to even");
        assert_eq!(f.round_to_integer(3.5), 4.0);
        assert_eq!(f.round_to_integer(-2.5), -2.0);
        f.control = CONTROL_INIT | (1 << 10); // round down
        assert_eq!(f.round_to_integer(2.9), 2.0);
        f.control = CONTROL_INIT | (2 << 10); // round up
        assert_eq!(f.round_to_integer(2.1), 3.0);
        f.control = CONTROL_INIT | (3 << 10); // truncate
        assert_eq!(f.round_to_integer(-2.9), -2.0);
    }
}
