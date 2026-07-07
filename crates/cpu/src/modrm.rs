//! 16-bit ModR/M decoding (real-mode addressing).
//!
//! 16-bit effective addresses are formed from a base register pair (or a
//! single register, or a direct displacement) plus an optional displacement.
//! The default segment is SS when BP is used as a base, else DS; a segment
//! override prefix replaces the default. The interpreter applies the override
//! after this function returns the default segment.
//!
//! 32/64-bit addressing modes (with SIB) arrive in Phases 2-3.

/// 16-bit base register used in an effective address.
#[derive(Clone, Copy, Debug)]
pub enum Reg {
    Bx,
    Bp,
    Si,
    Di,
    None,
}

/// A decoded 16-bit ModR/M operand.
///
/// `reg` is the reg field (always a register index). When `is_mem` is false the
/// rm field selects a register (`rm_reg`); when true it selects a memory
/// operand with default segment `seg` (index into the segment register file)
/// and an effective offset computed from the base pair + displacement.
#[derive(Clone, Copy, Debug)]
pub struct Modrm16Full {
    pub reg: u8,
    pub is_mem: bool,
    pub rm_reg: u8,
    pub seg: u8,
    pub base_hi: Reg,
    pub base_lo: Reg,
    pub disp: i16,
}

impl Modrm16Full {
    /// Decode a 16-bit ModR/M. `fetch_disp` reads subsequent displacement bytes
    /// (disp8 or disp16 as needed) from the instruction stream.
    pub fn decode(modrm: u8, mut fetch_disp: impl FnMut() -> u8) -> Modrm16Full {
        let mod_field = modrm >> 6;
        let reg = (modrm >> 3) & 7;
        let rm = modrm & 7;

        if mod_field == 3 {
            return Modrm16Full {
                reg,
                is_mem: false,
                rm_reg: rm,
                seg: 0,
                base_hi: Reg::None,
                base_lo: Reg::None,
                disp: 0,
            };
        }

        // Base registers for the 16-bit addressing modes. rm==6 with mod==0 is
        // a direct [disp16] (no base); rm==6 with mod!=0 is [BP+disp].
        let (uses_bp, pair) = match rm {
            0 => (false, (Reg::Bx, Reg::Si)),
            1 => (false, (Reg::Bx, Reg::Di)),
            2 => (true, (Reg::Bp, Reg::Si)),
            3 => (true, (Reg::Bp, Reg::Di)),
            4 => (false, (Reg::Si, Reg::None)),
            5 => (false, (Reg::Di, Reg::None)),
            6 if mod_field == 0 => (false, (Reg::None, Reg::None)),
            6 => (true, (Reg::Bp, Reg::None)),
            7 => (false, (Reg::Bx, Reg::None)),
            _ => unreachable!(),
        };

        let disp: i16 = match mod_field {
            0 if rm == 6 => {
                let lo = fetch_disp();
                let hi = fetch_disp();
                u16::from_le_bytes([lo, hi]) as i16
            }
            0 => 0,
            1 => fetch_disp() as i8 as i16,
            2 => {
                let lo = fetch_disp();
                let hi = fetch_disp();
                u16::from_le_bytes([lo, hi]) as i16
            }
            _ => unreachable!(),
        };

        let is_direct = mod_field == 0 && rm == 6;
        Modrm16Full {
            reg,
            is_mem: true,
            rm_reg: 0,
            seg: if uses_bp && !is_direct { 2 } else { 3 },
            base_hi: pair.0,
            base_lo: pair.1,
            disp,
        }
    }

    /// Effective 16-bit offset, given the current 16-bit register values.
    pub fn offset(&self, bx: u16, bp: u16, si: u16, di: u16) -> u16 {
        let mut o: i32 = self.disp as i32;
        for r in [self.base_hi, self.base_lo] {
            o += match r {
                Reg::Bx => bx as i32,
                Reg::Bp => bp as i32,
                Reg::Si => si as i32,
                Reg::Di => di as i32,
                Reg::None => 0,
            };
        }
        o as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_with(modrm: u8, disps: &[u8]) -> Modrm16Full {
        let mut i = 0;
        Modrm16Full::decode(modrm, || {
            let b = disps[i];
            i += 1;
            b
        })
    }

    #[test]
    fn mod11_is_register() {
        let m = decode_with(0xC0, &[]);
        assert!(!m.is_mem);
        assert_eq!(m.rm_reg, 0);
        assert_eq!(m.reg, 0);
    }

    #[test]
    fn direct_disp16_is_ds() {
        // mod=00 rm=6: [disp16], segment DS (index 3)
        let m = decode_with(0x06, &[0x00, 0xB8]);
        assert!(m.is_mem);
        assert_eq!(m.seg, 3);
        assert_eq!(m.disp as u16, 0xB800);
    }

    #[test]
    fn bp_based_uses_ss() {
        // mod=01 rm=6: [BP+disp8], segment SS (index 2)
        let m = decode_with(0x76, &[0x04]);
        assert!(m.is_mem);
        assert_eq!(m.seg, 2);
        assert_eq!(m.disp, 4);
    }

    #[test]
    fn bx_si_no_disp() {
        // mod=00 rm=0: [BX+SI], segment DS, disp 0
        let m = decode_with(0x00, &[]);
        assert!(m.is_mem);
        assert_eq!(m.seg, 3);
        assert_eq!(m.disp, 0);
        assert_eq!(m.offset(0x1234, 0, 0x10, 0), 0x1244);
    }
}
