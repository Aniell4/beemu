//! 16-bit and 32-bit ModR/M decoding.
//!
//! 16-bit effective addresses are formed from a base register pair (or a
//! single register, or a direct displacement) plus an optional displacement.
//! The default segment is SS when BP is used as a base, else DS; a segment
//! override prefix replaces the default. The interpreter applies the override
//! after this function returns the default segment.
//!
//! 32-bit addressing modes (with SIB byte) are implemented in
//! [`Modrm32Full`]. 64-bit addressing (long mode) arrives in Phase 3.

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
    /// How this operand's address is formed.
    pub addr_kind: AddrKind,
    /// For [`AddrKind::Addr32`], the effective address, computed at decode
    /// time. For [`AddrKind::RipRel`], the displacement from RIP. Unused for
    /// [`AddrKind::Addr16`], which addresses through `base_hi`/`base_lo`/`disp`.
    pub addr: u64,
}

/// How a ModR/M operand's effective address is formed.
///
/// This was a pair of `Option`s, which cost the struct twenty-four bytes to
/// say one of three things — on a value built for most instructions executed.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum AddrKind {
    /// 16-bit addressing: `base_hi + base_lo + disp`, computed at access time.
    /// Also the inert value for a register operand, which has no address.
    Addr16,
    /// `addr` is the effective address.
    Addr32,
    /// `addr` is a displacement from RIP, added at *access* time: RIP-relative
    /// is relative to the end of the whole instruction, including an immediate
    /// fetched after the ModR/M, so resolving it at decode time would be short
    /// by the immediate's size.
    RipRel,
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
                addr_kind: AddrKind::Addr16,
                addr: 0,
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
            addr_kind: AddrKind::Addr16,
            addr: 0,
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

// ---------------------------------------------------------------------------
// 32-bit ModR/M decoding
// ---------------------------------------------------------------------------

/// A decoded 32-bit ModR/M operand.
///
/// `reg` is the reg field (always a register index). When `is_mem` is false the
/// rm field selects a register (`rm_reg`); when true it selects a memory
/// operand with optional SIB byte, base register, index register, scale, and
/// displacement.
///
/// The effective address is: `base + index * (2^scale) + disp`.
/// - `base = None` means the base is a disp32 (the SIB base=101 + mod=00
///   special case), or EBP is absent.
/// - `index = None` means no index (the SIB index=100 / ESP special case).
///
/// Default segment: SS when the base register is EBP (index 5) or ESP (index 4)
/// in certain SIB configurations, else DS. A segment override replaces it.
#[derive(Clone, Copy, Debug)]
pub struct Modrm32Full {
    pub reg: u8,
    pub is_mem: bool,
    pub rm_reg: u8,
    pub seg: u8,
    pub has_sib: bool,
    pub base: Option<u8>,
    pub index: Option<u8>,
    pub scale: u8,
    pub disp: i32,
    /// True when this is RIP-relative addressing (mod=00, rm=101 in 64-bit
    /// mode). The effective address is RIP + disp32. The caller supplies RIP.
    pub rip_relative: bool,
}

impl Modrm32Full {
    /// Decode a 32-bit ModR/M. `sib_byte` is `Some(byte)` if the caller has
    /// already fetched the SIB byte (the interpreter fetches it as part of the
    /// decode). `fetch_disp` reads subsequent displacement bytes.
    pub fn decode(
        modrm: u8,
        sib_byte: Option<u8>,
        rex: u8,
        mut fetch_disp: impl FnMut() -> u8,
    ) -> Modrm32Full {
        // REX.B (bit 0) extends base / rm; REX.X (bit 1) extends the SIB index.
        let rex_b = (rex & 0x01) << 3;
        let rex_x = (rex & 0x02) << 2;
        let mod_field = modrm >> 6;
        let reg = (modrm >> 3) & 7;
        let rm = modrm & 7;

        if mod_field == 3 {
            return Modrm32Full {
                reg,
                is_mem: false,
                rm_reg: rm,
                seg: 0,
                has_sib: false,
                base: None,
                index: None,
                scale: 0,
                disp: 0,
                rip_relative: false,
            };
        }

        // rm=100 with mod!=3: SIB byte follows.
        let has_sib = rm == 4;

        if has_sib {
            let sib = sib_byte.unwrap_or(0);
            let scale = (sib >> 6) & 3;
            let index = (sib >> 3) & 7;
            let base = sib & 7;

            // SIB index=100 (ESP) means no index — but only without REX.X;
            // with REX.X set, index 0b1100 = r12 is a valid index register.
            let index_reg = if index == 4 && rex_x == 0 { None } else { Some(index | rex_x) };

            // SIB base=101 with mod=00: base is a disp32 (no register base).
            // With mod=01 or mod=10: base is EBP (5) + displacement.
            let (base_reg, disp, seg) = if base == 5 && mod_field == 0 {
                // disp32 follows; no base register.
                let d = fetch_disp32(&mut fetch_disp);
                // No EBP base, so default segment is DS.
                (None, d, 3u8)
            } else {
                let base_reg = Some(base | rex_b);
                // Default segment: SS if base is EBP (5) or ESP (4).
                let seg = if base == 5 || base == 4 { 2u8 } else { 3u8 };
                let d = match mod_field {
                    0 => 0,
                    1 => fetch_disp8(&mut fetch_disp),
                    2 => fetch_disp32(&mut fetch_disp),
                    _ => unreachable!(),
                };
                (base_reg, d, seg)
            };

            return Modrm32Full {
                reg,
                is_mem: true,
                rm_reg: 0,
                seg,
                has_sib: true,
                base: base_reg,
                index: index_reg,
                scale,
                disp,
                rip_relative: false,
            };
        }

        // No SIB byte.
        // rm=101 with mod=00: [disp32], no base register.
        if rm == 5 && mod_field == 0 {
            let d = fetch_disp32(&mut fetch_disp);
            return Modrm32Full {
                reg,
                is_mem: true,
                rm_reg: 0,
                seg: 3, // DS (no EBP base)
                has_sib: false,
                base: None,
                index: None,
                scale: 0,
                disp: d,
                rip_relative: true, // In 64-bit mode this is [RIP+disp32]
            };
        }

        // Standard base register. Default segment: SS if base is EBP (5).
        let seg = if rm == 5 { 2u8 } else { 3u8 };
        let disp = match mod_field {
            0 => 0,
            1 => fetch_disp8(&mut fetch_disp),
            2 => fetch_disp32(&mut fetch_disp),
            _ => unreachable!(),
        };

        Modrm32Full {
            reg,
            is_mem: true,
            rm_reg: 0,
            seg,
            has_sib: false,
            base: Some(rm | rex_b),
            index: None,
            scale: 0,
            disp,
            rip_relative: false,
        }
    }

    /// Compute the effective address from the current 64-bit register file.
    /// `base`/`index` are already REX-extended (0-15). The result wraps to 64
    /// bits; callers mask to 32 bits outside long mode.
    pub fn effective_addr(&self, regs: &[u64; 16]) -> u64 {
        let mut addr: i128 = self.disp as i128;
        if let Some(b) = self.base {
            addr += regs[b as usize] as i128;
        }
        if let Some(i) = self.index {
            addr += (regs[i as usize] as i128) << self.scale;
        }
        addr as u64
    }
}

fn fetch_disp8(fetch: &mut impl FnMut() -> u8) -> i32 {
    fetch() as i8 as i32
}

fn fetch_disp32(fetch: &mut impl FnMut() -> u8) -> i32 {
    let b0 = fetch();
    let b1 = fetch();
    let b2 = fetch();
    let b3 = fetch();
    u32::from_le_bytes([b0, b1, b2, b3]) as i32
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

    // ---- 32-bit ModR/M tests ----

    fn decode32_with(modrm: u8, sib: Option<u8>, disps: &[u8]) -> Modrm32Full {
        let mut i = 0;
        let sib_byte = sib;
        Modrm32Full::decode(modrm, sib_byte, 0, || {
            let b = disps[i];
            i += 1;
            b
        })
    }

    #[test]
    fn mod32_11_is_register() {
        let m = decode32_with(0xC0, None, &[]);
        assert!(!m.is_mem);
        assert_eq!(m.rm_reg, 0);
        assert_eq!(m.reg, 0);
    }

    #[test]
    fn mod32_00_direct_disp32() {
        // mod=00 rm=101: [disp32], segment DS
        let m = decode32_with(0x05, None, &[0x00, 0x80, 0x0B, 0x00]);
        assert!(m.is_mem);
        assert_eq!(m.seg, 3); // DS
        assert_eq!(m.disp, 0x000B8000);
        assert!(!m.has_sib);
    }

    #[test]
    fn mod32_00_rm_eax() {
        // mod=00 rm=000: [EAX], segment DS
        let m = decode32_with(0x00, None, &[]);
        assert!(m.is_mem);
        assert_eq!(m.seg, 3);
        assert_eq!(m.base, Some(0)); // EAX
        assert_eq!(m.index, None);
        assert_eq!(m.scale, 0);
        assert_eq!(m.disp, 0);
    }

    #[test]
    fn mod32_01_rm_ebp_disp8() {
        // mod=01 rm=101: [EBP+disp8], segment SS
        let m = decode32_with(0x45, None, &[0x08]);
        assert!(m.is_mem);
        assert_eq!(m.seg, 2); // SS (EBP-based)
        assert_eq!(m.base, Some(5)); // EBP
        assert_eq!(m.disp, 8);
    }

    #[test]
    fn mod32_sib_base_eax_index_ecx_scale2() {
        // mod=00 rm=100 (SIB follows), SIB: scale=10b(4x), index=001(ECX), base=000(EAX)
        // modrm = 0b00_000_100 = 0x04
        // SIB   = 0b10_001_000 = 0x88
        // -> [EAX + ECX*4], segment DS
        let m = decode32_with(0x04, Some(0x88), &[]);
        assert!(m.is_mem);
        assert!(m.has_sib);
        assert_eq!(m.base, Some(0)); // EAX
        assert_eq!(m.index, Some(1)); // ECX
        assert_eq!(m.scale, 2);
        assert_eq!(m.seg, 3); // DS
    }

    #[test]
    fn mod32_sib_no_index() {
        // modrm=0x04 (rm=100, SIB follows), SIB: index=100(ESP=no index), base=000(EAX)
        // SIB = 0b00_100_000 = 0x20
        let m = decode32_with(0x04, Some(0x20), &[]);
        assert!(m.is_mem);
        assert_eq!(m.index, None); // ESP as index = no index
        assert_eq!(m.base, Some(0));
    }

    #[test]
    fn mod32_sib_base_ebp_disp32() {
        // modrm=0x04 (rm=100, SIB follows), SIB base=101(special with mod=00)
        // SIB = 0b00_000_101 = 0x05, index=000(EAX)
        let m = decode32_with(0x04, Some(0x05), &[0x00, 0x10, 0x00, 0x00]);
        assert!(m.is_mem);
        assert_eq!(m.base, None); // base replaced by disp32
        assert_eq!(m.index, Some(0)); // EAX as index
        assert_eq!(m.disp, 0x1000);
        assert_eq!(m.seg, 3); // DS (no EBP base)
    }

    #[test]
    fn mod32_10_rm_edx_disp32() {
        // mod=10 rm=010: [EDX+disp32], segment DS
        // modrm = 0b10_000_010 = 0x82
        let m = decode32_with(0x82, None, &[0x00, 0x00, 0x01, 0x00]);
        assert!(m.is_mem);
        assert_eq!(m.base, Some(2)); // EDX
        assert_eq!(m.disp, 0x00010000);
    }

    #[test]
    fn mod32_sib_scale_8() {
        // modrm=0x04 (rm=100, SIB), SIB: scale=11b(8), index=010(EDX), base=000(EAX)
        // SIB = 0b11_010_000 = 0xD0
        let m = decode32_with(0x04, Some(0xD0), &[]);
        assert!(m.is_mem);
        assert_eq!(m.scale, 3); // 2^3 = 8
        assert_eq!(m.index, Some(2)); // EDX
        assert_eq!(m.base, Some(0)); // EAX
    }
}

