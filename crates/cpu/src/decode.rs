//! Instruction length decoding: how many bytes an instruction occupies and
//! how they are laid out, without executing it.
//!
//! The interpreter decodes and executes in one pass, so the shape of an
//! instruction is rediscovered every time it runs. A cache of decoded
//! instructions needs that shape as a value it can store, which starts with
//! being able to say where one instruction ends and the next begins.
//!
//! Getting that wrong desynchronises the instruction stream, so this module is
//! checked against the interpreter itself: with `BEEMU_DECODE_CHECK=1` every
//! executed instruction has its length predicted here and compared with the
//! distance RIP actually moved. A whole distribution boot is several billion
//! such comparisons.

use crate::regs::Regs;

/// Prefixes and layout of one instruction.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Layout {
    /// Total length in bytes, including prefixes.
    pub len: u8,
    /// Primary opcode; for the two-byte space, `0x0F00 | second byte`.
    pub opcode: u16,
    /// REX prefix byte, or 0.
    pub rex: u8,
    /// Segment-override prefix as a segment index, if present.
    pub seg_override: Option<u8>,
    /// 0x66 operand-size prefix.
    pub opsize_prefix: bool,
    /// 0x67 address-size prefix.
    pub addrsize_prefix: bool,
    /// 0xF2 / 0xF3.
    pub rep: Option<u8>,
    /// Offset of the ModR/M byte from the start of the instruction, if any.
    pub modrm_at: Option<u8>,
    /// Offset and width in bytes of the immediate, if any.
    pub imm_at: Option<(u8, u8)>,
}

/// What follows the opcode byte.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// No ModR/M and no immediate.
    None,
    /// ModR/M, no immediate.
    Modrm,
    /// ModR/M followed by an immediate of the given width.
    ModrmImm(ImmWidth),
    /// Immediate only.
    Imm(ImmWidth),
    /// Not a valid opcode on its own (prefix, or handled before we get here).
    Invalid,
}

/// How wide an immediate is, given the operand size in effect.
#[derive(Clone, Copy, PartialEq)]
enum ImmWidth {
    /// Always one byte.
    Byte,
    /// Always two bytes.
    Word,
    /// Two bytes with a 0x66 prefix, otherwise four. Never eight.
    OpSize,
    /// Two with 0x66, four normally, eight with REX.W (only `MOV r64, imm64`).
    OpSizeMax64,
    /// The address-sized displacement of a moffs form: eight in long mode.
    MoffsAddr,
    /// Two bytes then one — `ENTER imm16, imm8`.
    WordThenByte,
}

/// Where the instruction stream comes from. The caller supplies bytes because
/// the decoder is used both against guest memory and against a plain buffer in
/// tests.
pub trait ByteSource {
    fn byte(&mut self, offset: u8) -> u8;
}

impl<F: FnMut(u8) -> u8> ByteSource for F {
    fn byte(&mut self, offset: u8) -> u8 {
        self(offset)
    }
}

/// Longest instruction the architecture permits.
pub const MAX_LEN: u8 = 15;

/// Work out the layout of the instruction starting at offset 0 of `src`.
///
/// `regs` supplies the current mode, which decides whether 0x40-0x4F are REX
/// prefixes and how wide the default operand and address sizes are.
pub fn layout(regs: &Regs, src: &mut impl ByteSource) -> Layout {
    let long = regs.long_mode_active();
    // Outside long mode the default operand size comes from the code segment's
    // D bit; the interpreter models that as "32-bit in protected mode".
    let default_32 = long || regs.protected_mode();

    let mut l = Layout::default();
    let mut at: u8 = 0;

    // ---- prefixes ----
    loop {
        let b = src.byte(at);
        match b {
            0x26 => l.seg_override = Some(0),
            0x2E => l.seg_override = Some(1),
            0x36 => l.seg_override = Some(2),
            0x3E => l.seg_override = Some(3),
            0x64 => l.seg_override = Some(4),
            0x65 => l.seg_override = Some(5),
            0xF0 => {}
            0xF2 | 0xF3 => l.rep = Some(b),
            0x66 => l.opsize_prefix = true,
            0x67 => l.addrsize_prefix = true,
            0x40..=0x4F if long => l.rex = b,
            _ => break,
        }
        at += 1;
        if at >= MAX_LEN {
            l.len = MAX_LEN;
            return l;
        }
    }

    // ---- opcode ----
    let op1 = src.byte(at);
    at += 1;
    let (opcode, form) = if op1 == 0x0F {
        let op2 = src.byte(at);
        at += 1;
        (0x0F00 | op2 as u16, two_byte_form(op2))
    } else {
        (op1 as u16, one_byte_form(op1))
    };
    l.opcode = opcode;

    // ---- ModR/M, SIB and displacement ----
    let mut form = form;
    if matches!(form, Form::Modrm | Form::ModrmImm(_)) {
        l.modrm_at = Some(at);
        let modrm = src.byte(at);
        at += 1;
        // Group opcodes whose immediate depends on the ModR/M reg field.
        if let Some(f) = group_form(opcode, modrm) {
            form = f;
        }
        at += modrm_extra_bytes(modrm, l.addrsize_prefix, default_32, &mut |o| {
            src.byte(at + o)
        });
    }

    // ---- immediate ----
    if let Form::ModrmImm(w) | Form::Imm(w) = form {
        let width = imm_bytes(w, l.opsize_prefix, l.rex, long, default_32, l.addrsize_prefix);
        l.imm_at = Some((at, width));
        at += width;
    }

    l.len = at.min(MAX_LEN);
    l
}

/// Whether an instruction can touch memory, and so might fault part-way
/// through and need its registers rolled back.
///
/// `next` is the byte after the opcode — the ModR/M byte for the forms that
/// have one. Answering yes costs a register snapshot; answering yes wrongly
/// only costs speed, so anything unrecognised says yes.
///
/// The point of asking at all is that a snapshot reachable from every memory
/// accessor pins all sixteen guest registers in memory for the whole
/// instruction. Deciding once, here, lets the instructions that cannot fault
/// keep their operands in host registers.
pub fn touches_memory(opcode: u16, next: u8) -> bool {
    let (table, op) = if opcode >= 0x0F00 {
        (&TWO_BYTE_MEM, (opcode & 0xFF) as u8)
    } else {
        (&ONE_BYTE_MEM, opcode as u8)
    };
    match table[op as usize] {
        MEM_NEVER => false,
        MEM_ALWAYS => true,
        // MEM_MODRM: only when the operand is not a register.
        _ => next >> 6 != 3,
    }
}

/// Cannot reach memory: no ModR/M operand and no implicit one.
const MEM_NEVER: u8 = 0;
/// Always reaches memory, whatever the ModR/M byte says.
const MEM_ALWAYS: u8 = 1;
/// Reaches memory exactly when the ModR/M operand is a memory operand.
const MEM_MODRM: u8 = 2;

/// Opcodes with an implicit memory operand: the stack, the string registers,
/// the moffs forms, and anything that pushes a frame.
const fn implicit_memory(opcode: u16) -> bool {
    matches!(
        opcode,
        // PUSH/POP r, PUSHA/POPA
        0x50..=0x61
        // PUSH imm, PUSH imm8, INS/OUTS
        | 0x68 | 0x6A | 0x6C..=0x6F
        // CALL far, PUSHF/POPF
        | 0x9A | 0x9C | 0x9D
        // MOV al/eAX, moffs and back
        | 0xA0..=0xA3
        // MOVS, CMPS, STOS, LODS, SCAS
        | 0xA4..=0xA7 | 0xAA..=0xAF
        // RET imm16, RET, ENTER, LEAVE, RET far, INT3, INT imm8, INTO, IRET
        | 0xC2 | 0xC3 | 0xC8..=0xCF
        // XLAT
        | 0xD7
        // CALL rel (LOOP/JCXZ next to it do not touch memory)
        | 0xE8
        // JMP far
        | 0xEA
        // SYSCALL/SYSRET and the descriptor-table groups
        | 0x0F05 | 0x0F07 | 0x0F01 | 0x0F00
        // PUSH/POP FS and GS
        | 0x0FA0 | 0x0FA1 | 0x0FA8 | 0x0FA9
    )
}

/// Fold an opcode's [`Form`] and its implicit operands into one of the three
/// `MEM_*` answers. Anything the decoder does not recognise says `MEM_ALWAYS`:
/// a snapshot that was not needed only costs speed, a missing one costs
/// correctness.
const fn mem_class(opcode: u16) -> u8 {
    if implicit_memory(opcode) {
        return MEM_ALWAYS;
    }
    let form = if opcode >= 0x0F00 {
        two_byte_form((opcode & 0xFF) as u8)
    } else {
        one_byte_form(opcode as u8)
    };
    match form {
        Form::Modrm | Form::ModrmImm(_) => MEM_MODRM,
        Form::None | Form::Imm(_) => MEM_NEVER,
        Form::Invalid => MEM_ALWAYS,
    }
}

/// `mem_class` for every one-byte opcode, built at compile time so the hot
/// path is a load and a compare rather than a walk through the form tables.
static ONE_BYTE_MEM: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = mem_class(i as u16);
        i += 1;
    }
    t
};

/// The same for the 0x0F escape opcodes.
static TWO_BYTE_MEM: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = mem_class(0x0F00 | i as u16);
        i += 1;
    }
    t
};

/// Bytes the ModR/M byte pulls in after itself: a SIB byte and a displacement.
fn modrm_extra_bytes(
    modrm: u8,
    addrsize_prefix: bool,
    default_32: bool,
    sib: &mut impl FnMut(u8) -> u8,
) -> u8 {
    let md = modrm >> 6;
    let rm = modrm & 7;
    if md == 3 {
        return 0; // register operand: nothing follows
    }
    // 16-bit addressing has no SIB byte and a different displacement table.
    let addr_16 = if default_32 { addrsize_prefix } else { !addrsize_prefix };
    if addr_16 {
        return match (md, rm) {
            (0, 6) => 2, // [disp16]
            (0, _) => 0,
            (1, _) => 1,
            _ => 2,
        };
    }
    let mut extra = 0u8;
    let mut base_is_disp32 = false;
    if rm == 4 {
        let sib_byte = sib(0);
        extra += 1;
        // SIB base 101 with mod 00 means a disp32 and no base register.
        base_is_disp32 = (sib_byte & 7) == 5 && md == 0;
    }
    extra += match md {
        0 if rm == 5 => 4, // RIP-relative in long mode, [disp32] otherwise
        0 if base_is_disp32 => 4,
        0 => 0,
        1 => 1,
        _ => 4,
    };
    extra
}

/// Width in bytes of an immediate.
fn imm_bytes(
    w: ImmWidth,
    opsize_prefix: bool,
    rex: u8,
    long: bool,
    default_32: bool,
    addrsize_prefix: bool,
) -> u8 {
    // Operand size in effect: 16 with 0x66, otherwise the mode's default.
    let op16 = if default_32 { opsize_prefix } else { !opsize_prefix };
    match w {
        ImmWidth::Byte => 1,
        ImmWidth::Word => 2,
        ImmWidth::WordThenByte => 3,
        ImmWidth::OpSize => {
            if op16 {
                2
            } else {
                4
            }
        }
        ImmWidth::OpSizeMax64 => {
            if rex & 0x08 != 0 {
                8
            } else if op16 {
                2
            } else {
                4
            }
        }
        ImmWidth::MoffsAddr => {
            if long {
                8
            } else {
                // Address size, not operand size.
                let addr16 = if default_32 { addrsize_prefix } else { !addrsize_prefix };
                if addr16 {
                    2
                } else {
                    4
                }
            }
        }
    }
}

/// Immediate width for opcodes where the ModR/M reg field selects the
/// operation, and only some of those operations take one.
fn group_form(opcode: u16, modrm: u8) -> Option<Form> {
    let reg = (modrm >> 3) & 7;
    match opcode {
        // F6 /0 and /1 are TEST with an immediate; the rest (NOT, NEG, MUL,
        // IMUL, DIV, IDIV) have none.
        0xF6 => Some(if reg < 2 {
            Form::ModrmImm(ImmWidth::Byte)
        } else {
            Form::Modrm
        }),
        0xF7 => Some(if reg < 2 {
            Form::ModrmImm(ImmWidth::OpSize)
        } else {
            Form::Modrm
        }),
        // 0F 01: the reg field selects SGDT/SIDT/LGDT/LIDT/SMSW/LMSW/INVLPG
        // and, with mod 11, a scattering of no-operand instructions.
        0x0F01 => Some(Form::Modrm),
        _ => None,
    }
}

/// What follows a one-byte opcode.
const fn one_byte_form(op: u8) -> Form {
    match op {
        // ALU groups: r/m,r | r,r/m | al,imm8 | eAX,imm.
        0x00..=0x3F => match op & 7 {
            0..=3 => Form::Modrm,
            4 => Form::Imm(ImmWidth::Byte),
            5 => Form::Imm(ImmWidth::OpSize),
            // 0x06/0x07/0x0E/... are PUSH/POP sreg in 32-bit mode and
            // invalid in long mode; either way they carry nothing.
            _ => Form::None,
        },
        // INC/DEC r (32-bit mode) — REX prefixes are consumed above in long mode.
        0x40..=0x4F => Form::None,
        // PUSH/POP r.
        0x50..=0x5F => Form::None,
        0x60 | 0x61 => Form::None,       // PUSHA/POPA
        0x62 => Form::Modrm,             // BOUND
        0x63 => Form::Modrm,             // ARPL / MOVSXD
        0x68 => Form::Imm(ImmWidth::OpSize), // PUSH imm
        0x69 => Form::ModrmImm(ImmWidth::OpSize), // IMUL r, r/m, imm
        0x6A => Form::Imm(ImmWidth::Byte),   // PUSH imm8
        0x6B => Form::ModrmImm(ImmWidth::Byte), // IMUL r, r/m, imm8
        0x6C..=0x6F => Form::None,       // INS/OUTS
        0x70..=0x7F => Form::Imm(ImmWidth::Byte), // Jcc rel8
        0x80 => Form::ModrmImm(ImmWidth::Byte),
        0x81 => Form::ModrmImm(ImmWidth::OpSize),
        0x82 => Form::ModrmImm(ImmWidth::Byte), // undocumented alias of 0x80
        0x83 => Form::ModrmImm(ImmWidth::Byte), // sign-extended imm8
        0x84..=0x8F => Form::Modrm,      // TEST, XCHG, MOV, LEA, MOV sreg, POP r/m
        0x90..=0x97 => Form::None,       // NOP / XCHG eAX, r
        0x98 | 0x99 => Form::None,       // CBW/CWDE, CWD/CDQ
        0x9A => Form::Imm(ImmWidth::Word), // CALL far ptr16:16/32 — see note below
        0x9B..=0x9F => Form::None,       // WAIT, PUSHF, POPF, SAHF, LAHF
        0xA0..=0xA3 => Form::Imm(ImmWidth::MoffsAddr), // MOV al/eAX, moffs
        0xA4..=0xA7 => Form::None,       // MOVS, CMPS
        0xA8 => Form::Imm(ImmWidth::Byte),   // TEST al, imm8
        0xA9 => Form::Imm(ImmWidth::OpSize), // TEST eAX, imm
        0xAA..=0xAF => Form::None,       // STOS, LODS, SCAS
        0xB0..=0xB7 => Form::Imm(ImmWidth::Byte), // MOV r8, imm8
        0xB8..=0xBF => Form::Imm(ImmWidth::OpSizeMax64), // MOV r, imm
        0xC0 | 0xC1 => Form::ModrmImm(ImmWidth::Byte),   // shift r/m, imm8
        0xC2 => Form::Imm(ImmWidth::Word), // RET imm16
        0xC3 => Form::None,
        0xC4 | 0xC5 => Form::Modrm,      // LES/LDS (VEX in long mode; not supported)
        0xC6 => Form::ModrmImm(ImmWidth::Byte),
        0xC7 => Form::ModrmImm(ImmWidth::OpSize),
        0xC8 => Form::Imm(ImmWidth::WordThenByte), // ENTER imm16, imm8
        0xC9 => Form::None,              // LEAVE
        0xCA => Form::Imm(ImmWidth::Word), // RET far imm16
        0xCB | 0xCC => Form::None,
        0xCD => Form::Imm(ImmWidth::Byte), // INT imm8
        0xCE | 0xCF => Form::None,       // INTO, IRET
        0xD0..=0xD3 => Form::Modrm,      // shift r/m, 1 | CL
        0xD4 | 0xD5 => Form::Imm(ImmWidth::Byte), // AAM/AAD imm8
        0xD6 | 0xD7 => Form::None,       // SALC, XLAT
        0xD8..=0xDF => Form::Modrm,      // x87
        0xE0..=0xE3 => Form::Imm(ImmWidth::Byte), // LOOP/JCXZ rel8
        0xE4 | 0xE5 => Form::Imm(ImmWidth::Byte), // IN al/eAX, imm8
        0xE6 | 0xE7 => Form::Imm(ImmWidth::Byte), // OUT imm8, al/eAX
        0xE8 | 0xE9 => Form::Imm(ImmWidth::OpSize), // CALL/JMP rel
        0xEA => Form::Imm(ImmWidth::Word), // JMP far ptr — see note below
        0xEB => Form::Imm(ImmWidth::Byte), // JMP rel8
        0xEC..=0xEF => Form::None,       // IN/OUT dx
        0xF1 => Form::None,              // INT1
        0xF4 | 0xF5 => Form::None,       // HLT, CMC
        0xF6 | 0xF7 => Form::Modrm,      // refined by group_form
        0xF8..=0xFD => Form::None,       // CLC..STD
        0xFE | 0xFF => Form::Modrm,
        _ => Form::Invalid,
    }
}

/// What follows a two-byte (0x0F) opcode.
const fn two_byte_form(op: u8) -> Form {
    match op {
        0x00..=0x03 => Form::Modrm,      // group6, group7, LAR, LSL
        0x05..=0x0B => Form::None,       // SYSCALL, CLTS, SYSRET, UD2
        0x0D => Form::Modrm,             // PREFETCHW
        0x0E | 0x0F => Form::None,
        0x10..=0x17 => Form::Modrm,      // SSE moves
        0x18..=0x1F => Form::Modrm,      // prefetch hints, multi-byte NOP
        0x20..=0x23 => Form::Modrm,      // MOV to/from CR/DR
        0x28..=0x2F => Form::Modrm,      // SSE moves and conversions
        0x30..=0x37 => Form::None,       // WRMSR, RDTSC, RDMSR, RDPMC, SYSENTER/EXIT
        0x40..=0x4F => Form::Modrm,      // CMOVcc
        0x50..=0x6F => Form::Modrm,      // SSE
        0x70 => Form::ModrmImm(ImmWidth::Byte), // PSHUF* imm8
        0x71..=0x73 => Form::ModrmImm(ImmWidth::Byte), // shift groups, imm8
        0x74..=0x7F => Form::Modrm,      // SSE
        0x80..=0x8F => Form::Imm(ImmWidth::OpSize), // Jcc rel
        0x90..=0x9F => Form::Modrm,      // SETcc
        0xA0 | 0xA1 => Form::None,       // PUSH/POP FS
        0xA2 => Form::None,              // CPUID
        0xA3 => Form::Modrm,             // BT
        0xA4 => Form::ModrmImm(ImmWidth::Byte), // SHLD imm8
        0xA5 => Form::Modrm,             // SHLD cl
        0xA8 | 0xA9 => Form::None,       // PUSH/POP GS
        0xAA => Form::None,              // RSM
        0xAB => Form::Modrm,             // BTS
        0xAC => Form::ModrmImm(ImmWidth::Byte), // SHRD imm8
        0xAD => Form::Modrm,             // SHRD cl
        0xAE => Form::Modrm,             // fences, FXSAVE, LDMXCSR, CLFLUSH
        0xAF => Form::Modrm,             // IMUL
        0xB0..=0xB3 => Form::Modrm,      // CMPXCHG, LSS, BTR
        0xB4..=0xB7 => Form::Modrm,      // LFS, LGS, MOVZX
        0xB8 | 0xB9 => Form::Modrm,      // POPCNT / group10
        0xBA => Form::ModrmImm(ImmWidth::Byte), // BT/BTS/BTR/BTC imm8
        0xBB..=0xBF => Form::Modrm,      // BTC, BSF, BSR, MOVSX
        0xC0 | 0xC1 => Form::Modrm,      // XADD
        0xC2 => Form::ModrmImm(ImmWidth::Byte), // CMPPS imm8
        0xC3 => Form::Modrm,             // MOVNTI
        0xC4 => Form::ModrmImm(ImmWidth::Byte), // PINSRW imm8
        0xC5 => Form::ModrmImm(ImmWidth::Byte), // PEXTRW imm8
        0xC6 => Form::ModrmImm(ImmWidth::Byte), // SHUFPS imm8
        0xC7 => Form::Modrm,             // group9: CMPXCHG8B/16B, RDRAND
        0xC8..=0xCF => Form::None,       // BSWAP
        0xD0..=0xFF => Form::Modrm,      // SSE
        _ => Form::Invalid,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regs::{self, Regs};

    fn long_regs() -> Regs {
        let mut r = Regs {
            cr0: regs::CR0_PE | regs::CR0_PG,
            cr4: regs::CR4_PAE,
            efer: regs::EFER_LME,
            ..Default::default()
        };
        r.update_lma();
        assert!(r.long_mode_active());
        r
    }

    fn len_of(regs: &Regs, bytes: &[u8]) -> u8 {
        let b = bytes.to_vec();
        layout(regs, &mut |o: u8| b.get(o as usize).copied().unwrap_or(0)).len
    }

    #[test]
    fn lengths_of_common_long_mode_instructions() {
        let r = long_regs();
        // Each case is the encoding and the length it must report.
        let cases: &[(&[u8], u8)] = &[
            (&[0x90], 1),                                     // nop
            (&[0xC3], 1),                                     // ret
            (&[0x48, 0x89, 0xE5], 3),                         // mov rbp, rsp
            (&[0x48, 0x8B, 0x06], 3),                         // mov rax, [rsi]
            (&[0x48, 0x8B, 0x46, 0x08], 4),                   // mov rax, [rsi+8]
            (&[0x48, 0x8B, 0x86, 0x00, 0x01, 0x00, 0x00], 7), // mov rax, [rsi+0x100]
            (&[0x8B, 0x04, 0x24], 3),                         // mov eax, [rsp] (SIB)
            (&[0x8B, 0x44, 0x24, 0x08], 4),                   // mov eax, [rsp+8]
            (&[0x8B, 0x04, 0x25, 0, 0, 0, 0], 7),             // mov eax, [disp32] (SIB, no base)
            (&[0x48, 0x8D, 0x15, 0x2B, 0x30, 0x03, 0x00], 7), // lea rdx, [rip+0x3302b]
            (&[0xB8, 0x01, 0, 0, 0], 5),                      // mov eax, 1
            (&[0x48, 0xB8, 1, 2, 3, 4, 5, 6, 7, 8], 10),      // mov rax, imm64
            (&[0x66, 0xB8, 0x01, 0x00], 4),                   // mov ax, 1
            (&[0x83, 0xC0, 0x01], 3),                         // add eax, 1
            (&[0x81, 0xC0, 1, 0, 0, 0], 6),                   // add eax, imm32
            (&[0xF7, 0xD0], 2),                               // not eax   (group, no imm)
            (&[0xF7, 0xC0, 1, 0, 0, 0], 6),                   // test eax, imm32
            (&[0xF6, 0xC3, 0x01], 3),                         // test bl, 1
            (&[0xEB, 0x10], 2),                               // jmp rel8
            (&[0xE9, 0, 0, 0, 0], 5),                         // jmp rel32
            (&[0x0F, 0x84, 0, 0, 0, 0], 6),                   // je rel32
            (&[0x0F, 0x05], 2),                               // syscall
            (&[0x0F, 0xB6, 0xC0], 3),                         // movzx eax, al
            (&[0x0F, 0xBA, 0xE0, 0x01], 4),                   // bt eax, 1
            (&[0x0F, 0xA4, 0xC2, 0x04], 4),                   // shld edx, eax, 4
            (&[0xC6, 0x00, 0x41], 3),                         // mov byte [rax], 'A'
            (&[0xC7, 0x00, 1, 0, 0, 0], 6),                   // mov dword [rax], 1
            (&[0xC8, 0x10, 0x00, 0x00], 4),                   // enter 16, 0
            (&[0xCD, 0x80], 2),                               // int 0x80
            (&[0xF3, 0xA4], 2),                               // rep movsb
            (&[0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0], 9), // mov rax, fs:[disp32]
            (&[0xDD, 0x06], 2),                               // fld qword [rsi]
            (&[0x0F, 0xAE, 0x07], 3),                         // fxsave [rdi]
            (&[0x48, 0xA1, 1, 2, 3, 4, 5, 6, 7, 8], 10),      // mov rax, moffs64
        ];
        for (bytes, want) in cases {
            assert_eq!(len_of(&r, bytes), *want, "encoding {bytes:02x?}");
        }
    }

    /// In long mode 0x40-0x4F are REX prefixes; in 32-bit mode the same bytes
    /// are INC/DEC and end the instruction.
    #[test]
    fn rex_is_a_prefix_only_in_long_mode() {
        let long = long_regs();
        assert_eq!(len_of(&long, &[0x48, 0x89, 0xE5]), 3, "REX + mov");
        let prot = Regs { cr0: regs::CR0_PE, ..Default::default() };
        assert!(!prot.long_mode_active());
        assert_eq!(len_of(&prot, &[0x48]), 1, "dec eax");
    }

    /// The 0x66 prefix narrows an immediate; REX.W widens only `mov r64, imm64`.
    #[test]
    fn immediate_width_follows_the_operand_size() {
        let r = long_regs();
        assert_eq!(len_of(&r, &[0x05, 1, 0, 0, 0]), 5, "add eax, imm32");
        assert_eq!(len_of(&r, &[0x66, 0x05, 1, 0]), 4, "add ax, imm16");
        assert_eq!(len_of(&r, &[0x48, 0x05, 1, 0, 0, 0]), 6, "add rax, imm32 sign-extended");
    }

    /// A ModR/M byte pulls in a SIB byte and a displacement of its own.
    #[test]
    fn modrm_addressing_forms_pull_in_their_bytes() {
        let r = long_regs();
        // mod=00 rm=101 is RIP-relative with a disp32.
        assert_eq!(len_of(&r, &[0x8B, 0x05, 0, 0, 0, 0]), 6);
        // mod=01 with SIB and disp8.
        assert_eq!(len_of(&r, &[0x8B, 0x44, 0x24, 0x08]), 4);
        // mod=10 with SIB and disp32.
        assert_eq!(len_of(&r, &[0x8B, 0x84, 0x24, 0, 0, 0, 0]), 7);
        // mod=11 is a register operand: nothing follows.
        assert_eq!(len_of(&r, &[0x8B, 0xC1]), 2);
    }
}
