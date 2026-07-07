//! x86 register file and RFLAGS helpers.
//!
//! General-purpose registers are stored as full 64-bit values; 8/16/32-bit
//! accesses are views over them (with the documented high-bit preservation
//! rules). Segment registers are 16-bit. Phase 0 uses the 8- and 16-bit views
//! in real mode; 32/64-bit views arrive in Phases 2-3.

/// RFLAGS bit positions.
pub const CF: u64 = 1 << 0;
pub const PF: u64 = 1 << 2;
pub const AF: u64 = 1 << 4;
pub const ZF: u64 = 1 << 6;
pub const SF: u64 = 1 << 7;
pub const TF: u64 = 1 << 8;
pub const IF: u64 = 1 << 9;
pub const DF: u64 = 1 << 10;
pub const OF: u64 = 1 << 11;
/// I/O privilege level (bits 13:12).
pub const IOPL: u64 = 3 << 12;
/// Nested task flag.
pub const NT: u64 = 1 << 14;
/// Resume flag.
pub const RF: u64 = 1 << 16;
/// Virtual-8086 mode.
pub const VM: u64 = 1 << 17;
/// Alignment check.
pub const AC: u64 = 1 << 18;

/// CR0 bit positions.
pub const CR0_PE: u32 = 1 << 0;  // Protection Enable
pub const CR0_MP: u32 = 1 << 1;  // Monitor coprocessor
pub const CR0_EM: u32 = 1 << 2;  // Emulate coprocessor
pub const CR0_TS: u32 = 1 << 3;  // Task switched
pub const CR0_ET: u32 = 1 << 4;  // Extension type
pub const CR0_NE: u32 = 1 << 5;  // Numeric error
pub const CR0_WP: u32 = 1 << 16; // Write protect
pub const CR0_AM: u32 = 1 << 18; // Alignment mask
pub const CR0_NW: u32 = 1 << 29; // Not write-through
pub const CR0_CD: u32 = 1 << 30; // Cache disable
pub const CR0_PG: u32 = 1 << 31; // Paging enable

/// Segment registers, by index (0=ES,1=CS,2=SS,3=DS,4=FS,5=GS).
#[derive(Clone, Copy, Default, Debug)]
pub struct SegRegs {
    pub es: u16,
    pub cs: u16,
    pub ss: u16,
    pub ds: u16,
    pub fs: u16,
    pub gs: u16,
}

/// The architectural register file.
#[derive(Clone, Copy, Debug)]
pub struct Regs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub rsp: u64,
    pub rip: u64,
    pub rflags: u64,
    pub seg: SegRegs,
    // Control registers (Phase 2: protected mode + paging).
    pub cr0: u32,
    pub cr2: u32,
    pub cr3: u32,
    pub cr4: u32,
    // System table registers.
    /// GDTR: base + limit (16-bit limit, 32-bit base).
    pub gdtr_base: u32,
    pub gdtr_limit: u16,
    /// IDTR: base + limit.
    pub idtr_base: u32,
    pub idtr_limit: u16,
    // LDT and Task registers (selectors).
    pub ldtr: u16,
    pub tr: u16,
}

impl Default for Regs {
    fn default() -> Self {
        let mut r = Self {
            rax: 0,
            rbx: 0,
            rcx: 0,
            rdx: 0,
            rsi: 0,
            rdi: 0,
            rbp: 0,
            rsp: 0,
            rip: 0,
            rflags: 0x0002,
            seg: SegRegs::default(),
            cr0: 0,
            cr2: 0,
            cr3: 0,
            cr4: 0,
            gdtr_base: 0,
            gdtr_limit: 0,
            idtr_base: 0,
            idtr_limit: 0,
            ldtr: 0,
            tr: 0,
        };
        r.set_flag(IF, true);
        r
    }
}

impl Regs {
    // ---- flags ----
    pub fn get_flag(&self, bit: u64) -> bool {
        self.rflags & bit != 0
    }
    pub fn set_flag(&mut self, bit: u64, on: bool) {
        if on {
            self.rflags |= bit;
        } else {
            self.rflags &= !bit;
        }
    }

    // ---- 16-bit GPR access (index 0..8 = AX,CX,DX,BX,SP,BP,SI,DI) ----
    pub fn gpr16(&self, i: u8) -> u16 {
        match i & 7 {
            0 => self.rax as u16,
            1 => self.rcx as u16,
            2 => self.rdx as u16,
            3 => self.rbx as u16,
            4 => self.rsp as u16,
            5 => self.rbp as u16,
            6 => self.rsi as u16,
            7 => self.rdi as u16,
            _ => unreachable!(),
        }
    }
    /// Write a 16-bit GPR, preserving bits 63:16 (386+ semantics).
    pub fn set_gpr16(&mut self, i: u8, v: u16) {
        let mask = !(0xFFFFu64);
        let val = v as u64;
        match i & 7 {
            0 => self.rax = (self.rax & mask) | val,
            1 => self.rcx = (self.rcx & mask) | val,
            2 => self.rdx = (self.rdx & mask) | val,
            3 => self.rbx = (self.rbx & mask) | val,
            4 => self.rsp = (self.rsp & mask) | val,
            5 => self.rbp = (self.rbp & mask) | val,
            6 => self.rsi = (self.rsi & mask) | val,
            7 => self.rdi = (self.rdi & mask) | val,
            _ => unreachable!(),
        }
    }

    // ---- 8-bit GPR access (index 0..7 = AL,CL,DL,BL,AH,CH,DH,BH) ----
    pub fn gpr8(&self, i: u8) -> u8 {
        match i & 7 {
            0 => self.rax as u8,
            1 => self.rcx as u8,
            2 => self.rdx as u8,
            3 => self.rbx as u8,
            4 => (self.rax >> 8) as u8,
            5 => (self.rcx >> 8) as u8,
            6 => (self.rdx >> 8) as u8,
            7 => (self.rbx >> 8) as u8,
            _ => unreachable!(),
        }
    }
    pub fn set_gpr8(&mut self, i: u8, v: u8) {
        match i & 7 {
            0 => self.rax = (self.rax & !0x00FF) | v as u64,
            1 => self.rcx = (self.rcx & !0x00FF) | v as u64,
            2 => self.rdx = (self.rdx & !0x00FF) | v as u64,
            3 => self.rbx = (self.rbx & !0x00FF) | v as u64,
            4 => self.rax = (self.rax & !0xFF00) | (v as u64) << 8,
            5 => self.rcx = (self.rcx & !0xFF00) | (v as u64) << 8,
            6 => self.rdx = (self.rdx & !0xFF00) | (v as u64) << 8,
            7 => self.rbx = (self.rbx & !0xFF00) | (v as u64) << 8,
            _ => unreachable!(),
        }
    }

    // ---- segment registers (index 0..5 = ES,CS,SS,DS,FS,GS) ----
    pub fn sreg(&self, i: u8) -> u16 {
        match i & 7 {
            0 => self.seg.es,
            1 => self.seg.cs,
            2 => self.seg.ss,
            3 => self.seg.ds,
            4 => self.seg.fs,
            5 => self.seg.gs,
            _ => unreachable!(),
        }
    }
    pub fn set_sreg(&mut self, i: u8, v: u16) {
        match i & 7 {
            0 => self.seg.es = v,
            1 => self.seg.cs = v,
            2 => self.seg.ss = v,
            3 => self.seg.ds = v,
            4 => self.seg.fs = v,
            5 => self.seg.gs = v,
            _ => unreachable!(),
        }
    }

    /// Real-mode linear address for `seg:off`.
    pub fn lin(&self, seg: u8, off: u16) -> u64 {
        ((self.sreg(seg) as u64) << 4) + off as u64
    }

    /// True if protected mode is enabled (CR0.PE = 1).
    pub fn protected_mode(&self) -> bool {
        self.cr0 & CR0_PE != 0
    }

    /// True if paging is enabled (CR0.PG = 1 and CR0.PE = 1).
    pub fn paging_enabled(&self) -> bool {
        (self.cr0 & (CR0_PE | CR0_PG)) == (CR0_PE | CR0_PG)
    }

    // ---- 32-bit GPR access (index 0..8 = EAX,ECX,EDX,EBX,ESP,EBP,ESI,EDI) ----
    pub fn gpr32(&self, i: u8) -> u32 {
        match i & 7 {
            0 => self.rax as u32,
            1 => self.rcx as u32,
            2 => self.rdx as u32,
            3 => self.rbx as u32,
            4 => self.rsp as u32,
            5 => self.rbp as u32,
            6 => self.rsi as u32,
            7 => self.rdi as u32,
            _ => unreachable!(),
        }
    }
    /// Write a 32-bit GPR, zeroing bits 63:32 (x86-32 semantics: 32-bit
    /// writes zero-extend to 64 bits).
    pub fn set_gpr32(&mut self, i: u8, v: u32) {
        let val = v as u64;
        match i & 7 {
            0 => self.rax = val,
            1 => self.rcx = val,
            2 => self.rdx = val,
            3 => self.rbx = val,
            4 => self.rsp = val,
            5 => self.rbp = val,
            6 => self.rsi = val,
            7 => self.rdi = val,
            _ => unreachable!(),
        }
    }

    /// Generic GPR read by operand width (1=8, 2=16, 4=32).
    pub fn gpr(&self, i: u8, width: u8) -> u32 {
        match width {
            1 => self.gpr8(i) as u32,
            2 => self.gpr16(i) as u32,
            4 => self.gpr32(i),
            _ => unreachable!(),
        }
    }
    /// Generic GPR write by operand width.
    pub fn set_gpr(&mut self, i: u8, width: u8, v: u32) {
        match width {
            1 => self.set_gpr8(i, v as u8),
            2 => self.set_gpr16(i, v as u16),
            4 => self.set_gpr32(i, v),
            _ => unreachable!(),
        }
    }
}
