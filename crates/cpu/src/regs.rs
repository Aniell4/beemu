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
pub const CR0_PE: u64 = 1 << 0;  // Protection Enable
pub const CR0_MP: u64 = 1 << 1;  // Monitor coprocessor
pub const CR0_EM: u64 = 1 << 2;  // Emulate coprocessor
pub const CR0_TS: u64 = 1 << 3;  // Task switched
pub const CR0_ET: u64 = 1 << 4;  // Extension type
pub const CR0_NE: u64 = 1 << 5;  // Numeric error
pub const CR0_WP: u64 = 1 << 16; // Write protect
pub const CR0_AM: u64 = 1 << 18; // Alignment mask
pub const CR0_NW: u64 = 1 << 29; // Not write-through
pub const CR0_CD: u64 = 1 << 30; // Cache disable
pub const CR0_PG: u64 = 1 << 31; // Paging enable

/// EFER bit positions.
pub const EFER_SCE: u64 = 1 << 0;  // SYSCALL enable
pub const EFER_LME: u64 = 1 << 8;  // Long mode enable
pub const EFER_LMA: u64 = 1 << 10; // Long mode active (read-only)
pub const EFER_NXE: u64 = 1 << 11; // No-execute enable

/// CR4 bit positions.
pub const CR4_PAE: u64 = 1 << 5;   // Physical Address Extension

/// MSR addresses.
pub const MSR_EFER: u32 = 0xC0000080;
pub const MSR_STAR: u32 = 0xC0000081;
pub const MSR_LSTAR: u32 = 0xC0000082;
pub const MSR_CSTAR: u32 = 0xC0000083;
pub const MSR_FMASK: u32 = 0xC0000084;
pub const MSR_FS_BASE: u32 = 0xC0000100;
pub const MSR_GS_BASE: u32 = 0xC0000101;
pub const MSR_KERNEL_GS_BASE: u32 = 0xC0000102;
pub const MSR_APIC_BASE: u32 = 0x1B;
/// IA32_MISC_ENABLE. Bit 0 (Fast-String Enable) is set on every shipping
/// Intel part; software reads it to decide whether `rep movs`/`rep stos` are
/// the fast path. Reporting it clear makes Linux print "Disabled fast string
/// operations" and fall back to an unrolled copy — slower, and a tell that
/// the machine is not the CPU it claims to be.
pub const MSR_IA32_MISC_ENABLE: u32 = 0x1A0;
/// IA32_MISC_ENABLE.FAST_STRING.
pub const MISC_ENABLE_FAST_STRING: u64 = 1 << 0;
pub const MSR_SYSENTER_CS: u32 = 0x174;
pub const MSR_SYSENTER_ESP: u32 = 0x175;
pub const MSR_SYSENTER_EIP: u32 = 0x176;

/// Cached segment descriptor (loaded from GDT/LDT in protected mode).
#[derive(Clone, Copy, Default, Debug)]
pub struct SegCache {
    /// Base address of the segment.
    pub base: u32,
    /// Limit of the segment (before scaling by granularity).
    pub raw_limit: u32,
    /// Access rights byte (attributes).
    pub access: u8,
    /// Flags byte (granularity, default operand size, etc.).
    pub flags: u8,
    /// Whether this cache is valid (loaded from a descriptor).
    pub valid: bool,
    /// The selector that was loaded (includes RPL and TI bits).
    pub selector: u16,
}

impl SegCache {
    /// Effective limit after granularity scaling.
    pub fn limit(&self) -> u32 {
        if self.flags & 0x08 != 0 {
            // 4K granularity: limit = raw_limit << 12 | 0xFFF
            (self.raw_limit << 12) | 0xFFF
        } else {
            self.raw_limit
        }
    }

    /// DPL (descriptor privilege level) from the access byte.
    pub fn dpl(&self) -> u8 {
        (self.access >> 5) & 3
    }

    /// True if this is a code segment.
    pub fn is_code(&self) -> bool {
        self.access & 0x08 != 0
    }

    /// True if the segment is writable.
    pub fn is_writable(&self) -> bool {
        // For both code and data segments, bit 1 of the access byte is the
        // writable/write bit.
        self.access & 0x02 != 0
    }

    /// True if the segment is readable.
    pub fn is_readable(&self) -> bool {
        if self.is_code() {
            self.access & 0x02 != 0 || self.access & 0x08 != 0
        } else {
            true // data segments are always readable
        }
    }
}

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

/// Cached descriptors for all 6 segment registers (indexed same as SegRegs).
#[derive(Clone, Copy, Default, Debug)]
pub struct SegCaches {
    pub es: SegCache,
    pub cs: SegCache,
    pub ss: SegCache,
    pub ds: SegCache,
    pub fs: SegCache,
    pub gs: SegCache,
}

/// A rollback point for the general-purpose registers and flags. See
/// [`Regs::snapshot`].
#[derive(Clone, Copy, Default)]
pub struct RegSnapshot {
    gpr: [u64; 16],
    rflags: u64,
}

/// The architectural register file.
#[derive(Clone, Copy, Debug)]
pub struct Regs {
    // General-purpose registers (RAX-RDI + R8-R15).
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub rsp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub rflags: u64,
    pub seg: SegRegs,
    /// Cached segment descriptors for protected mode.
    pub seg_cache: SegCaches,
    // Control registers (64-bit for long mode).
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub cr8: u64,
    // System table registers (64-bit base for long mode).
    pub gdtr_base: u64,
    pub gdtr_limit: u16,
    pub idtr_base: u64,
    pub idtr_limit: u16,
    pub ldtr: u16,
    pub tr: u16,
    /// Linear base of the current Task State Segment (from the descriptor LTR
    /// loaded). In long mode the TSS holds the privilege-level stacks (RSP0-2) the
    /// CPU switches to when an interrupt raises the privilege level.
    pub tr_base: u64,
    // Model-Specific Registers.
    pub efer: u64,
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub fmask: u64,
    pub kernel_gs_base: u64,
    pub apic_base: u64,
    /// IA32_MISC_ENABLE (0x1A0). See [`MSR_IA32_MISC_ENABLE`].
    pub misc_enable: u64,
    pub sysenter_cs: u64,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    /// FS base (for 64-bit FS segment base addressing).
    pub fs_base: u64,
    /// GS base (for 64-bit GS segment base addressing).
    pub gs_base: u64,
    /// A20 gate enabled flag. When false, real-mode addresses wrap at 1MB.
    /// Enabled by the guest via port 0x92 or 8042 commands.
    pub a20_enabled: bool,
    /// SSE/SSE2 register file: 16 128-bit XMM registers (xmm0-xmm15). Stored as
    /// `u128` in little-endian lane order (byte 0 = lane 0 = bits 7:0), matching
    /// x86 memory layout. x86-64 mandates SSE2, and glibc/Windows use it
    /// unconditionally in string/memory routines, so this is baseline CPU state.
    pub xmm: [u128; 16],
}

impl Default for Regs {
    fn default() -> Self {
        let mut r = Self {
            rax: 0, rbx: 0, rcx: 0, rdx: 0,
            rsi: 0, rdi: 0, rbp: 0, rsp: 0,
            r8: 0, r9: 0, r10: 0, r11: 0,
            r12: 0, r13: 0, r14: 0, r15: 0,
            rip: 0,
            rflags: 0x0002,
            seg: SegRegs::default(),
            seg_cache: SegCaches::default(),
            cr0: 0, cr2: 0, cr3: 0, cr4: 0, cr8: 0,
            gdtr_base: 0, gdtr_limit: 0,
            idtr_base: 0, idtr_limit: 0,
            ldtr: 0, tr: 0, tr_base: 0,
            efer: 0, star: 0, lstar: 0, cstar: 0, fmask: 0,
            kernel_gs_base: 0,
            apic_base: 0xFEE00000,
            misc_enable: MISC_ENABLE_FAST_STRING,
            sysenter_cs: 0, sysenter_esp: 0, sysenter_eip: 0,
            fs_base: 0, gs_base: 0,
            a20_enabled: true, // BIOS enables A20 during POST
            xmm: [0; 16],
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

    // ---- XMM (SSE) register access (index 0..16) ----
    /// Read XMM register `i` as a 128-bit little-endian value.
    pub fn xmm(&self, i: u8) -> u128 {
        self.xmm[(i & 0xF) as usize]
    }
    /// Write XMM register `i`.
    pub fn set_xmm(&mut self, i: u8, v: u128) {
        self.xmm[(i & 0xF) as usize] = v;
    }
    /// Low 64 bits of XMM register `i` (the scalar/qword lane 0).
    pub fn xmm_lo64(&self, i: u8) -> u64 {
        self.xmm[(i & 0xF) as usize] as u64
    }
    /// Write the low 64 bits of XMM register `i`, zeroing the high 64
    /// (MOVQ-to-xmm semantics).
    pub fn set_xmm_lo64_zx(&mut self, i: u8, v: u64) {
        self.xmm[(i & 0xF) as usize] = v as u128;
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

    // ---- segment descriptor cache (protected mode) ----
    pub fn seg_cache(&self, i: u8) -> &SegCache {
        match i & 7 {
            0 => &self.seg_cache.es,
            1 => &self.seg_cache.cs,
            2 => &self.seg_cache.ss,
            3 => &self.seg_cache.ds,
            4 => &self.seg_cache.fs,
            5 => &self.seg_cache.gs,
            _ => unreachable!(),
        }
    }
    pub fn seg_cache_mut(&mut self, i: u8) -> &mut SegCache {
        match i & 7 {
            0 => &mut self.seg_cache.es,
            1 => &mut self.seg_cache.cs,
            2 => &mut self.seg_cache.ss,
            3 => &mut self.seg_cache.ds,
            4 => &mut self.seg_cache.fs,
            5 => &mut self.seg_cache.gs,
            _ => unreachable!(),
        }
    }

    /// Current privilege level (CPL = DPL of the CS cache, or 0 in real mode).
    pub fn cpl(&self) -> u8 {
        if self.protected_mode() {
            self.seg_cache(1).dpl()
        } else {
            0
        }
    }

    /// Linear address for a segment:offset in protected mode (base + offset)
    /// or real mode (seg << 4 + offset). The offset is 32-bit for protected
    /// mode and 16-bit for real mode.
    pub fn lin16(&self, seg: u8, off: u16) -> u64 {
        // In protected mode, always use the segment cache base (even if the
        // cache was invalidated during a real-mode excursion — the selector
        // still refers to the GDT entry, and the cached base is the correct
        // one until the guest explicitly reloads the segment).
        // In real mode, use seg << 4 if the cache is invalid (was set in real
        // mode), or the cached base if valid (was loaded from a GDT descriptor
        // and not yet reloaded). A20 gate wraps at 1MB when disabled.
        let cache = self.seg_cache(seg);
        if self.protected_mode() || cache.valid {
            (cache.base.wrapping_add(off as u32)) as u64
        } else {
            let addr = ((self.sreg(seg) as u64) << 4) + off as u64;
            if !self.a20_enabled {
                addr & 0xFFFFF
            } else {
                addr
            }
        }
    }
    pub fn lin32(&self, seg: u8, off: u32) -> u64 {
        let cache = self.seg_cache(seg);
        if self.protected_mode() || cache.valid {
            cache.base.wrapping_add(off) as u64
        } else {
            ((self.sreg(seg) as u64) << 4) + off as u64
        }
    }

    /// Linear address for a 64-bit offset. In long mode, segment bases are
    /// typically 0 (flat), but FS/GS can have non-zero bases via MSRs.
    pub fn lin64(&self, seg: u8, off: u64) -> u64 {
        if self.long_mode_active() {
            // In 64-bit mode, CS/DS/ES/SS bases are ignored (treated as 0).
            // FS and GS use their MSR bases.
            match seg & 7 {
                4 => self.fs_base.wrapping_add(off), // FS
                5 => self.gs_base.wrapping_add(off), // GS
                _ => off, // CS, DS, ES, SS: base = 0
            }
        } else if self.protected_mode() {
            let cache = self.seg_cache(seg);
            cache.base.wrapping_add(off as u32) as u64
        } else {
            ((self.sreg(seg) as u64) << 4) + off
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

    /// True if long mode is active (EFER.LMA = 1). This bit is set by the CPU
    /// when CR0.PG=1, CR4.PAE=1, and EFER.LME=1.
    pub fn long_mode_active(&self) -> bool {
        self.efer & EFER_LMA != 0
    }

    /// True if long mode is enabled (EFER.LME = 1), not necessarily active.
    pub fn long_mode_enabled(&self) -> bool {
        self.efer & EFER_LME != 0
    }

    /// True if PAE is enabled (CR4.PAE = 1).
    pub fn pae_enabled(&self) -> bool {
        self.cr4 & CR4_PAE != 0
    }

    /// Update EFER.LMA based on CR0.PG, CR4.PAE, and EFER.LME. Called after
    /// any CR0, CR4, or EFER write.
    pub fn update_lma(&mut self) {
        if (self.cr0 & CR0_PE != 0)
            && (self.cr0 & CR0_PG != 0)
            && (self.cr4 & CR4_PAE != 0)
            && (self.efer & EFER_LME != 0)
        {
            self.efer |= EFER_LMA;
        } else {
            self.efer &= !EFER_LMA;
        }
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

    // ---- 64-bit GPR access (index 0..15 = RAX,RCX,RDX,RBX,RSP,RBP,RSI,RDI,
    // R8,R9,R10,R11,R12,R13,R14,R15) ----
    /// The register state an instruction may modify, captured so a fault can
    /// roll it back.
    ///
    /// A faulting instruction has to leave no architectural trace: the kernel
    /// maps the missing page and re-executes it from the top. An instruction
    /// like `movsbl (%rsi),%esi` that has already written its destination
    /// would then compute its address from the clobbered register — which is
    /// how a routine demand-paged read turns into a segmentation fault at
    /// address zero.
    /// Write the rollback point directly into `dst`.
    ///
    /// Returning a `RegSnapshot` by value leaves the compiler free to build it
    /// on the stack and copy it in; at one call per memory access that copy is
    /// not free.
    pub fn snapshot_into(&self, dst: &mut RegSnapshot) {
        dst.gpr[0] = self.rax;
        dst.gpr[1] = self.rcx;
        dst.gpr[2] = self.rdx;
        dst.gpr[3] = self.rbx;
        dst.gpr[4] = self.rsp;
        dst.gpr[5] = self.rbp;
        dst.gpr[6] = self.rsi;
        dst.gpr[7] = self.rdi;
        dst.gpr[8] = self.r8;
        dst.gpr[9] = self.r9;
        dst.gpr[10] = self.r10;
        dst.gpr[11] = self.r11;
        dst.gpr[12] = self.r12;
        dst.gpr[13] = self.r13;
        dst.gpr[14] = self.r14;
        dst.gpr[15] = self.r15;
        dst.rflags = self.rflags;
    }

    pub fn snapshot(&self) -> RegSnapshot {
        RegSnapshot {
            gpr: [
                self.rax, self.rcx, self.rdx, self.rbx,
                self.rsp, self.rbp, self.rsi, self.rdi,
                self.r8, self.r9, self.r10, self.r11,
                self.r12, self.r13, self.r14, self.r15,
            ],
            rflags: self.rflags,
        }
    }

    /// Roll the registers back to a [`Regs::snapshot`].
    pub fn restore(&mut self, s: &RegSnapshot) {
        let g = &s.gpr;
        self.rax = g[0];
        self.rcx = g[1];
        self.rdx = g[2];
        self.rbx = g[3];
        self.rsp = g[4];
        self.rbp = g[5];
        self.rsi = g[6];
        self.rdi = g[7];
        self.r8 = g[8];
        self.r9 = g[9];
        self.r10 = g[10];
        self.r11 = g[11];
        self.r12 = g[12];
        self.r13 = g[13];
        self.r14 = g[14];
        self.r15 = g[15];
        self.rflags = s.rflags;
    }

    pub fn gpr64(&self, i: u8) -> u64 {
        match i & 0xF {
            0 => self.rax,
            1 => self.rcx,
            2 => self.rdx,
            3 => self.rbx,
            4 => self.rsp,
            5 => self.rbp,
            6 => self.rsi,
            7 => self.rdi,
            8 => self.r8,
            9 => self.r9,
            10 => self.r10,
            11 => self.r11,
            12 => self.r12,
            13 => self.r13,
            14 => self.r14,
            15 => self.r15,
            _ => unreachable!(),
        }
    }
    pub fn set_gpr64(&mut self, i: u8, v: u64) {
        match i & 0xF {
            0 => self.rax = v,
            1 => self.rcx = v,
            2 => self.rdx = v,
            3 => self.rbx = v,
            4 => self.rsp = v,
            5 => self.rbp = v,
            6 => self.rsi = v,
            7 => self.rdi = v,
            8 => self.r8 = v,
            9 => self.r9 = v,
            10 => self.r10 = v,
            11 => self.r11 = v,
            12 => self.r12 = v,
            13 => self.r13 = v,
            14 => self.r14 = v,
            15 => self.r15 = v,
            _ => unreachable!(),
        }
    }

    /// Generic GPR read for 64-bit index (0-15) by operand width (1, 2, 4, 8).
    pub fn gpr64x(&self, i: u8, width: u8) -> u64 {
        match width {
            1 => {
                // REX-mode 8-bit read: index 4-7 are SPL/BPL/SIL/DIL (the low
                // byte), NOT AH/CH/DH/BH. The AH/CH/DH/BH (bits 8-15) case only
                // applies with no REX prefix and is handled by the caller
                // (reg_read) before ever reaching here — so this is always the
                // low byte, matching set_gpr64x.
                self.gpr64(i) & 0xFF
            }
            2 => self.gpr64(i) & 0xFFFF,
            4 => self.gpr64(i) & 0xFFFFFFFF,
            8 => self.gpr64(i),
            _ => unreachable!(),
        }
    }
    /// Generic GPR write for 64-bit index (0-15) by operand width (1, 2, 4, 8).
    /// 32-bit writes zero-extend to 64 bits; 8/16-bit writes preserve upper bits.
    pub fn set_gpr64x(&mut self, i: u8, width: u8, v: u64) {
        match width {
            1 => {
                if i < 4 {
                    self.set_gpr64(i, (self.gpr64(i) & !0xFF) | (v & 0xFF));
                } else if i < 8 {
                    // SPL, BPL, SIL, DIL (low byte when REX is present)
                    self.set_gpr64(i, (self.gpr64(i) & !0xFF) | (v & 0xFF));
                } else {
                    self.set_gpr64(i, (self.gpr64(i) & !0xFF) | (v & 0xFF));
                }
            }
            2 => self.set_gpr64(i, (self.gpr64(i) & !0xFFFF) | (v & 0xFFFF)),
            4 => self.set_gpr64(i, v & 0xFFFFFFFF), // zero-extend
            8 => self.set_gpr64(i, v),
            _ => unreachable!(),
        }
    }

    /// Read an MSR by address. Returns (edx, eax) = high32:low32.
    pub fn rdmsr(&self, addr: u32) -> (u32, u32) {
        let val = match addr {
            MSR_EFER => self.efer,
            MSR_STAR => self.star,
            MSR_LSTAR => self.lstar,
            MSR_CSTAR => self.cstar,
            MSR_FMASK => self.fmask,
            MSR_FS_BASE => self.fs_base,
            MSR_GS_BASE => self.gs_base,
            MSR_KERNEL_GS_BASE => self.kernel_gs_base,
            MSR_APIC_BASE => self.apic_base,
            MSR_IA32_MISC_ENABLE => self.misc_enable,
            MSR_SYSENTER_CS => self.sysenter_cs,
            MSR_SYSENTER_ESP => self.sysenter_esp,
            MSR_SYSENTER_EIP => self.sysenter_eip,
            _ => 0,
        };
        ((val >> 32) as u32, val as u32)
    }

    /// Write an MSR by address. (edx, eax) = high32:low32.
    pub fn wrmsr(&mut self, addr: u32, edx: u32, eax: u32) {
        let val = ((edx as u64) << 32) | eax as u64;
        match addr {
            MSR_EFER => {
                self.efer = val;
                self.update_lma();
            }
            MSR_STAR => self.star = val,
            MSR_LSTAR => self.lstar = val,
            MSR_CSTAR => self.cstar = val,
            MSR_FMASK => self.fmask = val,
            MSR_FS_BASE => self.fs_base = val,
            MSR_GS_BASE => self.gs_base = val,
            MSR_KERNEL_GS_BASE => self.kernel_gs_base = val,
            MSR_APIC_BASE => self.apic_base = val,
            MSR_IA32_MISC_ENABLE => self.misc_enable = val,
            MSR_SYSENTER_CS => self.sysenter_cs = val,
            MSR_SYSENTER_ESP => self.sysenter_esp = val,
            MSR_SYSENTER_EIP => self.sysenter_eip = val,
            _ => {}
        }
    }
}
