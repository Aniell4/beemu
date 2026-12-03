//! The `/dev/kvm` ioctl surface, written out rather than pulled in.
//!
//! These are the kernel's numbers and structure layouts, from
//! `include/uapi/linux/kvm.h`. Nothing here is derived from a VMM: it is the
//! same ABI any program may call, in the same category as `mmap`.
//!
//! Every request number is computed from the structure it carries, so a
//! layout mistake shows up as a compile-time size change rather than an
//! `EINVAL` at run time.

/// The ioctl encoding: direction, size, type and number packed into 32 bits.
const NR_SHIFT: u32 = 0;
const TYPE_SHIFT: u32 = 8;
const SIZE_SHIFT: u32 = 16;
const DIR_SHIFT: u32 = 30;
const DIR_WRITE: u32 = 1;
const DIR_READ: u32 = 2;

/// KVM's ioctl type byte.
const KVMIO: u32 = 0xAE;

const fn io(nr: u32) -> u64 {
    ((KVMIO << TYPE_SHIFT) | (nr << NR_SHIFT)) as u64
}
const fn iow(nr: u32, size: usize) -> u64 {
    ((DIR_WRITE << DIR_SHIFT)
        | ((size as u32) << SIZE_SHIFT)
        | (KVMIO << TYPE_SHIFT)
        | (nr << NR_SHIFT)) as u64
}
const fn ior(nr: u32, size: usize) -> u64 {
    ((DIR_READ << DIR_SHIFT)
        | ((size as u32) << SIZE_SHIFT)
        | (KVMIO << TYPE_SHIFT)
        | (nr << NR_SHIFT)) as u64
}

/// Both directions: the caller fills a field in and the kernel writes the
/// rest back. The CPUID queries work this way — the count going in is the
/// space available, the count coming out is what was filled.
const fn iowr(nr: u32, size: usize) -> u64 {
    (((DIR_READ | DIR_WRITE) << DIR_SHIFT)
        | ((size as u32) << SIZE_SHIFT)
        | (KVMIO << TYPE_SHIFT)
        | (nr << NR_SHIFT)) as u64
}

pub const KVM_GET_API_VERSION: u64 = io(0x00);
pub const KVM_CREATE_VM: u64 = io(0x01);
pub const KVM_CHECK_EXTENSION: u64 = io(0x03);
pub const KVM_GET_VCPU_MMAP_SIZE: u64 = io(0x04);
pub const KVM_CREATE_VCPU: u64 = io(0x41);
pub const KVM_SET_USER_MEMORY_REGION: u64 =
    iow(0x46, std::mem::size_of::<KvmUserspaceMemoryRegion>());
/// A memory slot the guest may read and execute but not write.
pub const KVM_MEM_READONLY: u32 = 1 << 1;
pub const KVM_SET_TSS_ADDR: u64 = io(0x47);
pub const KVM_SET_IDENTITY_MAP_ADDR: u64 = iow(0x48, 8);
pub const KVM_CREATE_IRQCHIP: u64 = io(0x60);
pub const KVM_IRQ_LINE: u64 = iow(0x61, std::mem::size_of::<KvmIrqLevel>());
pub const KVM_GET_IRQCHIP: u64 = iowr(0x62, 520);
pub const KVM_CREATE_PIT2: u64 = iow(0x77, std::mem::size_of::<KvmPitConfig>());
pub const KVM_RUN: u64 = io(0x80);

/// Hand KVM a signal mask to install for the span the guest is running, and
/// restore afterwards. The argument is a `struct kvm_signal_mask`: a length
/// followed by that many bytes of set, so the request's own size is just the
/// four-byte header.
pub const KVM_SET_SIGNAL_MASK: u64 = iow(0x8B, 4);

/// The kernel's `sigset_t` is eight bytes — sixty-four signals — regardless of
/// the much larger one the C library exposes.
pub const KERNEL_SIGSET_LEN: usize = 8;
pub const KVM_GET_REGS: u64 = ior(0x81, std::mem::size_of::<KvmRegs>());
pub const KVM_SET_REGS: u64 = iow(0x82, std::mem::size_of::<KvmRegs>());
pub const KVM_GET_SREGS: u64 = ior(0x83, std::mem::size_of::<KvmSregs>());
pub const KVM_SET_SREGS: u64 = iow(0x84, std::mem::size_of::<KvmSregs>());
pub const KVM_INTERRUPT: u64 = iow(0x86, 4);
pub const KVM_SET_CPUID2: u64 = iow(0x90, std::mem::size_of::<KvmCpuid2Header>());
pub const KVM_GET_SUPPORTED_CPUID: u64 = iowr(0x05, std::mem::size_of::<KvmCpuid2Header>());
/// Write registers the kernel keeps itself. The argument is a `struct
/// kvm_msrs`: a count and padding, then that many 16-byte entries (index,
/// reserved, data). The answer is how many were written.
pub const KVM_SET_MSRS: u64 = iow(0x89, 8);
/// Read registers the kernel keeps itself, in the same layout.
pub const KVM_GET_MSRS: u64 = iowr(0x88, 8);

/// Turn a capability on, for capabilities that are switches rather than
/// facts. The argument names the capability and gives it four words of
/// configuration.
pub const KVM_ENABLE_CAP: u64 = iow(0xA3, std::mem::size_of::<KvmEnableCap>());

/// Capabilities worth asking about before relying on them.
pub const KVM_CAP_USER_MEMORY: u64 = 3;
pub const KVM_CAP_SET_TSS_ADDR: u64 = 4;
pub const KVM_CAP_IRQCHIP: u64 = 0;
/// Model-specific registers the kernel has no model of are turned into exits
/// rather than faults, so the machine can decide what they hold.
pub const KVM_CAP_X86_USER_SPACE_MSR: u64 = 188;

/// Which classes of access `KVM_CAP_X86_USER_SPACE_MSR` should hand over:
/// this one is "the ones the kernel would otherwise refuse".
pub const KVM_MSR_EXIT_REASON_UNKNOWN: u64 = 1 << 0;
/// The access was to a register a filter took away from the kernel.
pub const KVM_MSR_EXIT_REASON_FILTER: u64 = 1 << 2;

/// Install a filter saying which model-specific registers the kernel may
/// answer for itself.
pub const KVM_X86_SET_MSR_FILTER: u64 = iow(0xC6, std::mem::size_of::<KvmMsrFilter>());
/// A range's bitmap governs reads.
pub const KVM_MSR_FILTER_READ: u32 = 1 << 0;
/// And writes.
pub const KVM_MSR_FILTER_WRITE: u32 = 1 << 1;

/// The register `KVM_XEN_HVM_CONFIG` must be given for hypercalls to be handed
/// out at all. The kernel takes it only from the range set aside for
/// hypervisors' own registers; this one is clear of Hyper-V's and KVM's, and
/// the filter keeps it from the kernel, so it is an unknown register like any
/// other to the guest.
pub const XEN_HYPERCALL_MSR: u32 = 0x4000_0F00;

/// `DEBUGCTL` and the last-branch record stack it switches on: the stack's
/// selector and top-of-stack, and its from, to and info registers.
pub fn is_branch_record_msr(msr: u32) -> bool {
    matches!(msr, 0x1D9 | 0x1C8 | 0x1C9 | 0x680..=0x69F | 0x6C0..=0x6DF | 0xDC0..=0xDDF)
}

/// Whether the host's KVM module gives a guest the processor's own
/// `DEBUGCTL.BTF` and branch records. The stock module accepts the bits and
/// drops them; beemu's patched one says so with this parameter.
pub fn kernel_keeps_branch_records() -> bool {
    std::fs::read_to_string("/sys/module/kvm_intel/parameters/lab_debugctl_raw")
        .is_ok_and(|v| v.trim() == "Y")
}

/// Whether the host's KVM module answers `MPERF` and `APERF` itself, the way
/// the machine does (from the timestamp counter). Windows' hypervisor reads
/// the pair some 13,000 times a second; answered in the kernel that is an
/// exit each, answered here it was a trip out to this process each.
pub fn kernel_answers_aperf_mperf() -> bool {
    std::fs::read_to_string("/sys/module/kvm_intel/parameters/lab_aperfmperf")
        .is_ok_and(|v| v.trim() == "Y")
}

/// The performance counters and their controls: the general counters and
/// their event selects, the fixed counters, and the global control block.
pub fn is_performance_counter_msr(msr: u32) -> bool {
    matches!(msr, 0xC1..=0xC8 | 0x186..=0x18D | 0x309..=0x30B | 0x38D..=0x392)
}

/// Whether the kernel counts for the guest. It does unless the module was
/// loaded with its virtual PMU off.
pub fn kernel_counts_for_the_guest() -> bool {
    std::fs::read_to_string("/sys/module/kvm/parameters/enable_pmu")
        .is_ok_and(|v| v.trim() == "Y")
}

/// Registers taken from the kernel and answered by the machine instead.
///
/// A real processor does not have every register the kernel's model answers:
/// the power, thermal, RAPL, PMU, LBR and platform registers below exist on
/// the hardware, but the kernel either ignores writes to them or hands back
/// values of its own. Anything filtered here reaches the machine, which
/// models it (see `machine::MsrState`), and the ones the machine does not
/// model fault — as they do on the processor.
///
/// The KVM paravirtual range is here for the opposite reason: the kernel
/// knows those registers even when the guest is told no paravirtual CPUID
/// leaf exists, so a read succeeds where a bare processor faults. They are
/// routed so the machine can refuse them.
pub const MSRS_ANSWERED_HERE: &[u32] = &[
    // Platform and power management.
    0x17, 0x35, 0xCE, 0xE2, 0xE7, 0xE8, 0xFE, 0x10A, 0x123, 0x1A0, 0x1A2, 0x1A4, 0x1AA,
    0x1AD, 0x1B1, 0x345, 0x606, 0x64D, 0x65C, 0xC80,
    // IA32_MISC_PACKAGE_CTLS, which ARCH_CAPABILITIES says exists. Left to
    // the kernel it faulted, and Windows' hypervisor treats that fault as
    // fatal: it reset the machine a second into every boot, before Windows
    // could log anything, until recovery took over.
    0xBC,
    // Variable MTRR pairs 8 and 9, which MTRRcap promises and the kernel
    // does not keep.
    0x210, 0x211, 0x212, 0x213,
    // Machine-check and SMRR/PRMRR.
    0x1F2, 0x1F3, 0x1F4, 0x1F5, 0x1FB,
    // RAPL limits and counters.
    0x610, 0x611, 0x612, 0x613, 0x614, 0x615, 0x616, 0x617, 0x618, 0x619, 0x61A, 0x61B, 0x61C,
    0x638, 0x639, 0x63A, 0x63B, 0x63C, 0x63D, 0x63E, 0x63F, 0x640, 0x641, 0x642,
    // Performance counters and their controls.
    0x186, 0x187, 0x188, 0x189, 0x18A, 0x18B, 0x18C, 0x18D, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0x309, 0x30A, 0x30B, 0x38D, 0x38E, 0x38F, 0x390, 0x391, 0x392,
    // Performance state, thermal and HWP.
    0x198, 0x199, 0x19A, 0x19B, 0x19C, 0x19D, 0x1B0, 0x1B2, 0x770, 0x771, 0x772, 0x773,
    0x774, 0x777, 0xDB0, 0xDB1, 0xDB2,
    // Branch records and their configuration.
    0x1C8, 0x1C9, 0x1D9, 0x1DB, 0x1DC, 0x1DD, 0x1DE, 0x1E0, 0x680, 0x681, 0x682, 0x683,
    0x684, 0x685, 0x686, 0x687, 0x688, 0x689, 0x68A, 0x68B, 0x68C, 0x68D, 0x68E, 0x68F,
    0x6C0, 0x6C1, 0x6C2, 0x6C3, 0x6C4, 0x6C5, 0x6C6, 0x6C7, 0x6C8, 0x6C9, 0x6CA, 0x6CB,
    0x6CC, 0x6CD, 0x6CE, 0x6CF,
    0xDC0, 0xDC1, 0xDC2, 0xDC3, 0xDC4, 0xDC5, 0xDC6, 0xDC7, 0xDC8, 0xDC9, 0xDCA, 0xDCB,
    0xDCC, 0xDCD, 0xDCE, 0xDCF,
];

/// One run of registers and a bitmap with a bit for each: set, the kernel
/// handles the access; clear, it is handed out.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvmMsrFilterRange {
    pub flags: u32,
    pub nmsrs: u32,
    pub base: u32,
    pub _pad: u32,
    pub bitmap: *const u8,
}

/// The filter: what happens to registers no range names (zero: the kernel
/// keeps them), and up to sixteen ranges.
#[repr(C)]
pub struct KvmMsrFilter {
    pub flags: u32,
    pub _pad: u32,
    pub ranges: [KvmMsrFilterRange; 16],
}

impl Default for KvmMsrFilter {
    fn default() -> Self {
        Self {
            flags: 0,
            _pad: 0,
            ranges: [KvmMsrFilterRange {
                flags: 0,
                nmsrs: 0,
                base: 0,
                _pad: 0,
                bitmap: std::ptr::null(),
            }; 16],
        }
    }
}

/// Quirks are KVM behaviours kept for old guests, on unless turned off. The
/// capability's check answers with the mask of the ones that can be.
pub const KVM_CAP_DISABLE_QUIRKS2: u64 = 213;
/// Rewriting a hypercall instruction for the other vendor's (`VMMCALL` on an
/// Intel processor) into the one this processor has, in the guest's code.
pub const KVM_X86_QUIRK_FIX_HYPERCALL_INSN: u64 = 1 << 5;

/// Xen support, used here for one thing it brings: hypercalls handed out to
/// userspace instead of answered in the kernel. Its check answers with the
/// configuration flags the kernel accepts.
pub const KVM_CAP_XEN_HVM: u64 = 38;
pub const KVM_XEN_HVM_CONFIG_INTERCEPT_HCALL: u32 = 1 << 1;

/// The argument of `KVM_XEN_HVM_CONFIG`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvmXenHvmConfig {
    pub flags: u32,
    /// The register whose write installs a hypercall page. Interception is
    /// only switched on in the kernel while one is named.
    pub msr: u32,
    pub blob_addr_32: u64,
    pub blob_addr_64: u64,
    pub blob_size_32: u8,
    pub blob_size_64: u8,
    pub pad: [u8; 30],
}
pub const KVM_XEN_HVM_CONFIG: u64 = iow(0x7A, std::mem::size_of::<KvmXenHvmConfig>());
const _: () = assert!(std::mem::size_of::<KvmXenHvmConfig>() == 56);

/// The exception, interrupt and NMI state of a processor: what is being
/// delivered to it, which is how a fault is handed to the guest from here.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmVcpuEvents {
    pub exception_injected: u8,
    pub exception_nr: u8,
    pub exception_has_error_code: u8,
    pub exception_pending: u8,
    pub exception_error_code: u32,
    pub interrupt: [u8; 4],
    pub nmi: [u8; 4],
    pub sipi_vector: u32,
    pub flags: u32,
    pub smi: [u8; 4],
    pub triple_fault: [u8; 1],
    pub reserved: [u8; 26],
    pub exception_has_payload: u8,
    pub exception_payload: u64,
}
pub const KVM_GET_VCPU_EVENTS: u64 = ior(0x9F, std::mem::size_of::<KvmVcpuEvents>());
pub const KVM_SET_VCPU_EVENTS: u64 = iow(0xA0, std::mem::size_of::<KvmVcpuEvents>());
const _: () = assert!(std::mem::size_of::<KvmVcpuEvents>() == 64);
/// Invalid opcode: the fault a processor outside a hypervisor raises for
/// `VMCALL` and `VMMCALL`.
pub const UD_VECTOR: u8 = 6;

/// `kvm_run.exit_reason` values this backend handles.
pub const KVM_EXIT_UNKNOWN: u32 = 0;
pub const KVM_EXIT_IO: u32 = 2;
pub const KVM_EXIT_HLT: u32 = 5;
pub const KVM_EXIT_MMIO: u32 = 6;
pub const KVM_EXIT_IRQ_WINDOW_OPEN: u32 = 7;
pub const KVM_EXIT_SHUTDOWN: u32 = 8;
pub const KVM_EXIT_FAIL_ENTRY: u32 = 9;
pub const KVM_EXIT_INTERNAL_ERROR: u32 = 17;
pub const KVM_EXIT_X86_RDMSR: u32 = 29;
pub const KVM_EXIT_X86_WRMSR: u32 = 30;
pub const KVM_EXIT_XEN: u32 = 34;
/// `kvm_run.xen.type` for a hypercall.
pub const KVM_EXIT_XEN_HCALL: u32 = 1;

pub const KVM_EXIT_IO_IN: u8 = 0;
pub const KVM_EXIT_IO_OUT: u8 = 1;

/// An eventfd that raises an interrupt when signalled, and optionally one
/// KVM signals when the guest acknowledges it (for a level-triggered line).
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmIrqfd {
    pub fd: u32,
    pub gsi: u32,
    pub flags: u32,
    pub resamplefd: u32,
    pub pad: [u8; 16],
}
pub const KVM_IRQFD: u64 = iow(0x76, std::mem::size_of::<KvmIrqfd>());
pub const KVM_IRQFD_FLAG_RESAMPLE: u32 = 1 << 1;

/// One entry of the interrupt routing table: a GSI, and either an interrupt
/// controller pin or a message-signalled interrupt it delivers to.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmIrqRoutingEntry {
    pub gsi: u32,
    pub kind: u32,
    pub flags: u32,
    pub pad: u32,
    /// For a pin: chip, pin. For an MSI: address low, address high, data.
    pub u: [u32; 8],
}
/// Set a vCPU's machine-check capabilities (MCG_CAP): its bank count and
/// which optional features it has.
pub const KVM_X86_SETUP_MCE: u64 = iow(0x9C, 8);

/// A message-signalled interrupt to deliver once, now.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmMsi {
    pub address_lo: u32,
    pub address_hi: u32,
    pub data: u32,
    pub flags: u32,
    pub devid: u32,
    pub pad: [u8; 12],
}
const _: () = assert!(std::mem::size_of::<KvmMsi>() == 32);
pub const KVM_SIGNAL_MSI: u64 = iow(0xA5, std::mem::size_of::<KvmMsi>());

/// The local APICs in the kernel, the I/O APIC and PIC left to userspace.
/// The argument is how many GSIs are reserved for the I/O APIC's pins.
pub const KVM_CAP_SPLIT_IRQCHIP: u32 = 121;
/// Destinations as 32-bit x2APIC identifiers in MSIs and routes, the high
/// bits in the address's upper half; and a destination of 0xFF taken as an
/// ordinary identifier in x2APIC mode, not as xAPIC's broadcast.
pub const KVM_CAP_X2APIC_API: u32 = 129;
/// Instructions the kernel may be told to stop intercepting. Checking the
/// capability returns the ones this host allows; `MWAIT` is the first bit.
pub const KVM_CAP_X86_DISABLE_EXITS: u32 = 143;
pub const KVM_X86_DISABLE_EXITS_MWAIT: u64 = 1 << 0;
pub const KVM_X2APIC_API_USE_32BIT_IDS: u64 = 1 << 0;
pub const KVM_X2APIC_API_DISABLE_BROADCAST_QUIRK: u64 = 1 << 1;
/// A split-irqchip guest acknowledged a level-triggered vector that a route
/// for an I/O APIC pin names.
pub const KVM_EXIT_IOAPIC_EOI: u32 = 26;

pub const KVM_IRQ_ROUTING_IRQCHIP: u32 = 1;
pub const KVM_IRQ_ROUTING_MSI: u32 = 2;
pub const KVM_IRQCHIP_PIC_MASTER: u32 = 0;
pub const KVM_IRQCHIP_PIC_SLAVE: u32 = 1;
pub const KVM_IRQCHIP_IOAPIC: u32 = 2;
/// The table's header; its entries follow it.
pub const KVM_SET_GSI_ROUTING: u64 = iow(0x6A, 8);

const _: () = assert!(std::mem::size_of::<KvmIrqfd>() == 32);
const _: () = assert!(std::mem::size_of::<KvmIrqRoutingEntry>() == 48);

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmUserspaceMemoryRegion {
    pub slot: u32,
    pub flags: u32,
    pub guest_phys_addr: u64,
    pub memory_size: u64,
    /// Host address. Must be page-aligned, and must stay mapped for as long
    /// as the region is registered.
    pub userspace_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmIrqLevel {
    pub irq: u32,
    pub level: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmPitConfig {
    pub flags: u32,
    pub pad: [u32; 15],
}

/// The argument of `KVM_ENABLE_CAP`. The padding is part of the ABI: the
/// request size is baked into the ioctl number, and a shorter structure is a
/// different request the kernel does not answer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvmEnableCap {
    pub cap: u32,
    pub flags: u32,
    pub args: [u64; 4],
    pub pad: [u8; 64],
}

impl Default for KvmEnableCap {
    fn default() -> Self {
        Self {
            cap: 0,
            flags: 0,
            args: [0; 4],
            pad: [0; 64],
        }
    }
}

/// The general-purpose registers, in the kernel's order — not x86's encoding
/// order. RBX and RCX are swapped relative to the ModRM numbering, which is a
/// standing trap when copying values across.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KvmRegs {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rsp: u64,
    pub rbp: u64,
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
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KvmSegment {
    pub base: u64,
    pub limit: u32,
    pub selector: u16,
    pub type_: u8,
    pub present: u8,
    pub dpl: u8,
    pub db: u8,
    pub s: u8,
    pub l: u8,
    pub g: u8,
    pub avl: u8,
    pub unusable: u8,
    pub padding: u8,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KvmDtable {
    pub base: u64,
    pub limit: u16,
    pub padding: [u16; 3],
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct KvmSregs {
    pub cs: KvmSegment,
    pub ds: KvmSegment,
    pub es: KvmSegment,
    pub fs: KvmSegment,
    pub gs: KvmSegment,
    pub ss: KvmSegment,
    pub tr: KvmSegment,
    pub ldt: KvmSegment,
    pub gdt: KvmDtable,
    pub idt: KvmDtable,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub cr8: u64,
    pub efer: u64,
    pub apic_base: u64,
    pub interrupt_bitmap: [u64; 4],
}

/// Only the header; entries follow it in a variable-length allocation.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmCpuid2Header {
    pub nent: u32,
    pub padding: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct KvmCpuidEntry2 {
    pub function: u32,
    pub index: u32,
    pub flags: u32,
    pub eax: u32,
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
    pub padding: [u32; 3],
}

/// Offsets into the mmapped `kvm_run`. The structure is large and mostly a
/// union; addressing the few fields we need by offset avoids declaring the
/// whole thing and getting a field we never read wrong.
pub mod run {
    pub const REQUEST_INTERRUPT_WINDOW: usize = 0;
    pub const IMMEDIATE_EXIT: usize = 1;
    pub const EXIT_REASON: usize = 8;
    pub const READY_FOR_INTERRUPT_INJECTION: usize = 12;
    pub const IF_FLAG: usize = 13;
    /// Start of the exit-specific union.
    pub const UNION: usize = 32;

    /// `KVM_EXIT_IO`, relative to `UNION`.
    pub const IO_DIRECTION: usize = 0;
    pub const IO_SIZE: usize = 1;
    pub const IO_PORT: usize = 2;
    pub const IO_COUNT: usize = 4;
    pub const IO_DATA_OFFSET: usize = 8;

    /// `KVM_EXIT_MMIO`, relative to `UNION`.
    pub const MMIO_PHYS_ADDR: usize = 0;
    pub const MMIO_DATA: usize = 8;
    pub const MMIO_LEN: usize = 16;
    pub const MMIO_IS_WRITE: usize = 20;

    /// `KVM_EXIT_X86_RDMSR` and `WRMSR`, relative to `UNION`. `MSR_ERROR` and
    /// (for a read) `MSR_DATA` are the answer: they are written back into the
    /// page before re-entering, and a non-zero error becomes the fault the
    /// kernel would otherwise have injected on its own.
    pub const MSR_ERROR: usize = 0;
    pub const MSR_INDEX: usize = 12;
    pub const MSR_DATA: usize = 16;

    /// `KVM_EXIT_XEN`, relative to `UNION`: the kind of exit, and for a
    /// hypercall the privilege level it was made at.
    pub const XEN_TYPE: usize = 0;
    pub const XEN_HCALL_CPL: usize = 12;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The request numbers are the kernel's, and a wrong structure size
    /// silently changes them. These constants are from the kernel headers.
    #[test]
    fn request_numbers_match_the_kernel() {
        assert_eq!(KVM_GET_API_VERSION, 0xAE00);
        assert_eq!(KVM_CREATE_VM, 0xAE01);
        assert_eq!(KVM_GET_VCPU_MMAP_SIZE, 0xAE04);
        assert_eq!(KVM_CREATE_VCPU, 0xAE41);
        assert_eq!(KVM_RUN, 0xAE80);
        // Carry a structure, so these also assert its size.
        assert_eq!(KVM_SET_USER_MEMORY_REGION, 0x4020_AE46);
        assert_eq!(KVM_GET_REGS, 0x8090_AE81);
        assert_eq!(KVM_SET_REGS, 0x4090_AE82);
        assert_eq!(KVM_GET_SREGS, 0x8138_AE83);
        assert_eq!(KVM_SET_SREGS, 0x4138_AE84);
        // Both directions, and the size is the header alone — the entries
        // follow it in a larger allocation the kernel is told about through
        // the count. Encoding this as read-only had the kernel refuse it.
        assert_eq!(KVM_GET_SUPPORTED_CPUID, 0xC008_AE05);
        assert_eq!(KVM_SET_CPUID2, 0x4008_AE90);
        assert_eq!(KVM_SET_MSRS, 0x4008_AE89);
        assert_eq!(KVM_GET_MSRS, 0xC008_AE88);
        assert_eq!(KVM_GET_VCPU_EVENTS, 0x8040_AE9F);
        assert_eq!(KVM_SET_VCPU_EVENTS, 0x4040_AEA0);
        assert_eq!(KVM_XEN_HVM_CONFIG, 0x4038_AE7A);
    }

    #[test]
    fn structures_are_the_sizes_the_abi_expects() {
        assert_eq!(std::mem::size_of::<KvmUserspaceMemoryRegion>(), 32);
        assert_eq!(std::mem::size_of::<KvmMsrFilterRange>(), 24);
        assert_eq!(std::mem::size_of::<KvmMsrFilter>(), 392);
        assert_eq!(KVM_X86_SET_MSR_FILTER, 0x4188_AEC6);
        assert_eq!(std::mem::size_of::<KvmRegs>(), 144);
        assert_eq!(std::mem::size_of::<KvmSegment>(), 24);
        assert_eq!(std::mem::size_of::<KvmDtable>(), 16);
        assert_eq!(std::mem::size_of::<KvmSregs>(), 312);
        assert_eq!(std::mem::size_of::<KvmCpuidEntry2>(), 40);
    }
}
