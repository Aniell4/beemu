//! The processor: ports, model-specific registers, descriptor tables,
//! exceptions, and the jump in and out of a loaded image.

use core::arch::{asm, global_asm};

#[inline]
pub fn outb(port: u16, v: u8) {
    // SAFETY: port I/O has no memory effects the compiler can see.
    unsafe { asm!("out dx, al", in("dx") port, in("al") v, options(nomem, nostack, preserves_flags)) }
}
#[inline]
pub fn inb(port: u16) -> u8 {
    let v: u8;
    // SAFETY: as above.
    unsafe { asm!("in al, dx", in("dx") port, out("al") v, options(nomem, nostack, preserves_flags)) }
    v
}
#[inline]
pub fn outw(port: u16, v: u16) {
    // SAFETY: as above.
    unsafe { asm!("out dx, ax", in("dx") port, in("ax") v, options(nomem, nostack, preserves_flags)) }
}
#[inline]
pub fn inw(port: u16) -> u16 {
    let v: u16;
    // SAFETY: as above.
    unsafe { asm!("in ax, dx", in("dx") port, out("ax") v, options(nomem, nostack, preserves_flags)) }
    v
}
#[inline]
pub fn outl(port: u16, v: u32) {
    // SAFETY: as above.
    unsafe { asm!("out dx, eax", in("dx") port, in("eax") v, options(nomem, nostack, preserves_flags)) }
}
#[inline]
pub fn inl(port: u16) -> u32 {
    let v: u32;
    // SAFETY: as above.
    unsafe { asm!("in eax, dx", in("dx") port, out("eax") v, options(nomem, nostack, preserves_flags)) }
    v
}

#[inline]
pub fn rdtsc() -> u64 {
    // SAFETY: reading the time-stamp counter has no side effects.
    unsafe { core::arch::x86_64::_rdtsc() }
}

pub fn cpuid(leaf: u32, sub: u32) -> (u32, u32, u32, u32) {
    let r = core::arch::x86_64::__cpuid_count(leaf, sub);
    (r.eax, r.ebx, r.ecx, r.edx)
}

pub fn read_cr3() -> u64 {
    let v: u64;
    // SAFETY: reading CR3 has no side effects.
    unsafe { asm!("mov {}, cr3", out(reg) v, options(nomem, nostack)) };
    v
}

/// # Safety
/// The tables have to map everything that is running.
pub unsafe fn write_cr3(v: u64) {
    asm!("mov cr3, {}", in(reg) v, options(nostack));
}

/// Wait for an interrupt with interrupts allowed for exactly that long.
pub fn wait_for_interrupt() {
    // SAFETY: the only interrupt left unmasked is the firmware's own timer,
    // whose handler acknowledges it and returns.
    unsafe { asm!("sti", "hlt", "cli", options(nomem, nostack)) };
}

pub fn halt_forever() -> ! {
    loop {
        // SAFETY: stopping the processor.
        unsafe { asm!("cli", "hlt", options(nomem, nostack)) };
    }
}

// --- descriptor tables ----------------------------------------------------------

/// Selectors. Code at 0x38 and data at 0x30 are where this generation of
/// firmware leaves them, and a loader that copies CS into its own GDT copies
/// a value that means something.
pub const CODE64: u16 = 0x38;
pub const DATA: u16 = 0x30;

#[repr(C, align(16))]
struct Gdt([u64; 8]);

static mut GDT: Gdt = Gdt([
    0,
    0x00CF_9300_0000_FFFF, // 08 data
    0x00CF_9B00_0000_FFFF, // 10 32-bit code
    0x00CF_9300_0000_FFFF, // 18 data
    0x00CF_9A00_0000_FFFF, // 20 32-bit code
    0,
    0x00CF_9300_0000_FFFF, // 30 data
    0x00AF_9B00_0000_FFFF, // 38 64-bit code
]);

#[repr(C, packed)]
struct Pointer {
    limit: u16,
    base: u64,
}

#[repr(C, align(16))]
struct Idt([u64; 512]);
static mut IDT: Idt = Idt([0; 512]);

/// The vector the firmware's timer interrupt arrives on.
pub const TIMER_VECTOR: u8 = 0x40;

extern "C" {
    static beemu_exception_stubs: u8;
    static beemu_timer_stub: u8;
}

/// Load the firmware's own descriptor tables, in memory rather than flash.
pub fn init_tables() {
    // SAFETY: only ever called once, before anything else runs, and the
    // tables are statics that live for ever.
    unsafe {
        let gdt = Pointer {
            limit: (core::mem::size_of::<Gdt>() - 1) as u16,
            base: core::ptr::addr_of!(GDT) as u64,
        };
        asm!(
            "lgdt [{g}]",
            "push {cs}",
            "lea {t}, [rip + 2f]",
            "push {t}",
            "retfq",
            "2:",
            "mov ds, {ds:e}",
            "mov es, {ds:e}",
            "mov ss, {ds:e}",
            "xor {t:e}, {t:e}",
            "mov fs, {t:e}",
            "mov gs, {t:e}",
            g = in(reg) &gdt,
            cs = in(reg) CODE64 as u64,
            ds = in(reg) DATA as u64,
            t = out(reg) _,
        );

        let stubs = core::ptr::addr_of!(beemu_exception_stubs) as u64;
        let idt = &mut *core::ptr::addr_of_mut!(IDT);
        for v in 0..32u64 {
            set_gate(idt, v as usize, stubs + v * 16);
        }
        set_gate(idt, TIMER_VECTOR as usize, core::ptr::addr_of!(beemu_timer_stub) as u64);
        let p = Pointer {
            limit: (core::mem::size_of::<Idt>() - 1) as u16,
            base: idt as *mut Idt as u64,
        };
        asm!("lidt [{}]", in(reg) &p);
    }
}

fn set_gate(idt: &mut Idt, v: usize, at: u64) {
    let low = (at & 0xFFFF)
        | (CODE64 as u64) << 16
        | 0x8E00u64 << 32
        | ((at >> 16) & 0xFFFF) << 48;
    idt.0[v * 2] = low;
    idt.0[v * 2 + 1] = at >> 32;
}

/// What an exception left on the stack, in the order the stubs push it.
#[repr(C)]
pub struct Frame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub vector: u64,
    pub error: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

/// An exception in boot services is a bug in something that is running, and
/// all there is to do is say what it was. It is said on the serial port
/// whatever the debug setting, because this is the one line anyone looking
/// at a dead machine needs.
extern "C" fn exception(f: &Frame) -> ! {
    let cr2: u64;
    // SAFETY: reading CR2.
    unsafe { asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack)) };
    crate::serial::force(format_args!(
        "\r\nbeemu-uefi: exception {} error {:#x} at {:#x} cr2 {:#x} rsp {:#x}\r\n\
         rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rbp {:#x}\r\n",
        f.vector, f.error, f.rip, cr2, f.rsp, f.rax, f.rbx, f.rcx, f.rdx, f.rsi, f.rdi, f.rbp
    ));
    halt_forever()
}

extern "C" fn timer() {
    crate::time::timer_interrupt();
}

macro_rules! stub {
    ($n:literal) => {
        concat!(".p2align 4\n push 0\n push ", $n, "\n jmp beemu_exception_common\n")
    };
    ($n:literal, err) => {
        concat!(".p2align 4\n push ", $n, "\n jmp beemu_exception_common\n .byte 0x90, 0x90\n")
    };
}

global_asm!(
    ".text",
    ".p2align 4",
    ".global beemu_exception_stubs",
    "beemu_exception_stubs:",
    stub!(0), stub!(1), stub!(2), stub!(3), stub!(4), stub!(5), stub!(6), stub!(7),
    stub!(8, err), stub!(9), stub!(10, err), stub!(11, err), stub!(12, err), stub!(13, err),
    stub!(14, err), stub!(15), stub!(16), stub!(17, err), stub!(18), stub!(19), stub!(20),
    stub!(21, err), stub!(22), stub!(23), stub!(24), stub!(25), stub!(26), stub!(27),
    stub!(28), stub!(29, err), stub!(30, err), stub!(31),
    "beemu_exception_common:",
    "push rax", "push rbx", "push rcx", "push rdx", "push rsi", "push rdi", "push rbp",
    "push r8", "push r9", "push r10", "push r11", "push r12", "push r13", "push r14", "push r15",
    "mov rdi, rsp",
    "and rsp, -16",
    "call {exception}",
    ".p2align 4",
    ".global beemu_timer_stub",
    "beemu_timer_stub:",
    "push rax", "push rcx", "push rdx", "push rsi", "push rdi",
    "push r8", "push r9", "push r10", "push r11",
    "mov rax, rsp",
    "and rsp, -16",
    "push rax",
    "sub rsp, 8",
    "call {timer}",
    "add rsp, 8",
    "pop rsp",
    "pop r11", "pop r10", "pop r9", "pop r8",
    "pop rdi", "pop rsi", "pop rdx", "pop rcx", "pop rax",
    "iretq",
    exception = sym exception,
    timer = sym timer,
);

// --- images ----------------------------------------------------------------------

// Calling an image, and leaving it from anywhere inside it.
//
// `Exit` may be called from any depth of the image's own stack; it has to
// come back out of `StartImage` as though the entry point had returned. That
// is a longjmp: the call saves everything the Microsoft convention says a
// callee preserves — including xmm6 to xmm15, which the firmware never uses
// but the image that called StartImage does — and the exit restores it.
global_asm!(
    ".global beemu_call_image",
    "beemu_call_image:",
    // rcx entry, rdx handle, r8 system table, r9 where to keep the stack.
    "push rbp", "push rbx", "push rdi", "push rsi",
    "push r12", "push r13", "push r14", "push r15",
    "sub rsp, 168",
    "movdqu [rsp + 0], xmm6",
    "movdqu [rsp + 16], xmm7",
    "movdqu [rsp + 32], xmm8",
    "movdqu [rsp + 48], xmm9",
    "movdqu [rsp + 64], xmm10",
    "movdqu [rsp + 80], xmm11",
    "movdqu [rsp + 96], xmm12",
    "movdqu [rsp + 112], xmm13",
    "movdqu [rsp + 128], xmm14",
    "movdqu [rsp + 144], xmm15",
    "mov [r9], rsp",
    "mov rax, rcx",
    "mov rcx, rdx",
    "mov rdx, r8",
    "sub rsp, 32",
    "call rax",
    "add rsp, 32",
    "beemu_image_returned:",
    "movdqu xmm6, [rsp + 0]",
    "movdqu xmm7, [rsp + 16]",
    "movdqu xmm8, [rsp + 32]",
    "movdqu xmm9, [rsp + 48]",
    "movdqu xmm10, [rsp + 64]",
    "movdqu xmm11, [rsp + 80]",
    "movdqu xmm12, [rsp + 96]",
    "movdqu xmm13, [rsp + 112]",
    "movdqu xmm14, [rsp + 128]",
    "movdqu xmm15, [rsp + 144]",
    "add rsp, 168",
    "pop r15", "pop r14", "pop r13", "pop r12",
    "pop rsi", "pop rdi", "pop rbx", "pop rbp",
    "ret",
    ".global beemu_exit_image",
    "beemu_exit_image:",
    // rcx where the stack was kept, rdx the status.
    "mov rsp, [rcx]",
    "mov rax, rdx",
    "jmp beemu_image_returned",
);

extern "efiapi" {
    pub fn beemu_call_image(
        entry: usize,
        handle: crate::efi::Handle,
        st: *mut crate::efi::SystemTable,
        saved: *mut u64,
    ) -> crate::efi::Status;
    pub fn beemu_exit_image(saved: *mut u64, status: crate::efi::Status) -> !;
}

// --- interrupt controllers --------------------------------------------------------

/// Put the 8259s somewhere harmless and mask every line. They come out of
/// reset delivering on vectors that overlap the processor's exceptions; a
/// loader that turns interrupts on would take the timer as a double fault.
pub fn quiet_pics() {
    for (cmd, data, base, cascade) in [(0x20u16, 0x21u16, 0x68u8, 4u8), (0xA0, 0xA1, 0x70, 2)] {
        outb(cmd, 0x11);
        outb(data, base);
        outb(data, cascade);
        outb(data, 0x01);
        outb(data, 0xFF);
    }
}
