//! Time: the processor's counter measured against the ACPI timer, the
//! local APIC's timer to wake a waiting processor, and the CMOS clock.

use crate::arch::{inb, inl, outb, rdtsc};
use crate::efi::{Time, UNSPECIFIED_TIMEZONE};
use core::sync::atomic::{AtomicU64, Ordering};

/// The chipset's ACPI timer, 3.579545 MHz, 32 bits wide.
const PM_TIMER: u16 = 0x608;
const PM_TIMER_HZ: u64 = 3_579_545;

static TSC_HZ: AtomicU64 = AtomicU64::new(1_000_000_000);
static TSC_START: AtomicU64 = AtomicU64::new(0);

/// Measure the time-stamp counter against the ACPI timer over a fiftieth of
/// a second: long enough that the timer's granularity is a part in seventy
/// thousand, short enough that nobody waits for it.
pub fn calibrate() {
    let ticks = PM_TIMER_HZ / 50;
    let p0 = inl(PM_TIMER);
    let t0 = rdtsc();
    while inl(PM_TIMER).wrapping_sub(p0) < ticks as u32 {
        core::hint::spin_loop();
    }
    let t1 = rdtsc();
    let hz = (t1 - t0) * 50;
    TSC_HZ.store(hz.max(1_000_000), Ordering::Relaxed);
    TSC_START.store(t0, Ordering::Relaxed);
}

pub fn tsc_hz() -> u64 {
    TSC_HZ.load(Ordering::Relaxed)
}

/// Nanoseconds since the firmware started counting.
pub fn now_ns() -> u64 {
    let d = rdtsc().wrapping_sub(TSC_START.load(Ordering::Relaxed));
    (d as u128 * 1_000_000_000 / tsc_hz() as u128) as u64
}

pub fn stall_us(us: u64) {
    let end = rdtsc() + us * tsc_hz() / 1_000_000;
    while rdtsc() < end {
        core::hint::spin_loop();
    }
}

// --- the local APIC timer -------------------------------------------------------

const LAPIC: u64 = 0xFEE0_0000;
const LVT_TIMER: u64 = 0x320;
const TIMER_INITIAL: u64 = 0x380;
const TIMER_DIVIDE: u64 = 0x3E0;
const EOI: u64 = 0xB0;
const SVR: u64 = 0xF0;

fn lapic_write(reg: u64, v: u32) {
    // SAFETY: the local APIC's registers are at their architectural address,
    // identity-mapped.
    unsafe { core::ptr::write_volatile((LAPIC + reg) as *mut u32, v) }
}

fn lapic_read(reg: u64) -> u32 {
    // SAFETY: as above.
    unsafe { core::ptr::read_volatile((LAPIC + reg) as *const u32) }
}

/// Turn the local APIC on, with its timer pointed at the firmware's vector
/// and masked until something waits.
pub fn init_lapic() {
    lapic_write(SVR, lapic_read(SVR) | 0x100 | 0xFF);
    lapic_write(TIMER_DIVIDE, 0x3); // divide by 16
    lapic_write(LVT_TIMER, 1 << 16 | crate::arch::TIMER_VECTOR as u32);
}

/// Sleep until an interrupt or about a millisecond, whichever is first.
/// What every wait in boot services does between looking at the things it is
/// waiting for, so a machine at a boot menu costs its host nothing.
pub fn doze() {
    lapic_write(LVT_TIMER, crate::arch::TIMER_VECTOR as u32);
    // The APIC's clock is not known; a count that is a millisecond at
    // 16 MHz after division is a millisecond or less on anything this runs
    // on, and an early wake-up only means looking again.
    lapic_write(TIMER_INITIAL, 16_000);
    crate::arch::wait_for_interrupt();
    lapic_write(LVT_TIMER, 1 << 16 | crate::arch::TIMER_VECTOR as u32);
}

pub fn timer_interrupt() {
    lapic_write(EOI, 0);
}

/// Leave the APIC as a loader expects to find it: on, its timer masked.
pub fn quiet_lapic() {
    lapic_write(TIMER_INITIAL, 0);
    lapic_write(LVT_TIMER, 1 << 16 | crate::arch::TIMER_VECTOR as u32);
}

// --- the CMOS clock ----------------------------------------------------------------

fn cmos(reg: u8) -> u8 {
    outb(0x70, reg);
    inb(0x71)
}

fn cmos_write(reg: u8, v: u8) {
    outb(0x70, reg);
    outb(0x71, v);
}

fn from_bcd(v: u8) -> u8 {
    (v >> 4) * 10 + (v & 0xF)
}

fn to_bcd(v: u8) -> u8 {
    (v / 10) << 4 | (v % 10)
}

pub fn read_rtc() -> Time {
    // Wait out an update in progress, so the fields are from one second.
    let mut spins = 0;
    while cmos(0x0A) & 0x80 != 0 && spins < 1_000_000 {
        spins += 1;
    }
    let b = cmos(0x0B);
    let bcd = b & 0x04 == 0;
    let f = |v: u8| if bcd { from_bcd(v) } else { v };
    let mut hour = cmos(0x04);
    let pm = hour & 0x80 != 0;
    hour = f(hour & 0x7F);
    if b & 0x02 == 0 {
        hour %= 12;
        if pm {
            hour += 12;
        }
    }
    let century = f(cmos(0x32));
    let year = f(cmos(0x09)) as u16 + if (19..=21).contains(&century) { century as u16 * 100 } else { 2000 };
    Time {
        year,
        month: f(cmos(0x08)),
        day: f(cmos(0x07)),
        hour,
        minute: f(cmos(0x02)),
        second: f(cmos(0x00)),
        time_zone: UNSPECIFIED_TIMEZONE,
        ..Time::default()
    }
}

pub fn write_rtc(t: &Time) {
    let b = cmos(0x0B);
    let bcd = b & 0x04 == 0;
    let f = |v: u8| if bcd { to_bcd(v) } else { v };
    cmos_write(0x0B, b | 0x80);
    cmos_write(0x00, f(t.second));
    cmos_write(0x02, f(t.minute));
    cmos_write(0x04, f(t.hour));
    cmos_write(0x07, f(t.day));
    cmos_write(0x08, f(t.month));
    cmos_write(0x09, f((t.year % 100) as u8));
    cmos_write(0x32, f((t.year / 100) as u8));
    cmos_write(0x0B, b & !0x80);
}
