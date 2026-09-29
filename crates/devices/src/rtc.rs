//! MC146818 real-time clock and CMOS RAM (ports 0x70/0x71).
//!
//! This is where a PC learns what time it is. Without it the guest has no wall
//! clock at all: Linux reads these registers in `mach_get_cmos_time()` before
//! any filesystem is mounted, and whatever it finds becomes the system time.
//! Reading an unimplemented port gives 0xFF, which decodes to a date that is
//! months away from the truth — enough for OpenRC to declare a clock skew
//! against the files it just read off the install medium.
//!
//! Port 0x70 selects a register (and its top bit masks NMI); port 0x71 reads
//! or writes the selected one. Registers 0x00-0x0D are the clock and its
//! control; the rest is battery-backed RAM that firmware uses to describe the
//! machine.

use crate::pic::Pic;
use crate::Device;
use beemu_mem::Pio;
use std::cell::RefCell;
use std::rc::Rc;

/// The RTC's interrupt line on the slave PIC.
const RTC_IRQ: u8 = 8;

// Clock and control registers.
const REG_SECONDS: u8 = 0x00;
const REG_SECONDS_ALARM: u8 = 0x01;
const REG_MINUTES: u8 = 0x02;
const REG_MINUTES_ALARM: u8 = 0x03;
const REG_HOURS: u8 = 0x04;
const REG_HOURS_ALARM: u8 = 0x05;
const REG_WEEKDAY: u8 = 0x06;
const REG_DAY: u8 = 0x07;
const REG_MONTH: u8 = 0x08;
const REG_YEAR: u8 = 0x09;
const REG_STATUS_A: u8 = 0x0A;
const REG_STATUS_B: u8 = 0x0B;
const REG_STATUS_C: u8 = 0x0C;
const REG_STATUS_D: u8 = 0x0D;
/// Century, as every PC BIOS since the 1990s places it.
const REG_CENTURY: u8 = 0x32;

/// Status B: 24-hour mode (clear means 12-hour with a PM bit).
const B_24HOUR: u8 = 1 << 1;
/// Status B: binary mode (clear means the values are BCD).
const B_BINARY: u8 = 1 << 2;
/// Status B: update-ended interrupt enable.
const B_UIE: u8 = 1 << 4;
/// Status B: alarm interrupt enable.
const B_AIE: u8 = 1 << 5;
/// Status B: periodic interrupt enable.
const B_PIE: u8 = 1 << 6;
/// Status B: halt updates so the time can be written coherently.
const B_SET: u8 = 1 << 7;

/// Status C: update-ended flag.
const C_UF: u8 = 1 << 4;
/// Status C: alarm flag.
const C_AF: u8 = 1 << 5;
/// Status C: periodic flag.
const C_PF: u8 = 1 << 6;
/// Status C: any interrupt is pending.
const C_IRQF: u8 = 1 << 7;

/// The MC146818 RTC and its CMOS RAM.
pub struct Rtc {
    /// Register selected by the last write to the index port.
    index: u8,
    /// NMI masked, from bit 7 of the index port. Kept because reads of the
    /// index port on real parts return it, and because a guest that masks NMI
    /// expects it to stay masked.
    nmi_disabled: bool,
    /// Battery-backed RAM. The clock registers are answered from the running
    /// clock instead; the rest lives here.
    ram: [u8; 128],
    status_a: u8,
    status_b: u8,
    status_c: u8,
    /// Unix seconds the guest's clock read when the machine was switched on.
    base_unix: i64,
    /// Guest nanoseconds since then. Guest time, not host time, so the clock
    /// stays consistent with the TSC and the other timers.
    nanos: u128,
    /// Whole seconds already reported, to spot an update boundary.
    last_second: i64,
    /// Accumulator for the periodic interrupt, in periodic-clock units.
    periodic_frac: u64,
    pic: Rc<RefCell<Pic>>,
}

impl Rtc {
    /// Index/NMI-mask port. The data port is the next one up.
    pub const BASE: u16 = 0x70;
    /// Ports occupied: 0x70 (index) and 0x71 (data).
    pub const PORTS: u16 = 2;

    /// Create the RTC reading `unix_now`, describing a machine with `ram_bytes`
    /// of memory.
    pub fn new(unix_now: i64, ram_bytes: u64, pic: Rc<RefCell<Pic>>) -> Self {
        let mut rtc = Self {
            index: 0,
            nmi_disabled: false,
            ram: [0; 128],
            // Divider on (32.768 kHz) and a 1024 Hz periodic rate, which is
            // what firmware leaves behind.
            status_a: 0x26,
            status_b: B_24HOUR,
            status_c: 0,
            base_unix: unix_now,
            nanos: 0,
            last_second: unix_now,
            periodic_frac: 0,
            pic,
        };
        rtc.describe_memory(ram_bytes);
        rtc
    }

    /// Fill in the CMOS bytes that describe how much memory the machine has.
    ///
    /// A BIOS writes these at POST and operating systems older than the e820
    /// map read them back. Ours does not need them, but a guest that predates
    /// e820 does, and leaving them zero would describe a machine with no
    /// memory.
    fn describe_memory(&mut self, ram_bytes: u64) {
        let kb = ram_bytes / 1024;
        // Conventional memory is always 640 KB on a PC.
        self.write_pair(0x15, 640);
        // Extended memory, in KB above the first megabyte, saturating at the
        // 64 MB these sixteen-bit fields can express.
        let ext_kb = kb.saturating_sub(1024).min(0xFFFF) as u16;
        self.write_pair(0x17, ext_kb);
        self.write_pair(0x30, ext_kb);
        // Memory above 16 MB, in 64 KB units.
        let above_16m = kb.saturating_sub(16 * 1024) / 64;
        self.write_pair(0x34, above_16m.min(0xFFFF) as u16);
        // Equipment byte: a display is present, no floppy drives.
        self.ram[0x14] = 0x02;
    }

    fn write_pair(&mut self, at: u8, v: u16) {
        self.ram[at as usize] = v as u8;
        self.ram[at as usize + 1] = (v >> 8) as u8;
    }

    /// Advance the clock by `elapsed_nanos` of guest time, raising IRQ 8 for
    /// whichever interrupt sources the guest has enabled.
    pub fn tick(&mut self, elapsed_nanos: u64) {
        if self.status_b & B_SET == 0 {
            self.nanos += elapsed_nanos as u128;
        }

        // Periodic interrupt. Rate bits select 32768 >> (rate - 1) Hz.
        let rate = self.status_a & 0x0F;
        if rate >= 3 {
            let hz = 32768u64 >> (rate - 1);
            self.periodic_frac += elapsed_nanos * hz;
            if self.periodic_frac >= 1_000_000_000 {
                self.periodic_frac %= 1_000_000_000;
                self.status_c |= C_PF;
                if self.status_b & B_PIE != 0 {
                    self.fire();
                }
            }
        }

        // Update-ended interrupt, once per second of clock time.
        let now = self.now_unix();
        if now != self.last_second {
            self.last_second = now;
            self.status_c |= C_UF;
            if self.status_b & B_UIE != 0 {
                self.fire();
            }
            if self.status_b & B_AIE != 0 && self.alarm_matches(now) {
                self.status_c |= C_AF;
                self.fire();
            }
        }
    }

    fn fire(&mut self) {
        self.status_c |= C_IRQF;
        self.pic.borrow_mut().raise(RTC_IRQ);
    }

    /// Whether the alarm registers match the current time. A register holding
    /// a "don't care" value (top two bits set) matches anything, which is how
    /// software asks for "every minute" or "every hour".
    fn alarm_matches(&self, now: i64) -> bool {
        let (_, _, _, h, mi, s, _) = civil_from_unix(now);
        let f = |reg: u8, v: u32| {
            let raw = self.ram[reg as usize];
            raw & 0xC0 == 0xC0 || self.decode(raw) == v
        };
        f(REG_SECONDS_ALARM, s) && f(REG_MINUTES_ALARM, mi) && f(REG_HOURS_ALARM, h)
    }

    /// The current time as a Unix timestamp.
    pub fn now_unix(&self) -> i64 {
        self.base_unix + (self.nanos / 1_000_000_000) as i64
    }

    /// Encode a value the way Status B says the guest wants to read it.
    fn encode(&self, v: u32) -> u8 {
        if self.status_b & B_BINARY != 0 {
            v as u8
        } else {
            (((v / 10) << 4) | (v % 10)) as u8
        }
    }

    /// The inverse of [`Self::encode`].
    fn decode(&self, v: u8) -> u32 {
        if self.status_b & B_BINARY != 0 {
            v as u32
        } else {
            ((v >> 4) as u32) * 10 + (v & 0x0F) as u32
        }
    }

    /// Read a clock register, or `None` if the index is not one.
    fn read_clock(&self, reg: u8) -> Option<u8> {
        let (y, mo, d, h, mi, s, wd) = civil_from_unix(self.now_unix());
        Some(match reg {
            REG_SECONDS => self.encode(s),
            REG_MINUTES => self.encode(mi),
            REG_HOURS => {
                if self.status_b & B_24HOUR != 0 {
                    self.encode(h)
                } else {
                    // 12-hour mode keeps the PM flag in the top bit, and hour
                    // zero reads as twelve.
                    let pm = h >= 12;
                    let h12 = match h % 12 {
                        0 => 12,
                        other => other,
                    };
                    self.encode(h12) | if pm { 0x80 } else { 0 }
                }
            }
            // The weekday register is one-based with Sunday first.
            REG_WEEKDAY => self.encode(wd + 1),
            REG_DAY => self.encode(d),
            REG_MONTH => self.encode(mo),
            REG_YEAR => self.encode((y % 100) as u32),
            REG_CENTURY => self.encode((y / 100) as u32),
            _ => return None,
        })
    }

    /// Apply a write to a clock register by moving the clock's epoch, so the
    /// value the guest wrote is the value it reads back.
    fn write_clock(&mut self, reg: u8, v: u8) {
        let now = self.now_unix();
        let (mut y, mut mo, mut d, mut h, mut mi, mut s, _) = civil_from_unix(now);
        let val = self.decode(v & if reg == REG_HOURS { 0x7F } else { 0xFF });
        match reg {
            REG_SECONDS => s = val,
            REG_MINUTES => mi = val,
            REG_HOURS => {
                h = if self.status_b & B_24HOUR != 0 {
                    val
                } else {
                    let pm = v & 0x80 != 0;
                    (val % 12) + if pm { 12 } else { 0 }
                }
            }
            REG_DAY => d = val,
            REG_MONTH => mo = val,
            REG_YEAR => y = (y / 100) * 100 + val as i64,
            REG_CENTURY => y = val as i64 * 100 + y % 100,
            // The weekday follows from the date; writing it changes nothing.
            REG_WEEKDAY => return,
            _ => return,
        }
        let want = unix_from_civil(y, mo, d, h, mi, s);
        self.base_unix = want - (self.nanos / 1_000_000_000) as i64;
        self.last_second = want;
    }
}

impl Pio for Rtc {
    fn pio_read(&mut self, port: u16, _len: u8) -> u64 {
        match port {
            // The index port reads back the NMI mask on real parts; the
            // register number itself is write-only.
            0 => (if self.nmi_disabled { 0x80 } else { 0 }) as u64,
            _ => {
                let reg = self.index;
                if let Some(v) = self.read_clock(reg) {
                    return v as u64;
                }
                match reg {
                    // The update-in-progress bit is never set: the time is
                    // computed whole for each read, so there is no window in
                    // which a guest could catch it half-updated.
                    REG_STATUS_A => (self.status_a & 0x7F) as u64,
                    REG_STATUS_B => self.status_b as u64,
                    REG_STATUS_C => {
                        // Reading Status C clears it and drops the line.
                        let v = self.status_c;
                        self.status_c = 0;
                        v as u64
                    }
                    // Bit 7 is "RAM and time are valid" — clear means a dead
                    // battery, and Linux says so out loud.
                    REG_STATUS_D => 0x80,
                    _ => self.ram[(reg & 0x7F) as usize] as u64,
                }
            }
        }
    }

    fn pio_write(&mut self, port: u16, _len: u8, val: u64) {
        let v = val as u8;
        if port != 0 && std::env::var_os("BEEMU_RTCTRACE").is_some() {
            // Which register, and what was put in it. A guest that arms the
            // periodic interrupt and then waits for it looks, from outside,
            // exactly like a guest that is waiting for nothing.
            eprintln!("beemu: rtc write reg {:#04x} = {v:#04x}", self.index);
        }
        match port {
            0 => {
                self.nmi_disabled = v & 0x80 != 0;
                self.index = v & 0x7F;
            }
            _ => {
                let reg = self.index;
                match reg {
                    REG_STATUS_A => {
                        // The update-in-progress bit is read-only.
                        self.status_a = v & 0x7F;
                    }
                    REG_STATUS_B => self.status_b = v,
                    // Status C and D are read-only.
                    REG_STATUS_C | REG_STATUS_D => {}
                    REG_SECONDS | REG_MINUTES | REG_HOURS | REG_WEEKDAY | REG_DAY
                    | REG_MONTH | REG_YEAR | REG_CENTURY => self.write_clock(reg, v),
                    _ => self.ram[(reg & 0x7F) as usize] = v,
                }
            }
        }
    }
}

impl Device for Rtc {
    fn name(&self) -> &str {
        "MC146818 RTC"
    }
}

/// Days since 1970-01-01 for a proleptic-Gregorian civil date.
///
/// Howard Hinnant's `days_from_civil`. The odd-looking divisions are floor
/// division written out, because Rust's `/` truncates toward zero and the
/// algorithm needs the era to round down for dates before 1970.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64; // [0, 399]
    let mp = if m > 2 { m - 3 } else { m + 9 }; // March-based month
    let doy = (153 * mp as u64 + 2) / 5 + d as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe as i64 - 719468
}

/// The inverse of [`days_from_civil`].
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Split a Unix timestamp into (year, month, day, hour, minute, second,
/// weekday), weekday counting from zero on Sunday.
fn civil_from_unix(t: i64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let days = t.div_euclid(86_400);
    let secs = t.rem_euclid(86_400) as u32;
    let (y, m, d) = civil_from_days(days);
    // 1970-01-01 was a Thursday, four days after Sunday.
    let wd = (days + 4).rem_euclid(7) as u32;
    (y, m, d, secs / 3600, (secs / 60) % 60, secs % 60, wd)
}

/// Assemble a Unix timestamp from a civil date and time.
fn unix_from_civil(y: i64, mo: u32, d: u32, h: u32, mi: u32, s: u32) -> i64 {
    days_from_civil(y, mo, d) * 86_400 + (h * 3600 + mi * 60 + s) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make() -> (Rtc, Rc<RefCell<Pic>>) {
        let pic = Rc::new(RefCell::new(Pic::new()));
        // 2026-07-27 09:41:32 UTC, a Monday.
        (Rtc::new(1_785_145_292, 256 * 1024 * 1024, pic.clone()), pic)
    }

    fn read(rtc: &mut Rtc, reg: u8) -> u8 {
        rtc.pio_write(0, 1, reg as u64);
        rtc.pio_read(1, 1) as u8
    }

    #[test]
    fn civil_conversions_round_trip() {
        for t in [0i64, 1, 951_782_400, 1_785_145_292, 2_147_483_647] {
            let (y, mo, d, h, mi, s, _) = civil_from_unix(t);
            assert_eq!(unix_from_civil(y, mo, d, h, mi, s), t, "round trip at {t}");
        }
        // The epoch itself, and a leap day.
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(days_from_civil(2024, 2, 29), civil_days_check(2024, 2, 29));
    }

    fn civil_days_check(y: i64, m: u32, d: u32) -> i64 {
        // Independent check: count from the epoch a year at a time.
        let mut days = 0i64;
        for yy in 1970..y {
            days += if (yy % 4 == 0 && yy % 100 != 0) || yy % 400 == 0 { 366 } else { 365 };
        }
        let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
        let lens = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        for mm in 1..m {
            days += lens[mm as usize - 1];
        }
        days + d as i64 - 1
    }

    /// The whole point of the device: the guest must be able to read the real
    /// date. Reading an unimplemented port gave 0xFF for every field, which is
    /// what put the guest's clock months out and made OpenRC cry skew.
    #[test]
    fn reports_the_date_it_was_given() {
        let (mut rtc, _) = make();
        assert_eq!(read(&mut rtc, REG_YEAR), 0x26, "year 26 in BCD");
        assert_eq!(read(&mut rtc, REG_MONTH), 0x07);
        assert_eq!(read(&mut rtc, REG_DAY), 0x27);
        assert_eq!(read(&mut rtc, REG_HOURS), 0x09);
        assert_eq!(read(&mut rtc, REG_MINUTES), 0x41);
        assert_eq!(read(&mut rtc, REG_SECONDS), 0x32);
        assert_eq!(read(&mut rtc, REG_CENTURY), 0x20);
        // 2026-07-27 is a Monday; the register is one-based from Sunday.
        assert_eq!(read(&mut rtc, REG_WEEKDAY), 0x02);
        // Status D must report the battery and RAM good.
        assert_eq!(read(&mut rtc, REG_STATUS_D) & 0x80, 0x80);
    }

    /// Status B selects binary instead of BCD, and every field has to follow.
    #[test]
    fn binary_mode_is_honoured() {
        let (mut rtc, _) = make();
        rtc.pio_write(0, 1, REG_STATUS_B as u64);
        rtc.pio_write(1, 1, (B_24HOUR | B_BINARY) as u64);
        assert_eq!(read(&mut rtc, REG_MONTH), 7);
        assert_eq!(read(&mut rtc, REG_DAY), 27);
        assert_eq!(read(&mut rtc, REG_MINUTES), 41);
    }

    /// Twelve-hour mode puts the afternoon in the top bit.
    #[test]
    fn twelve_hour_mode_sets_the_pm_bit() {
        let pic = Rc::new(RefCell::new(Pic::new()));
        // 13:00:00 UTC.
        let mut rtc = Rtc::new(unix_from_civil(2026, 7, 27, 13, 0, 0), 1 << 20, pic);
        rtc.pio_write(0, 1, REG_STATUS_B as u64);
        rtc.pio_write(1, 1, 0);
        let h = read(&mut rtc, REG_HOURS);
        assert_eq!(h & 0x80, 0x80, "PM bit");
        assert_eq!(h & 0x7F, 0x01, "one o'clock");
    }

    /// The clock has to advance with guest time.
    #[test]
    fn time_advances_as_the_guest_runs() {
        let (mut rtc, _) = make();
        rtc.tick(3 * 1_000_000_000);
        assert_eq!(read(&mut rtc, REG_SECONDS), 0x35, "32 + 3 seconds");
    }

    /// `hwclock -w` writes the registers; reading them back must agree.
    #[test]
    fn writing_the_time_moves_the_clock() {
        let (mut rtc, _) = make();
        rtc.pio_write(0, 1, REG_STATUS_B as u64);
        rtc.pio_write(1, 1, (B_24HOUR | B_SET) as u64);
        for (reg, v) in [
            (REG_YEAR, 0x30u8),
            (REG_MONTH, 0x01),
            (REG_DAY, 0x15),
            (REG_HOURS, 0x08),
            (REG_MINUTES, 0x05),
            (REG_SECONDS, 0x00),
        ] {
            rtc.pio_write(0, 1, reg as u64);
            rtc.pio_write(1, 1, v as u64);
        }
        rtc.pio_write(0, 1, REG_STATUS_B as u64);
        rtc.pio_write(1, 1, B_24HOUR as u64);
        assert_eq!(read(&mut rtc, REG_YEAR), 0x30);
        assert_eq!(read(&mut rtc, REG_MONTH), 0x01);
        assert_eq!(read(&mut rtc, REG_DAY), 0x15);
        assert_eq!(read(&mut rtc, REG_HOURS), 0x08);
        assert_eq!(read(&mut rtc, REG_MINUTES), 0x05);
    }

    /// An enabled update-ended interrupt reaches the PIC on IRQ 8, and reading
    /// Status C clears the flags.
    #[test]
    fn update_interrupt_raises_irq8_and_status_c_clears() {
        let (mut rtc, pic) = make();
        rtc.pio_write(0, 1, REG_STATUS_B as u64);
        rtc.pio_write(1, 1, (B_24HOUR | B_UIE) as u64);
        rtc.tick(1_100_000_000);
        assert_ne!(pic.borrow().slave_irr & 1, 0, "IRQ8 pending on the slave");
        let c = read(&mut rtc, REG_STATUS_C);
        assert_ne!(c & C_UF, 0, "update-ended flag");
        assert_ne!(c & C_IRQF, 0, "interrupt-request flag");
        assert_eq!(read(&mut rtc, REG_STATUS_C), 0, "reading Status C clears it");
    }

    /// Holding SET stops the clock, which is what makes a multi-register write
    /// coherent.
    #[test]
    fn set_bit_freezes_the_clock() {
        let (mut rtc, _) = make();
        rtc.pio_write(0, 1, REG_STATUS_B as u64);
        rtc.pio_write(1, 1, (B_24HOUR | B_SET) as u64);
        rtc.tick(5 * 1_000_000_000);
        assert_eq!(read(&mut rtc, REG_SECONDS), 0x32, "clock held while SET");
    }

    /// Firmware describes memory here for guests that predate e820.
    #[test]
    fn cmos_describes_the_memory_size() {
        let (mut rtc, _) = make();
        assert_eq!(read(&mut rtc, 0x15) as u16 | ((read(&mut rtc, 0x16) as u16) << 8), 640);
        let ext = read(&mut rtc, 0x17) as u16 | ((read(&mut rtc, 0x18) as u16) << 8);
        assert_eq!(ext, 0xFFFF, "256 MB saturates the 16-bit KB field");
        let above16 = read(&mut rtc, 0x34) as u16 | ((read(&mut rtc, 0x35) as u16) << 8);
        assert_eq!(above16 as u32, (256 - 16) * 1024 / 64);
    }

    /// The index port's top bit masks NMI and must not be mistaken for part of
    /// the register number.
    #[test]
    fn nmi_mask_is_not_part_of_the_register_index() {
        let (mut rtc, _) = make();
        rtc.pio_write(0, 1, (0x80 | REG_MONTH) as u64);
        assert_eq!(rtc.pio_read(1, 1) as u8, 0x07, "still selects the month");
        assert_eq!(rtc.pio_read(0, 1) as u8 & 0x80, 0x80, "NMI reported masked");
    }
}
