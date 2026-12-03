//! The ACPI power-management block.
//!
//! A chipset's PM block is a handful of I/O registers that ACPI names in the
//! FADT: an event register pair, a control register, a free-running timer and
//! a set of general-purpose event bits. Between them they are how an operating
//! system reads wall-clock-independent time, arms wake events and turns the
//! machine off.
//!
//! It exists here because the FADT has to be honest. A table that names ports
//! is a promise those ports answer, and an operating system that finds them
//! dead does not conclude the table was wrong — it concludes the machine is
//! broken, usually several seconds into boot and with no message. The block is
//! laid out as the chipset this machine's other devices belong to lays it
//! out: a 500-series PCH, at 0x1800.

use std::cell::Cell;

use beemu_mem::Pio;

use crate::Device;

/// Where the block sits in I/O space: where the PCH's ACPI base address
/// register holds it on every board of this generation (the host's
/// /proc/ioports shows PM1a_EVT at 1800, PM1a_CNT at 1804, PM_TMR at 1808,
/// GPE0 at 1860 to 187f).
///
/// The FADT carries the address, so an operating system is content with any
/// value. It was 0x600, which is where QEMU's Q35 machine puts its block and
/// no Intel board does: one read of the FADT named the emulator.
pub const PM_BASE: u16 = 0x1800;

/// Offsets within the block.
///
/// The bus hands a device the offset from the base it registered at, not the
/// port the guest named — so these are what the registers are matched on, and
/// the absolute addresses below exist only for the table that publishes them.
/// Matching on the absolute ones instead leaves every register reading as
/// zero, which for the timer means a guest waiting for time to pass and
/// finding that it never does.
const OFF_PM1_STS: u16 = 0x00;
const OFF_PM1_EN: u16 = 0x02;
const OFF_PM1_CNT: u16 = 0x04;
const OFF_PM_TMR: u16 = 0x08;
const OFF_GPE0: u16 = 0x60;
/// How wide a span the block is registered over: the PCH's block is 0x80.
pub const PM_LEN: u16 = 0x80;

/// Status and enable for the fixed events, two 16-bit registers.
pub const PM1_EVT: u16 = PM_BASE + OFF_PM1_STS;
/// The control register: sleep type and the bit that acts on it.
pub const PM1_CNT: u16 = PM_BASE + OFF_PM1_CNT;
/// The free-running timer.
pub const PM_TMR: u16 = PM_BASE + OFF_PM_TMR;
/// General-purpose events, status then enable.
pub const GPE0_BASE: u16 = PM_BASE + OFF_GPE0;
/// How many bytes of general-purpose event register there are, status and
/// enable together. The FADT reports this whole span and the halves are
/// implied to be equal, so it must be even. The PCH has 128 event bits:
/// sixteen bytes of status and sixteen of enable.
pub const GPE0_LEN: u16 = 0x20;

// The block has to be wide enough to reach every register it contains, or the
// bus stops dispatching part way through it and the guest reads 0xFF from a
// register the tables told it was there.
const _: () = assert!(OFF_GPE0 + GPE0_LEN <= PM_LEN);
const _: () = assert!(PM_TMR - PM_BASE == OFF_PM_TMR);

/// The rate the ACPI timer counts at, fixed by the specification at
/// 3.579545 MHz — one third of the NTSC colour burst, for the same reason the
/// PIT runs at 1.193182 MHz.
pub const PM_TIMER_HZ: u64 = 3_579_545;

/// The timer is the full thirty-two bits wide rather than the older
/// twenty-four. The FADT says which, and this must agree with it.
const TMR_BITS: u32 = 32;

/// PM1 status: the timer's high bit changed.
const STS_TMR: u16 = 1 << 0;
/// PM1 status: the power button was pressed.
pub const STS_PWRBTN: u16 = 1 << 8;

/// PM1 control: act on the sleep type in the same write.
const CNT_SLP_EN: u16 = 1 << 13;
/// Where the sleep type sits in the control register.
const CNT_SLP_TYP_SHIFT: u16 = 10;
const CNT_SLP_TYP_MASK: u16 = 0x7;
/// PM1 control: interrupts are routed as ACPI events rather than legacy ones.
/// Read back, never acted on — there is no SMM here to switch between.
const CNT_SCI_EN: u16 = 1 << 0;

/// The sleep type the DSDT gives for a full power-off. The two must match or
/// the guest asks to be turned off and is not.
pub const SLP_TYP_S5: u16 = 5;
/// Hibernation: the memory is already on disk when it is asked for, so for
/// the machine it is the same as turning off.
pub const SLP_TYP_S4: u16 = 6;

/// What the guest has asked the machine to do.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PowerRequest {
    /// Nothing outstanding.
    #[default]
    None,
    /// Turn off.
    PowerOff,
}

/// Where the timer's time comes from.
///
/// It has to be the same clock the machine's other timers run on. A guest
/// calibrates one against another — that is most of what it uses this timer
/// for — and two clocks drawn from different sources disagree by however much
/// the run loop happened to drift, which the guest reports as a hardware
/// fault rather than as the bookkeeping mistake it is.
pub enum Clock {
    /// Time as the machine counts it, advanced by the run loop alongside the
    /// PIT and the HPET. This is what the interpreter uses, where time may run
    /// at a rate of the machine's choosing rather than the host's.
    Virtual(Cell<u64>),
    /// Time as the host measures it, read at the moment it is asked for.
    ///
    /// Under hardware virtualisation the guest's cycle counter is the host's,
    /// so this has to be as well. It is also finer than the run loop could
    /// ever be: a round is a tenth of a second and this timer is read to
    /// measure microseconds.
    Host(std::time::Instant),
}

/// The power-management block.
pub struct AcpiPm {
    /// Fixed-event status. Write-one-to-clear, as the specification says.
    pm1_sts: u16,
    /// Which fixed events may raise the system control interrupt.
    pm1_en: u16,
    /// The control register, less the act-now bit — that one is an action
    /// rather than a stored value and never reads back.
    pm1_cnt: u16,
    /// General-purpose event status and enable.
    gpe_sts: [u8; GPE0_LEN as usize / 2],
    gpe_en: [u8; GPE0_LEN as usize / 2],
    /// Where the timer's time comes from.
    clock: Clock,
    /// What the guest has asked for and the machine has not yet done.
    request: PowerRequest,
}

impl Default for AcpiPm {
    fn default() -> Self {
        Self::new()
    }
}

impl AcpiPm {
    /// A block whose timer is advanced by the run loop.
    pub fn new() -> Self {
        Self::with_clock(Clock::Virtual(Cell::new(0)))
    }

    /// A block whose timer reads the host's clock when asked.
    pub fn on_host_clock() -> Self {
        Self::with_clock(Clock::Host(std::time::Instant::now()))
    }

    fn with_clock(clock: Clock) -> Self {
        Self {
            pm1_sts: 0,
            pm1_en: 0,
            pm1_cnt: 0,
            gpe_sts: [0; GPE0_LEN as usize / 2],
            gpe_en: [0; GPE0_LEN as usize / 2],
            clock,
            request: PowerRequest::None,
        }
    }

    /// Advance the clock the timer is derived from.
    ///
    /// The count is computed from elapsed time rather than incremented, so
    /// that a run loop which services devices in bursts still presents a timer
    /// that moves at the rate the guest was promised. A guest calibrating one
    /// clock against another notices the difference immediately.
    ///
    /// A block reading the host's clock ignores this, but still has its event
    /// checked: the run loop is the only thing that comes past regularly, and
    /// an event nobody looks for is never raised.
    pub fn tick(&mut self, elapsed_nanos: u64) {
        let before = self.timer();
        if let Clock::Virtual(nanos) = &self.clock {
            nanos.set(nanos.get() + elapsed_nanos);
        }
        // The timer's fixed event fires when its top bit changes, which is how
        // a guest gets an interrupt out of a counter that only counts. Missing
        // it leaves a guest that armed the event waiting for one that never
        // comes, which it reports as the timer being broken.
        let top = 1 << (TMR_BITS - 1);
        if (before ^ self.timer()) & top != 0 {
            self.pm1_sts |= STS_TMR;
        }
    }

    /// The timer's current value, in its own ticks.
    pub fn timer(&self) -> u32 {
        let nanos = match &self.clock {
            Clock::Virtual(n) => n.get(),
            Clock::Host(origin) => origin.elapsed().as_nanos() as u64,
        };
        let ticks = nanos as u128 * PM_TIMER_HZ as u128 / 1_000_000_000;
        let mask = if TMR_BITS == 32 {
            u32::MAX
        } else {
            (1u32 << TMR_BITS) - 1
        };
        (ticks as u32) & mask
    }

    /// What the guest has asked for, cleared by asking.
    pub fn take_request(&mut self) -> PowerRequest {
        std::mem::replace(&mut self.request, PowerRequest::None)
    }

    /// Whether a fixed event is asserted and allowed to interrupt.
    pub fn sci_pending(&self) -> bool {
        self.pm1_sts & self.pm1_en != 0
    }

    /// Report a fixed event, such as the power button being pressed.
    pub fn raise(&mut self, status: u16) {
        self.pm1_sts |= status;
    }
}

impl Device for AcpiPm {
    fn name(&self) -> &str {
        "acpi-pm"
    }

    fn reset(&mut self) {
        self.pm1_sts = 0;
        self.pm1_en = 0;
        self.pm1_cnt = 0;
        self.gpe_sts = [0; GPE0_LEN as usize / 2];
        self.gpe_en = [0; GPE0_LEN as usize / 2];
        self.request = PowerRequest::None;
    }
}

impl Pio for AcpiPm {
    fn pio_read(&mut self, offset: u16, len: u8) -> u64 {
        let value = match offset {
            OFF_PM1_STS => u64::from(self.pm1_sts),
            OFF_PM1_EN => u64::from(self.pm1_en),
            OFF_PM1_CNT => u64::from(self.pm1_cnt | CNT_SCI_EN),
            OFF_PM_TMR => u64::from(self.timer()),
            p if (OFF_GPE0..OFF_GPE0 + GPE0_LEN).contains(&p) => {
                let half = GPE0_LEN as usize / 2;
                let i = (p - OFF_GPE0) as usize;
                if i < half {
                    u64::from(self.gpe_sts[i])
                } else {
                    u64::from(self.gpe_en[i - half])
                }
            }
            // A register within the block that is not one of the above still
            // has to read as something. Zero is what an unimplemented ACPI
            // register reads as, and is what the tables promise.
            _ => 0,
        };
        // Narrow reads of a wide register take the low bytes, which is what a
        // guest reading the timer a byte at a time expects.
        match len {
            1 => value & 0xFF,
            2 => value & 0xFFFF,
            _ => value & 0xFFFF_FFFF,
        }
    }

    fn pio_write(&mut self, offset: u16, _len: u8, val: u64) {
        let v = val as u16;
        match offset {
            // Write one to clear, not write to set: a guest acknowledging one
            // event must not silently arm every other.
            OFF_PM1_STS => self.pm1_sts &= !v,
            OFF_PM1_EN => self.pm1_en = v,
            OFF_PM1_CNT => {
                self.pm1_cnt = v & !CNT_SLP_EN;
                if v & CNT_SLP_EN != 0 {
                    let typ = (v >> CNT_SLP_TYP_SHIFT) & CNT_SLP_TYP_MASK;
                    if typ == SLP_TYP_S5 || typ == SLP_TYP_S4 {
                        self.request = PowerRequest::PowerOff;
                    }
                }
            }
            // The timer is read-only. A write is not an error worth reporting;
            // it is simply not how the register works.
            OFF_PM_TMR => {}
            p if (OFF_GPE0..OFF_GPE0 + GPE0_LEN).contains(&p) => {
                let half = GPE0_LEN as usize / 2;
                let i = (p - OFF_GPE0) as usize;
                if i < half {
                    self.gpe_sts[i] &= !(val as u8);
                } else {
                    self.gpe_en[i - half] = val as u8;
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bus hands a device the offset from where it was registered, so the
    /// registers are matched on those. This is worth stating on its own
    /// because getting it wrong is invisible: every register still answers,
    /// with zero, and a guest reading a timer that never moves waits for time
    /// to pass rather than reporting anything.
    #[test]
    fn registers_are_addressed_by_offset() {
        let mut pm = AcpiPm::new();
        pm.tick(1_000_000_000);
        assert_ne!(pm.pio_read(OFF_PM_TMR, 4), 0, "the timer is at its offset");
        assert_eq!(
            pm.pio_read(PM_TMR, 4),
            0,
            "and not at the absolute port, which is past the end of the block"
        );
    }

    /// The timer counts at the rate the specification fixes, because a guest
    /// calibrates its other clocks against this one.
    #[test]
    fn the_timer_runs_at_the_acpi_rate() {
        let mut pm = AcpiPm::new();
        pm.tick(1_000_000_000);
        assert_eq!(pm.timer(), PM_TIMER_HZ as u32);
        pm.tick(1_000_000_000);
        assert_eq!(pm.timer(), 2 * PM_TIMER_HZ as u32);
    }

    /// Status bits are cleared by writing them back, and a guest clearing one
    /// must not disturb the others.
    #[test]
    fn status_is_write_one_to_clear() {
        let mut pm = AcpiPm::new();
        pm.raise(STS_PWRBTN | STS_TMR);
        assert_eq!(pm.pio_read(OFF_PM1_STS, 2), u64::from(STS_PWRBTN | STS_TMR));
        pm.pio_write(OFF_PM1_STS, 2, u64::from(STS_PWRBTN));
        assert_eq!(pm.pio_read(OFF_PM1_STS, 2), u64::from(STS_TMR));
    }

    /// The sleep type only acts when the enable bit rides along with it, and
    /// the enable bit never reads back — it is an action, not a setting.
    #[test]
    fn sleeping_needs_the_type_and_the_enable_together() {
        let mut pm = AcpiPm::new();
        pm.pio_write(OFF_PM1_CNT, 2, u64::from(SLP_TYP_S5 << CNT_SLP_TYP_SHIFT));
        assert_eq!(pm.take_request(), PowerRequest::None, "no enable, no action");

        pm.pio_write(
            OFF_PM1_CNT,
            2,
            u64::from(SLP_TYP_S5 << CNT_SLP_TYP_SHIFT | CNT_SLP_EN),
        );
        assert_eq!(pm.take_request(), PowerRequest::PowerOff);
        assert_eq!(pm.take_request(), PowerRequest::None, "and only once");
        assert_eq!(
            pm.pio_read(OFF_PM1_CNT, 2) & u64::from(CNT_SLP_EN),
            0,
            "the enable bit does not stick"
        );
    }

    /// The timer's event fires when its top bit flips, not when it wraps. A
    /// guest that armed it and is never told has no way to notice.
    #[test]
    fn the_timer_event_fires_on_the_top_bit() {
        let half = 1u64 << (TMR_BITS - 1);
        let nanos_for = |ticks: u64| ticks * 1_000_000_000 / PM_TIMER_HZ;

        let mut pm = AcpiPm::new();
        pm.tick(nanos_for(half / 2));
        assert_eq!(pm.pio_read(OFF_PM1_STS, 2) & u64::from(STS_TMR), 0, "not yet");
        pm.tick(nanos_for(half));
        assert_eq!(
            pm.pio_read(OFF_PM1_STS, 2) & u64::from(STS_TMR),
            u64::from(STS_TMR)
        );
    }

    /// An interrupt is only owed when the event is both present and armed.
    #[test]
    fn an_event_interrupts_only_when_enabled() {
        let mut pm = AcpiPm::new();
        pm.raise(STS_PWRBTN);
        assert!(!pm.sci_pending(), "not armed");
        pm.pio_write(OFF_PM1_EN, 2, u64::from(STS_PWRBTN));
        assert!(pm.sci_pending());
    }
}
