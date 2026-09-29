//! HPET (High-Precision Event Timer).
//!
//! MMIO at 0xFED00000 (1KB register space). The HPET provides a main counter
//! and up to 3 (typically) comparator timers. Modern Linux uses the HPET as
//! a clock source and/or clock event device instead of the 8253 PIT.
//!
//! Register layout:
//! - 0x000: General Capabilities (64-bit, read-only)
//! - 0x010: General Configuration (64-bit)
//! - 0x0F0: Main Counter (64-bit, read/write)
//! - 0x100: Timer 0 Config (64-bit)
//! - 0x108: Timer 0 Comparator (64-bit)
//! - 0x120: Timer 1 Config
//! - 0x128: Timer 1 Comparator
//! - 0x140: Timer 2 Config
//! - 0x148: Timer 2 Comparator
//!
//! Phase 3f implements the registers Linux needs for boot: capabilities,
//! configuration, main counter, and timer 0 comparator. Timer firing raises
//! an interrupt via the IOAPIC.

use std::cell::RefCell;
use std::rc::Rc;

use beemu_mem::Mmio;
use crate::Device;

use crate::pic::Pic;

/// HPET register offsets.
const REG_CAPS: u64 = 0x000;
const REG_CONFIG: u64 = 0x010;
const REG_MAIN_COUNTER: u64 = 0x0F0;
const TIMER0_CONFIG: u64 = 0x100;
const TIMER0_COMPARATOR: u64 = 0x108;

/// HPET general config bits.
const CFG_ENABLE: u64 = 1 << 0; // Main counter enable

/// Timer config bits.
#[allow(dead_code)] const TN_INT_TYPE: u64 = 1 << 1; // 0=edge, 1=level
const TN_INT_ENABLE: u64 = 1 << 2; // Interrupt enable
const TN_PERIODIC: u64 = 1 << 3; // Periodic mode
const TN_32BIT: u64 = 1 << 5; // 32-bit mode (vs 64-bit)

/// HPET frequency in Hz (14.31818 MHz, the classic HPET clock).
const HPET_FREQ: u64 = 14_318_180;

/// HPET timer.
pub struct Hpet {
    /// General configuration.
    config: u64,
    /// Main counter (in HPET ticks).
    main_counter: u64,
    /// Timer 0 configuration.
    timer0_config: u64,
    /// Timer 0 comparator value.
    timer0_comparator: u64,
    /// Where the timer's interrupt line is raised.
    ///
    /// The same place every other device raises one, rather than into the
    /// interrupt controller model directly. Under hardware virtualisation the
    /// controllers belong to the kernel and beemu's own models are not in the
    /// path at all — a device that delivers straight into one raises an
    /// interrupt that reaches nothing, which for a clock means a guest that
    /// waits for its first tick and never gets it.
    pic: Rc<RefCell<Pic>>,
    /// IRQ number for timer 0 (programmed by the guest via the routing in
    /// the timer config register's bits 15:11, but simplified: the guest
    /// writes the IRQ to a separate field or we use a fixed IRQ 2).
    timer0_irq: u8,
    /// Fractional accumulator for tick conversion.
    frac: u64,
    /// Whether timer 0 has fired and needs an EOI (for level-triggered).
    timer0_fired: bool,
    /// When the counter should read the host's clock instead of being
    /// advanced by the run loop, and what it read when it was enabled.
    ///
    /// Under hardware virtualisation nothing calls [`Hpet::tick`] more often
    /// than the periodic wakeup, a tenth of a second — and this counter runs
    /// at fourteen megahertz and is read to measure microseconds. Worse, a
    /// guest calibrates its cycle counter against this one: two reads a
    /// hundred milliseconds of guest time apart that return the same value
    /// give a frequency of infinity, and every "wait a moment" computed from
    /// it waits for ever.
    host_clock: Option<(std::time::Instant, u64)>,
}

impl Hpet {
    /// MMIO base address.
    pub const BASE: u64 = 0xFED00000;

    /// How long one tick is, in femtoseconds. This is what a guest divides
    /// into a second to learn the counter's frequency, so it is the number
    /// that everything timed by this device ultimately rests on.
    pub const PERIOD_FS: u64 = 1_000_000_000_000_000 / HPET_FREQ;

    /// The general capabilities register, which is how the device describes
    /// itself and is entirely a set of fixed fields.
    ///
    /// The layout is the reason this is spelled out rather than assembled
    /// inline: the tick period lives in the *upper* half and everything else
    /// in the lower, and putting the period in the low half instead does not
    /// produce a device that reports the wrong speed — it produces one that
    /// reports a period of a single femtosecond, a counter running at 10^15
    /// Hz, and a guest whose every calculated delay is a billion times too
    /// short. Windows read this, believed it, and sat in a wait loop that by
    /// its own arithmetic had not yet begun.
    pub const CAPABILITIES: u64 = (Self::PERIOD_FS << 32)
        | (0x8086 << 16)   // vendor: Intel, as the ACPI table also says
        | (1 << 15)        // the legacy replacement route is supported
        | (1 << 13)        // the main counter is sixty-four bits wide
        // One timer. The field is a count less one, so it is left at zero —
        // written out rather than shifted in, because shifting zero into
        // place is an operation with no effect and reads as an oversight.
        | 0x01; // revision one

    pub fn new(pic: Rc<RefCell<Pic>>) -> Self {
        Self {
            config: 0,
            main_counter: 0,
            timer0_config: 0,
            timer0_comparator: 0,
            pic,
            timer0_irq: 2, // default to IRQ 2
            frac: 0,
            timer0_fired: false,
            host_clock: None,
        }
    }

    /// Read the counter from the host's clock rather than being advanced by
    /// the run loop. See [`Hpet::host_clock`].
    pub fn use_host_clock(&mut self) {
        self.host_clock = Some((std::time::Instant::now(), self.main_counter));
    }

    /// The main counter, as a guest reading it right now would see it.
    pub fn counter(&self) -> u64 {
        match self.host_clock {
            // A counter that is not running holds whatever it last read.
            _ if self.config & CFG_ENABLE == 0 => self.main_counter,
            Some((since, base)) => {
                let elapsed = since.elapsed().as_nanos();
                base.wrapping_add((elapsed * HPET_FREQ as u128 / 1_000_000_000) as u64)
            }
            None => self.main_counter,
        }
    }

    /// Advance the HPET main counter by `elapsed_nanos` of wall-clock time.
    /// If the main counter passes a comparator, fire the timer.
    pub fn tick(&mut self, elapsed_nanos: u64) {
        if self.config & CFG_ENABLE == 0 {
            return;
        }

        let old = self.main_counter;
        if self.host_clock.is_some() {
            // The counter keeps itself; this pass exists only to notice that
            // a comparator has been passed since the last one.
            self.main_counter = self.counter();
            if self.main_counter == old {
                return;
            }
        } else {
            // Convert nanoseconds to HPET ticks.
            let ticks = elapsed_nanos * HPET_FREQ / 1_000_000_000 + self.frac;
            self.frac = (elapsed_nanos * HPET_FREQ) % 1_000_000_000;

            if ticks == 0 {
                return;
            }
            self.main_counter = self.main_counter.wrapping_add(ticks);
        }

        // Check timer 0.
        if self.timer0_config & TN_INT_ENABLE != 0 {
            let is_32bit = self.timer0_config & TN_32BIT != 0;
            let mask = if is_32bit { 0xFFFFFFFF } else { 0xFFFFFFFFFFFFFFFF };

            let counter = self.main_counter & mask;
            let comparator = self.timer0_comparator & mask;

            // Check if the counter wrapped past the comparator.
            // For one-shot: fire when counter >= comparator.
            // For periodic: fire each time counter wraps past comparator.
            if counter >= comparator && old & mask < comparator {
                self.fire_timer0();
            } else if self.timer0_config & TN_PERIODIC != 0 && counter >= comparator {
                // Periodic: also fire on wrap-around
                self.fire_timer0();
            }
        }
    }

    fn fire_timer0(&mut self) {
        self.pic.borrow_mut().raise(self.timer0_irq);
        self.timer0_fired = true;

        // For periodic mode, advance the comparator.
        if self.timer0_config & TN_PERIODIC != 0 {
            self.timer0_comparator = self.timer0_comparator.wrapping_add(self.timer0_comparator);
        }
    }
}

impl Hpet {
    /// The whole 64-bit register an access falls in, and whether the access
    /// is to its upper half.
    ///
    /// Every register here is sixty-four bits wide, and a guest is entitled
    /// to read or write one as two thirty-two bit halves — which is what
    /// Windows does, and what a 32-bit guest has no choice but to do. Serving
    /// the low half at both addresses is not a rounding error: the upper half
    /// of the capabilities register is the counter's tick period, so a guest
    /// that reads it there gets a period of zero, and every duration it
    /// computes from that is a division by zero.
    fn register_of(offset: u64) -> (u64, bool) {
        (offset & !7, offset & 4 != 0)
    }
}

impl Mmio for Hpet {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        let (reg, high) = Self::register_of(offset);
        let whole = match reg {
            REG_CAPS => Self::CAPABILITIES,
            REG_CONFIG => self.config,
            REG_MAIN_COUNTER => self.counter(),
            TIMER0_CONFIG => self.timer0_config,
            TIMER0_COMPARATOR => self.timer0_comparator,
            _ => 0,
        };
        if high {
            whole >> 32
        } else {
            whole
        }
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        // A half-width write changes only its half and leaves the rest as it
        // was — the two halves of a register are written one after the other,
        // and a write that clears the half it is not addressing loses whatever
        // the guest put there first.
        let (reg, high) = Self::register_of(offset);
        let val = if len > 4 {
            val
        } else {
            let old = self.mmio_read(reg, 8);
            if high {
                (old & 0xFFFF_FFFF) | (val << 32)
            } else {
                (old & !0xFFFF_FFFF) | (val & 0xFFFF_FFFF)
            }
        };
        match reg {
            REG_CONFIG => {
                let was_running = self.config & CFG_ENABLE != 0;
                self.config = val;
                // Starting the counter starts it from where it was left, not
                // from however long the machine has been up.
                if !was_running && val & CFG_ENABLE != 0 && self.host_clock.is_some() {
                    self.use_host_clock();
                }
            }
            REG_MAIN_COUNTER => {
                // A guest may only set the counter while it is stopped, and
                // when it does the host-clock reading has to be re-based or
                // the next read undoes the write.
                self.main_counter = val;
                if self.host_clock.is_some() {
                    self.use_host_clock();
                }
            }
            TIMER0_CONFIG => {
                self.timer0_config = val;
                // Extract IRQ from bits 15:11 if the guest programs it.
                // Some guests use the IOAPIC redirection table instead.
            }
            TIMER0_COMPARATOR => self.timer0_comparator = val,
            _ => {}
        }
    }
}

impl Device for Hpet {
    fn name(&self) -> &str {
        "HPET"
    }
    fn reset(&mut self) {
        self.config = 0;
        self.main_counter = 0;
        self.timer0_config = 0;
        self.timer0_comparator = 0;
        self.frac = 0;
        self.timer0_fired = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::Mmio;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    /// A timer and the lines it raises.
    ///
    /// The lines are watched where every device raises them rather than at
    /// the controller, because which controller is live depends on the
    /// backend and a device is not supposed to know or care.
    fn make_hpet() -> (Hpet, Arc<AtomicU32>) {
        let pic = Rc::new(RefCell::new(Pic::new()));
        let raised = Arc::new(AtomicU32::new(u32::MAX));
        let seen = raised.clone();
        pic.borrow_mut()
            .set_line_sink(Box::new(move |line, level| {
                // Only the assertion is interesting here: the timer signals
                // an edge, so the release that follows it says nothing.
                if level {
                    seen.store(u32::from(line), Ordering::Relaxed);
                }
            }));
        (Hpet::new(pic), raised)
    }

    /// Everything a guest needs in order to use this device at all is in one
    /// register, and each field is checked here because a wrong one is not a
    /// wrong answer — it is a plausible answer about a different device.
    #[test]
    fn capabilities_describe_this_device() {
        let (hpet, _) = make_hpet();
        let caps = hpet.mmio_read(REG_CAPS, 8);

        // The tick period is the upper half, and is what a guest divides into
        // a second to get the frequency. In the lower half it would read as
        // one femtosecond and put every derived delay out by a factor of 10^9.
        let period = caps >> 32;
        assert_eq!(period, Hpet::PERIOD_FS);
        assert_eq!(
            1_000_000_000_000_000 / period,
            HPET_FREQ,
            "the frequency a guest computes is the one this counts at"
        );

        assert_eq!(caps & 0xFF, 1, "revision one");
        assert_eq!((caps >> 8) & 0x1F, 0, "one timer, counted from zero");
        assert_ne!(caps & (1 << 13), 0, "a 64-bit counter");
        assert_eq!((caps >> 16) & 0xFFFF, 0x8086, "vendor");
    }

    #[test]
    fn config_write_read() {
        let (mut hpet, _) = make_hpet();
        hpet.mmio_write(REG_CONFIG, 8, CFG_ENABLE);
        assert_eq!(hpet.mmio_read(REG_CONFIG, 8), CFG_ENABLE);
    }

    #[test]
    fn main_counter_write_read() {
        let (mut hpet, _) = make_hpet();
        hpet.mmio_write(REG_MAIN_COUNTER, 8, 0x12345678);
        assert_eq!(hpet.mmio_read(REG_MAIN_COUNTER, 8), 0x12345678);
    }

    #[test]
    fn timer0_fires() {
        let (mut hpet, raised) = make_hpet();
        // Enable HPET
        hpet.mmio_write(REG_CONFIG, 8, CFG_ENABLE);
        // Program timer 0: one-shot, interrupt enabled
        hpet.mmio_write(TIMER0_CONFIG, 8, TN_INT_ENABLE);
        // Set comparator to 1000 ticks
        hpet.mmio_write(TIMER0_COMPARATOR, 8, 1000);
        // Set main counter to 0
        hpet.mmio_write(REG_MAIN_COUNTER, 8, 0);

        // Tick enough to reach the comparator (1000 ticks at 14.3MHz ≈ 70µs)
        let nanos = (1000 * 1_000_000_000) / HPET_FREQ + 1;
        hpet.tick(nanos);

        assert_eq!(
            raised.load(Ordering::Relaxed),
            2,
            "the line the timer is routed to, raised where the machine can see it"
        );
    }

    #[test]
    fn disabled_hpet_no_tick() {
        let (mut hpet, raised) = make_hpet();
        // Don't enable HPET
        hpet.mmio_write(TIMER0_CONFIG, 8, TN_INT_ENABLE);
        hpet.mmio_write(TIMER0_COMPARATOR, 8, 100);
        hpet.tick(1_000_000);
        assert_eq!(raised.load(Ordering::Relaxed), u32::MAX, "nothing raised");
    }

    /// Sixty-four bit registers read as two halves, because that is how a
    /// guest without 64-bit accesses has to read them — and how Windows reads
    /// the capabilities even in long mode.
    #[test]
    fn registers_can_be_read_and_written_in_halves() {
        let (mut hpet, _) = make_hpet();

        // The bus delivers as many bytes as the access asked for, so the low
        // half is the low half of what comes back from offset zero.
        assert_eq!(
            hpet.mmio_read(REG_CAPS, 4) & 0xFFFF_FFFF,
            Hpet::CAPABILITIES & 0xFFFF_FFFF
        );
        assert_eq!(
            hpet.mmio_read(REG_CAPS + 4, 4),
            Hpet::PERIOD_FS,
            "the upper half is the tick period, and reading zero there makes \
             every duration a guest computes a division by zero"
        );

        // And a half-width write leaves the other half alone, because the two
        // arrive one after the other.
        hpet.mmio_write(TIMER0_COMPARATOR, 4, 0xAAAA_BBBB);
        hpet.mmio_write(TIMER0_COMPARATOR + 4, 4, 0xCCCC_DDDD);
        assert_eq!(hpet.mmio_read(TIMER0_COMPARATOR, 8), 0xCCCC_DDDD_AAAA_BBBB);
        assert_eq!(hpet.mmio_read(TIMER0_COMPARATOR + 4, 4), 0xCCCC_DDDD);
    }

    /// A counter driven by the host's clock still has to look like a counter:
    /// it starts where it was left, it advances, and writing it takes.
    #[test]
    fn the_host_clock_counter_advances_and_can_be_set() {
        let (mut hpet, _) = make_hpet();
        hpet.use_host_clock();
        hpet.mmio_write(REG_CONFIG, 8, CFG_ENABLE);

        let first = hpet.mmio_read(REG_MAIN_COUNTER, 8);
        std::thread::sleep(std::time::Duration::from_millis(2));
        let second = hpet.mmio_read(REG_MAIN_COUNTER, 8);
        assert!(
            second > first,
            "a counter that does not count gives a guest calibrating against \
             it a frequency of infinity, and every wait computed from that \
             never ends"
        );

        hpet.mmio_write(REG_MAIN_COUNTER, 8, 500);
        assert!(
            hpet.mmio_read(REG_MAIN_COUNTER, 8) >= 500,
            "a write is not undone by the next read"
        );
    }
}
