//! Which display mode the firmware starts in.
//!
//! A board reads the monitor's preferred mode from its EDID and starts the
//! display in it. That choice outlives the firmware: an operating system
//! with no driver for the adapter — Windows, on its Basic Display driver —
//! keeps the mode it inherits and can offer no other. Starting in 1024x768
//! left a Windows desktop locked at 1024x768 on a 1920x1080 monitor.

/// What the adapter's firmware driver offers: the common panel sizes.
pub const MODES: &[(u32, u32)] = &[
    (640, 480),
    (800, 600),
    (1024, 768),
    (1280, 720),
    (1280, 1024),
    (1600, 900),
    (1920, 1080),
];

/// Where the display starts when the monitor says nothing.
pub const DEFAULT_MODE: u32 = 2;

/// Which mode to start in, for a monitor that prefers `want` on an adapter
/// that drives up to `max` with `vram` bytes of memory: the monitor's own
/// when the adapter can show it, else the largest listed mode inside it —
/// what a board does with a panel its graphics cannot drive natively.
///
/// Returns the mode's number, and the monitor's mode when it has to be added
/// after the list to be offered at all.
pub fn starting_mode(
    want: Option<(u32, u32)>,
    max: (u32, u32),
    vram: u64,
) -> (u32, Option<(u32, u32)>) {
    let fits = |(w, h): (u32, u32)| {
        w <= max.0 && h <= max.1 && u64::from(w) * u64::from(h) * 4 <= vram
    };
    let Some((w, h)) = want.filter(|&(w, h)| w > 0 && h > 0) else {
        return (DEFAULT_MODE, None);
    };
    if fits((w, h)) {
        return match MODES.iter().position(|&m| m == (w, h)) {
            Some(i) => (i as u32, None),
            None => (MODES.len() as u32, Some((w, h))),
        };
    }
    let best = (0..MODES.len())
        .filter(|&i| fits(MODES[i]) && MODES[i].0 <= w && MODES[i].1 <= h)
        .max_by_key(|&i| MODES[i].0 * MODES[i].1);
    (best.map_or(DEFAULT_MODE, |i| i as u32), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADAPTER: (u32, u32) = (1920, 1200);
    const VRAM: u64 = 16 << 20;

    #[test]
    fn a_listed_monitor_mode_is_started_in() {
        let (n, extra) = starting_mode(Some((1920, 1080)), ADAPTER, VRAM);
        assert_eq!(MODES[n as usize], (1920, 1080));
        assert_eq!(extra, None);
    }

    #[test]
    fn an_unlisted_one_is_added_and_started_in() {
        assert_eq!(starting_mode(Some((1920, 1200)), ADAPTER, VRAM), (MODES.len() as u32, Some((1920, 1200))));
        assert_eq!(starting_mode(Some((1366, 768)), ADAPTER, VRAM), (MODES.len() as u32, Some((1366, 768))));
    }

    /// A 1440p or 4K monitor on an adapter that tops out at 1920x1200: the
    /// largest listed mode that fits inside the monitor's own.
    #[test]
    fn a_monitor_beyond_the_adapter_gets_the_largest_that_fits() {
        let (n, extra) = starting_mode(Some((2560, 1440)), ADAPTER, VRAM);
        assert_eq!(MODES[n as usize], (1920, 1080));
        assert_eq!(extra, None);
        let (n, _) = starting_mode(Some((3840, 2160)), ADAPTER, VRAM);
        assert_eq!(MODES[n as usize], (1920, 1080));
    }

    #[test]
    fn no_monitor_mode_is_the_default() {
        assert_eq!(starting_mode(None, ADAPTER, VRAM), (DEFAULT_MODE, None));
        assert_eq!(starting_mode(Some((0, 0)), ADAPTER, VRAM), (DEFAULT_MODE, None));
    }
}
