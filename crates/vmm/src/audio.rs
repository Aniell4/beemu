//! Joining the guest's sound card to the host's speakers.
//!
//! The device crate knows what the guest asked for and the host crate knows
//! how to make noise; neither knows about the other, and this is the seam
//! where they meet. Exactly the same arrangement as the display, where the
//! device keeps the CRTC state and the window draws pixels.

use beemu_devices::hda::AudioSink;
use beemu_host_ui::audio::HostAudio;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the machine is to be heard: it has a window on the screen.
///
/// A machine is heard when it is seen. One started without a window — by a
/// test, or from the dashboard — is silent until a window is opened onto it,
/// and silent again when that is closed. Deciding this once, at start, from
/// whether a window was asked for then, left every machine the dashboard
/// starts without speakers for good: it starts them all without a window and
/// opens one afterwards.
static AUDIBLE: AtomicBool = AtomicBool::new(false);

/// Say whether the machine is to be heard from here on.
pub fn set_audible(on: bool) {
    AUDIBLE.store(on, Ordering::Release);
}

/// Whether the guest has a stream playing.
static PLAYING: AtomicBool = AtomicBool::new(false);

/// How often the machine is brought round to move samples while a stream
/// plays.
const TICK: std::time::Duration = std::time::Duration::from_millis(4);

/// Bring the machine round every few milliseconds for as long as a stream
/// plays.
///
/// The card moves samples when the machine's loop services it, and the loop
/// comes round when the guest does something that needs it — or, with the
/// guest idle, ten times a second. So a tenth of a second of sound arrived
/// at once, then nothing for a tenth of a second: the host's device ran dry
/// between deliveries and the guest was told its buffers had finished late
/// and in clumps. It played, and it crackled. A sound card has a clock of
/// its own; this is it.
pub fn keep_time(machine: beemu_kvm::VcpuWaker) {
    let _ = std::thread::Builder::new().name("audio-clock".into()).spawn(move || loop {
        if PLAYING.load(Ordering::Acquire) {
            machine.wake();
            std::thread::sleep(TICK);
        } else {
            // Nothing playing: only how soon a new stream gets its first
            // tick, and its start has brought the machine round already.
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    });
}

/// The host's speakers, as the sound card sees them.
#[derive(Default)]
pub struct HostSink {
    audio: HostAudio,
    /// The stream the guest has running, if it has one: its rate and
    /// channels.
    stream: Option<(u32, u8)>,
    /// Whether the host's device is open and being fed.
    playing: bool,
}

impl HostSink {
    pub fn new() -> Self {
        Self::default()
    }
}

impl AudioSink for HostSink {
    fn start(&mut self, rate_hz: u32, bits: u8, channels: u8) {
        // Only the rate and the channel count reach the host: everything the
        // card offers is sixteen-bit, because that is all its codec claims
        // to support and a driver will not ask for what it was not offered.
        let _ = bits;
        // Remembered, not opened: whether there is anyone to hear it is
        // decided as the samples arrive, and may change while it plays.
        self.stream = Some((rate_hz, channels));
        self.playing = false;
        PLAYING.store(true, Ordering::Release);
    }

    fn play(&mut self, pcm: &[u8]) {
        let Some((rate, channels)) = self.stream else {
            return;
        };
        if !AUDIBLE.load(Ordering::Acquire) {
            // The window went away mid-stream. The device is given back, so
            // the host's mixer does not list a machine nobody is listening to.
            if std::mem::take(&mut self.playing) {
                self.audio.close();
            }
            return;
        }
        if !self.playing {
            self.audio.start(rate, channels);
            self.playing = true;
        }
        self.audio.play(pcm);
    }

    fn stop(&mut self) {
        PLAYING.store(false, Ordering::Release);
        self.audio.stop();
        self.stream = None;
        self.playing = false;
    }
}
