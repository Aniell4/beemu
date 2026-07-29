//! Joining the guest's sound card to the host's speakers.
//!
//! The device crate knows what the guest asked for and the host crate knows
//! how to make noise; neither knows about the other, and this is the seam
//! where they meet. Exactly the same arrangement as the display, where the
//! device keeps the CRTC state and the window draws pixels.

use beemu_devices::hda::AudioSink;
use beemu_host_ui::audio::HostAudio;

/// The host's speakers, as the sound card sees them.
#[derive(Default)]
pub struct HostSink {
    audio: HostAudio,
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
        self.audio.start(rate_hz, channels);
    }

    fn play(&mut self, pcm: &[u8]) {
        self.audio.play(pcm);
    }

    fn stop(&mut self) {
        self.audio.stop();
    }
}
