//! Playing samples on the host, through SDL.
//!
//! Deliberately not tied to the sound card's own interface: this crate is the
//! host frontend and knows how to make noise, and the device crate knows what
//! the guest asked for. The machine joins the two. That is the same split as
//! the display, where this crate draws pixels and has never heard of a CRTC.
//!
//! # Why a queue rather than a callback
//!
//! SDL will call back from its own audio thread when it wants more. That
//! thread must not go anywhere near the device models, which belong to the
//! thread running the machine and are not synchronised for anyone else. Using
//! SDL's queue instead means the machine pushes when it has samples and the
//! audio device drains on its own — nothing of ours ever runs on their thread.

/// How much audio may sit queued before samples are dropped instead of
/// stretching the delay.
///
/// The sound card paces itself against the wall clock, so this should never
/// be reached. If it ever is, dropping is the right answer: a queue that
/// grows is latency that never comes back, and audio arriving a second late
/// is worse than audio that skipped.
const MAX_QUEUED_MS: u32 = 250;

pub struct HostAudio {
    device: Option<sdl2::audio::AudioQueue<i16>>,
    /// The format currently open, so a stream that changes format reopens
    /// rather than playing on at the old rate.
    open: Option<(u32, u8)>,
    /// So a host with no sound says so once rather than every buffer.
    complained: bool,
}

impl HostAudio {
    pub fn new() -> Self {
        Self {
            device: None,
            open: None,
            complained: false,
        }
    }

    /// Open the host's audio for this format.
    ///
    /// Failure is not fatal and must not be: a machine whose host has no
    /// sound card still has a sound card of its own, and the guest is
    /// entitled to a working one either way.
    pub fn start(&mut self, rate_hz: u32, channels: u8) {
        let channels = channels.max(1);
        if self.open == Some((rate_hz, channels)) {
            if let Some(q) = &self.device {
                q.clear();
            }
            return;
        }
        let spec = sdl2::audio::AudioSpecDesired {
            freq: Some(rate_hz as i32),
            channels: Some(channels),
            samples: None,
        };
        match sdl2::init()
            .and_then(|sdl| sdl.audio())
            .and_then(|audio| audio.open_queue::<i16, _>(None, &spec))
        {
            Ok(q) => {
                q.resume();
                self.device = Some(q);
                self.open = Some((rate_hz, channels));
            }
            Err(e) => {
                if !self.complained {
                    self.complained = true;
                    eprintln!("beemu: no host audio ({e}); the guest's card still works");
                }
                self.device = None;
                self.open = None;
            }
        }
    }

    /// Hand over the next stretch of PCM, little-endian as the guest wrote it.
    pub fn play(&mut self, pcm: &[u8]) {
        let (Some(q), Some((rate, channels))) = (&self.device, self.open) else {
            return;
        };

        let bytes_per_ms = (rate * u32::from(channels) * 2 / 1000).max(1);
        if q.size() / bytes_per_ms > MAX_QUEUED_MS {
            return;
        }

        // The guest's bytes are already the format SDL wants, so this is a
        // reinterpretation rather than a conversion. A trailing odd byte is
        // half a sample: leaving it unsent keeps the pairing correct, and the
        // stream is continuous so it comes back round.
        let mut samples = Vec::with_capacity(pcm.len() / 2);
        for pair in pcm.chunks_exact(2) {
            samples.push(i16::from_le_bytes([pair[0], pair[1]]));
        }
        let _ = q.queue_audio(&samples);
    }

    /// The stream stopped. Its tail is dropped rather than played out — it is
    /// not wanted, and leaving it queued means it arrives over whatever plays
    /// next.
    pub fn stop(&mut self) {
        if let Some(q) = &self.device {
            q.clear();
        }
    }
}

impl Default for HostAudio {
    fn default() -> Self {
        Self::new()
    }
}
