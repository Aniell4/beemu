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

/// How much silence is put ahead of a stream that starts with nothing
/// queued, as slack against samples arriving unevenly.
const HEADROOM_MS: u32 = 40;

/// How long after putting that silence in an empty queue is believed to be
/// a stream that has fallen behind, rather than the host having just taken
/// a bite.
const REPRIME_AFTER: std::time::Duration = std::time::Duration::from_secs(2);

///
/// # Why SDL's own interface and not the crate's
///
/// The Rust wrapper lets one thread initialise SDL and refuses every other:
/// "Cannot initialize `Sdl` from more than one thread." The window is opened
/// on a thread of its own, the sound card belongs to the thread running the
/// machine, and whichever came second was turned away. The window always
/// came first, so the card never had speakers — the guest played, the
/// stream ran, and nothing was heard. SDL itself has no such rule for audio:
/// the subsystem is counted, and a queue may be fed from any thread.
pub struct HostAudio {
    device: Option<sdl2::sys::SDL_AudioDeviceID>,
    /// The format currently open, so a stream that changes format reopens
    /// rather than playing on at the old rate.
    open: Option<(u32, u8)>,
    /// So a host with no sound says so once rather than every buffer.
    complained: bool,
    /// When the slack was last put ahead of the stream; never, for a stream
    /// that has just started. See [`Self::play`].
    primed: Option<std::time::Instant>,
}

impl HostAudio {
    pub fn new() -> Self {
        Self {
            device: None,
            open: None,
            complained: false,
            primed: None,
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
            self.stop();
            return;
        }
        self.close();
        match open_queue(rate_hz, channels) {
            Ok(id) => {
                self.device = Some(id);
                self.open = Some((rate_hz, channels));
            }
            Err(e) => {
                if !self.complained {
                    self.complained = true;
                    eprintln!("beemu: no host audio ({e}); the guest's card still works");
                }
            }
        }
    }

    /// Give the host's device back.
    pub fn close(&mut self) {
        self.primed = None;
        if let Some(id) = self.device.take() {
            // SAFETY: a device this opened and has not closed.
            unsafe { sdl2::sys::SDL_CloseAudioDevice(id) };
        }
        self.open = None;
    }

    /// Hand over the next stretch of PCM, little-endian as the guest wrote it.
    pub fn play(&mut self, pcm: &[u8]) {
        let (Some(id), Some((rate, channels))) = (self.device, self.open) else {
            return;
        };

        let bytes_per_ms = (rate * u32::from(channels) * 2 / 1000).max(1);
        // SAFETY: a device this opened; the bytes are read before it returns.
        unsafe {
            let queued = sdl2::sys::SDL_GetQueuedAudioSize(id);
            if queued / bytes_per_ms > MAX_QUEUED_MS {
                return;
            }
            // A little silence goes in ahead of a stream's first samples:
            // they arrive a few milliseconds at a time and never quite
            // evenly, the host takes them in larger bites than that, and
            // with nothing in hand every bite finds the queue short — a gap
            // the ear hears as a click. This is the slack that absorbs it.
            //
            // Once a stream, and again only if the queue is found empty a
            // good while later, which is a stream that fell behind and would
            // otherwise click for the rest of its life. Not whenever the
            // queue reads empty: it reads empty for an instant after every
            // bite, and silence put in each time was silence in the middle
            // of the sound, thirty milliseconds of it several times a second.
            let now = std::time::Instant::now();
            let due = self
                .primed
                .is_none_or(|at| queued == 0 && now.duration_since(at) > REPRIME_AFTER);
            if due {
                self.primed = Some(now);
                let silence = vec![0u8; ((bytes_per_ms * HEADROOM_MS) & !3) as usize];
                sdl2::sys::SDL_QueueAudio(id, silence.as_ptr().cast(), silence.len() as u32);
            }
            // The guest's bytes are already the format the device was opened
            // with, so they go as they are. A trailing odd byte is half a
            // sample: leaving it unsent keeps the pairing correct, and the
            // stream is continuous so it comes back round.
            let whole = pcm.len() & !1;
            sdl2::sys::SDL_QueueAudio(id, pcm.as_ptr().cast(), whole as u32);
        }
    }

    /// The stream stopped. Its tail is dropped rather than played out — it is
    /// not wanted, and leaving it queued means it arrives over whatever plays
    /// next.
    pub fn stop(&mut self) {
        self.primed = None;
        if let Some(id) = self.device {
            // SAFETY: a device this opened.
            unsafe { sdl2::sys::SDL_ClearQueuedAudio(id) };
        }
    }
}

impl Drop for HostAudio {
    fn drop(&mut self) {
        self.close();
    }
}

/// Open the host's default output as a queue of sixteen-bit little-endian
/// samples, playing.
fn open_queue(rate_hz: u32, channels: u8) -> Result<sdl2::sys::SDL_AudioDeviceID, String> {
    use sdl2::sys;
    // SAFETY: plain calls into SDL. The subsystem is reference-counted and
    // may be started from any thread; the specification is a plain structure
    // that SDL copies, with no callback, which is what makes it a queue.
    unsafe {
        if sys::SDL_InitSubSystem(sys::SDL_INIT_AUDIO) != 0 {
            return Err(sdl2::get_error());
        }
        let mut want: sys::SDL_AudioSpec = std::mem::zeroed();
        want.freq = rate_hz as i32;
        want.format = sys::AUDIO_S16LSB as sys::SDL_AudioFormat;
        want.channels = channels;
        // Five milliseconds or so a buffer. The default is several times
        // that, and all of it is delay between a shot and its sound — and
        // the larger the host's bites, the more slack it takes to feed them.
        want.samples = 256;
        // No differences allowed: SDL converts if the host's device wants
        // another rate, rather than this having to.
        let id = sys::SDL_OpenAudioDevice(std::ptr::null(), 0, &want, std::ptr::null_mut(), 0);
        if id == 0 {
            return Err(sdl2::get_error());
        }
        sys::SDL_PauseAudioDevice(id, 0);
        Ok(id)
    }
}

impl Default for HostAudio {
    fn default() -> Self {
        Self::new()
    }
}
