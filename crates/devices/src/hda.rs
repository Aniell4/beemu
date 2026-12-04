//! An Intel HD Audio controller, with one codec on its link.
//!
//! # Why HDA
//!
//! The same rule as every other device here: a real device both operating
//! systems drive out of the box. Windows has shipped `hdaudbus` and a generic
//! function driver since Vista; Linux has `snd-hda-intel` everywhere. AC'97
//! is the one to avoid — modern Windows dropped its class driver, which turns
//! "audio works" into "go find a driver", and a paravirtual device is a
//! confession this machine is not allowed to make.
//!
//! # The shape of HDA
//!
//! The controller and the codec are different things and the split matters.
//! The *controller* is a DMA engine with rings; the *codec* is the thing with
//! converters and jacks, sitting on a serial link behind it. A driver talks to
//! the codec in *verbs* — 32-bit commands like "node 2, what are you?" — and
//! builds its whole model of the sound card from the answers. The controller
//! never interprets a verb; it only carries them.
//!
//! Verbs travel through two rings in guest memory: commands go out through
//! the CORB, responses come back through the RIRB. Audio itself moves through
//! *streams*: per-stream DMA engines walking a buffer descriptor list, again
//! in guest memory. Only doorbells and register pokes trap — the same
//! arrangement as the network rings, the USB rings and the framebuffer, and
//! for the same reason.
//!
//! # The codec graph
//!
//! Drivers do not trust a codec; they interrogate it. The root node names a
//! function group, the group names its widgets, and every widget answers for
//! its type, capabilities and connections. The graph here is the smallest
//! honest one: an audio function group with a stereo DAC feeding a line-out
//! jack. Both Linux's generic parser and Windows' class driver build a
//! playback device from exactly this walk — if the answers are incoherent
//! (a pin with no connection list, a count that disagrees with the nodes
//! behind it), the parser gives up and no sound card exists, however perfect
//! the DMA engine is.

use crate::pci::PciDevice;
use beemu_mem::{Bus, Mmio};
use std::time::Instant;

/// PCI identity. Class 0x0403 is "audio device: HD Audio", which is the whole
/// of what either operating system needs to bind its driver. The device is
/// the audio function of the chipset the rest of the machine claims (see
/// `docs/MACHINE_PROFILE.md`). It was the ICH6's, chosen for having the
/// oldest and least demanding driver path — and fifteen years older than
/// the host bridge beside it.
const CLASS_HDA: u32 = 0x0403_0000;
const VENDOR: u32 = 0x8086;
const DEVICE: u32 = 0xA348;
/// The codec on the link: vendor in the high half, device in the low.
const CODEC_ID: u32 = 0x13F6_9880;

pub const DEFAULT_BAR: u64 = 0xFE80_0000;
pub const BAR_LEN: u64 = 0x4000;
pub const DEFAULT_IRQ: u8 = 5;

// Controller registers, by byte offset.
const REG_GCAP: u64 = 0x00;
const REG_VMIN: u64 = 0x02;
const REG_VMAJ: u64 = 0x03;
const REG_OUTPAY: u64 = 0x04;
const REG_INPAY: u64 = 0x06;
const REG_GCTL: u64 = 0x08;
const REG_WAKEEN: u64 = 0x0C;
const REG_STATESTS: u64 = 0x0E;
const REG_INTCTL: u64 = 0x20;
const REG_INTSTS: u64 = 0x24;
const REG_WALCLK: u64 = 0x30;
const REG_CORBLBASE: u64 = 0x40;
const REG_CORBUBASE: u64 = 0x44;
const REG_CORBWP: u64 = 0x48;
const REG_CORBRP: u64 = 0x4A;
const REG_CORBCTL: u64 = 0x4C;
const REG_CORBSIZE: u64 = 0x4E;
const REG_RIRBLBASE: u64 = 0x50;
const REG_RIRBUBASE: u64 = 0x54;
const REG_RIRBWP: u64 = 0x58;
const REG_RINTCNT: u64 = 0x5A;
const REG_RIRBCTL: u64 = 0x5C;
const REG_RIRBSTS: u64 = 0x5D;
const REG_RIRBSIZE: u64 = 0x5E;
const REG_ICOI: u64 = 0x60;
const REG_ICII: u64 = 0x64;
const REG_ICIS: u64 = 0x68;
const REG_DPLBASE: u64 = 0x70;
const REG_DPUBASE: u64 = 0x74;

/// Stream descriptors: input streams first, then output.
/// Where the read-only copies of the wall clock and the streams' positions
/// begin: each at its own offset, this much further up.
const ALIAS_BASE: u64 = 0x2000;
const STREAM_BASE: u64 = 0x80;
const STREAM_STRIDE: u64 = 0x20;
const NUM_INPUT: usize = 4;
const NUM_OUTPUT: usize = 4;
const NUM_STREAMS: usize = NUM_INPUT + NUM_OUTPUT;

// Stream registers, from each stream's own base.
const SD_CTL: u64 = 0x00; // three bytes, with STS as the fourth
const SD_STS: u64 = 0x03;
const SD_LPIB: u64 = 0x04;
const SD_CBL: u64 = 0x08;
const SD_LVI: u64 = 0x0C;
const SD_FIFOS: u64 = 0x10;
const SD_FMT: u64 = 0x12;
const SD_BDPL: u64 = 0x18;
const SD_BDPU: u64 = 0x1C;

/// `GCTL` bits.
const GCTL_CRST: u32 = 1 << 0;

/// `SDCTL` bits.
const SDCTL_SRST: u32 = 1 << 0;
const SDCTL_RUN: u32 = 1 << 1;
const SDCTL_IOCE: u32 = 1 << 2;

/// `SDSTS` bits, cleared by writing one.
const SDSTS_BCIS: u8 = 1 << 2;
const SDSTS_FIFORDY: u8 = 1 << 5;

/// `INTSTS` bits above the per-stream ones.
const INTSTS_CONTROLLER: u32 = 1 << 30;
const INTSTS_GLOBAL: u32 = 1 << 31;
const INTCTL_GLOBAL_ENABLE: u32 = 1 << 31;
const INTCTL_CONTROLLER_ENABLE: u32 = 1 << 30;

/// `RIRBSTS` bits.
const RIRBSTS_RESPONSE: u8 = 1 << 0;

/// `ICIS` bits: command busy, response valid.
const ICIS_BUSY: u16 = 1 << 0;
const ICIS_VALID: u16 = 1 << 1;

/// How many bytes one service pass will move at most, as a guard against a
/// clock jump asking for minutes of audio at once.
const MAX_BURST: usize = 256 * 1024;

/// Where the guest's samples go on the host.
///
/// A trait rather than SDL, because the device crate has no business knowing
/// how the host plays sound — and a machine with no speakers still has a
/// sound card, so everything works identically with no sink at all.
pub trait AudioSink {
    /// A stream started, in this format. Always called before `play`.
    fn start(&mut self, rate_hz: u32, bits: u8, channels: u8);
    /// The next stretch of PCM, in the format `start` announced.
    fn play(&mut self, pcm: &[u8]);
    /// The stream stopped.
    fn stop(&mut self);
}

/// Whether `BEEMU_HDATRACE` asks for the streams' doings on standard error:
/// what the driver programs, each buffer as it finishes and whether there
/// was anything in it, and each acknowledgement. A driver and a card that
/// disagree about who fills which buffer when produce sound that is wrong
/// in ways no register shows.
fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BEEMU_HDATRACE").is_some())
}

/// Milliseconds since the first trace line, for telling how far apart
/// things happened.
fn trace_ms() -> u128 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis()
}

/// One stream DMA engine.
#[derive(Default)]
struct Stream {
    ctl: u32,
    sts: u8,
    lpib: u32,
    cbl: u32,
    lvi: u16,
    fmt: u16,
    bdp: u64,
    /// Where the engine is in the descriptor list.
    entry: usize,
    entry_offset: u32,
    /// Wall-clock pacing: when this stream last moved, and the fractional
    /// byte left over, so the rate is exact over time rather than rounded
    /// away per tick.
    last: Option<Instant>,
    carry_ns_bytes: u128,
    /// For the trace: how many bytes of the descriptor under the cursor
    /// were something other than zero.
    trace_nonzero: usize,
}

impl Stream {
    /// Bytes per second of the format the guest programmed.
    ///
    /// The samples live in containers: eight-bit samples in one byte,
    /// sixteen-bit in two, and everything wider in four. Pacing by sample
    /// width instead of container width plays twenty-four bit audio at
    /// three-quarter speed.
    fn byte_rate(&self) -> u64 {
        let base: u64 = if self.fmt & (1 << 14) != 0 { 44_100 } else { 48_000 };
        let mult = (u64::from(self.fmt >> 11) & 0x7) + 1;
        let div = (u64::from(self.fmt >> 8) & 0x7) + 1;
        let container: u64 = match (self.fmt >> 4) & 0x7 {
            0 => 1,
            1 => 2,
            _ => 4,
        };
        let chans = (u64::from(self.fmt) & 0xF) + 1;
        base * mult / div * container * chans
    }

    fn rate_hz(&self) -> u32 {
        let base: u32 = if self.fmt & (1 << 14) != 0 { 44_100 } else { 48_000 };
        let mult = (u32::from(self.fmt >> 11) & 0x7) + 1;
        let div = (u32::from(self.fmt >> 8) & 0x7) + 1;
        base * mult / div
    }

    fn bits(&self) -> u8 {
        match (self.fmt >> 4) & 0x7 {
            0 => 8,
            1 => 16,
            2 => 20,
            3 => 24,
            _ => 32,
        }
    }

    fn channels(&self) -> u8 {
        ((self.fmt & 0xF) + 1) as u8
    }

    fn running(&self) -> bool {
        self.ctl & SDCTL_RUN != 0
    }
}

/// The codec: a stereo DAC feeding a line-out jack, and the state a driver
/// sets on it.
///
/// Node 0 is the root, node 1 the audio function group, node 2 the DAC and
/// node 3 the pin. The numbering is part of the contract: every answer below
/// refers to these, and a driver cross-checks them against each other.
struct Codec {
    /// Power state per node, echoed back when asked. A driver powers nodes up
    /// and reads the state back before it trusts them.
    power: [u8; 4],
    /// The converter's programmed format, and which stream feeds it.
    dac_format: u16,
    dac_stream: u8,
    /// The pin's control byte — whether its output is enabled.
    pin_ctl: u8,
    /// The DAC's output amplifier: gain in steps for left and right, and
    /// whether each is muted. This is the machine's volume control — an
    /// operating system that finds it moves its master volume here rather
    /// than scaling samples itself.
    gain: [u8; 2],
    mute: [bool; 2],
}

/// The amplifier's range: this many one-decibel steps, with the top step
/// being no attenuation at all.
const AMP_STEPS: u8 = 0x4A;

impl Codec {
    fn new() -> Self {
        Self {
            power: [0; 4],
            dac_format: 0,
            dac_stream: 0,
            pin_ctl: 0,
            gain: [AMP_STEPS; 2],
            mute: [false; 2],
        }
    }

    /// Apply the amplifier to sixteen-bit stereo samples, in place.
    ///
    /// Without this the amplifier is a pair of registers: the guest turns
    /// its volume down, the registers change, and the sound is exactly as
    /// loud as before.
    fn amplify(&self, samples: &mut [u8]) {
        if self.gain == [AMP_STEPS; 2] && self.mute == [false; 2] {
            return; // unity: nothing to do, and the common case
        }
        let factor = |ch: usize| -> f32 {
            if self.mute[ch] {
                0.0
            } else {
                // One decibel a step, counted down from the top.
                let db = f32::from(self.gain[ch].min(AMP_STEPS)) - f32::from(AMP_STEPS);
                10f32.powf(db / 20.0)
            }
        };
        let f = [factor(0), factor(1)];
        for (i, s) in samples.chunks_exact_mut(2).enumerate() {
            let v = f32::from(i16::from_le_bytes([s[0], s[1]])) * f[i & 1];
            s.copy_from_slice(&(v as i16).to_le_bytes());
        }
    }

    /// Answer one verb. Unknown verbs answer zero, which is what real codecs
    /// do — a driver probing for optional features reads zero as "no".
    fn verb(&mut self, command: u32) -> u32 {
        let nid = ((command >> 20) & 0x7F) as usize;
        let long_verb = (command >> 8) & 0xFFF;
        let payload8 = command & 0xFF;
        // The four-bit verb form, used where the payload needs sixteen bits.
        let short_verb = (command >> 16) & 0xF;
        let payload16 = (command & 0xFFFF) as u16;

        match short_verb {
            // Set converter format: the write wide enough to need the short
            // form.
            0x2 if nid == 2 => {
                self.dac_format = payload16;
                return 0;
            }
            // Set amplifier gain and mute. The payload says which amplifier
            // (output, bit 15) and which channels (left 13, right 12), then
            // carries mute in bit 7 and the gain step below it.
            0x3 => {
                if nid == 2 && payload16 & (1 << 15) != 0 {
                    for (ch, bit) in [(0, 13), (1, 12)] {
                        if payload16 & (1 << bit) != 0 {
                            self.gain[ch] = (payload16 & 0x7F) as u8;
                            self.mute[ch] = payload16 & 0x80 != 0;
                        }
                    }
                }
                return 0;
            }
            // Get it back: one channel at a time, left if bit 13 is set. The
            // answer is the mute bit and the step — not the word that was
            // last written, which is what this once returned and which a
            // driver reads as a gain it never set.
            0xB => {
                if nid != 2 || payload16 & (1 << 15) == 0 {
                    return 0;
                }
                let ch = usize::from(payload16 & (1 << 13) == 0);
                return u32::from(self.gain[ch]) | (u32::from(self.mute[ch]) << 7);
            }
            _ => {}
        }

        match long_verb {
            // GET_PARAMETER: the questions a driver builds its model from.
            0xF00 => self.parameter(nid, payload8),
            // Connection list: who feeds this node. The pin is fed by the
            // DAC, and that single entry is the wire the whole card hangs on.
            0xF02 => {
                if nid == 3 {
                    2
                } else {
                    0
                }
            }
            // Power state: set and get. The answer carries the setting in
            // both nibbles — "asked for D0, arrived in D0" — because drivers
            // poll until the two agree.
            0x705 => {
                if nid < 4 {
                    self.power[nid] = (payload8 & 0xF) as u8;
                }
                0
            }
            0xF05 => {
                let p = u32::from(*self.power.get(nid).unwrap_or(&0));
                p | (p << 4)
            }
            // Converter stream binding: which stream tag this DAC listens to.
            0x706 => {
                if nid == 2 {
                    self.dac_stream = payload8 as u8;
                }
                0
            }
            0xF06 => u32::from(self.dac_stream),
            // Converter format, the long-form read.
            0xA00 => u32::from(self.dac_format),
            // Pin control: output enable lives here.
            0x707 => {
                if nid == 3 {
                    self.pin_ctl = payload8 as u8;
                }
                0
            }
            0xF07 => u32::from(self.pin_ctl),
            // Configuration default: what the jack is. Line out, on a jack,
            // front of the machine — the string of nibbles a driver turns
            // into "Speakers" in a sound panel.
            0xF1C => {
                if nid == 3 {
                    0x0101_4010
                } else {
                    0
                }
            }
            // Subsystem ID.
            0xF20 => CODEC_ID,
            // Accepted, remembered by nobody: caching of these is the
            // driver's business.
            0x708 | 0x709 | 0x70A | 0x70C | 0x70D | 0x70E | 0x717 | 0x720..=0x723 => 0,
            _ => 0,
        }
    }

    /// GET_PARAMETER, the heart of enumeration.
    fn parameter(&self, nid: usize, param: u32) -> u32 {
        match (nid, param) {
            // Who made this codec: a C-Media CMI9880. It used to be a number
            // nobody makes, to keep vendor drivers away — claiming a Realtek
            // part invites that vendor's driver path, with quirk tables
            // written against real hardware's bugs, and on Windows a vendor
            // package fetched for it that expects the real widget graph. But
            // an unassigned vendor is its own announcement. This part is the
            // one real identity that costs nothing: Linux's driver for it
            // does no more than run the generic parser over the graph, and
            // Windows has only its class driver for it.
            (0, 0x00) => CODEC_ID,
            (0, 0x02) => 0x0010_0100, // revision
            // The root has one function group, node 1. The function group has
            // two widgets, nodes 2 and 3. Count and start node must agree
            // with every answer below — a driver walks exactly this range.
            (0, 0x04) => (1 << 16) | 1,
            (1, 0x04) => (2 << 16) | 2,
            // Node 1 is an *audio* function group; anything else here and the
            // audio driver unbinds.
            (1, 0x05) => 0x01,
            // What the group can play: 44.1 and 48 kHz, sixteen-bit, PCM.
            (1, 0x0A) | (2, 0x0A) => (1 << 17) | (1 << 6) | (1 << 5),
            (1, 0x0B) | (2, 0x0B) => 0x1, // PCM
            // The widgets. Type lives in bits 23:20: 0 is an output
            // converter, 4 is a pin complex. Both are stereo and can be
            // powered down; the pin has a connection list.
            //
            // The converter describes itself rather than leaning on the
            // group's defaults: its own formats (bit 4) and its own
            // amplifier (bits 2 and 3), which is the one volume control this
            // card has. Both widgets used to set the amplifier bit while
            // describing no amplifier at all — no steps, no range, no mute —
            // which is a volume control with nothing behind it. The pin has
            // none, and no longer says it does.
            (2, 0x09) => 1 | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 10),
            (3, 0x09) => (4 << 20) | 1 | (1 << 8) | (1 << 10),
            // The amplifier: it can mute, and runs from the bottom step up
            // to no attenuation in steps of one decibel.
            (2, 0x12) => {
                (1 << 31) | (3 << 16) | (u32::from(AMP_STEPS) << 8) | u32::from(AMP_STEPS)
            }
            // The pin can drive an output. Without this bit the jack is
            // considered input-only and the DAC behind it is unreachable.
            (3, 0x0C) => 1 << 4,
            // The pin is fed by exactly one thing.
            (3, 0x0E) => 1,
            // Everything supports D0 through D3.
            (_, 0x0F) => 0x0F,
            _ => 0,
        }
    }
}

pub struct Hda {
    bdf: u32,
    config: [u32; 64],
    sizing: bool,

    gctl: u32,
    wakeen: u16,
    statests: u16,
    intctl: u32,

    corb_base: u64,
    corb_wp: u16,
    corb_rp: u16,
    corb_ctl: u8,
    rirb_base: u64,
    rirb_wp: u16,
    rirb_ctl: u8,
    rirbsts: u8,
    rintcnt: u16,

    /// The immediate command interface: a one-verb mailbox some drivers use
    /// instead of the rings.
    icoi: u32,
    icii: u32,
    icis: u16,

    dp_base: u64,

    streams: Vec<Stream>,
    codec: Codec,

    /// Set when the guest has rung something that needs the bus: a command
    /// ring doorbell, or a running stream that owes samples.
    kicked: bool,

    sink: Option<Box<dyn AudioSink>>,
    /// Total bytes handed to the sink, for a debug line to point at.
    pub played_bytes: u64,

    born: Instant,
    pic: Option<std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>>,
    irq: u8,
}

impl Hda {
    pub fn new(bdf: u32) -> Self {
        let mut config = [0u32; 64];
        config[0] = VENDOR | (DEVICE << 16);
        config[1] = 0x0000_0006; // memory space, bus master
        config[2] = CLASS_HDA;
        config[4] = DEFAULT_BAR as u32;
        config[11] = crate::pci::BOARD_SUBSYSTEM;
        config[15] = u32::from(DEFAULT_IRQ) | (1 << 8);

        Self {
            bdf,
            config,
            sizing: false,
            gctl: 0,
            wakeen: 0,
            statests: 0,
            intctl: 0,
            corb_base: 0,
            corb_wp: 0,
            corb_rp: 0,
            corb_ctl: 0,
            rirb_base: 0,
            rirb_wp: 0,
            rirb_ctl: 0,
            rirbsts: 0,
            rintcnt: 0,
            icoi: 0,
            icii: 0,
            icis: 0,
            dp_base: 0,
            streams: (0..NUM_STREAMS).map(|_| Stream::default()).collect(),
            codec: Codec::new(),
            kicked: false,
            sink: None,
            played_bytes: 0,
            born: Instant::now(),
            pic: None,
            irq: DEFAULT_IRQ,
        }
    }

    /// Answer as a particular generation's controller. See
    /// [`crate::pci::Identity`].
    pub fn with_identity(mut self, id: crate::pci::Identity) -> Self {
        id.apply(&mut self.config);
        self
    }

    pub fn with_irq(
        mut self,
        pic: std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>,
        irq: u8,
    ) -> Self {
        self.pic = Some(pic);
        self.irq = irq;
        self.config[15] = u32::from(irq) | (1 << 8);
        self
    }

    /// Give the samples somewhere to go. Without one the card still works —
    /// streams run, positions advance, interrupts fire — which is a machine
    /// with the speakers unplugged, not a machine with no sound card.
    pub fn set_sink(&mut self, sink: Box<dyn AudioSink>) {
        self.sink = Some(sink);
    }

    /// Whether the machine should call [`Self::service`]: a doorbell has been
    /// rung, or a stream is running and owes samples at its own pace.
    pub fn wants_service(&self) -> bool {
        self.kicked || self.streams.iter().any(Stream::running)
    }

    /// Act on the rings and move the streams, with a bus in hand.
    pub fn service(&mut self, bus: &mut dyn Bus) {
        self.kicked = false;
        self.run_corb(bus);
        let now = Instant::now();
        for i in 0..self.streams.len() {
            self.advance_stream(bus, i, now);
        }
        self.update_irq();
    }

    /// Consume verbs from the command ring and answer into the response ring.
    fn run_corb(&mut self, bus: &mut dyn Bus) {
        // Both rings have to be running: consuming commands with nowhere to
        // put the answers loses them, and the driver waits forever on a
        // response that was dropped rather than delayed.
        if self.corb_ctl & 0x2 == 0 || self.rirb_ctl & 0x2 == 0 || self.corb_base == 0 {
            return;
        }
        let mut responded = false;
        // Ring size is 256 entries; the wrap is the ring.
        while self.corb_rp != self.corb_wp {
            self.corb_rp = (self.corb_rp + 1) % 256;
            let verb = bus.read32(self.corb_base + u64::from(self.corb_rp) * 4);
            let response = self.codec.verb(verb);
            // `BEEMU_HDADBG`: the conversation a driver builds its picture of
            // the codec from. A driver that dislikes one answer does not say
            // which; it just presents a sound card that plays nothing.
            if beemu_mem::debug_flag!("BEEMU_HDADBG") {
                eprintln!(
                    "beemu: hda verb codec{} nid{} {:#07x} -> {response:#010x}",
                    verb >> 28,
                    (verb >> 20) & 0x7F,
                    verb & 0xF_FFFF
                );
            }

            self.rirb_wp = (self.rirb_wp + 1) % 256;
            let at = self.rirb_base + u64::from(self.rirb_wp) * 8;
            bus.write32(at, response);
            // The extended half carries which codec answered — address zero —
            // and whether it was unsolicited, which ours never is.
            bus.write32(at + 4, 0);
            responded = true;
        }
        if responded && self.rirb_ctl & 0x1 != 0 {
            self.rirbsts |= RIRBSTS_RESPONSE;
        }
    }

    /// Move one stream at its own pace.
    fn advance_stream(&mut self, bus: &mut dyn Bus, idx: usize, now: Instant) {
        let s = &mut self.streams[idx];
        if !s.running() {
            s.last = None;
            return;
        }
        if s.cbl == 0 || s.bdp == 0 {
            return;
        }
        let Some(last) = s.last.replace(now) else {
            // The first tick after starting establishes the clock; the data
            // starts flowing on the next.
            if tracing() {
                eprintln!(
                    "hda {}ms sd{idx} starts: fmt={:#06x} cbl={} lvi={} ctl={:#x} dp={:#x}",
                    trace_ms(), s.fmt, s.cbl, s.lvi, s.ctl, self.dp_base
                );
                let (bdp, lvi) = (s.bdp, u64::from(s.lvi));
                for i in 0..=lvi.min(31) {
                    let e = bdp + i * 16;
                    eprintln!(
                        "hda   entry {i}: addr={:#x} len={} ioc={}",
                        u64::from(bus.read32(e)) | (u64::from(bus.read32(e + 4)) << 32),
                        bus.read32(e + 8),
                        bus.read32(e + 12) & 1
                    );
                }
            }
            return;
        };

        // Exact pacing: carry the remainder in nanosecond-bytes so the rate
        // holds over time instead of drifting by the rounding of every tick.
        let elapsed = now.duration_since(last).as_nanos();
        let rate = u128::from(s.byte_rate());
        let total = elapsed * rate + s.carry_ns_bytes;
        let mut budget = (total / 1_000_000_000) as usize;
        s.carry_ns_bytes = total % 1_000_000_000;
        budget = budget.min(MAX_BURST);
        // Whole frames only, with the odd bytes left owing. A sample cut in
        // half between two passes cannot be scaled by the amplifier — and is
        // not a sample to whatever plays it, either.
        let odd = budget % 4;
        budget -= odd;
        s.carry_ns_bytes += odd as u128 * 1_000_000_000;

        let is_output = idx >= NUM_INPUT;
        let mut moved: Vec<u8> = Vec::new();

        while budget > 0 {
            let s = &self.streams[idx];
            // The descriptor under the cursor: address, length, and whether
            // finishing it should say so.
            let e = s.bdp + (s.entry as u64) * 16;
            let addr = u64::from(bus.read32(e)) | (u64::from(bus.read32(e + 4)) << 32);
            let len = bus.read32(e + 8);
            let ioc = bus.read32(e + 12) & 1 != 0;
            if len == 0 {
                break;
            }
            let left = (len - self.streams[idx].entry_offset) as usize;
            let n = left.min(budget);

            if is_output {
                let start = moved.len();
                moved.resize(start + n, 0);
                bus.read_bytes(addr + u64::from(self.streams[idx].entry_offset), &mut moved[start..]);
            } else {
                // A capture stream with no source records silence, which is a
                // microphone with nothing happening in front of it. Leaving
                // the stream unmoved instead hangs whatever is recording.
                let zeros = vec![0u8; n];
                bus.write_bytes(addr + u64::from(self.streams[idx].entry_offset), &zeros);
            }

            if is_output && tracing() {
                let fresh = &moved[moved.len() - n..];
                self.streams[idx].trace_nonzero += fresh.iter().filter(|&&b| b != 0).count();
            }

            let s = &mut self.streams[idx];
            s.entry_offset += n as u32;
            s.lpib = (s.lpib + n as u32) % s.cbl.max(1);
            budget -= n;

            if s.entry_offset >= len {
                if tracing() {
                    eprintln!(
                        "hda {}ms sd{idx} entry {} done: {len} bytes, {} not zero, ioc={} lpib={}",
                        trace_ms(), s.entry, s.trace_nonzero, u8::from(ioc), s.lpib
                    );
                    s.trace_nonzero = 0;
                }
                s.entry_offset = 0;
                if ioc {
                    // Whether this interrupts is `intsts`' business: it
                    // reads this bit against the stream's enable.
                    s.sts |= SDSTS_BCIS;
                }
                // Past the last valid entry, the list is a ring.
                s.entry = if s.entry >= s.lvi as usize { 0 } else { s.entry + 1 };
            }
        }

        if is_output && !moved.is_empty() {
            self.played_bytes += moved.len() as u64;
            self.codec.amplify(&mut moved);
            if let Some(sink) = &mut self.sink {
                sink.play(&moved);
            }
        }

        // The DMA position buffer: where each stream has reached, written to
        // guest memory for the driver to read without a register access.
        if self.dp_base != 0 {
            let lpib = self.streams[idx].lpib;
            bus.write32(self.dp_base + (idx as u64) * 8, lpib);
        }
    }

    /// What `INTSTS` reads: per-stream bits, the controller bit, and the
    /// global OR — each gated by its enable, because a masked interrupt is
    /// not pending, it is ignored.
    fn intsts(&self) -> u32 {
        // A stream's bit is its own status showing through: pending while
        // "buffer complete" is set and the stream asked to be told, and gone
        // the moment the driver writes that status bit back.
        //
        // It was once a separate flag, set when a buffer finished and never
        // cleared by anything. With the line pulsed that went unnoticed.
        // With the line held as a level it is an interrupt that cannot be
        // acknowledged: the first buffer to finish left the handler running
        // back to back for as long as the stream played — forty million
        // exits, and three seconds of tone taking two minutes to finish.
        let mut v = 0u32;
        for (i, s) in self.streams.iter().enumerate() {
            if s.sts & SDSTS_BCIS != 0 && s.ctl & SDCTL_IOCE != 0 {
                v |= 1 << i;
            }
        }
        v &= self.intctl;
        if self.rirbsts & RIRBSTS_RESPONSE != 0 && self.intctl & INTCTL_CONTROLLER_ENABLE != 0 {
            v |= INTSTS_CONTROLLER;
        }
        if v != 0 && self.intctl & INTCTL_GLOBAL_ENABLE != 0 {
            v |= INTSTS_GLOBAL;
        }
        v
    }

    /// Hold the interrupt line at what `INTSTS` says: asserted while
    /// anything enabled is pending, released when the driver has
    /// acknowledged it.
    ///
    /// A level rather than a pulse, for the reason the network card's is: a
    /// buffer finishing while the driver is still in its handler for the
    /// last one would otherwise raise nothing, and a stream that misses one
    /// buffer-complete interrupt is never refilled again.
    fn update_irq(&mut self) {
        if let Some(pic) = &self.pic {
            pic.borrow_mut()
                .set_line(self.irq, self.intsts() & INTSTS_GLOBAL != 0);
        }
    }

    /// Full controller reset: everything back to power-on except what is
    /// physically attached.
    fn reset(&mut self) {
        let sink = self.sink.take();
        let pic = self.pic.take();
        let irq = self.irq;
        let bdf = self.bdf;
        let played = self.played_bytes;
        *self = Self::new(bdf);
        self.sink = sink;
        self.pic = pic;
        self.irq = irq;
        self.played_bytes = played;
    }

    fn stream_of(offset: u64) -> (usize, u64) {
        let idx = ((offset - STREAM_BASE) / STREAM_STRIDE) as usize;
        (idx, (offset - STREAM_BASE) % STREAM_STRIDE)
    }

    fn stream_read(&self, idx: usize, off: u64) -> u32 {
        let Some(s) = self.streams.get(idx) else { return 0 };
        match off {
            SD_CTL => s.ctl | (u32::from(s.sts) << 24),
            SD_STS => u32::from(s.sts),
            SD_LPIB => s.lpib,
            SD_CBL => s.cbl,
            SD_LVI => u32::from(s.lvi),
            SD_FIFOS => 256,
            SD_FMT => u32::from(s.fmt),
            SD_BDPL => s.bdp as u32,
            SD_BDPU => (s.bdp >> 32) as u32,
            _ => 0,
        }
    }

    fn stream_write(&mut self, idx: usize, off: u64, v: u32, len: u8) {
        let is_output = idx >= NUM_INPUT;
        let Some(s) = self.streams.get_mut(idx) else { return };
        if tracing() {
            eprintln!("hda {}ms sd{idx} write +{off:#04x} = {v:#x} ({len} bytes)", trace_ms());
        }
        match off {
            SD_CTL => {
                let was_running = s.running();
                // Stream reset: everything about the transfer goes back to
                // zero, and the bit reads back set until software clears it —
                // the same handshake as the controller's own reset.
                if v & SDCTL_SRST != 0 {
                    let fmt = s.fmt;
                    *s = Stream {
                        ctl: SDCTL_SRST,
                        fmt,
                        ..Default::default()
                    };
                    return;
                }
                let keep_sts = s.sts;
                s.ctl = v & 0x00FF_FFFF;
                s.sts = if len == 4 { keep_sts & !((v >> 24) as u8) } else { keep_sts };
                if !was_running && s.running() {
                    s.sts |= SDSTS_FIFORDY;
                    s.last = None;
                    if is_output {
                        let (rate, bits, chans) = (s.rate_hz(), s.bits(), s.channels());
                        if let Some(sink) = &mut self.sink {
                            sink.start(rate, bits, chans);
                        }
                    }
                    self.kicked = true;
                } else if was_running && !s.running() {
                    s.sts &= !SDSTS_FIFORDY;
                    if is_output {
                        if let Some(sink) = &mut self.sink {
                            sink.stop();
                        }
                    }
                }
            }
            SD_STS => s.sts &= !(v as u8),
            SD_CBL => s.cbl = v,
            SD_LVI => s.lvi = v as u16,
            SD_FMT => s.fmt = v as u16,
            SD_BDPL => s.bdp = (s.bdp & !0xFFFF_FFFF) | u64::from(v & !0x7F),
            SD_BDPU => s.bdp = (s.bdp & 0xFFFF_FFFF) | (u64::from(v) << 32),
            _ => {}
        }
    }
}

impl Mmio for Hda {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        if tracing() {
            // Each register and width a driver reads, once: which of them
            // it reads at all is the question, and it reads them constantly.
            static SEEN: std::sync::Mutex<Vec<(u64, u8)>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&(offset, len)) {
                seen.push((offset, len));
                eprintln!("hda {}ms first read of +{offset:#06x} ({len} bytes)", trace_ms());
            }
        }
        // The aliases. The link positions and the wall clock are repeated
        // two pages up, where an operating system can map them into a
        // program without mapping the controls beside them — and where
        // Windows' driver reads a stream's position from. Unanswered, they
        // read zero: the stream was always at the start of its buffer as
        // far as Windows could tell, so it filled the same half of the
        // buffer every time and never the other, and what was heard was ten
        // milliseconds of sound and ten of silence, a hundred times a
        // second.
        if offset == ALIAS_BASE + REG_WALCLK {
            return self.mmio_read(REG_WALCLK, len);
        }
        let alias = ALIAS_BASE + STREAM_BASE;
        if offset >= alias && offset < alias + NUM_STREAMS as u64 * STREAM_STRIDE {
            let (idx, off) = Self::stream_of(offset - ALIAS_BASE);
            return match off {
                SD_LPIB => u64::from(self.stream_read(idx, SD_LPIB)),
                _ => 0,
            };
        }
        if offset >= STREAM_BASE && offset < STREAM_BASE + NUM_STREAMS as u64 * STREAM_STRIDE {
            let (idx, off) = Self::stream_of(offset);
            // Sub-register reads land on their own offsets: the status byte
            // and the format word are read narrow by every driver.
            return match (off, len) {
                (SD_STS, 1) => u64::from(self.stream_read(idx, SD_STS) as u8),
                (SD_LVI, 2) | (SD_FMT, 2) | (SD_FIFOS, 2) => {
                    u64::from(self.stream_read(idx, off) as u16)
                }
                _ => u64::from(self.stream_read(idx, off)),
            };
        }
        let v: u64 = match offset {
            REG_GCAP => u64::from((NUM_OUTPUT as u32) << 12 | (NUM_INPUT as u32) << 8 | 1),
            REG_VMIN => 0,
            REG_VMAJ => 1,
            // How much the link can carry in each direction per frame, in
            // sixteen-bit words: sixty out and twenty-nine in, which is what
            // a single data line at 48 kHz frames holds.
            //
            // These read zero for a long time, and zero is not "unspecified",
            // it is "none". Windows adds up what a stream needs against this
            // before it allocates one, found no room for anything, and
            // refused every stream without touching a stream register or
            // sending the codec a format. The endpoint appeared, reported
            // itself working, and had no format at all — so every attempt to
            // play failed with "unsupported format", for a card whose formats
            // were never the problem.
            REG_OUTPAY => 0x3C,
            REG_INPAY => 0x1D,
            REG_GCTL => u64::from(self.gctl),
            REG_WAKEEN => u64::from(self.wakeen),
            REG_STATESTS => u64::from(self.statests),
            REG_INTCTL => u64::from(self.intctl),
            REG_INTSTS => u64::from(self.intsts()),
            // The wall clock: a free-running 24 MHz counter drivers use to
            // measure link time. Derived from the host's clock, which is what
            // it is on real hardware too.
            REG_WALCLK => {
                u64::from((self.born.elapsed().as_nanos() * 24 / 1000) as u32)
            }
            REG_CORBLBASE => u64::from(self.corb_base as u32),
            REG_CORBUBASE => u64::from((self.corb_base >> 32) as u32),
            REG_CORBWP => u64::from(self.corb_wp),
            REG_CORBRP => u64::from(self.corb_rp),
            REG_CORBCTL => u64::from(self.corb_ctl),
            REG_CORBSIZE => 0x42, // 256 entries, and only that size supported
            REG_RIRBLBASE => u64::from(self.rirb_base as u32),
            REG_RIRBUBASE => u64::from((self.rirb_base >> 32) as u32),
            REG_RIRBWP => u64::from(self.rirb_wp),
            REG_RINTCNT => u64::from(self.rintcnt),
            REG_RIRBCTL => u64::from(self.rirb_ctl),
            REG_RIRBSTS => u64::from(self.rirbsts),
            REG_RIRBSIZE => 0x42,
            REG_ICOI => u64::from(self.icoi),
            REG_ICII => u64::from(self.icii),
            REG_ICIS => u64::from(self.icis),
            REG_DPLBASE => u64::from(self.dp_base as u32 | u32::from(self.dp_base != 0)),
            REG_DPUBASE => u64::from((self.dp_base >> 32) as u32),
            _ => 0,
        };
        // Narrow reads of wide registers take their slice; the registers
        // above are stored at their natural width already.
        v & match len {
            1 => 0xFF,
            2 => 0xFFFF,
            _ => 0xFFFF_FFFF,
        }
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        let v = val as u32;
        if offset >= STREAM_BASE && offset < STREAM_BASE + NUM_STREAMS as u64 * STREAM_STRIDE {
            let (idx, off) = Self::stream_of(offset);
            // Byte writes into the middle of the control register are how
            // drivers set the stream tag without touching the run bit.
            if off == 2 && len == 1 {
                let s = &mut self.streams[idx];
                s.ctl = (s.ctl & 0x00FFFF) | (v << 16);
            } else if off == SD_STS && len == 1 {
                self.stream_write(idx, SD_STS, v, 1);
            } else {
                self.stream_write(idx, off, v, len);
            }
            // Acknowledging a stream's status is what lets the line go.
            self.update_irq();
            return;
        }
        match offset {
            REG_GCTL => {
                if v & GCTL_CRST == 0 {
                    self.reset();
                    self.update_irq();
                    return;
                }
                if self.gctl & GCTL_CRST == 0 {
                    // Coming out of reset is when codecs announce themselves:
                    // the state-change bit is how a driver learns address
                    // zero has something on it. Without this it enumerates
                    // nothing and unloads.
                    self.statests |= 1;
                }
                self.gctl = v;
            }
            REG_WAKEEN => self.wakeen = v as u16,
            REG_STATESTS => self.statests &= !(v as u16),
            REG_INTCTL => self.intctl = v,
            REG_INTSTS => {}
            REG_CORBLBASE => self.corb_base = (self.corb_base & !0xFFFF_FFFF) | u64::from(v & !0x7F),
            REG_CORBUBASE => self.corb_base = (self.corb_base & 0xFFFF_FFFF) | (u64::from(v) << 32),
            REG_CORBWP => {
                self.corb_wp = (v as u16) & 0xFF;
                self.kicked = true;
            }
            REG_CORBRP => {
                // The reset handshake: write the bit, read it back set, write
                // it clear. The pointer itself goes to zero.
                if v & 0x8000 != 0 {
                    self.corb_rp = 0x8000;
                } else {
                    self.corb_rp = 0;
                }
            }
            // Starting a ring is a doorbell too. Windows queues its first
            // verbs, advances the write pointer, and only then sets the run
            // bit — so the pointer write finds the ring stopped and does
            // nothing, and unless the run bit looks again the verbs sit there
            // unanswered. The driver waited, saw no response, shut the
            // controller down and reported a sound card with no codec on it.
            REG_CORBCTL => {
                self.corb_ctl = v as u8;
                self.kicked = true;
            }
            REG_RIRBLBASE => self.rirb_base = (self.rirb_base & !0xFFFF_FFFF) | u64::from(v & !0x7F),
            REG_RIRBUBASE => self.rirb_base = (self.rirb_base & 0xFFFF_FFFF) | (u64::from(v) << 32),
            REG_RIRBWP => {
                if v & 0x8000 != 0 {
                    self.rirb_wp = 0;
                }
            }
            REG_RINTCNT => self.rintcnt = v as u16,
            REG_RIRBCTL => {
                self.rirb_ctl = v as u8;
                // The same, from the other side: answers need both rings.
                self.kicked = true;
            }
            REG_RIRBSTS => self.rirbsts &= !(v as u8),
            // The immediate interface: one verb in, one response out, no
            // memory involved — which is why it can answer inside the write.
            REG_ICOI => self.icoi = v,
            REG_ICIS => {
                if v & u32::from(ICIS_BUSY) != 0 {
                    self.icii = self.codec.verb(self.icoi);
                    self.icis = ICIS_VALID;
                }
                if v & u32::from(ICIS_VALID) != 0 {
                    self.icis &= !ICIS_VALID;
                }
            }
            REG_DPLBASE => {
                self.dp_base = if v & 1 != 0 {
                    (self.dp_base & !0xFFFF_FFFF) | u64::from(v & !0x7F)
                } else {
                    0
                };
            }
            REG_DPUBASE => self.dp_base = (self.dp_base & 0xFFFF_FFFF) | (u64::from(v) << 32),
            _ => {}
        }
        // Whatever was written may have acknowledged or masked something.
        self.update_irq();
    }
}

impl PciDevice for Hda {
    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset / 4) as usize;
        if i == 4 && self.sizing {
            return !(BAR_LEN as u32 - 1);
        }
        self.config.get(i).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let i = (offset / 4) as usize;
        match i {
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0xFFFF),
            4 => self.sizing = val == 0xFFFF_FFFF,
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "hda"
    }
}

/// The controller as PCI enumeration sees it, sharing one model with the bus.
pub struct HdaPci(pub std::rc::Rc<std::cell::RefCell<Hda>>);

impl PciDevice for HdaPci {
    fn config_read(&self, offset: u8) -> u32 {
        self.0.borrow().config_read(offset)
    }
    fn config_write(&mut self, offset: u8, val: u32) {
        self.0.borrow_mut().config_write(offset, val);
    }
    fn bdf(&self) -> u32 {
        self.0.borrow().bdf()
    }
    fn name(&self) -> &str {
        "hda"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beemu_mem::PhysBus;

    fn controller() -> Hda {
        Hda::new(6 << 11)
    }

    /// Ask the codec one verb through the immediate interface.
    fn ask(c: &mut Hda, nid: u32, verb: u32, payload: u32) -> u32 {
        c.mmio_write(REG_ICOI, 4, u64::from((nid << 20) | (verb << 8) | payload));
        c.mmio_write(REG_ICIS, 2, u64::from(ICIS_BUSY));
        assert_ne!(
            c.mmio_read(REG_ICIS, 2) as u16 & ICIS_VALID,
            0,
            "the response is marked valid"
        );
        c.mmio_read(REG_ICII, 4) as u32
    }

    /// The class code is the whole of what makes an OS load a sound driver.
    #[test]
    fn it_is_an_hd_audio_controller() {
        let c = controller();
        assert_eq!(c.config_read(8), CLASS_HDA);
        assert_eq!(c.mmio_read(REG_GCAP, 2), (4 << 12) | (4 << 8) | 1);
        assert_eq!(c.mmio_read(REG_VMAJ, 1), 1, "HDA 1.0");
    }

    /// The link has room for streams, and says so. Zero here is a card on
    /// which no stream can ever be allocated, however sound the rest is.
    #[test]
    fn the_link_reports_room_for_streams() {
        let c = controller();
        assert_eq!(c.mmio_read(REG_OUTPAY, 2), 0x3C, "sixty words out per frame");
        assert_eq!(c.mmio_read(REG_INPAY, 2), 0x1D, "twenty-nine in");
    }

    /// The converter has a real amplifier: what is set is what is read back,
    /// a channel at a time, and it changes the samples.
    #[test]
    fn the_amplifier_holds_its_setting_and_scales_the_samples() {
        let mut codec = Codec::new();
        let ask = |c: &mut Codec, nid: u32, verb: u32| c.verb((nid << 20) | verb);
        assert_ne!(ask(&mut codec, 2, 0xF0009) & (1 << 2), 0, "the DAC has an output amp");
        assert_eq!(ask(&mut codec, 3, 0xF0009) & (1 << 2), 0, "the pin has none");
        let caps = ask(&mut codec, 2, 0xF0012);
        assert_ne!(caps & (1 << 31), 0, "it can mute");
        assert_eq!((caps >> 8) & 0x7F, u32::from(AMP_STEPS), "and has a range");

        // Unity to begin with: samples pass through untouched.
        let mut pcm = 1000i16.to_le_bytes().repeat(2);
        codec.amplify(&mut pcm);
        assert_eq!(i16::from_le_bytes([pcm[0], pcm[1]]), 1000);

        // Left down twenty decibels, right muted.
        ask(&mut codec, 2, 0x30000 | 0xA000 | u32::from(AMP_STEPS - 20));
        ask(&mut codec, 2, 0x30000 | 0x9000 | 0x80);
        assert_eq!(ask(&mut codec, 2, 0xB0000 | 0xA000), u32::from(AMP_STEPS - 20));
        assert_eq!(ask(&mut codec, 2, 0xB0000 | 0x8000) & 0x80, 0x80, "right reads muted");
        codec.amplify(&mut pcm);
        assert_eq!(i16::from_le_bytes([pcm[0], pcm[1]]), 100, "a tenth of the amplitude");
        assert_eq!(i16::from_le_bytes([pcm[2], pcm[3]]), 0, "and silence on the right");
    }

    /// A stream's interrupt is its status showing through, so acknowledging
    /// the status is what ends it. A flag kept apart from the status could
    /// not be acknowledged at all once the line was held as a level.
    #[test]
    fn acknowledging_a_stream_ends_its_interrupt() {
        let mut c = controller();
        c.mmio_write(REG_GCTL, 4, u64::from(GCTL_CRST));
        c.mmio_write(REG_INTCTL, 4, 0xC000_0000 | (1 << NUM_INPUT));
        let out = NUM_INPUT;
        c.streams[out].ctl = SDCTL_IOCE;
        c.streams[out].sts |= SDSTS_BCIS;
        assert_ne!(c.intsts() & INTSTS_GLOBAL, 0, "a finished buffer interrupts");
        let sd = STREAM_BASE + out as u64 * STREAM_STRIDE;
        c.mmio_write(sd + SD_STS, 1, u64::from(SDSTS_BCIS));
        assert_eq!(c.intsts(), 0, "and writing the bit back clears it");
    }

    /// Coming out of reset is when the codec announces itself. A driver reads
    /// the state-change register to learn address zero answers; without that
    /// bit it enumerates nothing and unloads.
    #[test]
    fn leaving_reset_announces_the_codec() {
        let mut c = controller();
        assert_eq!(c.mmio_read(REG_STATESTS, 2), 0);
        c.mmio_write(REG_GCTL, 4, u64::from(GCTL_CRST));
        assert_eq!(c.mmio_read(REG_GCTL, 4) as u32 & GCTL_CRST, GCTL_CRST);
        assert_eq!(c.mmio_read(REG_STATESTS, 2), 1, "codec zero is present");

        // Acknowledged by writing one, like every status register.
        c.mmio_write(REG_STATESTS, 2, 1);
        assert_eq!(c.mmio_read(REG_STATESTS, 2), 0);
    }

    /// The command ring pointer reset is a handshake: write the bit, see it
    /// set, clear it, see it clear. Drivers poll both halves and give up on
    /// the controller if either never happens.
    #[test]
    fn the_corb_pointer_reset_handshake_completes() {
        let mut c = controller();
        c.mmio_write(REG_CORBRP, 2, 0x8000);
        assert_ne!(c.mmio_read(REG_CORBRP, 2) & 0x8000, 0, "set while resetting");
        c.mmio_write(REG_CORBRP, 2, 0);
        assert_eq!(c.mmio_read(REG_CORBRP, 2), 0, "and clear after");
    }

    /// A verb through the rings: the driver writes a command, rings the
    /// doorbell, and the response appears in its memory with the write
    /// pointer advanced and the interrupt flagged.
    #[test]
    fn a_verb_travels_the_rings() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        c.mmio_write(REG_GCTL, 4, 1);
        c.mmio_write(REG_CORBLBASE, 4, 0x1000);
        c.mmio_write(REG_RIRBLBASE, 4, 0x2000);
        c.mmio_write(REG_CORBCTL, 1, 0x2);
        c.mmio_write(REG_RIRBCTL, 1, 0x3); // run, interrupt on response

        // GET_PARAMETER(VENDOR_ID) on the root node, in entry one.
        bus.write32(0x1004, 0xF00 << 8);
        c.mmio_write(REG_CORBWP, 2, 1);
        assert!(c.wants_service(), "the doorbell was rung");
        c.service(&mut bus);

        assert_eq!(c.mmio_read(REG_CORBRP, 2), 1, "the command was consumed");
        assert_eq!(c.mmio_read(REG_RIRBWP, 2), 1, "the response was produced");
        assert_eq!(bus.read32(0x2008), CODEC_ID, "and it is the vendor id");
        assert_eq!(bus.read32(0x200C), 0, "from codec zero, solicited");
        assert_ne!(
            c.mmio_read(REG_RIRBSTS, 1) as u8 & RIRBSTS_RESPONSE,
            0,
            "with the response interrupt flagged"
        );
    }

    /// The codec graph is coherent: the counts agree with the nodes behind
    /// them, the pin connects to the DAC, and the jack says what it is. This
    /// is the walk both generic parsers do, and any answer out of place means
    /// no sound card.
    #[test]
    fn the_codec_graph_is_coherent() {
        let mut c = controller();
        assert_eq!(ask(&mut c, 0, 0xF00, 0x04), (1 << 16) | 1, "root: one group");
        assert_eq!(ask(&mut c, 1, 0xF00, 0x05) & 0xFF, 1, "an audio group");
        assert_eq!(ask(&mut c, 1, 0xF00, 0x04), (2 << 16) | 2, "two widgets");

        let dac = ask(&mut c, 2, 0xF00, 0x09);
        assert_eq!((dac >> 20) & 0xF, 0, "node two converts output");
        assert_eq!(dac & 1, 1, "in stereo");

        let pin = ask(&mut c, 3, 0xF00, 0x09);
        assert_eq!((pin >> 20) & 0xF, 4, "node three is a pin");
        assert_eq!(ask(&mut c, 3, 0xF00, 0x0E), 1, "fed by one thing");
        assert_eq!(ask(&mut c, 3, 0xF02, 0), 2, "which is the DAC");
        assert_ne!(ask(&mut c, 3, 0xF00, 0x0C) & (1 << 4), 0, "and it can drive out");
        assert_eq!(ask(&mut c, 3, 0xF1C, 0), 0x0101_4010, "a line-out jack");
    }

    /// Power states echo back settled: drivers poll until "asked for" and
    /// "arrived in" agree, and a codec that never settles is never used.
    #[test]
    fn power_states_settle_immediately() {
        let mut c = controller();
        ask(&mut c, 1, 0x705, 0); // D0
        assert_eq!(ask(&mut c, 1, 0xF05, 0), 0, "in D0, arrived");
        ask(&mut c, 2, 0x705, 3); // D3
        assert_eq!(ask(&mut c, 2, 0xF05, 0), 3 | (3 << 4), "in D3, arrived");
    }

    /// Set an output stream up the way a driver does: descriptor list of two
    /// buffers in guest memory, format, then run.
    fn start_stream(bus: &mut PhysBus, c: &mut Hda, fmt: u16) {
        let sd = STREAM_BASE + (NUM_INPUT as u64) * STREAM_STRIDE; // first output
        for (i, addr) in [0x4000u32, 0x5000].iter().enumerate() {
            let e = 0x3000 + i as u64 * 16;
            bus.write32(e, *addr);
            bus.write32(e + 4, 0);
            bus.write32(e + 8, 0x1000); // each buffer one page
            bus.write32(e + 12, 1); // interrupt on completion
        }
        c.mmio_write(sd + SD_BDPL, 4, 0x3000);
        c.mmio_write(sd + SD_CBL, 4, 0x2000);
        c.mmio_write(sd + SD_LVI, 2, 1);
        c.mmio_write(sd + SD_FMT, 2, u64::from(fmt));
        c.mmio_write(REG_INTCTL, 4, u64::from(INTCTL_GLOBAL_ENABLE | (1 << NUM_INPUT)));
        c.mmio_write(sd + SD_CTL, 4, u64::from(SDCTL_RUN | SDCTL_IOCE));
    }

    /// A sink that records what it was given.
    struct Recorder(std::rc::Rc<std::cell::RefCell<(Vec<u8>, u32)>>);
    impl AudioSink for Recorder {
        fn start(&mut self, rate: u32, _bits: u8, _chans: u8) {
            self.0.borrow_mut().1 = rate;
        }
        fn play(&mut self, pcm: &[u8]) {
            self.0.borrow_mut().0.extend_from_slice(pcm);
        }
        fn stop(&mut self) {}
    }

    /// Drive the stream by explicit clock steps, so the test owns time.
    fn tick(c: &mut Hda, bus: &mut PhysBus, idx: usize, ns: u128) {
        let now = Instant::now();
        // Establish or advance the stream's clock by force: tests must not
        // sleep to make time pass.
        c.streams[idx].last = Some(now - std::time::Duration::from_nanos(ns as u64));
        c.advance_stream(bus, idx, now);
        c.update_irq();
    }

    /// Samples move from guest memory to the sink at the format's own rate,
    /// the position register follows, and finishing a flagged buffer raises
    /// the interrupt the driver schedules by.
    #[test]
    fn a_running_stream_plays_guest_memory_at_its_own_pace() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        let record = std::rc::Rc::new(std::cell::RefCell::new((Vec::new(), 0u32)));
        c.set_sink(Box::new(Recorder(record.clone())));

        // Recognisable samples in the first buffer.
        let pattern: Vec<u8> = (0..0x1000).map(|i| (i % 253) as u8).collect();
        bus.write_bytes(0x4000, &pattern);

        // 48 kHz, 16-bit, stereo: 192000 bytes a second.
        start_stream(&mut bus, &mut c, 0x0011);
        assert_eq!(record.borrow().1, 48_000, "the sink was told the rate");

        // One hundredth of a second is exactly 1920 bytes.
        let out = NUM_INPUT;
        tick(&mut c, &mut bus, out, 10_000_000);
        assert_eq!(record.borrow().0.len(), 1920, "paced, not dumped");
        assert_eq!(&record.borrow().0[..64], &pattern[..64], "and the guest's bytes");
        assert_eq!(c.streams[out].lpib, 1920, "the position followed");
        // And in the copy two pages up, which is where Windows reads it.
        // That copy answering zero is a stream that never leaves the start
        // of its buffer: Windows refilled one half of it for ever and the
        // other half played as silence.
        let sd = STREAM_BASE + out as u64 * STREAM_STRIDE;
        assert_eq!(c.mmio_read(ALIAS_BASE + sd + SD_LPIB, 4), 1920, "the alias follows too");
        assert_eq!(c.mmio_read(ALIAS_BASE + sd + SD_CBL, 4), 0, "and is of the position alone");

        // Enough further time to finish the first buffer and raise its
        // completion interrupt.
        tick(&mut c, &mut bus, out, 20_000_000);
        assert_ne!(c.streams[out].sts & SDSTS_BCIS, 0, "buffer complete");
        assert_ne!(
            c.mmio_read(REG_INTSTS, 4) as u32 & (1 << out),
            0,
            "the stream's interrupt is pending"
        );
        assert_ne!(
            c.mmio_read(REG_INTSTS, 4) as u32 & INTSTS_GLOBAL,
            0,
            "and the global bit says so"
        );
    }

    /// The descriptor list is a ring: past the last valid entry it starts
    /// over, and the position wraps at the buffer length. This is how audio
    /// plays forever out of finite memory.
    #[test]
    fn the_descriptor_list_wraps() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        start_stream(&mut bus, &mut c, 0x0011);
        let out = NUM_INPUT;
        // Fifty milliseconds is 9600 bytes: through both 4096-byte buffers
        // and 1408 into the ring's second lap.
        tick(&mut c, &mut bus, out, 50_000_000);
        assert_eq!(c.streams[out].lpib, 9600 - 0x2000, "wrapped at the cyclic length");
        assert_eq!(c.streams[out].entry, 0, "back on the first descriptor");
        assert_eq!(c.streams[out].entry_offset, 9600 - 0x2000);
    }

    /// A capture stream with no source records silence rather than stopping:
    /// leaving it unmoved hangs whatever is recording.
    #[test]
    fn a_capture_stream_records_silence() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        // Poison the buffer so silence is distinguishable from "untouched".
        bus.write_bytes(0x4000, &[0xAAu8; 0x1000]);
        let sd = STREAM_BASE; // first input stream
        bus.write32(0x3000, 0x4000);
        bus.write32(0x3008, 0x1000);
        c.mmio_write(sd + SD_BDPL, 4, 0x3000);
        c.mmio_write(sd + SD_CBL, 4, 0x1000);
        c.mmio_write(sd + SD_LVI, 2, 0);
        c.mmio_write(sd + SD_FMT, 2, 0x0011);
        c.mmio_write(sd + SD_CTL, 4, u64::from(SDCTL_RUN));

        tick(&mut c, &mut bus, 0, 10_000_000);
        let mut got = [0u8; 16];
        bus.read_bytes(0x4000, &mut got);
        assert_eq!(got, [0u8; 16], "the microphone hears nothing");
        assert_eq!(c.streams[0].lpib, 1920, "but time passes");
    }

    /// The pace comes from the format. Twenty-four bit audio lives in
    /// four-byte containers — pacing by sample width would play it at
    /// three-quarter speed, which is the kind of wrong a listener hears
    /// before a test does.
    #[test]
    fn the_pace_comes_from_the_container_not_the_sample() {
        let mut s = Stream {
            fmt: 0x0031, // 48 kHz, 24-bit, stereo
            ..Default::default()
        };
        assert_eq!(s.byte_rate(), 48_000 * 4 * 2, "four-byte containers");
        s.fmt = 0x4011; // 44.1 kHz, 16-bit, stereo
        assert_eq!(s.byte_rate(), 44_100 * 2 * 2);
        assert_eq!(s.rate_hz(), 44_100);
    }

    /// Stopping the stream tells the sink; a sink left running plays the
    /// tail of a buffer forever.
    #[test]
    fn stopping_a_stream_stops_the_sink() {
        struct Flag(std::rc::Rc<std::cell::Cell<bool>>);
        impl AudioSink for Flag {
            fn start(&mut self, _: u32, _: u8, _: u8) {}
            fn play(&mut self, _: &[u8]) {}
            fn stop(&mut self) {
                self.0.set(true);
            }
        }
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        let stopped = std::rc::Rc::new(std::cell::Cell::new(false));
        c.set_sink(Box::new(Flag(stopped.clone())));
        start_stream(&mut bus, &mut c, 0x0011);
        let sd = STREAM_BASE + (NUM_INPUT as u64) * STREAM_STRIDE;
        c.mmio_write(sd + SD_CTL, 4, 0);
        assert!(stopped.get());
    }

    /// A full reset forgets everything but keeps what is physically attached
    /// — the sink is the speakers, and a reset does not unplug them.
    #[test]
    fn reset_forgets_state_but_not_the_speakers() {
        let mut c = controller();
        c.set_sink(Box::new(Recorder(Default::default())));
        c.mmio_write(REG_GCTL, 4, 1);
        c.mmio_write(REG_CORBLBASE, 4, 0x1000);
        c.mmio_write(REG_GCTL, 4, 0); // back into reset
        assert_eq!(c.mmio_read(REG_CORBLBASE, 4), 0, "the ring is forgotten");
        assert_eq!(c.mmio_read(REG_GCTL, 4) as u32 & GCTL_CRST, 0, "and it reads in reset");
        assert!(c.sink.is_some(), "the speakers are still attached");
    }
}
