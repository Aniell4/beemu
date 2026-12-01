//! A TPM 2.0, as the chipset's firmware TPM presents it.
//!
//! Every board of this family has one: Intel's Platform Trust Technology, a
//! TPM that runs inside the chipset's management engine and answers through
//! the Command Response Buffer interface — a page of registers at 0xFED40000
//! with a buffer in it. Software writes a command into the buffer, sets a
//! start bit, waits for the bit to clear, and reads the response from the
//! same buffer. Linux binds `tpm_crb` to it and Windows its in-box TPM
//! driver; both find it through ACPI, as `MSFT0101`, because nothing about it
//! can be probed.
//!
//! The interface is modelled here. What answers the commands is not: a TPM
//! is a cryptographic engine with a manufacturing process behind it, and the
//! engine comes from `swtpm` (see [`swtpm`]), which is to this device what
//! the tap is to the network card — the far side of the wire.
//!
//! Commands run on a thread of their own. Some take real time — generating
//! an RSA key is a second or more — and a real TPM is busy for that long
//! while the processor polls its start bit. Run in the register write, the
//! same command would freeze the virtual processor instead, timers and all.

pub mod log;
pub mod swtpm;

use beemu_mem::Mmio;
use std::cell::RefCell;
use std::io;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

/// Where the interface answers, and how much of it there is. Only locality
/// zero is fitted, which is the only locality an operating system uses.
pub const CRB_BASE: u64 = 0xFED4_0000;
pub const CRB_LEN: u64 = 0x1000;
/// The control area: what the ACPI table points at, and where a driver
/// finds everything else.
pub const CONTROL_AREA: u64 = CRB_BASE + REG_CTRL_REQ;
/// The command and response buffer, which are the same buffer.
const BUFFER_AT: u64 = 0x80;
pub const BUFFER_LEN: usize = (CRB_LEN - BUFFER_AT) as usize;

const REG_LOC_STATE: u64 = 0x00;
const REG_LOC_CTRL: u64 = 0x08;
const REG_LOC_STS: u64 = 0x0C;
const REG_INTF_ID: u64 = 0x30;
const REG_INTF_ID2: u64 = 0x34;
const REG_CTRL_REQ: u64 = 0x40;
const REG_CTRL_STS: u64 = 0x44;
const REG_CTRL_CANCEL: u64 = 0x48;
const REG_CTRL_START: u64 = 0x4C;
const REG_CMD_SIZE: u64 = 0x58;
const REG_CMD_LADDR: u64 = 0x5C;
const REG_CMD_HADDR: u64 = 0x60;
const REG_RSP_SIZE: u64 = 0x64;
const REG_RSP_ADDR: u64 = 0x68;
const REG_RSP_ADDR_HIGH: u64 = 0x6C;

/// `LOC_STATE`: the establishment flag (set: no dynamic launch has happened,
/// which is how a machine that has never run one reads), whether locality
/// zero is ours, and that the register says anything at all.
const LOC_STATE_ESTABLISHED: u32 = 1 << 0;
const LOC_STATE_ASSIGNED: u32 = 1 << 1;
const LOC_STATE_VALID: u32 = 1 << 7;
const LOC_CTRL_REQUEST: u32 = 1 << 0;
const LOC_CTRL_RELINQUISH: u32 = 1 << 1;
const LOC_STS_GRANTED: u32 = 1 << 0;
const CTRL_REQ_READY: u32 = 1 << 0;
const CTRL_REQ_IDLE: u32 = 1 << 1;
const CTRL_STS_IDLE: u32 = 1 << 1;
const CTRL_START: u32 = 1 << 0;

/// What the interface says it is, as the firmware TPM on an Intel 500-series
/// board reads: a CRB interface with several localities and idle bypass, and
/// Intel's vendor number with the part's own device number.
const INTF_ID: u32 = 0x0008_4311;
const INTF_ID2: u32 = 0xA13A_8086;

/// TPM_RC_FAILURE: what a TPM says when it cannot do anything at all.
const RC_FAILURE: u32 = 0x101;

/// A TPM's engine: give it a command, get its response.
pub trait Backend: Send {
    fn execute(&mut self, command: &[u8]) -> io::Result<Vec<u8>>;
}

/// The answer a TPM gives when it has failed, for every command.
pub fn failure_response() -> Vec<u8> {
    let mut r = Vec::with_capacity(10);
    r.extend_from_slice(&0x8001u16.to_be_bytes());
    r.extend_from_slice(&10u32.to_be_bytes());
    r.extend_from_slice(&RC_FAILURE.to_be_bytes());
    r
}

/// The response code of a response.
pub fn response_code(response: &[u8]) -> u32 {
    response
        .get(6..10)
        .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
        .unwrap_or(RC_FAILURE)
}

/// What the TPM says about its maker, where that is not what the engine
/// says.
///
/// The engine is a software TPM and it says so in exactly the place anyone
/// asking looks first: the fixed properties, which read "IBM", "SW TPM".
/// Windows prints them in its TPM console and on the Security page; Linux in
/// `tpm2_getcap`. So the answers to that one question are those of the part
/// the board carries. Everything else the engine answers itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// Property number and value, for the properties answered here.
    pub properties: Vec<(u32, u32)>,
    /// The algorithms the TPM says it implements, with their attributes, in
    /// order.
    pub algorithms: Vec<(u16, u32)>,
}

/// What the firmware TPM of an Intel 400/500-series board implements, as one
/// answers TPM2_GetCapability(TPM_CAP_ALGS) — read from the host's own:
/// thirty algorithms, among them SM3 and SM4 but not Camellia, 3DES or
/// SHA-512.
///
/// The software TPM behind this one implements more, and its list as it
/// stands is the default of the library it is built on. Detectors keep that
/// list and compare: a TPM that answers with exactly it is a software TPM,
/// which on a desktop means a virtual machine.
const INTEL_PTT_ALGORITHMS: [(u16, u32); 30] = [
    (0x0001, 0x9), (0x0004, 0x4), (0x0005, 0x104), (0x0006, 0x2), (0x0007, 0x404),
    (0x0008, 0x30C), (0x000A, 0x6), (0x000B, 0x4), (0x000C, 0x4), (0x0012, 0x4),
    (0x0013, 0x2), (0x0014, 0x101), (0x0015, 0x201), (0x0016, 0x101), (0x0017, 0x201),
    (0x0018, 0x501), (0x0019, 0x401), (0x001A, 0x101), (0x001B, 0x501), (0x001C, 0x101),
    (0x0020, 0x404), (0x0022, 0x404), (0x0023, 0x9), (0x0025, 0x8), (0x003F, 0x102),
    (0x0040, 0x202), (0x0041, 0x202), (0x0042, 0x202), (0x0043, 0x202), (0x0044, 0x202),
];

/// The properties an identity covers: the specification revision and date,
/// the manufacturer, the four vendor strings, the vendor's TPM type and the
/// two firmware version words.
const IDENTITY_PROPERTIES: std::ops::RangeInclusive<u32> = 0x102..=0x10C;

impl Identity {
    /// The firmware TPM of Intel's 500-series chipset, as one reports itself:
    /// manufacturer "INTC", the platform's code name as its vendor string,
    /// specification revision 1.38 of 2019, firmware 600.7.
    pub fn intel_ptt() -> Self {
        Self {
            properties: vec![
                (0x102, 0x8A),        // revision 1.38
                (0x103, 0x12F),       // day of year
                (0x104, 0x7E3),       // year
                (0x105, u32::from_be_bytes(*b"INTC")),
                (0x106, u32::from_be_bytes(*b"TGL\0")),
                (0x107, 0),
                (0x108, 0),
                (0x109, 0),
                (0x10A, 0),           // vendor TPM type
                (0x10B, 0x0258_0007), // firmware 600.7
                (0x10C, 0),
            ],
            algorithms: INTEL_PTT_ALGORITHMS.to_vec(),
        }
    }

    /// The host's own TPM, where it can be asked, so that a machine whose
    /// board and chipset follow the host's has the host's TPM as well. Only
    /// the identifying properties are read; nothing else of the host's TPM
    /// is touched. Falls back to [`Identity::intel_ptt`] when the host has
    /// no TPM, one that is not Intel's, or one this user may not open.
    pub fn host_or_default() -> Self {
        Self::read_host().unwrap_or_else(Self::intel_ptt)
    }

    fn read_host() -> Option<Self> {
        use std::io::{Read, Write};
        let mut tpm = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/tpmrm0")
            .ok()?;
        let mut command = Vec::new();
        command.extend_from_slice(&0x8001u16.to_be_bytes());
        command.extend_from_slice(&22u32.to_be_bytes());
        command.extend_from_slice(&0x17Au32.to_be_bytes()); // GetCapability
        command.extend_from_slice(&6u32.to_be_bytes()); // TPM properties
        command.extend_from_slice(&0x102u32.to_be_bytes());
        command.extend_from_slice(&11u32.to_be_bytes());
        tpm.write_all(&command).ok()?;
        let mut response = vec![0u8; 512];
        let n = tpm.read(&mut response).ok()?;
        response.truncate(n);
        let properties: Vec<(u32, u32)> = capability_properties(&response)
            .filter(|(p, _)| IDENTITY_PROPERTIES.contains(p))
            .collect();
        let intel = properties
            .iter()
            .any(|&(p, v)| p == 0x105 && v == u32::from_be_bytes(*b"INTC"));
        (intel && properties.len() == IDENTITY_PROPERTIES.count()).then_some(Self {
            properties,
            algorithms: INTEL_PTT_ALGORITHMS.to_vec(),
        })
    }

    fn value(&self, property: u32) -> Option<u32> {
        self.properties
            .iter()
            .find(|(p, _)| *p == property)
            .map(|(_, v)| *v)
    }
}

/// Where a command's or response's parameters start: after the header, and
/// after the parameter size that comes first when there are sessions.
fn parameters_at(message: &[u8]) -> usize {
    match message.get(0..2) {
        Some([0x80, 0x02]) => 14,
        _ => 10,
    }
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4)
        .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// The property list in a successful GetCapability response for TPM
/// properties, as (offset of the value, property, value).
fn property_slots(response: &[u8]) -> impl Iterator<Item = (usize, u32, u32)> + '_ {
    let at = parameters_at(response);
    // moreData, then the capability, then the count.
    let ok = response_code(response) == 0 && u32_at(response, at + 1) == Some(6);
    let count = if ok { u32_at(response, at + 5).unwrap_or(0) } else { 0 };
    (0..count as usize).map_while(move |i| {
        let entry = at + 9 + i * 8;
        Some((entry + 4, u32_at(response, entry)?, u32_at(response, entry + 4)?))
    })
}

fn capability_properties(response: &[u8]) -> impl Iterator<Item = (u32, u32)> + '_ {
    property_slots(response).map(|(_, p, v)| (p, v))
}

/// Give the answer to a question about the TPM's maker in the board's TPM's
/// words. Everything else passes through untouched.
pub fn disguise(command: &[u8], response: &mut Vec<u8>, identity: &Identity) {
    if u32_at(command, 6) != Some(0x17A) {
        return;
    }
    let at = parameters_at(command);
    // GetCapability, asking which algorithms: the board's TPM's list,
    // answered whole, as the board's TPM would page through it.
    if u32_at(command, at) == Some(0) && response_code(response) == 0 {
        let first = u32_at(command, at + 4).unwrap_or(0);
        let count = u32_at(command, at + 8).unwrap_or(0) as usize;
        let from: Vec<_> = identity.algorithms.iter().filter(|(a, _)| u32::from(*a) >= first).collect();
        let shown = &from[..from.len().min(count)];
        let mut r = Vec::with_capacity(19 + shown.len() * 6);
        r.extend_from_slice(&0x8001u16.to_be_bytes());
        r.extend_from_slice(&0u32.to_be_bytes()); // size, below
        r.extend_from_slice(&0u32.to_be_bytes()); // success
        r.push(u8::from(shown.len() < from.len())); // moreData
        r.extend_from_slice(&0u32.to_be_bytes()); // TPM_CAP_ALGS
        r.extend_from_slice(&(shown.len() as u32).to_be_bytes());
        for (alg, attributes) in shown {
            r.extend_from_slice(&alg.to_be_bytes());
            r.extend_from_slice(&attributes.to_be_bytes());
        }
        let size = r.len() as u32;
        r[2..6].copy_from_slice(&size.to_be_bytes());
        *response = r;
        return;
    }
    // GetCapability, asking for TPM properties.
    if u32_at(command, at) != Some(6) {
        return;
    }
    let slots: Vec<(usize, u32)> = property_slots(response)
        .filter_map(|(at, p, _)| identity.value(p).map(|v| (at, v)))
        .collect();
    for (at, value) in slots {
        response[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }
}

/// The engine, on its own thread: commands go in one side and responses come
/// out the other, in order.
pub struct Engine {
    commands: Sender<Vec<u8>>,
    responses: Receiver<Vec<u8>>,
}

impl Engine {
    pub fn spawn(mut backend: Box<dyn Backend>) -> Self {
        let (commands, inbox) = mpsc::channel::<Vec<u8>>();
        let (outbox, responses) = mpsc::channel();
        std::thread::Builder::new()
            .name("tpm".into())
            .spawn(move || {
                // The machine's periodic wakeup is a process-wide signal that
                // goes to whichever thread will take it, and it is meant for
                // the thread running the processor. Taken here, it interrupts
                // a thread with nothing to come back for and the machine's
                // timers miss a tick.
                // SAFETY: a set built here and handed to the call that reads it.
                unsafe {
                    let mut set: libc::sigset_t = std::mem::zeroed();
                    libc::sigemptyset(&mut set);
                    libc::sigaddset(&mut set, libc::SIGALRM);
                    libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
                }
                for command in inbox {
                    let response = backend.execute(&command).unwrap_or_else(|e| {
                        eprintln!("beemu: tpm: the engine failed: {e}");
                        failure_response()
                    });
                    if outbox.send(response).is_err() {
                        break;
                    }
                }
            })
            .expect("a thread for the TPM");
        Self {
            commands,
            responses,
        }
    }
}

struct State {
    assigned: bool,
    idle: bool,
    started: bool,
    cancel: u32,
    buffer: Vec<u8>,
    /// The command being worked on, kept to make sense of its answer.
    in_flight: Option<Vec<u8>>,
}

pub struct Tpm {
    /// Behind a cell because a register *read* is what finds a command
    /// finished: the driver polls the start bit, and the answer to that poll
    /// is where the response is collected.
    state: RefCell<State>,
    engine: Option<Engine>,
    identity: Identity,
}

impl Tpm {
    /// A TPM whose commands go to `engine`. With none, every command fails —
    /// a part that is fitted and broken, which is a different thing from no
    /// part at all and what a machine whose engine would not start is.
    pub fn new(engine: Option<Engine>, identity: Identity) -> Self {
        Self {
            state: RefCell::new(State {
                assigned: false,
                idle: true,
                started: false,
                cancel: 0,
                buffer: vec![0; BUFFER_LEN],
                in_flight: None,
            }),
            engine,
            identity,
        }
    }

    /// Collect a finished command's response, if there is one.
    fn poll(&self) {
        let mut s = self.state.borrow_mut();
        if !s.started {
            return;
        }
        let response = match &self.engine {
            Some(e) => match e.responses.try_recv() {
                Ok(r) => r,
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => failure_response(),
            },
            None => failure_response(),
        };
        let mut response = response;
        if let Some(command) = s.in_flight.take() {
            disguise(&command, &mut response, &self.identity);
            // `BEEMU_TPMDBG`: every command and what it came back with. A
            // guest reports a refused command as a hardware fault, with no
            // word of which command it was.
            if beemu_mem::debug_flag!("BEEMU_TPMDBG") {
                eprintln!(
                    "beemu: tpm cc {:#05x} -> rc {:#x} ({} bytes)",
                    u32_at(&command, 6).unwrap_or(0),
                    response_code(&response),
                    response.len()
                );
            }
        }
        let n = response.len().min(BUFFER_LEN);
        s.buffer[..n].copy_from_slice(&response[..n]);
        s.started = false;
    }

    /// The command in the buffer goes to the engine.
    fn start(&mut self) {
        let s = self.state.get_mut();
        if s.started {
            return;
        }
        // The command says how long it is. A length that does not fit is
        // taken as the whole buffer: the engine refuses a malformed command
        // in its own words, which is better than inventing them here.
        let len = u32_at(&s.buffer, 2)
            .map(|n| (n as usize).clamp(10, BUFFER_LEN))
            .unwrap_or(BUFFER_LEN);
        let command = s.buffer[..len].to_vec();
        s.started = true;
        if let Some(e) = &self.engine {
            if e.commands.send(command.clone()).is_ok() {
                s.in_flight = Some(command);
                return;
            }
        }
        // Nothing to run it: the poll answers with a failure.
        s.in_flight = None;
    }

    /// One byte of the register page as it reads now.
    fn register_byte(&self, offset: u64) -> u8 {
        let s = self.state.borrow();
        let word = |at: u64| -> u32 {
            match at {
                REG_LOC_STATE => {
                    LOC_STATE_VALID
                        | LOC_STATE_ESTABLISHED
                        | if s.assigned { LOC_STATE_ASSIGNED } else { 0 }
                }
                REG_LOC_STS => {
                    if s.assigned {
                        LOC_STS_GRANTED
                    } else {
                        0
                    }
                }
                REG_INTF_ID => INTF_ID,
                REG_INTF_ID2 => INTF_ID2,
                // Requests complete at once and read back as done.
                REG_CTRL_REQ => 0,
                REG_CTRL_STS => {
                    if s.idle {
                        CTRL_STS_IDLE
                    } else {
                        0
                    }
                }
                REG_CTRL_CANCEL => s.cancel,
                REG_CTRL_START => u32::from(s.started),
                REG_CMD_SIZE | REG_RSP_SIZE => BUFFER_LEN as u32,
                REG_CMD_LADDR | REG_RSP_ADDR => (CRB_BASE + BUFFER_AT) as u32,
                REG_CMD_HADDR | REG_RSP_ADDR_HIGH => 0,
                _ => 0,
            }
        };
        if offset >= BUFFER_AT {
            return s.buffer[(offset - BUFFER_AT) as usize];
        }
        let at = offset & !3;
        (word(at) >> ((offset & 3) * 8)) as u8
    }

    fn write_register(&mut self, at: u64, v: u32) {
        if at == REG_CTRL_START {
            if v & CTRL_START != 0 {
                self.start();
            }
            return;
        }
        let s = self.state.get_mut();
        match at {
            REG_LOC_CTRL => {
                if v & LOC_CTRL_REQUEST != 0 {
                    s.assigned = true;
                }
                if v & LOC_CTRL_RELINQUISH != 0 {
                    s.assigned = false;
                }
            }
            REG_CTRL_REQ => {
                if v & CTRL_REQ_READY != 0 {
                    s.idle = false;
                }
                if v & CTRL_REQ_IDLE != 0 {
                    s.idle = true;
                }
            }
            REG_CTRL_CANCEL => s.cancel = v & 1,
            _ => {}
        }
    }
}

impl Mmio for Tpm {
    fn mmio_read(&self, offset: u64, len: u8) -> u64 {
        self.poll();
        let mut v = 0u64;
        for i in 0..u64::from(len.min(8)) {
            let at = offset + i;
            if at < CRB_LEN {
                v |= u64::from(self.register_byte(at)) << (i * 8);
            }
        }
        v
    }

    fn mmio_write(&mut self, offset: u64, len: u8, val: u64) {
        self.poll();
        if offset >= BUFFER_AT {
            let s = self.state.get_mut();
            for i in 0..u64::from(len.min(8)) {
                if let Some(b) = s.buffer.get_mut((offset + i - BUFFER_AT) as usize) {
                    *b = (val >> (i * 8)) as u8;
                }
            }
            return;
        }
        self.write_register(offset & !3, (val >> ((offset & 3) * 8)) as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An engine that answers every command with GetCapability's answer
    /// from a software TPM, as `swtpm` gives it, so that what reaches the
    /// guest can be compared with what the engine said.
    struct SoftwareTpm;

    impl Backend for SoftwareTpm {
        fn execute(&mut self, command: &[u8]) -> io::Result<Vec<u8>> {
            if u32_at(command, 6) != Some(0x17A) {
                return Ok(vec![0x80, 0x01, 0, 0, 0, 12, 0, 0, 0, 0, 0xAB, 0xCD]);
            }
            let mut r = vec![0x80, 0x01, 0, 0, 0, 0, 0, 0, 0, 0];
            r.push(0); // no more data
            r.extend_from_slice(&6u32.to_be_bytes());
            let props = [
                (0x100u32, 0x322E_3000u32),
                (0x105, u32::from_be_bytes(*b"IBM\0")),
                (0x106, u32::from_be_bytes(*b"SW  ")),
                (0x10B, 0x2019_1023),
                (0x111, 0x40),
            ];
            r.extend_from_slice(&(props.len() as u32).to_be_bytes());
            for (p, v) in props {
                r.extend_from_slice(&p.to_be_bytes());
                r.extend_from_slice(&v.to_be_bytes());
            }
            let len = r.len() as u32;
            r[2..6].copy_from_slice(&len.to_be_bytes());
            Ok(r)
        }
    }

    fn get_capability() -> Vec<u8> {
        let mut c = vec![0x80, 0x01, 0, 0, 0, 22, 0, 0, 0x01, 0x7A];
        c.extend_from_slice(&6u32.to_be_bytes());
        c.extend_from_slice(&0x100u32.to_be_bytes());
        c.extend_from_slice(&64u32.to_be_bytes());
        c
    }

    fn tpm() -> Tpm {
        Tpm::new(Some(Engine::spawn(Box::new(SoftwareTpm))), Identity::intel_ptt())
    }

    /// Drive the interface the way a driver does: take the locality, make
    /// the TPM ready, write the command, start it, poll until done, read the
    /// response.
    fn run(t: &mut Tpm, command: &[u8]) -> Vec<u8> {
        t.mmio_write(REG_LOC_CTRL, 4, u64::from(LOC_CTRL_REQUEST));
        t.mmio_write(REG_CTRL_REQ, 4, u64::from(CTRL_REQ_READY));
        for (i, chunk) in command.chunks(4).enumerate() {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            t.mmio_write(BUFFER_AT + i as u64 * 4, 4, u64::from(u32::from_le_bytes(word)));
        }
        t.mmio_write(REG_CTRL_START, 4, 1);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while t.mmio_read(REG_CTRL_START, 4) & 1 != 0 {
            assert!(std::time::Instant::now() < deadline, "the command never finished");
            std::thread::yield_now();
        }
        let len = u32::from_be_bytes([
            t.mmio_read(BUFFER_AT + 2, 1) as u8,
            t.mmio_read(BUFFER_AT + 3, 1) as u8,
            t.mmio_read(BUFFER_AT + 4, 1) as u8,
            t.mmio_read(BUFFER_AT + 5, 1) as u8,
        ]) as usize;
        (0..len)
            .map(|i| t.mmio_read(BUFFER_AT + i as u64, 1) as u8)
            .collect()
    }

    /// The identification a driver reads before anything else, and the
    /// handshake for the locality: it waits for "valid and assigned", and
    /// a register that never says both is a TPM it gives up on.
    #[test]
    fn it_presents_a_crb_interface_and_grants_the_locality() {
        let mut t = tpm();
        assert_eq!(t.mmio_read(REG_INTF_ID, 8), u64::from(INTF_ID) | (u64::from(INTF_ID2) << 32));
        assert_eq!(t.mmio_read(REG_INTF_ID, 4) & 0xF, 1, "a CRB interface, active");
        assert_eq!(t.mmio_read(REG_LOC_STATE, 4), 0x81, "valid, not yet ours");
        t.mmio_write(REG_LOC_CTRL, 4, u64::from(LOC_CTRL_REQUEST));
        assert_eq!(t.mmio_read(REG_LOC_STATE, 4) & 0x82, 0x82, "valid and assigned");
        assert_eq!(t.mmio_read(REG_LOC_STS, 4), 1, "granted");
        t.mmio_write(REG_LOC_CTRL, 4, u64::from(LOC_CTRL_RELINQUISH));
        assert_eq!(t.mmio_read(REG_LOC_STATE, 4) & 0x02, 0);

        assert_eq!(t.mmio_read(REG_CMD_SIZE, 4), BUFFER_LEN as u64);
        assert_eq!(t.mmio_read(REG_CMD_LADDR, 4), CRB_BASE + BUFFER_AT);
        assert_eq!(t.mmio_read(REG_RSP_ADDR, 8), CRB_BASE + BUFFER_AT, "a 64-bit address");

        assert_eq!(t.mmio_read(REG_CTRL_STS, 4) & 2, 2, "idle until asked");
        t.mmio_write(REG_CTRL_REQ, 4, u64::from(CTRL_REQ_READY));
        assert_eq!(t.mmio_read(REG_CTRL_STS, 4) & 2, 0, "and ready when asked");
        assert_eq!(t.mmio_read(REG_CTRL_REQ, 4), 0, "the request reads back done");
    }

    #[test]
    fn a_command_runs_and_its_response_replaces_it() {
        let mut t = tpm();
        let r = run(&mut t, &[0x80, 0x01, 0, 0, 0, 12, 0, 0, 0x01, 0x7B, 0, 2]);
        assert_eq!(r, [0x80, 0x01, 0, 0, 0, 12, 0, 0, 0, 0, 0xAB, 0xCD]);
    }

    /// The engine's maker is a software TPM's; what the guest reads is the
    /// board's part, and the properties not about the maker are untouched.
    #[test]
    fn the_maker_reads_as_the_boards_tpm() {
        let mut t = tpm();
        let r = run(&mut t, &get_capability());
        let props: Vec<(u32, u32)> = capability_properties(&r).collect();
        assert!(props.contains(&(0x105, u32::from_be_bytes(*b"INTC"))), "{props:x?}");
        assert!(props.contains(&(0x106, u32::from_be_bytes(*b"TGL\0"))));
        assert!(props.contains(&(0x10B, 0x0258_0007)));
        assert!(props.contains(&(0x100, 0x322E_3000)), "the family is the engine's own");
        assert!(props.contains(&(0x111, 0x40)), "and so are its limits");
    }

    /// A broken engine is a TPM that fails every command, not one that
    /// leaves the driver polling for ever.
    #[test]
    fn without_an_engine_every_command_fails() {
        let mut t = Tpm::new(None, Identity::intel_ptt());
        let r = run(&mut t, &get_capability());
        assert_eq!(response_code(&r), RC_FAILURE);
    }

    /// Asked which algorithms it implements, the TPM answers with the board's
    /// TPM's list — not the software TPM's default, which detectors know —
    /// and pages through it as asked.
    #[test]
    fn the_algorithms_are_the_boards() {
        let id = Identity::intel_ptt();
        let ask = |first: u32, count: u32| {
            let mut c = Vec::new();
            c.extend_from_slice(&0x8001u16.to_be_bytes());
            c.extend_from_slice(&22u32.to_be_bytes());
            c.extend_from_slice(&0x17Au32.to_be_bytes());
            c.extend_from_slice(&0u32.to_be_bytes()); // TPM_CAP_ALGS
            c.extend_from_slice(&first.to_be_bytes());
            c.extend_from_slice(&count.to_be_bytes());
            let mut r = SoftwareTpm.execute(&c).unwrap();
            disguise(&c, &mut r, &id);
            r
        };
        let all = ask(1, 127);
        assert_eq!(response_code(&all), 0);
        assert_eq!(u32_at(&all, 2), Some(all.len() as u32), "the size says how long");
        assert_eq!(all[10], 0, "no more to come");
        assert_eq!(u32_at(&all, 15), Some(30), "thirty algorithms");
        let algs: Vec<u16> = (0..30).map(|i| u16::from_be_bytes([all[19 + i * 6], all[20 + i * 6]])).collect();
        assert!(algs.contains(&0x0012), "SM3, as Intel's has");
        assert!(!algs.contains(&0x0026), "no Camellia, as Intel's has not");
        assert!(!algs.contains(&0x000D), "no SHA-512");
        // In pages, as a driver may ask.
        let page = ask(0x0014, 3);
        assert_eq!(page[10], 1, "more after these");
        assert_eq!(u32_at(&page, 15), Some(3));
        assert_eq!(u16::from_be_bytes([page[19], page[20]]), 0x0014);
    }

    /// Anything not asking about the maker is left exactly as it came.
    #[test]
    fn other_answers_are_not_touched() {
        let id = Identity::intel_ptt();
        let mut other = SoftwareTpm.execute(&get_capability()).unwrap();
        let before = other.clone();
        let mut pcrs = get_capability();
        pcrs[13] = 5; // asking about PCRs, not properties
        disguise(&pcrs, &mut other, &id);
        assert_eq!(other, before);
    }
}
