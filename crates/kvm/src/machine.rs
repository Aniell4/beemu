//! Running a beemu machine on hardware: the loop that turns guest exits into
//! calls on beemu's own devices.
//!
//! The division of labour is the whole point. KVM executes instructions and
//! resolves guest page tables; it never sees a device. Every port and every
//! MMIO address the guest touches comes back here and is answered by the same
//! [`Bus`] and [`PioBus`] the interpreter uses, so the machine the guest sees
//! is beemu's regardless of what is executing it.

use crate::ioctl::KvmSregs;
use crate::{Exit, GuestMemory, Vcpu, VcpuWaker, Vm};
use beemu_mem::{Bus, PioBus};
use std::collections::HashMap;
use std::io;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, LazyLock, Mutex};

/// Why the machine loop returned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stop {
    /// The guest executed HLT and no interrupt is pending.
    Halted,
    /// The guest triple-faulted or asked to power off.
    Shutdown,
    /// The instruction budget ran out.
    Budget,
    /// KVM could not enter the guest, or failed inside it.
    Failed(&'static str),
}

/// The I/O APIC's EOI register. A broadcast EOI the kernel hands back
/// (`Exit::IoapicEoi`) is delivered as a write of the vector here: it is
/// exactly what the register means, and what the guest writes itself when it
/// suppresses the broadcast and acknowledges the I/O APIC directly.
pub const IOAPIC_EOI: u64 = 0xFEC0_0040;

/// The registers the machine answers for itself.
///
/// The kernel's model of these is wrong in both directions. Values it answers
/// are the kernel's, not the processor's (a blank `DEBUGCTL`, a `DEBUGCTL`
/// write discarded, a zeroed `PERF_STATUS`); values it does not answer at all
/// would fault where the processor has a register. A detector reads both.
///
/// Two classes are held:
///
/// * **Live** registers are read straight off processor 0 and mostly refuse
///   writes, as the silicon does. Reading the host is what keeps them
///   coherent with the brand string, the CPUID leaves and the machine the
///   guest thinks it is on. `/dev/cpu/0/msr` needs root; without it a small
///   table of values from this processor family stands in.
/// * **Shadow** registers are per-vCPU storage: the processor ignores writes
///   to some of them or has no model for them, but software writes and reads
///   them back. `DEBUGCTL` is the important one — a hypervisor that drops the
///   LBR bits is visible by toggling them. The branch records themselves are
///   shadowed too: a read returns whatever was last written rather than the
///   fault a kernel without LBR support raises.
///
///   Storage is the fallback, not the goal: a shadowed `DEBUGCTL` reads back
///   and does nothing, and shadowed counters never count. Where the host's
///   KVM can do the real thing (branch records, the performance counters,
///   `MPERF`/`APERF`) those registers are not routed here at all; see
///   `Vm::route_unknown_msrs_to_userspace`.
///
/// A register in neither class faults, which is what a reserved register does
/// on the processor. The previous default answered zero to everything, so any
/// reserved register a detector picked succeeded and said "hypervisor".
pub struct MsrState {
    shadow: HashMap<u32, u64>,
}

impl Default for MsrState {
    fn default() -> Self {
        Self::new()
    }
}

impl MsrState {
    pub fn new() -> Self {
        Self { shadow: HashMap::new() }
    }

    fn read(&self, index: u32) -> Option<u64> {
        // The paravirtual ranges: the kernel still answers these when the
        // guest is shown no paravirtual CPUID leaf, and a bare processor has
        // no handlers for them.
        if (0x4B56_4D00..=0x4B56_4DFF).contains(&index) || index == 0x4000_0F00 {
            return None;
        }
        // MPERF and APERF count: at the rated clock and at the actual clock
        // while the core runs. Both are answered from the timestamp counter,
        // so they advance between reads and their ratio is one — the rated
        // speed. They were "live", but the host's are root-only and the
        // fallback was zero: Windows 11 divided zero by zero and Task
        // Manager showed the processor running at 0.00 GHz.
        if index == 0xE7 || index == 0xE8 {
            // SAFETY: RDTSC has no preconditions.
            return Some(unsafe { core::arch::x86_64::_rdtsc() });
        }
        if let Some(v) = self.shadow.get(&index) {
            return Some(*v);
        }
        if is_shadow(index) {
            return Some(seed(index).unwrap_or(0));
        }
        if is_live(index) {
            return Some(host_msr(index).or_else(|| seed(index)).unwrap_or(0));
        }
        None
    }

    fn write(&mut self, index: u32, value: u64) -> bool {
        // The counters are writable on the processor. A write is accepted
        // and not kept: what software uses is the difference between reads.
        if index == 0xE7 || index == 0xE8 {
            return true;
        }
        if is_shadow(index) {
            // LBR_TOS names an entry in the 32-entry stack. The processor
            // masks the index; storing an unmasked one would let software
            // read back something the record never is.
            let value = if index == 0x1C9 { value & 0x3F } else { value };
            self.shadow.insert(index, value);
            return true;
        }
        if is_live(index) {
            // Status, identity and unit registers are read-only on the
            // processor; writing them faults. Limits, policy knobs and the
            // SMBASE are writable, and the write is kept.
            if writable_live(index) {
                self.shadow.insert(index, value);
                return true;
            }
            return false;
        }
        false
    }
}

/// Registers read from the live processor.
fn is_live(index: u32) -> bool {
    matches!(
        index,
        0x17 | 0x35
            | 0xCE
            | 0xE2
            | 0xFE
            | 0x10A
            | 0x123
            | 0x1A0
            | 0x1A2
            | 0x1A4
            | 0x1AA
            | 0x1AD
            | 0x198
            | 0x19C
            | 0x19D
            | 0x1B1
            | 0x1F2..=0x1F5
            | 0x1FB
            | 0x345
            | 0x606
            | 0x610..=0x61C
            | 0x638..=0x642
            | 0x64D
            | 0x65C
            | 0x771
            | 0x777
            | 0xBC
            | 0xC80
            | 0xDB2
    )
}

/// Live registers a write is allowed to change.
fn writable_live(index: u32) -> bool {
    matches!(
        index,
        0x123
            | 0x1A0
            | 0x1A4
            | 0x1AA
            | 0xE2
            | 0x1F2..=0x1F5
            | 0x1FB
            | 0x610..=0x61C
            | 0x638..=0x642
            | 0x19C
            | 0x1B1
            | 0x777
            | 0xDB2
            | 0xBC
            | 0xC80
    )
}

/// Registers with stored values of their own.
fn is_shadow(index: u32) -> bool {
    matches!(
        index,
        0x199
            | 0x19A
            | 0x19B
            | 0x1B0
            | 0x1B2
            | 0x770
            | 0x772..=0x774
            | 0x186..=0x18D
            | 0xC1..=0xC8
            | 0x309..=0x30B
            | 0x38D..=0x392
            | 0x1C8
            | 0x1C9
            // Variable MTRR pairs 8 and 9. MTRRcap says ten, as this
            // processor family has; the kernel keeps eight, and an OS that
            // copies every pair to each processor faulted on the ninth.
            | 0x210..=0x213
            | 0x1D9
            | 0x1DB..=0x1DE
            | 0x1E0
            | 0x680..=0x68F
            | 0x6C0..=0x6CF
            | 0xDC0..=0xDCF
            | 0xDB0
            | 0xDB1
    )
}

/// A value for a register when the host's cannot be read.
fn seed(index: u32) -> Option<u64> {
    let ratio = u64::from(rated_ratio());
    Some(match index {
        0x17 => 0x0004_0000_0000_0000,
        0xCE => ratio << 8,
        0xFE => 0x1D0A,
        0x10A => 0x0A0A_0C2B,
        0x1A0 => 0x0085_0089,
        0x1A2 => 100 << 16,
        0x1AD => 0x3031_3234,
        0x198 => 0x2C0C_0000_0000 | (ratio << 8),
        0x19C | 0x1B1 => 0x8836_0000,
        0x19D => 0,
        0x199 => 0x2400,
        0x1AA => 0x0040_1CC0,
        0xE2 => 0x7400_0000,
        // HWP capabilities and the request the firmware leaves programmed.
        // A leaf 6 that advertises hardware P-states above a zero capability
        // register is a processor that cannot pick any state.
        0x771 => 0x0109_2434,
        0x770 => 1,
        0x772 | 0x774 => 0x3408,
        0x773 => 0,
        0x606 => 0x000A_0E03,
        // PERF_CAPABILITIES, which CPUID's PDCM bit says to read. It names
        // the branch-record format (5 on this family), and a zero here
        // beside a working branch stack is a format no processor has.
        0x345 => 0x33C5,
        0x1B0 | 0x123 | 0x1A4 | 0x777 | 0xDB2 | 0x64D | 0x65C | 0xBC | 0xC80
        | 0x1F2..=0x1F5 | 0x1FB | 0x610..=0x61C | 0x638..=0x642 => 0,
        _ => return None,
    })
}

/// A register read off the processor the guest is actually running on.
///
/// `/dev/cpu/0/msr` is root-only; when it cannot be opened the caller falls
/// back to [`seed`]. Reads use the file position in the descriptor directly,
/// so several vCPUs can read at once without a lock.
fn host_msr(index: u32) -> Option<u64> {
    use std::os::unix::fs::FileExt;
    static FILE: LazyLock<Option<std::fs::File>> =
        LazyLock::new(|| std::fs::File::open("/dev/cpu/0/msr").ok());
    let file = (*FILE).as_ref()?;
    let mut bytes = [0u8; 8];
    match file.read_at(&mut bytes, u64::from(index) * 8) {
        Ok(8) => Some(u64::from_le_bytes(bytes)),
        _ => None,
    }
}

/// The processor's rated speed as a multiple of 100 MHz, read from the one
/// place it is stated: the "@ 3.60GHz" at the end of the brand string, which
/// is the host's and therefore the guest's.
fn rated_ratio() -> u8 {
    static RATIO: LazyLock<u8> = LazyLock::new(|| {
        let mut brand = Vec::new();
        for leaf in 0x8000_0002u32..=0x8000_0004 {
            let r = core::arch::x86_64::__cpuid(leaf);
            for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                brand.extend_from_slice(&reg.to_le_bytes());
            }
        }
        ratio_in(&String::from_utf8_lossy(&brand))
    });
    *RATIO
}

/// The ratio a brand string states, or a plausible one where it states none.
fn ratio_in(brand: &str) -> u8 {
    brand
        .rfind("GHz")
        .and_then(|at| {
            let start = brand[..at]
                .rfind(|c: char| !(c.is_ascii_digit() || c == '.'))
                .map_or(0, |i| i + 1);
            brand[start..at].parse::<f32>().ok()
        })
        .map(|ghz| (ghz * 10.0).round() as u8)
        .filter(|r| *r > 0)
        .unwrap_or(32)
}

/// A vCPU bound to a bus, run until something needs the caller's attention.
pub struct Machine {
    pub vcpu: Vcpu,
    /// Registers answered by the machine, shared with the other processors.
    msrs: Arc<Mutex<MsrState>>,
    /// Exits serviced, which is the number that decides how fast this is.
    /// Every one is a round trip out of the guest and back.
    pub pio_exits: u64,
    pub mmio_exits: u64,
    pub halts: u64,
    /// Whether to report every device access made by address.
    trace_mmio: bool,
}

impl Machine {
    pub fn new(vcpu: Vcpu, msrs: Arc<Mutex<MsrState>>) -> Self {
        Self {
            vcpu,
            msrs,
            pio_exits: 0,
            mmio_exits: 0,
            halts: 0,
            trace_mmio: std::env::var_os("BEEMU_MMIODBG").is_some(),
        }
    }

    /// Run until the guest halts, stops, or `max_exits` have been serviced.
    ///
    /// The budget is what keeps the caller's timers and UI alive: without it a
    /// guest that never touches a device would never come back.
    pub fn run(
        &mut self,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        max_exits: u64,
        serviced: &mut dyn FnMut(&mut dyn Bus),
    ) -> io::Result<Stop> {
        for _ in 0..max_exits {
            match self.vcpu.run()? {
                Exit::Io {
                    out,
                    size,
                    port,
                    count,
                    data_offset,
                } => {
                    self.pio_exits += 1;
                    self.service_pio(pio, out, size, port, count, data_offset);
                    serviced(bus);
                }
                Exit::Mmio { addr, len, write } => {
                    self.mmio_exits += 1;
                    // There are very few of these compared with port accesses,
                    // and each one is a guest reaching for a device by
                    // address. When a guest stops making progress, the last
                    // one it made is usually the device it is waiting on.
                    self.service_mmio(bus, addr, len, write);
                    if self.trace_mmio {
                        // Reported after servicing, so a read shows what the
                        // device answered rather than only that it was asked.
                        // SAFETY: still the buffer of the exit just handled.
                        let d = unsafe { self.vcpu.mmio_data(len as usize) };
                        let mut v = 0u64;
                        for (i, b) in d.iter().take(8).enumerate() {
                            v |= u64::from(*b) << (i * 8);
                        }
                        eprintln!(
                            "beemu: mmio {} {addr:#x} = {v:#x} ({len})",
                            if write { "write" } else { "read " }
                        );
                    }
                    serviced(bus);
                }
                Exit::IoapicEoi { vector } => {
                    bus.write32(IOAPIC_EOI, u32::from(vector));
                    serviced(bus);
                }
                Exit::Rdmsr { index } => {
                    let value = self
                        .msrs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .read(index);
                    // A register that faults is worth a line: on the
                    // processor it is one a detector picked to see whether
                    // the machine has it, and on a guest that faults
                    // unexpectedly it is why.
                    match value {
                        Some(v) if self.trace_mmio => {
                            eprintln!("beemu: rdmsr {index:#x} -> {v:#x}")
                        }
                        Some(_) => {}
                        None => eprintln!("beemu: rdmsr {index:#x} faults"),
                    }
                    self.vcpu.complete_msr(value);
                }
                Exit::Wrmsr { index, data } => {
                    if self.trace_mmio {
                        eprintln!("beemu: wrmsr {index:#x} = {data:#x}");
                    }
                    let writable = self
                        .msrs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .write(index, data);
                    if !writable {
                        eprintln!("beemu: wrmsr {index:#x} faults");
                    }
                    self.vcpu.complete_msr(writable.then_some(0));
                }
                // There is no hypervisor here to call: see
                // `Vm::fault_hypercalls`.
                Exit::Hypercall { cpl } => {
                    if self.trace_mmio {
                        eprintln!("beemu: VMCALL at CPL {cpl}, refused");
                    }
                    self.vcpu.refuse_hypercall()?;
                }
                Exit::Hlt => {
                    self.halts += 1;
                    return Ok(Stop::Halted);
                }
                Exit::Shutdown => return Ok(Stop::Shutdown),
                // The guest can take an interrupt now. The caller injects on
                // its next pass; nothing to do but go round again.
                Exit::IrqWindowOpen => {}
                // A signal took the CPU back. Hand control to the caller so
                // it can draw, deliver input and decide whether to re-enter.
                Exit::Interrupted => return Ok(Stop::Budget),
                Exit::FailEntry => return Ok(Stop::Failed("KVM could not enter the guest")),
                Exit::InternalError => return Ok(Stop::Failed("KVM internal error")),
                Exit::Other(_) | Exit::Unknown => {
                    return Ok(Stop::Failed("unhandled KVM exit"))
                }
            }
        }
        Ok(Stop::Budget)
    }

    fn service_pio(
        &mut self,
        pio: &mut dyn PioBus,
        out: bool,
        size: u8,
        port: u16,
        count: u32,
        data_offset: u64,
    ) {
        let total = size as usize * count as usize;
        // SAFETY: immediately after the IO exit that named this offset and
        // these dimensions.
        let data = unsafe { self.vcpu.io_data(data_offset, total) };
        serve_pio(pio, out, size, port, count, data);
    }

    fn service_mmio(&mut self, bus: &mut dyn Bus, addr: u64, len: u32, write: bool) {
        // SAFETY: immediately after the MMIO exit that named this length.
        let data = unsafe { self.vcpu.mmio_data(len as usize) };
        serve_mmio(bus, addr, len, write, data);
    }
}

/// A port access, answered by beemu's PIO map, whichever processor made it.
///
/// `count` is the repeat count of a string instruction: KVM coalesces
/// `rep outsb` into one exit carrying many bytes, which is exactly why this
/// is fast — the guest's whole transfer costs a single round trip.
pub fn serve_pio(pio: &mut dyn PioBus, out: bool, size: u8, port: u16, count: u32, data: &mut [u8]) {
    let stride = size as usize;
    for i in 0..count as usize {
        let Some(slot) = data.get_mut(i * stride..(i + 1) * stride) else {
            return;
        };
        if out {
            match size {
                1 => pio.pio_write8(port, slot[0]),
                2 => pio.pio_write16(port, u16::from_le_bytes([slot[0], slot[1]])),
                _ => pio.pio_write32(port, u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]])),
            }
        } else {
            match size {
                1 => slot[0] = pio.pio_read8(port),
                2 => slot.copy_from_slice(&pio.pio_read16(port).to_le_bytes()),
                _ => slot.copy_from_slice(&pio.pio_read32(port).to_le_bytes()),
            }
        }
    }
}

/// An access to something that is not RAM, answered by beemu's bus,
/// whichever processor made it.
pub fn serve_mmio(bus: &mut dyn Bus, addr: u64, len: u32, write: bool, data: &mut [u8]) {
    {
        if write {
            match len {
                1 => bus.write8(addr, data[0]),
                2 => bus.write16(addr, u16::from_le_bytes([data[0], data[1]])),
                4 => bus.write32(addr, u32::from_le_bytes([data[0], data[1], data[2], data[3]])),
                // A sixty-four bit access, as one instruction. Devices here
                // model their wide registers as two halves — that is how a
                // driver without 64-bit stores has to write them — so it is
                // delivered as the two halves, low first.
                //
                // The alternative is what this used to do: fall through to a
                // byte-by-byte copy. A device asked for byte three of a
                // register has no such register, so seven of the eight bytes
                // went nowhere and the eighth was taken for the whole value.
                // Windows writes the xHCI's event ring address with one
                // instruction; the controller recorded a ring at address zero
                // and dropped every event it ever raised, so no USB device
                // was ever announced and the machine had no mouse.
                8 => {
                    let w = |i: usize| {
                        u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]])
                    };
                    bus.write32(addr, w(0));
                    bus.write32(addr + 4, w(4));
                }
                _ => bus.write_bytes(addr, &data[..len as usize]),
            }
        } else {
            match len {
                1 => data[0] = bus.read8(addr),
                2 => data[..2].copy_from_slice(&bus.read16(addr).to_le_bytes()),
                4 => data[..4].copy_from_slice(&bus.read32(addr).to_le_bytes()),
                8 => {
                    data[..4].copy_from_slice(&bus.read32(addr).to_le_bytes());
                    data[4..8].copy_from_slice(&bus.read32(addr + 4).to_le_bytes());
                }
                _ => {
                    let mut tmp = [0u8; 8];
                    bus.read_bytes(addr, &mut tmp[..len as usize]);
                    data[..len as usize].copy_from_slice(&tmp[..len as usize]);
                }
            }
        }
    }
}

/// The processors after the first.
///
/// Each runs on a thread of its own, because each is a `KVM_RUN` that blocks
/// for as long as its guest code runs. What they cannot do on their own
/// thread is touch a device: the devices belong to the machine's thread, as
/// they always have, and a model written for one caller is not made safe for
/// several by adding processors. So an access a processor makes to a port or
/// a device's registers is copied out, handed to the machine's thread, made
/// there, and the answer copied back — while the processor that made it
/// waits, which is what a processor stalled on an uncached read does anyway.
///
/// The machine's thread is usually inside its own processor's guest code, so
/// a request also pulls that processor out, the same targeted wakeup a frame
/// arriving on the wire uses. Everything else a processor needs —
/// interrupts, its own APIC, being started by the others with INIT and
/// SIPI — the kernel already does.
pub mod processors {
    use super::*;

    /// A device access, as one processor's exit described it.
    pub enum Access {
        Pio { out: bool, size: u8, port: u16, count: u32 },
        Mmio { addr: u64, len: u32, write: bool },
    }

    /// An access waiting to be made on the machine's thread.
    pub struct Request {
        pub cpu: u32,
        pub access: Access,
        data: Vec<u8>,
        answer: Sender<Vec<u8>>,
    }

    impl Request {
        /// Make the access, and let the processor that asked go on.
        pub fn serve(self, bus: &mut dyn Bus, pio: &mut dyn PioBus) {
            let mut data = self.data;
            match self.access {
                Access::Pio { out, size, port, count } => {
                    serve_pio(pio, out, size, port, count, &mut data)
                }
                Access::Mmio { addr, len, write } => serve_mmio(bus, addr, len, write, &mut data),
            }
            let _ = self.answer.send(data);
        }
    }

    /// What a processor sends the machine's thread.
    pub enum Message {
        Access(Request),
        /// It can go no further. A triple fault on any processor is a
        /// shutdown cycle, which on a PC is the chipset resetting the whole
        /// machine; anything else is a fault in this program.
        Stopped { cpu: u32, why: String, reset: bool },
    }

    /// Start processor `cpu` on a thread of its own. Its accesses arrive on
    /// `machine_inbox`, and `machine` is pulled out of its guest each time
    /// one does.
    pub fn start(
        cpu: u32,
        mut vcpu: Vcpu,
        machine_inbox: Sender<Message>,
        machine: VcpuWaker,
        msrs: Arc<Mutex<MsrState>>,
    ) -> io::Result<std::thread::JoinHandle<()>> {
        std::thread::Builder::new()
            .name(format!("cpu{cpu}"))
            .spawn(move || {
                // The periodic wakeup is for the machine's thread. Taken here
                // instead, it would interrupt a processor that has nothing to
                // come back for, and the machine's devices would miss a tick.
                block_on_this_thread(&[libc::SIGALRM, crate::WAKE_SIGNAL]);
                crate::pin_processor(cpu);
                let (answers_to, answers) = mpsc::channel();
                let stop = |why: String, reset: bool| {
                    let _ = machine_inbox.send(Message::Stopped { cpu, why, reset });
                    machine.wake();
                };
                let ask = |access: Access, data: Vec<u8>| -> Option<Vec<u8>> {
                    let request = Request {
                        cpu,
                        access,
                        data,
                        answer: answers_to.clone(),
                    };
                    machine_inbox.send(Message::Access(request)).ok()?;
                    machine.wake();
                    answers.recv().ok()
                };
                loop {
                    let exit = match vcpu.run() {
                        Ok(e) => e,
                        Err(e) => return stop(format!("could not run: {e}"), false),
                    };
                    match exit {
                        Exit::Io { out, size, port, count, data_offset } => {
                            let len = size as usize * count as usize;
                            // SAFETY: immediately after the exit that named
                            // this offset and length.
                            let data = unsafe { vcpu.io_data(data_offset, len) }.to_vec();
                            let Some(answer) = ask(Access::Pio { out, size, port, count }, data)
                            else {
                                return;
                            };
                            if !out {
                                // SAFETY: as above; the guest has not run since.
                                unsafe { vcpu.io_data(data_offset, len) }.copy_from_slice(&answer);
                            }
                        }
                        Exit::Mmio { addr, len, write } => {
                            // SAFETY: immediately after the exit that named
                            // this length.
                            let data = unsafe { vcpu.mmio_data(len as usize) }.to_vec();
                            let Some(answer) = ask(Access::Mmio { addr, len, write }, data) else {
                                return;
                            };
                            if !write {
                                // SAFETY: as above.
                                unsafe { vcpu.mmio_data(len as usize) }.copy_from_slice(&answer);
                            }
                        }
                        // See `IOAPIC_EOI`.
                        Exit::IoapicEoi { vector } => {
                            let data = u32::from(vector).to_le_bytes().to_vec();
                            let eoi = Access::Mmio { addr: IOAPIC_EOI, len: 4, write: true };
                            if ask(eoi, data).is_none() {
                                return;
                            }
                        }
                        Exit::Rdmsr { index } => {
                            let value = msrs
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .read(index);
                            vcpu.complete_msr(value)
                        }
                        Exit::Wrmsr { index, data } => {
                            let writable = msrs
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .write(index, data);
                            vcpu.complete_msr(writable.then_some(0))
                        }
                        Exit::Hypercall { .. } => {
                            if let Err(e) = vcpu.refuse_hypercall() {
                                return stop(format!("could not refuse a hypercall: {e}"), false);
                            }
                        }
                        // Halting is the kernel's to wait out when it has the
                        // interrupt controllers, and these two are nothing to
                        // act on: back into the guest.
                        Exit::Hlt | Exit::IrqWindowOpen | Exit::Interrupted => {}
                        Exit::Shutdown => return stop("a triple fault".into(), true),
                        Exit::FailEntry => return stop("KVM could not enter the guest".into(), false),
                        Exit::InternalError => return stop("a KVM internal error".into(), false),
                        Exit::Other(n) => return stop(format!("an unhandled exit ({n})"), false),
                        Exit::Unknown => return stop("an unknown exit".into(), false),
                    }
                }
            })
    }

    /// Make every access the other processors are waiting on. Returns how
    /// many were made, and the first processor that has stopped, if one has.
    pub fn serve(
        inbox: &Receiver<Message>,
        bus: &mut dyn Bus,
        pio: &mut dyn PioBus,
        serviced: &mut dyn FnMut(&mut dyn Bus),
    ) -> (u64, Option<(u32, String, bool)>) {
        let mut made = 0;
        while let Ok(message) = inbox.try_recv() {
            match message {
                Message::Access(request) => {
                    request.serve(bus, pio);
                    made += 1;
                    // The same follow-up an access from the first processor
                    // gets: a doorbell rung from any processor is a doorbell.
                    serviced(bus);
                }
                Message::Stopped { cpu, why, reset } => return (made, Some((cpu, why, reset))),
            }
        }
        (made, None)
    }

    /// Keep these signals from being delivered to the calling thread.
    pub fn block_on_this_thread(signals: &[libc::c_int]) {
        // SAFETY: a set built here and handed to the call that reads it.
        unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            for &s in signals {
                libc::sigaddset(&mut set, s);
            }
            libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        }
    }
}

/// Put a vCPU where a machine is at power-on: real mode, executing the reset
/// vector at `f000:fff0`, exactly as the silicon would.
///
/// beemu's firmware lives at the top of the low megabyte and takes it from
/// there, so the guest reaches ISOLINUX and the kernel through our own boot
/// path rather than anything the kernel provides.
pub fn reset_vcpu(vcpu: &Vcpu) -> io::Result<()> {
    reset_vcpu_with(vcpu, 0xF_0000)
}

/// Power-on state with CS based where the silicon bases it, `ffff0000`, so
/// the first fetch is sixteen bytes below 4 GiB: the end of a flash part.
/// This is the real reset state; the UEFI firmware is where real firmware is.
pub fn reset_vcpu_at_top(vcpu: &Vcpu) -> io::Result<()> {
    reset_vcpu_with(vcpu, 0xFFFF_0000)
}

fn reset_vcpu_with(vcpu: &Vcpu, cs_base: u64) -> io::Result<()> {
    let mut sregs = vcpu.sregs()?;
    for seg in [
        &mut sregs.ds,
        &mut sregs.es,
        &mut sregs.fs,
        &mut sregs.gs,
        &mut sregs.ss,
    ] {
        seg.base = 0;
        seg.limit = 0xFFFF;
        seg.selector = 0;
        seg.present = 1;
        seg.type_ = 3;
        seg.s = 1;
        seg.db = 0;
        seg.g = 0;
        seg.l = 0;
        seg.dpl = 0;
        seg.unusable = 0;
    }
    // The reset vector: CS has selector f000 but a base of ffff0000, so the
    // first fetch is at fffffff0. Real firmware is aliased there; ours lives
    // in the low megabyte, so the base is f0000 and execution starts at
    // ffff into it — the classic 16-byte-from-the-top entry point.
    sregs.cs.base = cs_base;
    sregs.cs.selector = 0xF000;
    sregs.cs.limit = 0xFFFF;
    sregs.cs.present = 1;
    sregs.cs.type_ = 11;
    sregs.cs.s = 1;
    sregs.cs.db = 0;
    sregs.cs.g = 0;
    sregs.cs.l = 0;
    sregs.cs.dpl = 0;
    sregs.cs.unusable = 0;

    sregs.cr0 = 0x6000_0010; // CD | NW | ET, protection off
    sregs.cr2 = 0;
    sregs.cr3 = 0;
    sregs.cr4 = 0;
    sregs.efer = 0;
    vcpu.set_sregs(&sregs)?;

    vcpu.set_regs(&crate::ioctl::KvmRegs {
        rip: 0xFFF0,
        rflags: 0x2,
        ..Default::default()
    })?;
    Ok(())
}

/// Hand the guest its RAM.
///
/// Two regions, not one: the guest physical address space has a hole from
/// 0xA0000 to 0xFFFFF where the VGA window and firmware live. Mapping RAM
/// across it would make those addresses plain memory and the devices behind
/// them unreachable — the guest would write the framebuffer and nothing would
/// appear.
pub fn map_guest_ram(vm: &mut Vm, mem: &GuestMemory, hole: std::ops::Range<u64>) -> io::Result<()> {
    let len = mem.len() as u64;
    // SAFETY: the mapping outlives the VM; the caller owns it.
    unsafe {
        vm.set_user_memory_region(0, hole.start, mem.as_ptr())?;
        if len > hole.end {
            vm.set_user_memory_region(
                hole.end,
                len - hole.end,
                mem.as_ptr().add(hole.end as usize),
            )?;
        }
    }
    Ok(())
}

/// Read the guest's mode out of its segment registers, for diagnostics.
pub fn mode_of(sregs: &KvmSregs) -> &'static str {
    if sregs.efer & (1 << 10) != 0 {
        "long"
    } else if sregs.cr0 & 1 != 0 {
        "protected"
    } else {
        "real"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The speed register has to say what the name says.
    #[test]
    fn the_rated_ratio_is_the_speed_in_the_name() {
        assert_eq!(ratio_in("Intel(R) Core(TM) i9-10850K CPU @ 3.60GHz"), 36);
        assert_eq!(ratio_in("Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz"), 32);
        assert_eq!(ratio_in("Intel(R) Xeon(R) CPU @ 2.2GHz"), 22);
        assert_eq!(ratio_in("AMD Ryzen 7 5800X 8-Core Processor"), 32, "none stated");
        assert_eq!(ratio_in(""), 32);
    }

    /// A register modelled here is answered here only if the kernel hands
    /// it over. One that was modelled and not routed was answered by the
    /// kernel with a fault, and Windows' hypervisor reset the machine on it.
    #[test]
    fn every_modelled_register_reaches_the_machine() {
        let routed = crate::ioctl::MSRS_ANSWERED_HERE;
        for index in 0..0x2000u32 {
            if is_live(index) || is_shadow(index) || index == 0xE7 || index == 0xE8 {
                assert!(routed.contains(&index), "MSR {index:#x} is modelled but never routed");
            }
        }
    }

    /// Windows takes the clock speed from how far APERF moved against MPERF.
    /// Two zeroes made it 0.00 GHz.
    #[test]
    fn the_performance_counters_count() {
        let mut msrs = MsrState::new();
        let (m0, a0) = (msrs.read(0xE7).unwrap(), msrs.read(0xE8).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(1));
        let (m1, a1) = (msrs.read(0xE7).unwrap(), msrs.read(0xE8).unwrap());
        assert!(m1 > m0 && a1 > a0, "both advance");
        assert!(msrs.write(0xE7, 0), "the counters are writable");
    }

    /// The paravirtual registers exist in the kernel even with no
    /// paravirtual leaf shown. A bare processor faults on them, and so must
    /// the machine, or the read succeeding is the hypervisor.
    #[test]
    fn paravirtual_and_reserved_registers_fault() {
        let mut msrs = MsrState::new();
        for index in [0x4B56_4D00, 0x4B56_4DFF, 0x4000_0F00, 0x4D00, 0x7777_7777] {
            assert_eq!(msrs.read(index), None, "read {index:#x}");
            assert!(!msrs.write(index, 1), "write {index:#x}");
        }
    }

    /// The branch-trace control is the probe: bits written and read back must
    /// come back, so a guest that toggles them sees the write happened. A
    /// kernel that drops the write reads the old value and gives itself away.
    #[test]
    fn debugctl_is_kept() {
        let mut msrs = MsrState::new();
        let before = msrs.read(0x1D9).expect("DEBUGCTL exists");
        assert!(msrs.write(0x1D9, before ^ 3));
        assert_eq!(msrs.read(0x1D9), Some(before ^ 3));
    }

    /// The branch stack is a real array on the processor: the top-of-stack
    /// index names one of its entries and is masked.
    #[test]
    fn branch_records_are_stored_and_tos_is_masked() {
        let mut msrs = MsrState::new();
        assert!(msrs.write(0x680, 0xFFFF_8000_1234_5678));
        assert_eq!(msrs.read(0x680), Some(0xFFFF_8000_1234_5678));
        assert!(msrs.write(0x1C9, 0x1FF));
        assert_eq!(msrs.read(0x1C9), Some(0x3F));
    }

    /// Status registers are the processor's and read-only; writing one faults
    /// as it does on the silicon.
    #[test]
    fn status_registers_refuse_writes() {
        let mut msrs = MsrState::new();
        assert!(msrs.read(0x1A2).is_some(), "temperature target exists");
        assert!(!msrs.write(0x1A2, 0));
    }

    /// `PERF_CTL` is the one Hyper-V writes during boot; it must keep the
    /// written value rather than fault.
    #[test]
    fn perf_control_takes_a_write() {
        let mut msrs = MsrState::new();
        assert!(msrs.write(0x199, 0x2400));
        assert_eq!(msrs.read(0x199), Some(0x2400));
    }
}
