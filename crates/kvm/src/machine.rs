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
use std::io;
use std::sync::mpsc::{self, Receiver, Sender};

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

/// What a model-specific register holds, for the registers the kernel has no
/// model of.
///
/// What reaches this function is chipset territory: the architectural set is
/// answered in the kernel and never exits. These are the registers a real
/// Coffee Lake board answers about itself — thread counts, power units,
/// thermal targets — and software that reads them was written against
/// machines where they exist, so the default here is a zero and a log line
/// rather than the fault a missing register would earn. The fault is the one
/// answer known to be wrong: Windows reads several of these before it has an
/// exception handler it can survive, and the result was not an error message
/// but a kernel frozen at its boot logo waiting for a debugger.
fn msr_read(index: u32) -> Option<u64> {
    match index {
        // MSR_CORE_THREAD_COUNT: threads in the package, then cores. This one
        // must not be zero — it is a divisor in anything that partitions work
        // by core.
        0x35 => Some((1 << 16) | 1),
        // MSR_PLATFORM_INFO: the non-turbo ratio in bits 15:8, in units of
        // the 100 MHz bus clock. A ratio of zero is a processor that runs at
        // zero hertz, and a fixed one is a processor whose name says one
        // speed while this register says another — it was 24, on a guest
        // whose brand string read 3.60GHz. So it is the speed in the name.
        0xCE => Some(u64::from(rated_ratio()) << 8),
        // MSR_UNCORE_RATIO_LIMIT: the fastest and slowest the uncore clock
        // may run, as ratios, in the low and second bytes. The kernel
        // refuses this one itself, so it reaches here only because it was
        // taken from it (`MSRS_ANSWERED_HERE`).
        0x620 => Some((8 << 8) | u64::from(rated_ratio())),
        // MSR_UNCORE_PERF_STATUS: the ratio the uncore is running at now,
        // which is the one above.
        0x621 => Some(u64::from(rated_ratio())),
        // MSR_RAPL_POWER_UNIT: the energy/power/time units the power meters
        // are denominated in. The customary value on client parts.
        0x606 => Some(0x000A_0E03),
        // MSR_TEMPERATURE_TARGET: TjMax in bits 23:16. A hundred degrees, as
        // client silicon reports.
        0x1A2 => Some(100 << 16),
        _ => None,
    }
}

/// The processor's rated speed as a multiple of 100 MHz, read from the one
/// place it is stated: the "@ 3.60GHz" at the end of the brand string, which
/// is the host's and therefore the guest's.
fn rated_ratio() -> u8 {
    static RATIO: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *RATIO.get_or_init(|| {
        let mut brand = Vec::new();
        for leaf in 0x8000_0002u32..=0x8000_0004 {
            let r = core::arch::x86_64::__cpuid(leaf);
            for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                brand.extend_from_slice(&reg.to_le_bytes());
            }
        }
        ratio_in(&String::from_utf8_lossy(&brand))
    })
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
    /// Exits serviced, which is the number that decides how fast this is.
    /// Every one is a round trip out of the guest and back.
    pub pio_exits: u64,
    pub mmio_exits: u64,
    pub halts: u64,
    /// Whether to report every device access made by address.
    trace_mmio: bool,
}

impl Machine {
    pub fn new(vcpu: Vcpu) -> Self {
        Self {
            vcpu,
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
                Exit::Rdmsr { index } => {
                    // A register nothing here models is worth a line even
                    // without tracing on: each one is a fact about the
                    // machine that software wanted and this file does not yet
                    // state.
                    match msr_read(index) {
                        Some(v) if self.trace_mmio => {
                            eprintln!("beemu: rdmsr {index:#x} -> {v:#x}")
                        }
                        Some(_) => {}
                        None => eprintln!("beemu: rdmsr {index:#x} unmodeled, answering 0"),
                    }
                    self.vcpu.complete_msr(Some(msr_read(index).unwrap_or(0)));
                }
                Exit::Wrmsr { index, data } => {
                    if self.trace_mmio {
                        eprintln!("beemu: wrmsr {index:#x} = {data:#x}");
                    }
                    // Accepted and discarded. The registers that land here
                    // are knobs — power limits, prefetcher control — and a
                    // knob with no mechanism behind it still has to turn:
                    // software sets them and checks nothing, but a fault
                    // becomes an exception the guest never expected to handle.
                    self.vcpu.complete_msr(Some(0));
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
    ) -> io::Result<std::thread::JoinHandle<()>> {
        std::thread::Builder::new()
            .name(format!("cpu{cpu}"))
            .spawn(move || {
                // The periodic wakeup is for the machine's thread. Taken here
                // instead, it would interrupt a processor that has nothing to
                // come back for, and the machine's devices would miss a tick.
                block_on_this_thread(&[libc::SIGALRM, crate::WAKE_SIGNAL]);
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
                        Exit::Rdmsr { index } => {
                            vcpu.complete_msr(Some(msr_read(index).unwrap_or(0)))
                        }
                        Exit::Wrmsr { .. } => vcpu.complete_msr(Some(0)),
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
}
