//! A SATA controller, in AHCI mode.
//!
//! # Why, when the IDE controller already works
//!
//! It does, and an operating system installs onto it. But a machine built in
//! this decade does not have a parallel ATA controller, and this one is not
//! supposed to read as a virtual machine — the same reason the input devices
//! are USB rather than PS/2. Windows' installer expects `storahci`, which is
//! the driver it ships and the one it looks for; Linux binds `ahci` to the
//! same class code without being told anything.
//!
//! It is also faster by construction. IDE moves a sector by having the
//! processor read it a word at a time out of a port, which under hardware
//! virtualisation is an exit per word. Here the driver describes where the
//! data goes in a table in its own memory and rings a doorbell; the transfer
//! is one pass over guest memory and the only thing that traps is the
//! doorbell. That is the same arrangement as the network card's rings and the
//! framebuffer, for the same reason.
//!
//! # Shape
//!
//! One register window. The first 0x100 bytes are the host bus adapter's own
//! registers — what it can do, which ports exist, which of them are asking for
//! attention. After that, 0x80 bytes per port.
//!
//! Everything else is in guest memory: a *command list* of thirty-two slots
//! per port, each naming a *command table* that holds the ATA command and a
//! scatter-gather list of where the data belongs. The driver sets a bit in
//! `PxCI` to say a slot is ready, and clearing that bit is how the controller
//! says it is done.

use crate::disk::{Disk, SECTOR};
use crate::optical::Optical;
use crate::pci::PciDevice;
use beemu_mem::{Bus, Mmio};

/// PCI identity. `010601` is a mass-storage controller, SATA, AHCI — the
/// class code is what both Linux and Windows dispatch on.
const CLASS_AHCI: u32 = 0x0106_0100;
const VENDOR: u32 = 0x8086;
/// The SATA controller of the chipset the rest of the machine claims (see
/// `docs/MACHINE_PROFILE.md`). It was an ICH9's, a part ten years older than
/// the host bridge it sat beside.
const DEVICE: u32 = 0xA352;

pub const DEFAULT_BAR: u64 = 0xFE90_0000;
pub const BAR_LEN: u64 = 0x2000;
/// The line this raises. Not nine, which is the system control interrupt's.
///
/// Sharing that one works in the sense that both drivers get called, and it
/// costs a full ACPI dispatch for every completion the disk reports — a
/// hundred and forty thousand of them while an image was being written. It
/// also means a line held by this controller keeps waking the power
/// management driver, which looks at its own registers, finds nothing, and
/// hands back. A disk that is busy has no business doing that.
pub const DEFAULT_IRQ: u8 = 3;

/// Host registers.
const REG_CAP: u64 = 0x00;
const REG_GHC: u64 = 0x04;
const REG_IS: u64 = 0x08;
const REG_PI: u64 = 0x0C;
const REG_VS: u64 = 0x10;
const REG_CAP2: u64 = 0x24;

/// Where the per-port registers begin, and how far apart they are.
const PORT_BASE: u64 = 0x100;
const PORT_STRIDE: u64 = 0x80;

/// Port registers, as offsets from a port's own base.
const P_CLB: u64 = 0x00;
const P_CLBU: u64 = 0x04;
const P_FB: u64 = 0x08;
const P_FBU: u64 = 0x0C;
const P_IS: u64 = 0x10;
const P_IE: u64 = 0x14;
const P_CMD: u64 = 0x18;
const P_TFD: u64 = 0x20;
const P_SIG: u64 = 0x24;
const P_SSTS: u64 = 0x28;
const P_SCTL: u64 = 0x2C;
const P_SERR: u64 = 0x30;
const P_SACT: u64 = 0x34;
const P_CI: u64 = 0x38;

/// `GHC` bits.
const GHC_RESET: u32 = 1 << 0;
const GHC_INTERRUPT_ENABLE: u32 = 1 << 1;
const GHC_AHCI_ENABLE: u32 = 1 << 31;

/// `PxCMD` bits.
const CMD_START: u32 = 1 << 0;
const CMD_FIS_RECEIVE_ENABLE: u32 = 1 << 4;
const CMD_FIS_RECEIVE_RUNNING: u32 = 1 << 14;
const CMD_LIST_RUNNING: u32 = 1 << 15;

/// `PxIS` / `PxIE`: the only cause raised here is "a register FIS arrived",
/// which is what completing a command produces.
const INT_D2H_REGISTER_FIS: u32 = 1 << 0;
/// "A Set Device Bits FIS arrived": queued commands have finished.
const INT_SET_DEVICE_BITS: u32 = 1 << 3;
/// "The drive reported an error." An optical drive's driver is told about a
/// refused command through this and no other way: it does not look at the
/// status the command left behind unless this says there is something to
/// see. Without it every refusal is taken for a success, the driver reads
/// its own unfilled buffer as the drive's answer, and — because refusing is
/// how such a drive says "I don't do that" — it concludes the drive supports
/// everything it was asked about.
const INT_TASK_FILE_ERROR: u32 = 1 << 30;

/// `PxTFD` status bits, which are the ATA status register.
/// Never set: a command here completes within the register write that issued
/// it, so there is no window in which the drive is working and software could
/// observe it. Kept named because a driver polls for its absence, and the
/// reason it is always absent is worth stating.
#[allow(dead_code)]
const ATA_BUSY: u32 = 1 << 7;
const ATA_READY: u32 = 1 << 6;
/// Likewise never set: data moves through the descriptors rather than a data
/// register, so there is nothing for software to be asked to transfer.
#[allow(dead_code)]
const ATA_DRQ: u32 = 1 << 3;
const ATA_ERR: u32 = 1 << 0;

/// The signature a plain SATA disk reports. A driver reads this to learn what
/// is on the port; an optical drive answers `0xEB140101` instead and is driven
/// completely differently.
const SIG_SATA_DISK: u32 = 0x0000_0101;
const SIG_SATA_OPTICAL: u32 = 0xEB14_0101;

/// The commands a packet device takes: say what you are, and here is a
/// command block. The block itself is sixteen bytes in the command table,
/// this far in.
const ATA_IDENTIFY_PACKET: u8 = 0xA1;
const ATA_PACKET: u8 = 0xA0;
const ATA_DEVICE_RESET: u8 = 0x08;
const TABLE_COMMAND_BLOCK: u64 = 0x40;
/// The error register's "command aborted" bit.
const ATA_ERROR_ABORT: u32 = 0x04;

/// `PxSSTS`: device present and communication established, at generation one,
/// and the interface active rather than asleep.
const SSTS_PRESENT: u32 = SSTS_DET_ESTABLISHED | (0x1 << 4) | (0x1 << 8);

/// `PxSSTS` device detection, in the low four bits.
const SSTS_DET_NONE: u32 = 0;
/// Something is there but the link has not been established — what a port
/// looks like while software is holding it in reset.
const SSTS_DET_PRESENT: u32 = 1;
const SSTS_DET_ESTABLISHED: u32 = 3;

/// `PxSCTL` device detection, which is software's side of the same
/// conversation: what it wants the link to do.
const SCTL_DET: u32 = 0xF;
/// Begin initialisation — hold the link in reset until this goes back to zero.
const SCTL_DET_INIT: u32 = 1;
/// Take the interface down and leave it down.
const SCTL_DET_DISABLE: u32 = 4;

/// `PxSERR` diagnostics: the link changed, which is what a completed reset
/// looks like from software's side. It clears it by writing it back.
const SERR_DIAG_EXCHANGE: u32 = 1 << 26;

/// How many slots a port's command list has. Thirty-two is the maximum and
/// what every real controller reports.
const COMMAND_SLOTS: u32 = 32;

/// ATA commands this controller answers.
const ATA_READ_DMA_EXT: u8 = 0x25;
const ATA_WRITE_DMA_EXT: u8 = 0x35;
/// Native command queueing: up to thirty-two reads and writes outstanding at
/// once, each tagged with its slot, completed by a Set Device Bits FIS that
/// names every tag it finishes.
const ATA_READ_FPDMA_QUEUED: u8 = 0x60;
const ATA_WRITE_FPDMA_QUEUED: u8 = 0x61;
const ATA_READ_DMA: u8 = 0xC8;
const ATA_WRITE_DMA: u8 = 0xCA;
const ATA_IDENTIFY: u8 = 0xEC;
const ATA_FLUSH_CACHE: u8 = 0xE7;
const ATA_FLUSH_CACHE_EXT: u8 = 0xEA;
const ATA_SET_FEATURES: u8 = 0xEF;
const ATA_VERIFY_EXT: u8 = 0x42;

/// The largest transfer one command may ask for, as a guard on descriptors the
/// guest writes. Well past what any driver issues in one go.
const MAX_TRANSFER: usize = 8 * 1024 * 1024;

/// What a disk is asked to do.
enum Work {
    Read { lba: u64, len: usize },
    Write { lba: u64, data: Vec<u8> },
    Flush,
}

/// One command's worth of work for a disk, and what is needed to finish the
/// command when the disk has done it.
struct Job {
    work: Work,
    slot: u32,
    /// Which life of the port this belongs to: see `Port::epoch`.
    epoch: u64,
    /// Whether it was a queued command, which is reported differently.
    queued: bool,
    /// The command header, where the count of bytes moved goes.
    header: u64,
    /// Where the guest wants what was read.
    prdt: u64,
    prdt_len: usize,
}

/// What became of a command slot when it was run.
enum Ran {
    /// Finished, as a queued command.
    Queued,
    /// Finished the ordinary way, or refused.
    Plain,
    /// Given to the disk; it finishes when the disk does.
    WithDisk,
}

/// A job the disk has finished.
struct Done {
    job: Job,
    /// What was read, for a read; how much was written, for a write.
    outcome: std::io::Result<(Vec<u8>, usize)>,
}

/// Called when a disk has finished something, from the disk's thread: it
/// brings the machine round to collect it.
type Notify = std::sync::Arc<std::sync::OnceLock<Box<dyn Fn() + Send + Sync>>>;

/// A disk, on a thread of its own.
///
/// The disk used to be read where the command was decoded, on the thread
/// that runs the machine. That thread is the one every processor's device
/// accesses queue for, so for as long as a read took — ten milliseconds, on
/// a disk with a head to move — nothing else in the machine was answered: no
/// timer read, no interrupt acknowledged, no key delivered. A guest opening
/// a menu stalled for the sum of every read behind it. A real disk is given
/// a command and interrupts when it is done; in between the machine runs.
///
/// One thread a disk, in order. Commands a guest queues together may not
/// depend on each other's order, but one thread makes that nobody's problem.
struct DiskWorker {
    sectors: u64,
    jobs: std::sync::mpsc::Sender<Job>,
    done: std::sync::mpsc::Receiver<Done>,
    /// How many finished jobs are waiting to be collected.
    ready: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl DiskWorker {
    fn spawn(mut disk: Box<dyn Disk>, notify: Notify) -> Self {
        use std::sync::atomic::Ordering;
        let sectors = disk.sectors();
        let (jobs, work) = std::sync::mpsc::channel::<Job>();
        let (finished, done) = std::sync::mpsc::channel();
        let ready = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = ready.clone();
        let spawned = std::thread::Builder::new().name("disk".into()).spawn(move || {
            // Ends when the controller is dropped and the channel with it.
            for mut job in work {
                let outcome = match std::mem::replace(&mut job.work, Work::Flush) {
                    Work::Read { lba, len } => {
                        let mut buf = vec![0u8; len];
                        disk.read(lba, &mut buf).map(|()| (buf, 0))
                    }
                    Work::Write { lba, data } => disk.write(lba, &data).map(|()| (Vec::new(), data.len())),
                    // A guest asking for this is about to depend on the
                    // answer — a journal commit, or an installer saying it
                    // has finished. Its failure is not the command's, though:
                    // the command has only ever been acknowledged.
                    Work::Flush => {
                        let _ = disk.flush();
                        Ok((Vec::new(), 0))
                    }
                };
                counter.fetch_add(1, Ordering::Release);
                if finished.send(Done { job, outcome }).is_err() {
                    return;
                }
                if let Some(n) = notify.get() {
                    n();
                }
            }
        });
        // No thread, no disk: every command sent to it fails for want of a
        // listener, which the guest sees as a drive that reports errors.
        if let Err(e) = spawned {
            eprintln!("beemu: cannot start a disk's thread: {e}");
        }
        Self { sectors, jobs, done, ready }
    }
}

/// One port, and the disk on it.
struct Port {
    clb: u64,
    fb: u64,
    is: u32,
    ie: u32,
    cmd: u32,
    serr: u32,
    sact: u32,
    ci: u32,
    tfd: u32,
    /// What software last asked the link to do. Read back as written, because
    /// that is how software checks the controller heard it: libata writes this
    /// and reads it again, and a register that always answers zero makes it
    /// report "failed to resume link" for a link that is perfectly fine.
    sctl: u32,
    /// What the link is actually doing, which follows from the above rather
    /// than being fixed.
    ssts: u32,
    disk: Option<DiskWorker>,
    /// An optical drive, on a port that has one instead of a disk.
    optical: Option<Optical>,
    /// Slots whose command is with the disk: issued, not yet finished, and
    /// not to be started a second time by the next doorbell.
    busy: u32,
    /// Counts the port's lives. Stopping or resetting a port forgets what
    /// was issued on it, but the disk may still be working on some of it;
    /// what it finishes for an earlier life is thrown away rather than
    /// reported against whatever now occupies the slot.
    epoch: u64,
}

impl Port {
    fn new(disk: Option<DiskWorker>) -> Self {
        Self::with(disk, None)
    }

    /// Forget everything the disk is still doing for this port.
    fn abandon(&mut self) {
        self.epoch += 1;
        self.busy = 0;
        if self.tfd & ATA_BUSY != 0 {
            self.tfd = ATA_READY;
        }
    }

    fn with(disk: Option<DiskWorker>, optical: Option<Optical>) -> Self {
        // A port comes up with its link already established if something is on
        // it. There is no wire to negotiate over, and a driver that finds a
        // device present can get on with it.
        let ssts = if disk.is_some() || optical.is_some() {
            SSTS_PRESENT
        } else {
            SSTS_DET_NONE
        };
        Self {
            ssts,
            sctl: 0,
            clb: 0,
            fb: 0,
            is: 0,
            ie: 0,
            cmd: 0,
            serr: 0,
            sact: 0,
            ci: 0,
            // Ready, not busy: a driver waits for exactly this before it will
            // issue anything.
            tfd: ATA_READY,
            disk,
            optical,
            busy: 0,
            epoch: 0,
        }
    }

    fn present(&self) -> bool {
        self.disk.is_some() || self.optical.is_some()
    }
}

pub struct Ahci {
    bdf: u32,
    config: [u32; 64],
    sizing: bool,
    ghc: u32,
    is: u32,
    ports: Vec<Port>,
    pic: Option<std::rc::Rc<std::cell::RefCell<crate::pic::Pic>>>,
    irq: u8,
    /// Commands rung but not yet run: a register write has no bus to walk the
    /// descriptors with, so it records which port was poked. Same arrangement
    /// as the network card's doorbell.
    pending: Vec<usize>,
    /// How the disks say they have finished something. Until it is set
    /// ([`Self::set_notify`]) nobody would come for the answer, so each
    /// command waits for its disk before the next is looked at.
    notify: Notify,
    /// What the drives' serial numbers are drawn from: see `serial`.
    serial_seed: u64,
}

impl Ahci {
    pub fn new(bdf: u32, disks: Vec<Option<Box<dyn Disk>>>) -> Self {
        let notify = Notify::default();
        let mut config = [0u32; 64];
        config[0] = VENDOR | (DEVICE << 16);
        config[1] = 0x0000_0006; // memory space, bus master
        config[2] = CLASS_AHCI;
        // BAR5 is where AHCI puts its window, and a driver looks there and
        // nowhere else.
        config[9] = DEFAULT_BAR as u32;
        config[11] = crate::pci::BOARD_SUBSYSTEM;
        config[15] = u32::from(DEFAULT_IRQ) | (1 << 8);

        Self {
            bdf,
            config,
            sizing: false,
            ghc: 0,
            is: 0,
            ports: disks
                .into_iter()
                .map(|d| Port::new(d.map(|d| DiskWorker::spawn(d, notify.clone()))))
                .collect(),
            pic: None,
            irq: DEFAULT_IRQ,
            pending: Vec::new(),
            notify,
            serial_seed: 0,
        }
    }

    /// Draw the drives' serial numbers from `seed`: something of the
    /// machine's own that it keeps, so that the numbers are its own too.
    pub fn with_serials_from(mut self, seed: u64) -> Self {
        self.serial_seed = seed;
        self
    }

    /// Let the disks work while the machine runs: `wake` is called, from a
    /// disk's thread, whenever one has finished something, and must bring
    /// the machine round to [`Self::service`].
    pub fn set_notify(&self, wake: Box<dyn Fn() + Send + Sync>) {
        let _ = self.notify.set(wake);
    }

    /// Fit an optical drive holding `disc` on `port`.
    ///
    /// This is where a machine of this decade has its DVD drive: on the same
    /// controller as its disks. It used to be on a parallel IDE controller
    /// of a kind last fitted fifteen years before the rest of the chipset,
    /// because that was the path the firmware could boot through.
    pub fn with_optical(mut self, port: usize, disc: Box<dyn Disk>) -> Self {
        while self.ports.len() <= port {
            self.ports.push(Port::new(None));
        }
        self.ports[port] = Port::with(None, Some(Optical::new(disc)));
        self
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

    /// Which ports have something on them, as `PI` reports it.
    fn implemented(&self) -> u32 {
        let mut m = 0;
        for (i, p) in self.ports.iter().enumerate() {
            if p.present() {
                m |= 1 << i;
            }
        }
        m
    }

    /// Whether the machine has anything to do.
    pub fn wants_service(&self) -> bool {
        !self.pending.is_empty() || self.ports.iter().any(Self::has_finished)
    }

    /// Whether a port's disk has finished something not yet collected.
    fn has_finished(p: &Port) -> bool {
        p.disk
            .as_ref()
            .is_some_and(|d| d.ready.load(std::sync::atomic::Ordering::Acquire) != 0)
    }

    /// What the controller is holding, for when a guest has stopped talking
    /// to it. Outstanding commands mean the controller owes an answer; none
    /// outstanding with a cause still set means the answer was given and the
    /// guest never noticed.
    pub fn debug_state(&self) -> String {
        let p = &self.ports[0];
        format!(
            "ghc={:#x} is={:#x} p0: ci={:#x} is={:#x} ie={:#x} tfd={:#x} cmd={:#x} pending={}",
            self.ghc,
            self.is,
            p.ci,
            p.is,
            p.ie,
            p.tfd,
            p.cmd,
            self.pending.len()
        )
    }

    /// Run the commands whose doorbells have been rung.
    pub fn service(&mut self, bus: &mut dyn Bus) {
        // What the disks have finished first: it frees slots, and a driver
        // that is told of a completion issues its next command at once.
        for port in 0..self.ports.len() {
            if Self::has_finished(&self.ports[port]) {
                self.collect(bus, port, false);
            }
        }
        for port in std::mem::take(&mut self.pending) {
            self.run_port(bus, port);
        }
    }

    /// Finish the commands a port's disk has done: put what was read where
    /// the guest asked, free the slots, and say so. With `wait`, not before
    /// everything the port has with its disk is done.
    fn collect(&mut self, bus: &mut dyn Bus, port: usize, wait: bool) {
        let mut queued_done = 0u32;
        let mut plain_done = false;
        loop {
            let p = &self.ports[port];
            let Some(disk) = &p.disk else { break };
            let next = if wait && p.busy != 0 {
                disk.done.recv().ok()
            } else {
                disk.done.try_recv().ok()
            };
            let Some(Done { job, outcome }) = next else { break };
            disk.ready.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            if job.epoch != p.epoch {
                continue; // for a life of the port that is over
            }
            let ok = match outcome {
                Ok((data, written)) => {
                    let moved = if data.is_empty() {
                        written
                    } else {
                        self.scatter(bus, job.prdt, job.prdt_len, &data)
                    };
                    // How much was moved goes back in the command header,
                    // which is what a driver checks to see it got everything
                    // it asked for.
                    bus.write32(job.header + 4, moved as u32);
                    self.ports[port].tfd = ATA_READY;
                    true
                }
                Err(_) => {
                    self.fail(port);
                    false
                }
            };
            let p = &mut self.ports[port];
            p.busy &= !(1 << job.slot);
            // Clearing the bit is how the controller says the slot is free
            // again; a driver polls exactly this to know its command finished.
            p.ci &= !(1 << job.slot);
            if ok && job.queued {
                queued_done |= 1 << job.slot;
            } else {
                plain_done = true;
            }
        }
        if queued_done != 0 {
            self.complete_queued(bus, port, queued_done);
        }
        if plain_done {
            self.complete(bus, port);
        }
    }

    /// Give a command to the port's disk. Returns false, with the port
    /// marked failed, if there is no disk to give it to.
    #[allow(clippy::too_many_arguments)]
    fn hand_over(
        &mut self,
        port: usize,
        slot: u32,
        queued: bool,
        header: u64,
        prdt: u64,
        prdt_len: usize,
        work: Work,
    ) -> bool {
        let p = &mut self.ports[port];
        let job = Job { work, slot, epoch: p.epoch, queued, header, prdt, prdt_len };
        if p.disk.as_ref().is_some_and(|d| d.jobs.send(job).is_ok()) {
            p.busy |= 1 << slot;
            // A drive is busy for as long as an ordinary command takes; a
            // queued one leaves it ready for the next, which is the point.
            if !queued {
                p.tfd = ATA_BUSY;
            }
            true
        } else {
            self.fail(port);
            false
        }
    }

    /// Work every issued slot on a port.
    fn run_port(&mut self, bus: &mut dyn Bus, port: usize) {
        let Some(p) = self.ports.get(port) else { return };
        // Nothing runs until the driver has started the port and given the
        // controller somewhere to put the answers.
        if p.cmd & CMD_START == 0 || p.clb == 0 {
            return;
        }
        // Which slots finished as queued commands, and whether any finished
        // the ordinary way: they are reported differently.
        let mut queued_done = 0u32;
        let mut plain_done = false;
        let mut with_disk = false;
        for slot in 0..COMMAND_SLOTS {
            // Issued, and not already with the disk from an earlier doorbell.
            if self.ports[port].ci & !self.ports[port].busy & (1 << slot) == 0 {
                continue;
            }
            if self.ports[port].optical.is_none() {
                match self.run_slot(bus, port, slot) {
                    Ran::WithDisk => {
                        with_disk = true;
                        continue;
                    }
                    Ran::Queued => {
                        queued_done |= 1 << slot;
                        self.ports[port].ci &= !(1 << slot);
                        continue;
                    }
                    Ran::Plain => {}
                }
            }
            // An ordinary command, already run above if this is a disk.
            plain_done = true;
            if self.ports[port].optical.is_some() && !self.run_packet_slot(bus, port, slot) {
                // A refused command stops the port with the slot still
                // issued, which is how the driver finds out which command it
                // was. Nothing further runs until the driver has stopped the
                // port and started it again.
                self.ports[port].is |= INT_TASK_FILE_ERROR;
                break;
            }
            // Clearing the bit is how the controller says the slot is free
            // again; a driver polls exactly this to know its command finished.
            self.ports[port].ci &= !(1 << slot);
        }
        if queued_done != 0 {
            self.complete_queued(bus, port, queued_done);
        }
        // Not when all the doorbell found was with the disk already: that
        // would announce the end of a command still being carried out.
        if plain_done || (queued_done == 0 && !with_disk && self.ports[port].busy == 0) {
            self.complete(bus, port);
        }
        // With nobody to call when a disk finishes, it is waited for here.
        if with_disk && self.notify.get().is_none() {
            self.collect(bus, port, true);
        }
    }

    /// Say queued commands finished: a Set Device Bits FIS naming their
    /// tags, which the controller also clears from `PxSACT`, and one
    /// interrupt for all of them. That one interrupt for a batch, rather than
    /// one per command, is most of what queueing is for.
    fn complete_queued(&mut self, bus: &mut dyn Bus, port: usize, tags: u32) {
        let p = &mut self.ports[port];
        p.sact &= !tags;
        if p.fb != 0 && p.cmd & CMD_FIS_RECEIVE_ENABLE != 0 {
            // The received-FIS area keeps a Set Device Bits FIS at 0x58.
            let at = p.fb + 0x58;
            bus.write8(at, 0xA1);
            bus.write8(at + 1, 0x40); // interrupt
            bus.write8(at + 2, (p.tfd as u8) & 0x77); // status, low and high
            bus.write8(at + 3, (p.tfd >> 8) as u8); // error
            bus.write32(at + 4, tags); // the tags now done
        }
        p.is |= INT_SET_DEVICE_BITS;
        self.is |= 1 << port;
        self.update_irq();
    }

    /// Execute one command slot on a port with an optical drive. Returns
    /// whether the drive accepted the command.
    fn run_packet_slot(&mut self, bus: &mut dyn Bus, port: usize, slot: u32) -> bool {
        let header = self.ports[port].clb + u64::from(slot) * 32;
        let dw0 = bus.read32(header);
        let prdt_len = (dw0 >> 16) as usize;
        let table = u64::from(bus.read32(header + 8)) | (u64::from(bus.read32(header + 12)) << 32);
        if table == 0 {
            return true;
        }
        let command = bus.read8(table + 2);
        let prdt = table + 0x80;

        let mut block = [0u8; 16];
        if command == ATA_PACKET {
            bus.read_bytes(table + TABLE_COMMAND_BLOCK, &mut block);
        }
        if std::env::var_os("BEEMU_AHCITRACE").is_some() {
            eprintln!("beemu: ahci p{port} s{slot} cmd {command:#04x} packet {block:02x?}");
        }

        // The error register is the second byte of the task file. A refused
        // command block reports its sense key in the top half of it; a
        // command the drive does not take at all reports "aborted".
        let refused = |error: u32| ATA_READY | ATA_ERR | (error << 8);
        let Some(drive) = self.ports[port].optical.as_mut() else {
            return true;
        };
        let answer = match command {
            ATA_IDENTIFY_PACKET => Ok(drive.identify()),
            ATA_PACKET => drive
                .execute(&block)
                .map_err(|r| refused(u32::from(r.key) << 4)),
            ATA_SET_FEATURES | ATA_DEVICE_RESET => Ok(Vec::new()),
            // Including plain IDENTIFY: a packet device refuses it, and the
            // refusal is how a driver that guessed wrong learns what it has.
            _ => Err(refused(ATA_ERROR_ABORT)),
        };
        match answer {
            Ok(data) => {
                let moved = self.scatter(bus, prdt, prdt_len, &data);
                bus.write32(header + 4, moved as u32);
                self.ports[port].tfd = ATA_READY;
                true
            }
            Err(tfd) => {
                bus.write32(header + 4, 0);
                self.ports[port].tfd = tfd;
                false
            }
        }
    }

    /// Execute one command slot. Returns whether it was a queued command
    /// that succeeded, which is finished differently from the others.
    fn run_slot(&mut self, bus: &mut dyn Bus, port: usize, slot: u32) -> Ran {
        let header = self.ports[port].clb + u64::from(slot) * 32;
        let dw0 = bus.read32(header);
        let prdt_len = (dw0 >> 16) as usize;
        let table = u64::from(bus.read32(header + 8)) | (u64::from(bus.read32(header + 12)) << 32);
        if table == 0 {
            return Ran::Plain;
        }

        // The command FIS sits at the front of the table. Byte 2 is the ATA
        // command, and the address is spread across three registers plus their
        // "expanded" halves, which is how 48-bit addressing was bolted on.
        let command = bus.read8(table + 2);

        // The 48-bit commands and the 28-bit ones read their address and
        // count from different places, and reading one as the other is not a
        // near miss.
        //
        // A 28-bit command's address stops at twenty-eight bits — the top
        // four live in the device register — and its count is a single byte
        // in which zero means two hundred and fifty-six. Read as a 48-bit
        // command, that byte pair is zero, which means *sixty-five thousand*
        // sectors: a thirty-two megabyte transfer the controller refuses, so
        // the driver retries, and is refused again, for ever. Windows
        // formatting a volume issues exactly these, and sat rewriting the
        // same four blocks until it was killed.
        let queued = matches!(command, ATA_READ_FPDMA_QUEUED | ATA_WRITE_FPDMA_QUEUED);
        let wide = queued
            || matches!(
                command,
                ATA_READ_DMA_EXT | ATA_WRITE_DMA_EXT | ATA_VERIFY_EXT
            );
        let lba = if wide {
            u64::from(bus.read8(table + 4))
                | (u64::from(bus.read8(table + 5)) << 8)
                | (u64::from(bus.read8(table + 6)) << 16)
                | (u64::from(bus.read8(table + 8)) << 24)
                | (u64::from(bus.read8(table + 9)) << 32)
                | (u64::from(bus.read8(table + 10)) << 40)
        } else {
            u64::from(bus.read8(table + 4))
                | (u64::from(bus.read8(table + 5)) << 8)
                | (u64::from(bus.read8(table + 6)) << 16)
                | (u64::from(bus.read8(table + 7) & 0x0F) << 24)
        };
        let count = if queued {
            // A queued command's count is in the features registers; its
            // count register holds the tag instead.
            match u64::from(bus.read8(table + 3)) | (u64::from(bus.read8(table + 11)) << 8) {
                0 => 65536,
                n => n,
            }
        } else if wide {
            match u64::from(bus.read8(table + 12)) | (u64::from(bus.read8(table + 13)) << 8) {
                0 => 65536,
                n => n,
            }
        } else {
            match u64::from(bus.read8(table + 12)) {
                0 => 256,
                n => n,
            }
        };

        if std::env::var_os("BEEMU_AHCITRACE").is_some() {
            // Every command, in order. A driver that has stopped making
            // progress is waiting on one particular command, and which one it
            // was is not visible from anywhere else.
            eprintln!(
                "beemu: ahci p{port} s{slot} cmd {command:#04x} lba {lba} count {count} prdt {prdt_len}"
            );
        }

        // The scatter-gather list follows the command, at a fixed offset.
        let prdt = table + 0x80;

        let bytes = match command {
            ATA_IDENTIFY => {
                let id = self.identify(port);
                self.scatter(bus, prdt, prdt_len, &id)
            }
            // Reading, writing and flushing are the disk's to do, on its own
            // thread; the command finishes in `collect` when it has.
            ATA_READ_DMA | ATA_READ_DMA_EXT | ATA_READ_FPDMA_QUEUED
            | ATA_WRITE_DMA | ATA_WRITE_DMA_EXT | ATA_WRITE_FPDMA_QUEUED
            | ATA_FLUSH_CACHE | ATA_FLUSH_CACHE_EXT => {
                let len = (count as usize).saturating_mul(SECTOR as usize);
                let work = match command {
                    ATA_FLUSH_CACHE | ATA_FLUSH_CACHE_EXT => Work::Flush,
                    _ if len > MAX_TRANSFER => {
                        self.fail(port);
                        return Ran::Plain;
                    }
                    ATA_READ_DMA | ATA_READ_DMA_EXT | ATA_READ_FPDMA_QUEUED => {
                        Work::Read { lba, len }
                    }
                    // What is to be written is taken from the guest now: the
                    // disk's thread has no way into guest memory, and the
                    // guest is free to reuse the buffer once told it is done.
                    _ => Work::Write { lba, data: self.gather(bus, prdt, prdt_len, len) },
                };
                return if self.hand_over(port, slot, queued, header, prdt, prdt_len, work) {
                    Ran::WithDisk
                } else {
                    Ran::Plain
                };
            }
            // Accepted and does nothing: a driver sets transfer modes and
            // waits for the acknowledgement before going on.
            ATA_SET_FEATURES | ATA_VERIFY_EXT => 0,
            _ => {
                self.fail(port);
                return Ran::Plain;
            }
        };

        // How much was moved goes back in the command header, which is what a
        // driver checks to see it got everything it asked for.
        bus.write32(header + 4, bytes as u32);
        self.ports[port].tfd = ATA_READY;
        if queued {
            Ran::Queued
        } else {
            Ran::Plain
        }
    }

    fn fail(&mut self, port: usize) {
        self.ports[port].tfd = ATA_READY | ATA_ERR;
    }

    /// Write `data` out across the descriptors the driver provided.
    ///
    /// Each names an address and a length, and together they are where the
    /// data belongs — which need not be one contiguous span, because the
    /// guest's own buffer rarely is.
    fn scatter(&self, bus: &mut dyn Bus, prdt: u64, entries: usize, data: &[u8]) -> usize {
        let mut done = 0usize;
        for i in 0..entries.min(0xFFFF) {
            if done >= data.len() {
                break;
            }
            let e = prdt + (i as u64) * 16;
            let addr = u64::from(bus.read32(e)) | (u64::from(bus.read32(e + 4)) << 32);
            // The length is stored one less than it is, so a descriptor can
            // describe four megabytes in twenty-two bits and none can describe
            // nothing.
            let len = ((bus.read32(e + 12) & 0x3F_FFFF) + 1) as usize;
            let n = len.min(data.len() - done);
            bus.write_bytes(addr, &data[done..done + n]);
            done += n;
        }
        done
    }

    /// Collect `want` bytes from the descriptors, for a write.
    fn gather(&self, bus: &dyn Bus, prdt: u64, entries: usize, want: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(want.min(MAX_TRANSFER));
        for i in 0..entries.min(0xFFFF) {
            if out.len() >= want {
                break;
            }
            let e = prdt + (i as u64) * 16;
            let addr = u64::from(bus.read32(e)) | (u64::from(bus.read32(e + 4)) << 32);
            let len = ((bus.read32(e + 12) & 0x3F_FFFF) + 1) as usize;
            let n = len.min(want - out.len());
            let start = out.len();
            out.resize(start + n, 0);
            bus.read_bytes(addr, &mut out[start..]);
        }
        out
    }

    /// The identify block: five hundred and twelve bytes describing the drive.
    ///
    /// The fields that matter are the ones a driver refuses to go on without:
    /// that it supports 48-bit addressing, and how many sectors it has both
    /// ways round. A drive that reports a size only in the 28-bit field is
    /// capped at 128 GiB however large it really is.
    fn identify(&self, port: usize) -> Vec<u8> {
        let sectors = self.ports[port]
            .disk
            .as_ref()
            .map(|d| d.sectors)
            .unwrap_or(0);
        let mut w = [0u16; 256];
        w[0] = 0x0040; // not removable, fixed device
        w[1] = 16383; // cylinders, as every modern drive lies
        w[3] = 16; // heads
        w[6] = 63; // sectors per track
        // Serial, firmware and model, space-padded and byte-swapped within
        // each word, which is how ATA has always carried text.
        //
        // The text is a real drive's, as the machine profile asks. It used
        // to read "beemu SATA disk", serial BEEMU000…, and the disk's model
        // is the first thing any inventory of a machine prints.
        //
        // The model is the one of that range with this many sectors, when
        // there is one: a drive that calls itself 500GB and holds 64 MB, or
        // 96 GiB, is contradicted by the next field anyone reads. And the
        // serial is this machine's and this port's: it was one constant,
        // the same on both disks of a machine and on every machine.
        put_ata_string(&mut w[10..20], &self.serial(port));
        put_ata_string(&mut w[23..27], "RVT04B6Q");
        put_ata_string(&mut w[27..47], model_for(sectors));
        w[47] = 0x8010; // maximum sectors per multiple command
        w[49] = 0x0300; // LBA and DMA supported
        w[50] = 0x4000;
        w[53] = 0x0006; // words 64-70 and 88 are valid
        let lba28 = sectors.min(0x0FFF_FFFF) as u32;
        w[60] = lba28 as u16;
        w[61] = (lba28 >> 16) as u16;
        w[63] = 0x0007; // multiword DMA modes
        w[64] = 0x0003; // PIO modes 3 and 4
        w[75] = 31; // queue depth, one less than the slots
        // Serial ATA capabilities: native command queueing (bit 8), at
        // 1.5, 3 and 6 Gb/s. Without it Windows sends one command, waits for
        // its interrupt and only then sends the next — a doorbell, an
        // interrupt and a round of register reads for every four kilobytes.
        w[76] = 0x010E;
        w[80] = 0x01F0; // ATA-4 through ATA-8
        w[82] = 0x0040; // write cache
        w[83] = 0x5400; // 48-bit addressing supported, flush cache ext
        w[84] = 0x4000;
        w[85] = 0x0040;
        w[86] = 0x1400; // 48-bit addressing enabled
        w[87] = 0x4000;
        w[88] = 0x203F; // ultra DMA modes
        // The 48-bit sector count, which is the one that decides the size.
        w[100] = sectors as u16;
        w[101] = (sectors >> 16) as u16;
        w[102] = (sectors >> 32) as u16;
        w[103] = (sectors >> 48) as u16;
        w[106] = 0x4000; // logical sectors are 512 bytes
        w[217] = 0x0001; // not a rotating drive

        let mut out = Vec::with_capacity(512);
        for x in w {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    /// The serial number of the drive on `port`: the shape that range's
    /// have, with digits drawn from what the machine was seeded with.
    fn serial(&self, port: usize) -> String {
        let mut x = self.serial_seed ^ (port as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        x = x.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        x ^= x >> 29;
        format!("S4XBNF0M{:06}{}", x % 1_000_000, (b'A' + ((x >> 40) % 26) as u8) as char)
    }

    /// Say a command finished: leave a register FIS where the driver told us
    /// to, flag the cause, and raise the line if it is listening.
    fn complete(&mut self, bus: &mut dyn Bus, port: usize) {
        let p = &self.ports[port];
        // The received-FIS area has a fixed layout; a device-to-host register
        // FIS goes at offset 0x40, and a driver reads the drive's status out
        // of it rather than from a register.
        if p.fb != 0 && p.cmd & CMD_FIS_RECEIVE_ENABLE != 0 {
            let at = p.fb + 0x40;
            bus.write8(at, 0x34); // a device-to-host register FIS
            bus.write8(at + 1, 0x40); // interrupt
            bus.write8(at + 2, p.tfd as u8); // status
            bus.write8(at + 3, (p.tfd >> 8) as u8); // error
        }
        self.ports[port].is |= INT_D2H_REGISTER_FIS;
        self.is |= 1 << port;
        self.update_irq();
    }

    /// Drive the interrupt line to match the causes still outstanding.
    ///
    /// Held, not pulsed. This is a PCI device on a line it shares — with the
    /// power-management interrupt, among others — and such a line is level
    /// triggered: it stays asserted until the device's own status says it has
    /// been dealt with. A pulse is lost whenever a second completion lands
    /// before the guest has acknowledged the first, and the guest then waits
    /// for a completion that already happened.
    fn update_irq(&mut self) {
        let asserted = self.ghc & GHC_INTERRUPT_ENABLE != 0
            && self
                .ports
                .iter()
                .any(|p| {
                    p.is & p.ie & (INT_D2H_REGISTER_FIS | INT_SET_DEVICE_BITS | INT_TASK_FILE_ERROR)
                        != 0
                });
        if let Some(pic) = &self.pic {
            pic.borrow_mut().set_line(self.irq, asserted);
        }
    }

    fn port_read(&self, port: usize, off: u64) -> u32 {
        let Some(p) = self.ports.get(port) else {
            return 0;
        };
        match off {
            P_CLB => p.clb as u32,
            P_CLBU => (p.clb >> 32) as u32,
            P_FB => p.fb as u32,
            P_FBU => (p.fb >> 32) as u32,
            P_IS => p.is,
            P_IE => p.ie,
            P_CMD => p.cmd,
            P_TFD => p.tfd,
            // What is on the port. A driver reads this to decide how to drive
            // it, and answering for an empty port invents a disk.
            P_SIG => {
                if p.optical.is_some() {
                    SIG_SATA_OPTICAL
                } else if p.present() {
                    SIG_SATA_DISK
                } else {
                    0xFFFF_FFFF
                }
            }
            P_SSTS => p.ssts,
            P_SCTL => p.sctl,
            P_SERR => p.serr,
            P_SACT => p.sact,
            P_CI => p.ci,
            _ => 0,
        }
    }

    fn port_write(&mut self, port: usize, off: u64, v: u32) {
        let Some(p) = self.ports.get_mut(port) else {
            return;
        };
        match off {
            P_CLB => p.clb = (p.clb & !0xFFFF_FFFF) | u64::from(v & !0x3FF),
            P_CLBU => p.clb = (p.clb & 0xFFFF_FFFF) | (u64::from(v) << 32),
            P_FB => p.fb = (p.fb & !0xFFFF_FFFF) | u64::from(v & !0xFF),
            P_FBU => p.fb = (p.fb & 0xFFFF_FFFF) | (u64::from(v) << 32),
            // Cleared by writing one, like every other "something happened"
            // register: treating them as ordinary bits means acknowledging a
            // cause sets it again.
            P_IS => {
                p.is &= !v;
                self.is &= !(1 << port);
                // The line follows the causes: acknowledging the last one is
                // what releases it.
                self.update_irq();
            }
            P_IE => {
                p.ie = v;
                self.update_irq();
            }
            P_CMD => {
                // The running bits are the controller's answer to the start
                // bits, not something software sets. A driver waits for them
                // to follow what it asked for, and stopping a port it can no
                // longer see stopped is how a reset hangs.
                let mut c = v & !(CMD_LIST_RUNNING | CMD_FIS_RECEIVE_RUNNING);
                if c & CMD_START != 0 {
                    c |= CMD_LIST_RUNNING;
                }
                if c & CMD_FIS_RECEIVE_ENABLE != 0 {
                    c |= CMD_FIS_RECEIVE_RUNNING;
                }
                // Stopping a port forgets what was issued on it. This is how
                // a driver recovers from a refused command: the slot stays
                // issued until the port is stopped, and a slot that survived
                // the stop would be run again the moment it restarted.
                if c & CMD_START == 0 {
                    p.ci = 0;
                    p.sact = 0;
                    p.abandon();
                    if p.tfd & ATA_ERR != 0 {
                        p.tfd = ATA_READY;
                    }
                }
                p.cmd = c;
            }
            P_SERR => p.serr &= !v,
            P_SACT => p.sact |= v,
            // Software drives the link through this: it asks for a reset, sees
            // the link go down, then releases it and waits for it to come back
            // up. Answering nothing at all leaves it waiting through every
            // timeout it has before deciding to carry on anyway.
            P_SCTL => {
                p.sctl = v;
                // A link held in reset has no commands on it.
                if v & SCTL_DET == SCTL_DET_INIT {
                    p.abandon();
                }
                p.ssts = match (v & SCTL_DET, p.present()) {
                    // Held in reset: something is there, but nothing is
                    // talking to it.
                    (SCTL_DET_INIT, true) => SSTS_DET_PRESENT,
                    (SCTL_DET_INIT, false) | (SCTL_DET_DISABLE, _) => SSTS_DET_NONE,
                    // Released, or never asked for: the link is up as fast as
                    // there is anything to bring up, since there is no wire.
                    (_, true) => {
                        // The link changed, which software is told about here
                        // and acknowledges by writing it back. Reporting a
                        // reset that left no trace makes it doubt the reset.
                        p.serr |= SERR_DIAG_EXCHANGE;
                        SSTS_PRESENT
                    }
                    (_, false) => SSTS_DET_NONE,
                };
            }
            P_CI => {
                p.ci |= v;
                if v != 0 {
                    self.pending.push(port);
                }
            }
            _ => {}
        }
    }
}

/// How many sectors the drives of the range these call themselves have, by
/// the capacity in their name: an image made exactly this large is a drive
/// that says what it is.
pub const REAL_DRIVE_SECTORS: [(u64, &str); 4] = [
    (488_397_168, "Samsung SSD 860 EVO 250GB"),
    (976_773_168, "Samsung SSD 860 EVO 500GB"),
    (1_953_525_168, "Samsung SSD 860 EVO 1TB"),
    (3_907_029_168, "Samsung SSD 860 EVO 2TB"),
];

/// The model a drive of `sectors` calls itself: the real one of that size,
/// or, for a size no drive of the range has, the one it always did.
fn model_for(sectors: u64) -> &'static str {
    REAL_DRIVE_SECTORS.iter().find(|m| m.0 == sectors).map_or("Samsung SSD 860 EVO 500GB", |m| m.1)
}

/// Put text into an identify block the way ATA carries it: fixed width, space
/// padded, and byte-swapped within each word.
fn put_ata_string(words: &mut [u16], text: &str) {
    let b = text.as_bytes();
    for (i, w) in words.iter_mut().enumerate() {
        let hi = *b.get(i * 2).unwrap_or(&b' ');
        let lo = *b.get(i * 2 + 1).unwrap_or(&b' ');
        *w = (u16::from(hi) << 8) | u16::from(lo);
    }
}

impl Mmio for Ahci {
    fn mmio_read(&self, offset: u64, _len: u8) -> u64 {
        let v: u32 = if offset >= PORT_BASE {
            let port = ((offset - PORT_BASE) / PORT_STRIDE) as usize;
            self.port_read(port, (offset - PORT_BASE) % PORT_STRIDE)
        } else {
            match offset {
                // Slots, ports, 64-bit addressing, and native command
                // queueing — every SATA controller of this decade has it,
                // and a driver that sees it batches its commands.
                REG_CAP => {
                    (COMMAND_SLOTS - 1) << 8
                        | (self.ports.len().saturating_sub(1) as u32)
                        | (1 << 31) // 64-bit addressing
                        | (1 << 30) // native command queueing
                        | (1 << 18) // AHCI mode only
                        | (0x3 << 20) // generation 3 speed
                }
                REG_GHC => self.ghc,
                REG_IS => self.is,
                REG_PI => self.implemented(),
                REG_VS => 0x0001_0300, // AHCI 1.3
                REG_CAP2 => 0,
                _ => 0,
            }
        };
        u64::from(v)
    }

    fn mmio_write(&mut self, offset: u64, _len: u8, val: u64) {
        let v = val as u32;
        if offset >= PORT_BASE {
            let port = ((offset - PORT_BASE) / PORT_STRIDE) as usize;
            self.port_write(port, (offset - PORT_BASE) % PORT_STRIDE, v);
            return;
        }
        match offset {
            REG_GHC => {
                if v & GHC_RESET != 0 {
                    // A reset clears everything but what is plugged in. The
                    // reset bit reads back as zero once it is done, and a
                    // driver spins on that.
                    for p in &mut self.ports {
                        let disk = p.disk.take();
                        let optical = p.optical.take();
                        // The count of lives goes on: what the disk is still
                        // doing was for the port as it was before this.
                        let epoch = p.epoch + 1;
                        *p = Port::with(disk, optical);
                        p.epoch = epoch;
                    }
                    self.is = 0;
                    self.ghc = GHC_AHCI_ENABLE;
                    return;
                }
                self.ghc = v | GHC_AHCI_ENABLE;
                self.update_irq();
            }
            REG_IS => {
                self.is &= !v;
                self.update_irq();
            }
            _ => {}
        }
    }
}

impl PciDevice for Ahci {
    fn config_read(&self, offset: u8) -> u32 {
        let i = (offset / 4) as usize;
        if i == 9 && self.sizing {
            return !(BAR_LEN as u32 - 1);
        }
        self.config.get(i).copied().unwrap_or(0)
    }

    fn config_write(&mut self, offset: u8, val: u32) {
        let i = (offset / 4) as usize;
        match i {
            1 => self.config[1] = (self.config[1] & 0xFFFF_0000) | (val & 0xFFFF),
            9 => self.sizing = val == 0xFFFF_FFFF,
            _ => {}
        }
    }

    fn bdf(&self) -> u32 {
        self.bdf
    }

    fn name(&self) -> &str {
        "ahci"
    }
}

/// The controller as PCI enumeration sees it, sharing one model with the bus.
pub struct AhciPci(pub std::rc::Rc<std::cell::RefCell<Ahci>>);

impl PciDevice for AhciPci {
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
        "ahci"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::MemoryDisk;
    use beemu_mem::PhysBus;

    fn controller() -> Ahci {
        Ahci::new(5 << 11, vec![Some(Box::new(MemoryDisk::new(2048)))])
    }

    fn port0(off: u64) -> u64 {
        PORT_BASE + off
    }

    /// The class code is what makes an operating system load a SATA driver,
    /// and `storahci` and `ahci` both dispatch on exactly this.
    #[test]
    fn it_is_an_ahci_sata_controller() {
        let c = controller();
        assert_eq!(c.config_read(8), CLASS_AHCI, "class 01, subclass 06, AHCI");
        assert_eq!(c.config_read(0x24) & !0xF, DEFAULT_BAR as u32, "the window is BAR 5");
    }

    /// A driver reads which ports exist and what is on them before it will
    /// touch either. An empty port must not answer as a disk.
    #[test]
    fn only_populated_ports_report_a_disk() {
        let c = Ahci::new(0, vec![Some(Box::new(MemoryDisk::new(64))), None]);
        assert_eq!(c.mmio_read(REG_PI, 4), 0b01, "one port populated");
        assert_eq!(c.mmio_read(port0(P_SIG), 4), u64::from(SIG_SATA_DISK));
        assert_ne!(c.mmio_read(port0(P_SSTS), 4) & 0xF, 0, "and present");

        let empty = PORT_BASE + PORT_STRIDE;
        assert_eq!(c.mmio_read(empty + P_SSTS, 4), 0, "the other is empty");
        assert_ne!(c.mmio_read(empty + P_SIG, 4), u64::from(SIG_SATA_DISK));
    }

    /// The running bits are the controller's answer, not something software
    /// sets. A driver waits for them to follow what it asked for.
    #[test]
    fn the_running_bits_follow_the_start_bits() {
        let mut c = controller();
        c.mmio_write(port0(P_CMD), 4, u64::from(CMD_START | CMD_FIS_RECEIVE_ENABLE));
        let cmd = c.mmio_read(port0(P_CMD), 4) as u32;
        assert_ne!(cmd & CMD_LIST_RUNNING, 0, "the list is running");
        assert_ne!(cmd & CMD_FIS_RECEIVE_RUNNING, 0, "and so is FIS receive");

        c.mmio_write(port0(P_CMD), 4, 0);
        let cmd = c.mmio_read(port0(P_CMD), 4) as u32;
        assert_eq!(cmd & CMD_LIST_RUNNING, 0, "and they stop when it stops");
    }

    /// Software resets a link by asking for it, watching it go down, then
    /// releasing it and watching it come back. Every step has to be visible,
    /// including the register reading back what was written — libata writes
    /// this and reads it again, and a register that always answers zero has
    /// it report "failed to resume link" for a link that is perfectly fine.
    #[test]
    fn the_link_can_be_reset_and_says_so_at_every_step() {
        let mut c = controller();
        assert_eq!(
            c.mmio_read(port0(P_SSTS), 4) as u32 & 0xF,
            SSTS_DET_ESTABLISHED,
            "up to begin with"
        );

        // Hold it in reset: the device is still there, the link is not.
        c.mmio_write(port0(P_SCTL), 4, u64::from(SCTL_DET_INIT));
        assert_eq!(
            c.mmio_read(port0(P_SCTL), 4) as u32 & SCTL_DET,
            SCTL_DET_INIT,
            "read back as written"
        );
        assert_eq!(
            c.mmio_read(port0(P_SSTS), 4) as u32 & 0xF,
            SSTS_DET_PRESENT,
            "present, not communicating"
        );

        // Release it.
        c.mmio_write(port0(P_SCTL), 4, 0);
        assert_eq!(
            c.mmio_read(port0(P_SSTS), 4) as u32 & 0xF,
            SSTS_DET_ESTABLISHED,
            "and it comes back"
        );
        assert_ne!(
            c.mmio_read(port0(P_SERR), 4) as u32 & SERR_DIAG_EXCHANGE,
            0,
            "with the change recorded, so the reset left a trace"
        );

        // Which software acknowledges by writing it back.
        c.mmio_write(port0(P_SERR), 4, u64::from(SERR_DIAG_EXCHANGE));
        assert_eq!(c.mmio_read(port0(P_SERR), 4) as u32 & SERR_DIAG_EXCHANGE, 0);
    }

    /// Disabling the interface takes the link down and leaves it down — an
    /// empty port must not come back as a disk.
    #[test]
    fn disabling_the_interface_keeps_the_link_down() {
        let mut c = controller();
        c.mmio_write(port0(P_SCTL), 4, u64::from(SCTL_DET_DISABLE));
        assert_eq!(c.mmio_read(port0(P_SSTS), 4) as u32 & 0xF, SSTS_DET_NONE);
    }

    /// Set a port up the way a driver does, and issue one command.
    /// Native command queueing, as a driver uses it: advertised by the
    /// controller and the drive, two commands set active and issued with one
    /// doorbell, and both finished by one Set Device Bits FIS that names
    /// their tags, with the tags cleared from PxSACT and one interrupt.
    #[test]
    fn queued_commands_finish_together_and_say_which() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        assert_ne!(c.mmio_read(REG_CAP, 4) & (1 << 30), 0, "the controller queues");
        let id = c.identify(0);
        assert_ne!(u16::from_le_bytes([id[152], id[153]]) & (1 << 8), 0, "and so does the drive");

        c.mmio_write(REG_GHC, 4, u64::from(GHC_AHCI_ENABLE | GHC_INTERRUPT_ENABLE));
        c.mmio_write(port0(P_CLB), 4, 0x10000);
        c.mmio_write(port0(P_FB), 4, 0x20000);
        c.mmio_write(port0(P_IE), 4, u64::from(INT_SET_DEVICE_BITS));
        c.mmio_write(port0(P_CMD), 4, u64::from(CMD_START | CMD_FIS_RECEIVE_ENABLE));
        // Slot 3 writes sector 40 from 0x50000; slot 5 reads it to 0x60000.
        for (slot, command, buf, table) in [
            (3u64, ATA_WRITE_FPDMA_QUEUED, 0x50000u32, 0x30000u64),
            (5, ATA_READ_FPDMA_QUEUED, 0x60000, 0x31000),
        ] {
            bus.write32(0x10000 + slot * 32, 1 << 16);
            bus.write32(0x10008 + slot * 32, table as u32);
            bus.write8(table, 0x27);
            bus.write8(table + 1, 0x80);
            bus.write8(table + 2, command);
            bus.write8(table + 3, 1); // one sector, in the features field
            bus.write8(table + 4, 40);
            bus.write8(table + 12, (slot as u8) << 3); // the tag
            bus.write32(table + 0x80, buf);
            bus.write32(table + 0x8C, 511);
        }
        bus.write_bytes(0x50000, &[0xC3; 512]);
        c.mmio_write(port0(P_SACT), 4, (1 << 3) | (1 << 5));
        c.mmio_write(port0(P_CI), 4, (1 << 3) | (1 << 5));
        c.service(&mut bus);

        let mut back = [0u8; 512];
        bus.read_bytes(0x60000, &mut back);
        assert_eq!(back, [0xC3; 512], "written, then read back, in slot order");
        assert_eq!(c.mmio_read(port0(P_CI), 4), 0);
        assert_eq!(c.mmio_read(port0(P_SACT), 4), 0, "both tags finished");
        assert_eq!(bus.read8(0x20058), 0xA1, "a Set Device Bits FIS");
        assert_eq!(bus.read32(0x2005C), (1 << 3) | (1 << 5), "naming both tags");
        assert_eq!(c.mmio_read(port0(P_IS), 4) as u32, INT_SET_DEVICE_BITS, "one cause, not a register FIS");
    }

    /// A disk that does nothing until it is told to, as one with a head to
    /// move does nothing for ten milliseconds.
    struct Slow(MemoryDisk, std::sync::mpsc::Receiver<()>);

    impl Disk for Slow {
        fn sectors(&self) -> u64 {
            self.0.sectors()
        }
        fn read(&mut self, lba: u64, buf: &mut [u8]) -> std::io::Result<()> {
            let _ = self.1.recv();
            self.0.read(lba, buf)
        }
        fn write(&mut self, lba: u64, data: &[u8]) -> std::io::Result<()> {
            self.0.write(lba, data)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// With somebody to call when it has finished, the disk works while the
    /// machine runs: the command stays issued and says nothing until the
    /// disk is done, and then finishes as it always did. And a port stopped
    /// in the meantime hears nothing of what was issued before the stop.
    #[test]
    fn a_slow_disk_does_not_hold_the_machine() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut bus = PhysBus::new(1 << 20);
        let (go, gate) = std::sync::mpsc::channel();
        let mut disk = MemoryDisk::new(2048);
        disk.write(40, &[0x5A; 512]).unwrap();
        let mut c = Ahci::new(0, vec![Some(Box::new(Slow(disk, gate)))]);
        let called = std::sync::Arc::new(AtomicUsize::new(0));
        let n = called.clone();
        c.set_notify(Box::new(move || {
            n.fetch_add(1, Ordering::SeqCst);
        }));
        let finished = |want| {
            while called.load(Ordering::SeqCst) < want {
                std::thread::yield_now();
            }
        };

        c.mmio_write(REG_GHC, 4, u64::from(GHC_AHCI_ENABLE | GHC_INTERRUPT_ENABLE));
        c.mmio_write(port0(P_CLB), 4, 0x10000);
        c.mmio_write(port0(P_FB), 4, 0x20000);
        c.mmio_write(port0(P_IE), 4, u64::from(INT_SET_DEVICE_BITS));
        let start = u64::from(CMD_START | CMD_FIS_RECEIVE_ENABLE);
        c.mmio_write(port0(P_CMD), 4, start);
        // Slot 5 reads sector 40 to 0x60000, queued.
        let (slot, table) = (5u64, 0x31000u64);
        bus.write32(0x10000 + slot * 32, 1 << 16);
        bus.write32(0x10008 + slot * 32, table as u32);
        bus.write8(table, 0x27);
        bus.write8(table + 1, 0x80);
        bus.write8(table + 2, ATA_READ_FPDMA_QUEUED);
        bus.write8(table + 3, 1);
        bus.write8(table + 4, 40);
        bus.write8(table + 12, (slot as u8) << 3);
        bus.write32(table + 0x80, 0x60000);
        bus.write32(table + 0x8C, 511);

        c.mmio_write(port0(P_SACT), 4, 1 << 5);
        c.mmio_write(port0(P_CI), 4, 1 << 5);
        c.service(&mut bus);
        assert_eq!(c.mmio_read(port0(P_CI), 4), 1 << 5, "still issued: the disk has it");
        assert_eq!(c.mmio_read(port0(P_IS), 4), 0, "and nothing has happened yet");
        assert!(!c.wants_service(), "nor is there anything to do meanwhile");
        // A second doorbell while it is out must not start it again.
        c.mmio_write(port0(P_CI), 4, 1 << 5);
        c.service(&mut bus);
        assert_eq!(c.mmio_read(port0(P_IS), 4), 0);

        go.send(()).unwrap();
        finished(1);
        assert!(c.wants_service(), "the disk has finished, and said so");
        c.service(&mut bus);
        let mut back = [0u8; 512];
        bus.read_bytes(0x60000, &mut back);
        assert_eq!(back, [0x5A; 512]);
        assert_eq!(c.mmio_read(port0(P_CI), 4), 0);
        assert_eq!(c.mmio_read(port0(P_SACT), 4), 0);
        assert_eq!(bus.read32(0x2005C), 1 << 5, "the tag, in a Set Device Bits FIS");
        assert_eq!(c.mmio_read(port0(P_IS), 4) as u32, INT_SET_DEVICE_BITS);

        // Again, and this time the port is stopped while the disk works.
        c.mmio_write(port0(P_IS), 4, u64::from(INT_SET_DEVICE_BITS));
        bus.write_bytes(0x60000, &[0; 512]);
        c.mmio_write(port0(P_SACT), 4, 1 << 5);
        c.mmio_write(port0(P_CI), 4, 1 << 5);
        c.service(&mut bus);
        c.mmio_write(port0(P_CMD), 4, 0);
        c.mmio_write(port0(P_CMD), 4, start);
        go.send(()).unwrap();
        finished(2);
        c.service(&mut bus);
        assert_eq!(c.mmio_read(port0(P_IS), 4), 0, "nothing is said of a command the stop forgot");
        bus.read_bytes(0x60000, &mut back);
        assert_eq!(back, [0; 512], "and nothing written into the guest for it");
        assert!(!c.wants_service());
    }

    fn issue(bus: &mut PhysBus, c: &mut Ahci, command: u8, lba: u64, count: u16, buf: u64, len: u32) {
        c.mmio_write(REG_GHC, 4, u64::from(GHC_AHCI_ENABLE | GHC_INTERRUPT_ENABLE));
        c.mmio_write(port0(P_CLB), 4, 0x10000);
        c.mmio_write(port0(P_FB), 4, 0x20000);
        c.mmio_write(port0(P_IE), 4, u64::from(INT_D2H_REGISTER_FIS));
        c.mmio_write(port0(P_CMD), 4, u64::from(CMD_START | CMD_FIS_RECEIVE_ENABLE));

        // Command header for slot 0: one descriptor, table at 0x30000.
        bus.write32(0x10000, 1 << 16);
        bus.write32(0x10008, 0x30000);
        bus.write32(0x1000C, 0);

        // The command itself, at the front of the table.
        bus.write8(0x30000, 0x27); // host-to-device register FIS
        bus.write8(0x30001, 0x80); // this is a command
        bus.write8(0x30002, command);
        bus.write8(0x30004, lba as u8);
        bus.write8(0x30005, (lba >> 8) as u8);
        bus.write8(0x30006, (lba >> 16) as u8);
        bus.write8(0x30008, (lba >> 24) as u8);
        bus.write8(0x30009, (lba >> 32) as u8);
        bus.write8(0x3000A, (lba >> 40) as u8);
        bus.write8(0x3000C, count as u8);
        bus.write8(0x3000D, (count >> 8) as u8);

        // One scatter-gather descriptor, at the table's fixed offset.
        bus.write32(0x30080, buf as u32);
        bus.write32(0x30084, 0);
        bus.write32(0x3008C, len - 1); // stored one less than it is

        c.mmio_write(port0(P_CI), 4, 1);
        c.service(bus);
    }

    /// The 28-bit commands count their sectors in one byte, where zero means
    /// two hundred and fifty-six — not the sixty-five thousand that the same
    /// zero means for a 48-bit command.
    ///
    /// Reading one as the other asks for a thirty-two megabyte transfer, which
    /// the controller refuses; the driver retries, is refused again, and never
    /// gets anywhere. Windows formatting a volume issues these, and sat
    /// rewriting the same four blocks for as long as it was left running.
    #[test]
    fn a_twenty_eight_bit_write_counts_its_sectors_in_one_byte() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        for (i, b) in (0..512 * 2).map(|i| (i % 251) as u8).enumerate() {
            bus.write8(0x50000 + i as u64, b);
        }

        // Count zero, as a 28-bit command: two hundred and fifty-six sectors.
        // Only two are actually described, which is what limits the transfer.
        issue(&mut bus, &mut c, ATA_WRITE_DMA, 40, 0, 0x50000, 512 * 2);
        assert_eq!(
            c.mmio_read(port0(P_TFD), 4) as u32 & ATA_ERR,
            0,
            "a count of zero is 256 sectors, not a refusal"
        );

        issue(&mut bus, &mut c, ATA_READ_DMA, 40, 2, 0x60000, 512 * 2);
        for i in 0..512 * 2u64 {
            assert_eq!(bus.read8(0x60000 + i), bus.read8(0x50000 + i), "byte {i}");
        }
    }

    /// A 28-bit address is twenty-eight bits, and the bytes that carry the
    /// upper half of a 48-bit one are not part of it. Reading them anyway
    /// sends the transfer somewhere else entirely.
    #[test]
    fn a_twenty_eight_bit_address_ignores_the_expanded_bytes() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();

        bus.write8(0x50000, 0xA5);
        issue(&mut bus, &mut c, ATA_WRITE_DMA, 5, 1, 0x50000, 512);

        // The same command again, with the bytes only a 48-bit command reads
        // set to something impossible. It must still land on sector five.
        bus.write8(0x50000, 0x5A);
        bus.write8(0x30008, 0xFF);
        bus.write8(0x30009, 0xFF);
        bus.write8(0x3000A, 0xFF);
        c.mmio_write(port0(P_CI), 4, 1);
        c.service(&mut bus);

        issue(&mut bus, &mut c, ATA_READ_DMA, 5, 1, 0x60000, 512);
        assert_eq!(
            bus.read8(0x60000),
            0x5A,
            "the second write went to sector five, not past the end of the disk"
        );
    }

    /// The identify block is what a driver sizes the disk from. Reporting a
    /// size only in the 28-bit field caps the drive at 128 GiB however large
    /// it is.
    #[test]
    fn identify_reports_the_disk_and_its_real_size() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = Ahci::new(0, vec![Some(Box::new(MemoryDisk::new(4096)))]);
        issue(&mut bus, &mut c, ATA_IDENTIFY, 0, 1, 0x40000, 512);

        let word = |n: u64| bus.read16(0x40000 + n * 2) as u64;
        let lba48 = word(100) | (word(101) << 16) | (word(102) << 32) | (word(103) << 48);
        assert_eq!(lba48, 4096, "the 48-bit sector count");
        assert_ne!(word(83) & 0x0400, 0, "48-bit addressing supported");
        assert_ne!(word(86) & 0x0400, 0, "and enabled");
        // The model, byte-swapped within each word as ATA carries text.
        let mut model = String::new();
        for i in 27..47u64 {
            let w = word(i);
            model.push((w >> 8) as u8 as char);
            model.push((w & 0xFF) as u8 as char);
        }
        assert!(model.starts_with("Samsung SSD 860 EVO"), "got {model:?}");
    }

    /// A drive calls itself by the capacity it has, and no two drives of a
    /// machine, nor the same port of two machines, share a serial number:
    /// both were one constant once, on a 64 MB disk that said 500GB.
    #[test]
    fn a_drive_says_what_size_it_is_and_has_a_serial_of_its_own() {
        assert_eq!(model_for(488_397_168), "Samsung SSD 860 EVO 250GB");
        assert_eq!(model_for(1_953_525_168), "Samsung SSD 860 EVO 1TB");
        let one = Ahci::new(0, vec![None, None]).with_serials_from(1);
        let other = Ahci::new(0, vec![None, None]).with_serials_from(2);
        assert_ne!(one.serial(0), one.serial(1));
        assert_ne!(one.serial(0), other.serial(0));
        assert_eq!(one.serial(0), Ahci::new(0, vec![None]).with_serials_from(1).serial(0));
        let s = one.serial(0);
        assert!(s.len() == 15 && s.starts_with("S4XBNF0M") && s.is_ascii(), "got {s:?}");
    }

    /// A write followed by a read gives back what was written, through the
    /// descriptors rather than a port.
    #[test]
    fn a_sector_written_comes_back() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();

        let payload: Vec<u8> = (0..512).map(|i| (i % 251) as u8).collect();
        bus.write_bytes(0x50000, &payload);
        issue(&mut bus, &mut c, ATA_WRITE_DMA_EXT, 9, 1, 0x50000, 512);

        issue(&mut bus, &mut c, ATA_READ_DMA_EXT, 9, 1, 0x60000, 512);
        let mut got = vec![0u8; 512];
        bus.read_bytes(0x60000, &mut got);
        assert_eq!(got, payload);
    }

    /// Finishing a command clears the slot's bit — which is what a driver
    /// polls to know it is done — and leaves a status FIS where it was told.
    #[test]
    fn finishing_a_command_clears_the_slot_and_reports_status() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        issue(&mut bus, &mut c, ATA_IDENTIFY, 0, 1, 0x40000, 512);

        assert_eq!(c.mmio_read(port0(P_CI), 4), 0, "the slot is free again");
        assert_ne!(c.mmio_read(port0(P_IS), 4) as u32 & INT_D2H_REGISTER_FIS, 0);
        assert_ne!(c.mmio_read(REG_IS, 4), 0, "and the host register agrees");
        // The received FIS: a device-to-host register FIS carrying the status.
        assert_eq!(bus.read8(0x20040), 0x34, "a register FIS");
        assert_ne!(bus.read8(0x20042) & ATA_READY as u8, 0, "drive ready");
        assert_eq!(bus.read8(0x20042) & ATA_ERR as u8, 0, "no error");
    }

    /// Interrupt causes are cleared by writing one to them; as ordinary bits
    /// the acknowledgement would set them again and the driver would service
    /// the same completion for ever.
    #[test]
    fn interrupt_causes_are_cleared_by_writing_one() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        issue(&mut bus, &mut c, ATA_IDENTIFY, 0, 1, 0x40000, 512);
        assert_ne!(c.mmio_read(port0(P_IS), 4), 0);

        c.mmio_write(port0(P_IS), 4, u64::from(INT_D2H_REGISTER_FIS));
        assert_eq!(c.mmio_read(port0(P_IS), 4), 0, "acknowledged");
        assert_eq!(c.mmio_read(REG_IS, 4), 0, "and the host register too");
    }

    /// A command the controller does not implement is reported as an error
    /// rather than silently succeeding — a driver that is told a write
    /// happened when it did not will not write it again.
    #[test]
    fn an_unknown_command_is_reported_as_an_error() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        issue(&mut bus, &mut c, 0x99, 0, 1, 0x40000, 512);
        assert_ne!(
            c.mmio_read(port0(P_TFD), 4) as u32 & ATA_ERR,
            0,
            "the error bit is set"
        );
    }

    /// Nothing is executed on a port the driver has not started, whatever is
    /// written to the issue register: the descriptors it points at are not
    /// set up yet, and following them reads whatever is in memory.
    #[test]
    fn a_stopped_port_runs_nothing() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        c.mmio_write(port0(P_CLB), 4, 0x10000);
        c.mmio_write(port0(P_CI), 4, 1);
        c.service(&mut bus);
        assert_eq!(c.mmio_read(port0(P_CI), 4), 1, "still outstanding");
        assert_eq!(c.mmio_read(REG_IS, 4), 0, "and nothing was reported");
    }

    /// A transfer larger than any driver issues is refused rather than
    /// allocated: the count comes from the guest.
    #[test]
    fn an_absurd_transfer_is_refused() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = controller();
        issue(&mut bus, &mut c, ATA_READ_DMA_EXT, 0, 0, 0x40000, 512);
        assert_ne!(c.mmio_read(port0(P_TFD), 4) as u32 & ATA_ERR, 0, "refused");
    }

    fn port1(off: u64) -> u64 {
        PORT_BASE + PORT_STRIDE + off
    }

    /// A disk on port zero and a disc in a drive on port one, whose every
    /// block starts with its own number.
    fn with_a_drive() -> Ahci {
        let mut disc = MemoryDisk::new(4 * 64);
        for block in 0..64u64 {
            disc.write(block * 4, &[block as u8; 2048]).unwrap();
        }
        controller().with_optical(1, Box::new(disc))
    }

    /// Send a command block to the drive on port one.
    fn packet(bus: &mut PhysBus, c: &mut Ahci, command: u8, block: &[u8], buf: u64, len: u32) {
        c.mmio_write(REG_GHC, 4, u64::from(GHC_AHCI_ENABLE | GHC_INTERRUPT_ENABLE));
        c.mmio_write(port1(P_CLB), 4, 0x50000);
        c.mmio_write(port1(P_FB), 4, 0x60000);
        c.mmio_write(
            port1(P_IE),
            4,
            u64::from(INT_D2H_REGISTER_FIS | INT_TASK_FILE_ERROR),
        );
        c.mmio_write(port1(P_CMD), 4, u64::from(CMD_START | CMD_FIS_RECEIVE_ENABLE));
        bus.write32(0x50000, 1 << 16);
        bus.write32(0x50008, 0x70000);
        bus.write32(0x5000C, 0);
        bus.write8(0x70000, 0x27);
        bus.write8(0x70001, 0x80);
        bus.write8(0x70002, command);
        bus.write_bytes(0x70000 + TABLE_COMMAND_BLOCK, &[0; 16]);
        bus.write_bytes(0x70000 + TABLE_COMMAND_BLOCK, block);
        bus.write32(0x70080, buf as u32);
        bus.write32(0x70084, 0);
        bus.write32(0x7008C, len - 1);
        c.mmio_write(port1(P_CI), 4, 1);
        c.service(bus);
    }

    /// The signature is how a driver decides which kind of driver to be.
    #[test]
    fn a_port_with_a_drive_on_it_says_so() {
        let c = with_a_drive();
        assert_eq!(c.mmio_read(port0(P_SIG), 4) as u32, SIG_SATA_DISK);
        assert_eq!(c.mmio_read(port1(P_SIG), 4) as u32, SIG_SATA_OPTICAL);
        assert_eq!(c.mmio_read(REG_PI, 4), 0b11, "both ports implemented");
        assert_eq!(c.mmio_read(port1(P_SSTS), 4) as u32 & 0xF, SSTS_DET_ESTABLISHED);
    }

    /// A read of the disc, as a command block inside a packet command, lands
    /// in the buffer the descriptors name.
    #[test]
    fn a_command_block_reads_the_disc() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = with_a_drive();
        // READ(10), block 5, two blocks.
        let read = [0x28, 0, 0, 0, 0, 5, 0, 0, 2, 0];
        packet(&mut bus, &mut c, ATA_PACKET, &read, 0x80000, 4096);
        assert_eq!(c.mmio_read(port1(P_CI), 4), 0, "finished");
        assert_eq!(c.mmio_read(port1(P_TFD), 4) as u32 & ATA_ERR, 0);
        assert_eq!(bus.read8(0x80000), 5);
        assert_eq!(bus.read8(0x80000 + 2048), 6);
        assert_eq!(bus.read32(0x50004), 4096, "and the count moved is reported");

        packet(&mut bus, &mut c, ATA_IDENTIFY_PACKET, &[], 0x80000, 512);
        assert_eq!(bus.read16(0x80000) >> 14, 0b10, "it identifies as a packet device");
    }

    /// A refusal has to be loud. The driver learns of it from the error
    /// cause alone, finds which command it was from the slot still being
    /// issued, and gets the port back by stopping and restarting it.
    #[test]
    fn a_refused_command_block_stops_the_port_until_it_is_restarted() {
        let mut bus = PhysBus::new(1 << 20);
        let mut c = with_a_drive();
        packet(&mut bus, &mut c, ATA_PACKET, &[0xFF], 0x80000, 512);
        let is = c.mmio_read(port1(P_IS), 4) as u32;
        assert_ne!(is & INT_TASK_FILE_ERROR, 0, "the error cause is raised");
        let tfd = c.mmio_read(port1(P_TFD), 4) as u32;
        assert_ne!(tfd & ATA_ERR, 0);
        assert_eq!((tfd >> 12) & 0xF, 5, "sense key: illegal request");
        assert_eq!(c.mmio_read(port1(P_CI), 4), 1, "the slot is still issued");
        assert_eq!(bus.read8(0x60000 + 0x43), (tfd >> 8) as u8, "and the FIS carries the error");

        c.mmio_write(port1(P_CMD), 4, u64::from(CMD_FIS_RECEIVE_ENABLE));
        assert_eq!(c.mmio_read(port1(P_CI), 4), 0, "stopping forgets it");
        assert_eq!(c.mmio_read(port1(P_TFD), 4) as u32 & ATA_ERR, 0);

        // And the plain IDENTIFY a disk answers is refused by a drive.
        c.mmio_write(port1(P_IS), 4, u64::from(u32::MAX));
        packet(&mut bus, &mut c, ATA_IDENTIFY, &[], 0x80000, 512);
        assert_ne!(c.mmio_read(port1(P_TFD), 4) as u32 & ATA_ERR, 0);
    }
}
