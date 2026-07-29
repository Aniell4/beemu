//! beemu — the VM binary. Wires memory, devices, CPU, timing, and the host
//! display into an interactive machine.
//!
//! Usage:
//!   beemu                     — boot the built-in Phase 3 kernel
//!   beemu <disk-image>        — boot from a disk image file (raw or ISO)
//!   BEEMU_HEADLESS=1 beemu    — headless mode (terminal output, no SDL window)

use beemu::bios;
use beemu::linux_boot;

use std::cell::{Cell, RefCell};
use std::env;
use std::rc::Rc;
use std::time::{Duration, Instant};

use beemu_cpu::{CpuBackend, CpuError, Interpreter, StopReason};
use beemu_devices::{Hpet, IdeController, IntelHostBridge, IoApic, IrqController, Kbc8042, Lapic, PciHostBridge, Pic, Pit, Port61, Rtc, Uart16550};
use beemu_gpu::{VgaText, VGA_CRTC_BASE, VGA_TEXT_BASE, VGA_TEXT_LEN};
use beemu_host_ui::{run_terminal, Display, InputEvent};
use beemu_mem::{PhysBus, Pio, PioBus, PioBusImpl};
use beemu_platform::MachineProfile;
use beemu_timing::VirtualClock;

use bios::BiosServices;
use beemu_cpu::regs::{RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15};

/// Embedded Phase-3 kernel (fallback when no disk image is provided).
const PHASE3_MBR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/phase3.bin"));

/// Real-mode MBR load address.
const MBR_LOAD: u64 = 0x7C00;

/// How large the hard disk claims to be when one is not sized explicitly.
/// It costs nothing until written, so the number only has to be big enough
/// not to get in the way.
const DEFAULT_DISK_GIB: u64 = 16;

/// Read `n` bytes from `offset` in a file, without reading anything else.
///
/// Used to look at the handful of structures on an installation medium that
/// say where its boot image is. Those are sixteen bytes in a file that may be
/// five gigabytes, and reading the file to find them is the difference
/// between a machine that starts at once and one that spends a minute and
/// five gigabytes of memory before it begins.
fn read_at(path: &str, offset: u64, n: usize) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; n];
    let mut got = 0;
    while got < n {
        match f.read(&mut buf[got..])? {
            0 => break,
            k => got += k,
        }
    }
    buf.truncate(got);
    Ok(buf)
}

/// Read at most `n` bytes from the front of a file, without minding that it
/// may be shorter — or very much longer.
fn read_prefix(path: &str, n: usize) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; n];
    let mut got = 0;
    while got < n {
        match f.read(&mut buf[got..])? {
            0 => break,
            k => got += k,
        }
    }
    buf.truncate(got);
    Ok(buf)
}

/// The disk on the SATA controller, if one was asked for.
fn sata_disk() -> Option<Box<dyn beemu_devices::disk::Disk>> {
    use beemu_devices::disk::{Disk, SparseImage, SECTOR};
    let path = env::var("BEEMU_SATA").ok()?;
    let gib: u64 = env::var("BEEMU_SATA_GIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_DISK_GIB);
    match SparseImage::open(std::path::Path::new(&path), gib * 1024 * 1024 * 1024 / SECTOR) {
        Ok(image) => {
            let have = image.sectors() * SECTOR / (1024 * 1024 * 1024);
            let used = image.allocated_bytes().unwrap_or(0) / (1024 * 1024);
            println!("beemu: sata {path} ({have} GiB, {used} MiB in use)");
            Some(Box::new(image))
        }
        Err(e) => {
            eprintln!("beemu: cannot open the SATA image {path}: {e}");
            None
        }
    }
}

/// The machine's hard disk, on the secondary IDE channel.
///
/// `BEEMU_DISK` names the image; without it the machine has no hard disk at
/// all, which is the right default for booting a live image and the wrong one
/// for installing. `BEEMU_DISK_GIB` sizes a new image — an existing one keeps
/// the size it already has, since the guest has a partition table describing
/// that size.
fn ide_hard_disk(
    pic: &Rc<RefCell<Pic>>,
) -> Option<Rc<RefCell<IdeController>>> {
    let path = env::var("BEEMU_DISK").ok()?;
    let gib: u64 = env::var("BEEMU_DISK_GIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_DISK_GIB);
    let sectors = gib * 1024 * 1024 * 1024 / beemu_devices::disk::SECTOR;

    match beemu_devices::disk::SparseImage::open(std::path::Path::new(&path), sectors) {
        Ok(image) => {
            use beemu_devices::disk::Disk;
            let have = image.sectors() * beemu_devices::disk::SECTOR / (1024 * 1024 * 1024);
            let used = image.allocated_bytes().unwrap_or(0) / (1024 * 1024);
            println!("beemu: disk {path} ({have} GiB, {used} MiB in use)");
            Some(Rc::new(RefCell::new(
                IdeController::with_disk(Box::new(image)).with_irq(pic.clone(), 15),
            )))
        }
        Err(e) => {
            eprintln!("beemu: cannot open the disk image {path}: {e}");
            None
        }
    }
}

/// What the display adapter says it is.
///
/// The class code is what decides the adapter's *role* — every operating
/// system finds its primary display by looking for a VGA-compatible
/// controller — but the vendor and device decide which driver tries to bind,
/// and that is a real trade-off rather than a free choice.
///
/// Claiming to be the integrated graphics of the machine profile beemu
/// otherwise presents would be the most convincing answer, and it is the wrong
/// one: Windows and Linux would both load the vendor's real driver, which
/// would then talk to a command engine, display pipes and power wells that are
/// not there. A display that is claimed and then not driven is a black screen.
///
/// So the adapter answers as something no vendor driver will claim, which
/// leaves both systems on the generic path they already have for a VESA
/// framebuffer — Windows' Basic Display Adapter, and Linux's `bochs-drm`,
/// which is in-tree and gives real kernel modesetting for nothing. It is a
/// recognisable identity to anyone looking for one, and pinning that down
/// belongs with the rest of the machine profile rather than here; `BEEMU_GPU_ID`
/// overrides it in the meantime.
const DISPLAY_VENDOR: u16 = 0x1234;
const DISPLAY_DEVICE: u16 = 0x1111;

/// Safety cap per batch of instructions before yielding to the event loop.
const BATCH_SIZE: u64 = 500_000;
/// Safety cap so a runaway guest can't loop forever.
const MAX_INSTRUCTIONS: u64 = 10_000_000_000;
/// Target frame rate for display updates.
const FRAME_INTERVAL: Duration = Duration::from_millis(16);

/// PCI mechanism-1 config address / data ports.
const PCI_CONFIG_ADDRESS: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

/// RAM size for disk-image boot (256 MB).
const RAM_SIZE_DISK: usize = 256 * 1024 * 1024;
/// RAM size for built-in kernel boot (4 MB — enough for page tables).
const RAM_SIZE_BUILTIN: usize = 4 * 1024 * 1024;
/// RAM size for direct kernel bring-up (512 MB — room to decompress + initrd).
const RAM_SIZE_KERNEL: usize = 512 * 1024 * 1024;

/// Whether an image is an ISO 9660 filesystem — the "CD001" identifier in the
/// primary volume descriptor at sector 16 of a 2048-byte-sectored medium.
fn is_iso9660(image: &[u8]) -> bool {
    image.len() >= 0x8801 && &image[0x8001..0x8006] == b"CD001"
}

/// Set-1 scancode for a printable character, or `None` if it has no key.
///
/// Only the unshifted keys a login needs are covered — the point is to be able
/// to drive a console session without a window, so a headless run can prove
/// that a keystroke reaches a getty and comes back as an echoed character.
fn scancode_for(c: char) -> Option<(u8, bool)> {
    const ROWS: [(&str, u8); 4] = [
        ("1234567890-=", 0x02),
        ("qwertyuiop[]", 0x10),
        ("asdfghjkl;'", 0x1E),
        ("zxcvbnm,./", 0x2C),
    ];
    for (row, base) in ROWS {
        if let Some(i) = row.find(c.to_ascii_lowercase()) {
            return Some((base + i as u8, c.is_ascii_uppercase()));
        }
    }
    // The shifted characters, which share a key with an unshifted one. These
    // were missing, and their absence was silent: a character with no
    // scancode is skipped, so a typed command arrived subtly different from
    // the one written. `ls /sys/bus/pci/devices/*/uevent` became
    // `ls /sys/bus/pci/devices//uevent`, and a path with a colon in it lost
    // the colon — which reads as the guest being wrong rather than the
    // keyboard being incomplete.
    const SHIFTED: [(char, u8); 21] = [
        ('!', 0x02),
        ('@', 0x03),
        ('#', 0x04),
        ('$', 0x05),
        ('%', 0x06),
        ('^', 0x07),
        ('&', 0x08),
        ('*', 0x09),
        ('(', 0x0A),
        (')', 0x0B),
        ('_', 0x0C),
        ('+', 0x0D),
        ('{', 0x1A),
        ('}', 0x1B),
        (':', 0x27),
        ('"', 0x28),
        ('~', 0x29),
        ('|', 0x2B),
        ('<', 0x33),
        ('>', 0x34),
        ('?', 0x35),
    ];
    if let Some((_, sc)) = SHIFTED.iter().find(|(k, _)| *k == c) {
        return Some((*sc, true));
    }
    match c {
        '\n' => Some((0x1C, false)), // Enter
        ' ' => Some((0x39, false)),
        '\t' => Some((0x0F, false)),
        '`' => Some((0x29, false)),
        '\\' => Some((0x2B, false)),
        _ => None,
    }
}

#[cfg(test)]
mod key_tests {
    use super::scancode_for;

    /// Every character a test might type has to have a key. One that does not
    /// is dropped in silence, and the command the guest runs is not the one
    /// that was written.
    #[test]
    fn the_characters_shell_commands_need_all_have_keys() {
        for c in "abcxyz0189-=[];',./ \n\t`\\!@#$%^&*()_+{}:\"~|<>?".chars() {
            assert!(scancode_for(c).is_some(), "no key for {c:?}");
        }
    }

    /// Shifted characters share a key with an unshifted one, and must say so.
    #[test]
    fn shifted_characters_share_their_keys() {
        for (shifted, plain) in [('*', '8'), (':', ';'), ('|', '\\'), ('?', '/')] {
            let (a, shift) = scancode_for(shifted).unwrap();
            let (b, _) = scancode_for(plain).unwrap();
            assert_eq!(a, b, "{shifted:?} and {plain:?} are the same key");
            assert!(shift, "{shifted:?} needs shift");
        }
    }
}

/// Queue `text` as keystrokes in the keyboard controller: each character as a
/// make/break pair, shifted where the character needs it.
fn type_text(kbc: &Rc<RefCell<Kbc8042>>, text: &str) {
    const LEFT_SHIFT: u8 = 0x2A;
    let mut kbc = kbc.borrow_mut();
    for c in text.chars() {
        let Some((sc, shift)) = scancode_for(c) else {
            continue;
        };
        if shift {
            kbc.push_scancode(LEFT_SHIFT);
        }
        kbc.push_scancode(sc);
        kbc.push_scancode(sc | 0x80);
        if shift {
            kbc.push_scancode(LEFT_SHIFT | 0x80);
        }
    }
}

/// Firmware POST for the onboard PCI functions.
///
/// A real BIOS configures the chipset before it hands control to a boot
/// sector, and operating systems rely on finding that work already done.
/// Talking to the config ports rather than the device objects keeps this
/// honest: it is exactly the sequence firmware issues, and it stays correct
/// for whatever guest boots afterwards.
fn firmware_pci_post(pio: &mut PioBusImpl) {
    // Enable both IDE channels on the PIIX function at 00:01.0. The part
    // powers up with them disabled; drivers read the enable bits back and
    // skip a channel that reports itself unwired, so the disk on the legacy
    // ports would never be probed.
    let addr = 0x8000_0000u32 | beemu_devices::pci::PIIX_IDETIM as u32 | (1 << 11);
    pio.pio_write32(PCI_CONFIG_ADDRESS, addr);
    pio.pio_write32(
        PCI_CONFIG_DATA,
        beemu_devices::pci::PIIX_IDETIM_CHANNEL_ENABLE,
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();

    // The manager is a different program wearing the same binary: it lists
    // machines and starts them, and starting one runs this binary again with
    // that machine's arguments. Keeping it one executable means the manager
    // cannot launch a different build from the one it is part of.
    if args.iter().any(|a| a == "--manager") {
        let library = beemu::manager::default_library();
        let exe = env::current_exe().unwrap_or_else(|_| "beemu".into());
        println!("beemu: machines in {}", library.display());
        if let Err(e) = beemu::manager::run(&library, &exe) {
            eprintln!("beemu: the manager could not open a window: {e}");
            std::process::exit(1);
        }
        return;
    }

    // Developer bring-up path (opt-in): boot a Linux bzImage directly through
    // our own boot-protocol loader. This does NOT hardcode Linux into the
    // machine — it is a CPU-validation harness like QEMU's `-kernel`. The normal
    // path (below) is OS-agnostic: our firmware boots whatever the disk holds.
    let kernel_path = env::var("BEEMU_KERNEL").ok();
    // A disk image given as the positional argument is attached either way:
    // with a kernel it skips the firmware and bootloader, which turns a
    // twenty-minute reproduction into a three-minute one when the bug being
    // chased is in what the guest does *after* it has a disk.
    let disk_path = if args.len() >= 2 {
        Some(args[1].as_str())
    } else {
        None
    };

    let profile = MachineProfile::intel_q370_coffee_lake();
    println!("beemu: target profile = {}", profile.name);

    // Load the boot image, if one was given.
    //
    // Only optical media is read in full: the boot record has to be parsed out
    // of it and a disc is small enough to hold. A hard-disk image is left on
    // the host and opened — reading a sixteen-gigabyte disk into memory to look
    // at its first sector is exactly what the sparse image exists to avoid, and
    // it would cost more memory than the machine has.
    let mut boot_is_optical = false;
    let disk_data: Vec<u8> = if let Some(path) = disk_path {
        println!("beemu: loading disk image from {path}");
        // Enough to recognise the medium: the primary volume descriptor of an
        // ISO 9660 image sits at sector sixteen.
        let head = match read_prefix(path, 64 * 1024) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("beemu: failed to read disk image: {e}");
                std::process::exit(1);
            }
        };
        boot_is_optical = is_iso9660(&head);
        if boot_is_optical {
            let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            println!(
                "beemu: optical image, {} MiB ({} sectors) — opened, not loaded",
                size / (1024 * 1024),
                size / 2048
            );
            head
        } else {
            // Not read: the controller opens it below. What is kept is the
            // first sector, which is the part the firmware looks at.
            println!("beemu: opening {path} as a hard disk");
            head
        }
    } else {
        println!("beemu: no disk image specified, booting built-in Phase 3 kernel");
        Vec::new()
    };

    let booting_kernel = kernel_path.is_some();
    let booting_disk = !disk_data.is_empty();
    let ram_size = if booting_kernel {
        RAM_SIZE_KERNEL
    } else if booting_disk {
        RAM_SIZE_DISK
    } else {
        RAM_SIZE_BUILTIN
    };
    // How much memory the machine has, in megabytes. The default suits the
    // software engines, where every megabyte is emulated; on hardware the
    // guest's memory costs nothing to run and a modern kernel wants more.
    let ram_size = env::var("BEEMU_RAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb * 1024 * 1024)
        .unwrap_or(ram_size);

    // Physical address space (RAM).
    //
    // Under hardware virtualisation the guest writes RAM directly, with no
    // dispatch through us, so the bytes must live in the mapping handed to
    // the kernel — and firmware, device transfers and debug reads all have to
    // see that same memory. Everything downstream of here is identical either
    // way: the same devices, the same firmware, the same boot path.
    let kvm_requested = env::var("BEEMU_KVM").is_ok();
    let guest_mem = if kvm_requested {
        match beemu_kvm::GuestMemory::new(ram_size) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!("beemu: cannot allocate guest memory for KVM: {e}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };
    let mut bus = match &guest_mem {
        // SAFETY: the mapping is owned by `guest_mem`, which outlives the bus
        // and the machine built on it.
        Some(m) => unsafe { PhysBus::with_external_ram(m.as_ptr(), m.len()) },
        None => PhysBus::new(ram_size),
    };

    // VGA text device at 0xB8000.
    let vga: Rc<RefCell<VgaText>> = VgaText::shared();
    // Video memory is left as plain RAM rather than trapped as MMIO. The
    // processor writes a framebuffer at full speed on real hardware, and
    // trapping it costs a round trip per byte — a single `rep movsw`
    // scrolling one line becomes thousands of them. The device keeps the CRTC
    // state that says how to read that memory; the display reads the memory.
    let _ = VGA_TEXT_LEN;

    // The graphics half of the display: a VESA-capable adapter with a linear
    // framebuffer, which is what a desktop is drawn into.
    //
    // Its video memory is one allocation used two ways. Under hardware
    // virtualisation it is handed to the kernel as a memory slot, so the guest
    // draws straight into it with nothing in the way — a trap per store would
    // be millions of round trips for a single frame. For the software
    // backends the same bytes are reached through the bus, which costs an
    // interpreter nothing, since it has no round trip to pay in the first
    // place. Either way the window thread reads that one allocation, exactly
    // as a display controller scans out of video memory while software writes
    // it.
    let vram_mem = match beemu_kvm::GuestMemory::new(beemu_gpu::vbe::VRAM_BYTES as usize) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("beemu: cannot allocate video memory: {e}");
            std::process::exit(1);
        }
    };
    let gpu: Rc<RefCell<beemu_gpu::vbe::Display>> = Rc::new(RefCell::new(
        // Bus 0, device 2, function 0.
        beemu_gpu::vbe::Display::new(2 << 11, DISPLAY_VENDOR, DISPLAY_DEVICE),
    ));

    // Reachable through the bus for the software backends. Under KVM the same
    // allocation is given to the kernel as a memory slot instead, so this
    // registration would only ever get in the way — a trap the guest must not
    // take.
    if guest_mem.is_none() {
        // SAFETY: the mapping is owned by `vram_mem`, which outlives the bus
        // and everything built on it.
        let vram = unsafe {
            beemu_gpu::vbe::Vram::new(vram_mem.as_ptr(), beemu_gpu::vbe::VRAM_BYTES as usize)
        };
        bus.register_mmio(
            beemu_gpu::vbe::LFB_BASE,
            beemu_gpu::vbe::VRAM_BYTES,
            Rc::new(RefCell::new(vram)),
        );
    }

    // Port I/O bus with all devices.
    let mut pio = PioBusImpl::new();

    // PIC (8259A interrupt controller).
    let pic: Rc<RefCell<Pic>> = Rc::new(RefCell::new(Pic::new()));
    pio.register(0x20, 2, pic.clone());
    // Slave PIC (IRQ 8-15, cascaded onto the master's IRQ 2): the disk lives
    // on IRQ 14, so without it storage interrupts never reach the guest.
    pio.register(
        0xA0,
        2,
        Rc::new(RefCell::new(beemu_devices::pic::PicSlavePort::new(pic.clone()))),
    );

    // UART (serial port COM1 at 0x3F8, IRQ 4). BEEMU_STDIN pre-loads received
    // bytes so a scripted session can be fed to a serial console/shell.
    let uart: Rc<RefCell<Uart16550>> = Rc::new(RefCell::new(Uart16550::com1(pic.clone())));
    if let Ok(input) = env::var("BEEMU_STDIN") {
        // Interpret literal "\n" as newlines for convenience.
        uart.borrow_mut().push_rx_str(&input.replace("\\n", "\n"));
    }
    pio.register(0x3F8, 8, uart.clone());

    // PIT (8253 timer at 0x40).
    let pit: Rc<RefCell<Pit>> = Rc::new(RefCell::new(Pit::new(pic.clone())));
    pio.register(0x40, 4, pit.clone());

    // KBC (8042 keyboard controller). The real chip decodes only the data port
    // (0x60) and the command/status port (0x64) — 0x61 belongs to System Control
    // Port B, so it must not be swallowed by this range.
    let kbc: Rc<RefCell<Kbc8042>> = Rc::new(RefCell::new(Kbc8042::new(pic.clone())));
    pio.register(0x60, 1, kbc.clone());
    pio.register(
        0x64,
        1,
        Rc::new(RefCell::new(beemu_devices::kbc::KbcCommandPort::new(kbc.clone()))),
    );

    // BEEMU_KEYS types a string on the keyboard once the guest has settled.
    // "Settled" rather than a fixed instruction count because the console a
    // getty puts on tty1 appears late in a boot and flushes its input queue
    // when it opens the terminal — anything typed earlier is discarded. A
    // guest sitting at a prompt is idle, so waiting for a stretch of idle
    // outer-loop iterations lands the keystrokes where a person would type
    // them. BEEMU_KEYS_AT sets an optional instruction floor as well.
    let keys_text = env::var("BEEMU_KEYS").ok().map(|s| s.replace("\\n", "\n"));
    let keys_at: u64 = env::var("BEEMU_KEYS_AT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    /// Consecutive halted outer-loop iterations (each ~1 ms) after which the
    /// guest counts as waiting for input. A guest at a prompt still wakes for
    /// every timer tick, so what distinguishes it is going straight back to
    /// sleep each time.
    const KEYS_IDLE_SETTLE: u32 = 3000;
    /// How many times to retype. A boot has its own multi-second pauses, and a
    /// terminal flushes anything typed before it was opened, so the text is
    /// offered again on each new idle stretch until the attempts run out.
    const KEYS_MAX_ATTEMPTS: u32 = 24;
    let mut keys_idle: u32 = 0;
    let mut keys_attempts: u32 = 0;
    let keys_enabled = keys_text.is_some();

    // System Control Port B (0x61): PIT channel 2 gate/OUT + refresh toggle.
    // Linux polls this while calibrating the TSC against the PIT.
    let port61: Rc<RefCell<Port61>> = Rc::new(RefCell::new(Port61::new(pit.clone())));
    pio.register(Port61::PORT, 1, port61.clone());

    // VGA CRTC registers (0x3D4 index / 0x3D5 data): the hardware cursor and
    // `vgacon`'s scroll start-address. Same device as the 0xB8000 text memory.
    pio.register(VGA_CRTC_BASE, 2, vga.clone());

    // The index/data pair the firmware sets graphics modes through. This is
    // beemu's own path to its own adapter, not something a guest is expected
    // to know: what a guest sees is the VESA service the firmware builds on
    // top of it.
    // Registered as registers rather than a span of bytes: both ports are
    // sixteen bits wide and they sit one byte apart, so a word access to the
    // data port is one register read and not two bytes, the second of which
    // belongs to nobody.
    pio.register_wide(
        beemu_gpu::vbe::DISPI_INDEX_PORT,
        2,
        gpu.clone() as Rc<RefCell<dyn Pio>>,
    );

    // PCI host bridge.
    let pci_hb: Rc<RefCell<PciHostBridge>> = Rc::new(RefCell::new(PciHostBridge::new()));
    pci_hb.borrow_mut().register(Box::new(IntelHostBridge::new()));
    // Advertise the IDE controller so the kernel binds a storage
    // driver to the legacy ports and enumerates the disk.
    pci_hb.borrow_mut().register(Box::new(beemu_devices::PiixIdeController::new()));
    // The display, so an operating system can find it and read where its
    // framebuffer is. A VGA-compatible controller in config space is how both
    // Linux and Windows decide which device is the machine's screen.
    pci_hb
        .borrow_mut()
        .register(Box::new(beemu_gpu::vbe::DisplayPci(gpu.clone())));

    // The USB controller, and the keyboard and mouse on it. This is where
    // input is meant to arrive: the 8042 above is what answers before a driver
    // has loaded, which is the same job it does on real hardware.
    let usb = Rc::new(RefCell::new(
        // Bus 0, device 4, function 0.
        beemu_devices::xhci::Xhci::new(4 << 11).with_irq(pic.clone(), beemu_devices::xhci::DEFAULT_IRQ),
    ));
    pci_hb
        .borrow_mut()
        .register(Box::new(beemu_devices::xhci::XhciPci(usb.clone())));
    bus.register_mmio(
        beemu_devices::xhci::DEFAULT_BAR,
        beemu_devices::xhci::BAR_LEN,
        usb.clone(),
    );

    // The network card, and the interface behind it. Without an interface the
    // card is still fitted and its driver still binds — it simply reports no
    // link, which is a machine with an unplugged cable rather than a machine
    // whose network mysteriously does not exist.
    let tap = match beemu_devices::tap::Tap::open("beemu0") {
        Ok(t) => {
            // This is the interface the guest sits behind, so it is the one
            // that gets an address, forwarding and translation.
            t.provision_host();
            println!("beemu: network on {}", t.name());
            Some(t)
        }
        Err(e) => {
            eprintln!("beemu: {e}");
            None
        }
    };
    let nic = Rc::new(RefCell::new(
        beemu_devices::e1000::E1000::new(
            // Bus 0, device 3, function 0.
            3 << 11,
            // Locally administered, so it cannot collide with a real card.
            [0x52, 0x54, 0x00, 0xBE, 0xEE, 0x00],
            tap,
        )
        .with_irq(pic.clone(), 11),
    ));
    pci_hb
        .borrow_mut()
        .register(Box::new(beemu_devices::e1000::E1000Pci(nic.clone())));
    bus.register_mmio(
        beemu_devices::e1000::DEFAULT_BAR,
        beemu_devices::e1000::BAR_LEN,
        nic.clone(),
    );
    // One region covering 0xCF8-0xCFF: the address register and the data
    // register are two halves of the same device, and the bus hands the
    // device an offset within the region.
    pio.register(0xCF8, 8, pci_hb.clone());

    // IDE/ATA controller (primary, ports 0x1F0-0x1F7 + 0x3F6).
    // The control/alt-status register sits at 0x3F6, far from the command
    // block at 0x1F0, so it needs its own region presenting the offset the
    // controller expects (the bus addresses devices by offset).
    // An ISO is optical media, so it is attached as one: a guest that finds a
    // CD-ROM uses its optical-media path (a read-only disc, a table of
    // contents, 2048-byte blocks) instead of treating the image as a hard
    // disk it could write to.
    let ide: Rc<RefCell<IdeController>> = if booting_disk {
        let controller = if boot_is_optical {
            println!("beemu: attaching the image as an ATAPI CD-ROM");
            // Opened, not loaded: a disc is read a few hundred megabytes at a
            // time out of something that may be five gigabytes.
            let path = disk_path.expect("a disk path, since one was read");
            match beemu_devices::disk::SparseImage::open_read_only(std::path::Path::new(path)) {
                Ok(image) => IdeController::cdrom_disk(Box::new(image)),
                Err(e) => {
                    eprintln!("beemu: cannot open {path}: {e}");
                    std::process::exit(1);
                }
            }
        } else {
            // Opened rather than loaded, and writable: booting from an
            // installed system means writing to it as it runs.
            let path = disk_path.expect("a disk path, since one was read");
            match beemu_devices::disk::SparseImage::open(std::path::Path::new(path), 0) {
                Ok(image) => IdeController::with_disk(Box::new(image)),
                Err(e) => {
                    eprintln!("beemu: cannot open {path}: {e}");
                    std::process::exit(1);
                }
            }
        };
        Rc::new(RefCell::new(controller.with_irq(pic.clone(), 14)))
    } else {
        Rc::new(RefCell::new(
            IdeController::with_size(32768).with_irq(pic.clone(), 14),
        ))
    };
    pio.register(0x1F0, 8, ide.clone());
    pio.register(
        0x3F6,
        1,
        Rc::new(RefCell::new(beemu_devices::ide::IdeControlPort::new(ide.clone()))),
    );

    // The sound card. Its samples go to the host's speakers if there are any;
    // if there are not, the card still works — streams run, positions advance,
    // interrupts fire — which is a machine with nothing plugged into the jack
    // rather than a machine with no sound card.
    let hda = Rc::new(RefCell::new(
        // Bus 0, device 6, function 0.
        beemu_devices::hda::Hda::new(6 << 11)
            .with_irq(pic.clone(), beemu_devices::hda::DEFAULT_IRQ),
    ));
    if env::var("BEEMU_HEADLESS").is_err() {
        hda.borrow_mut()
            .set_sink(Box::new(beemu::audio::HostSink::new()));
    }
    pci_hb
        .borrow_mut()
        .register(Box::new(beemu_devices::hda::HdaPci(hda.clone())));
    bus.register_mmio(
        beemu_devices::hda::DEFAULT_BAR,
        beemu_devices::hda::BAR_LEN,
        hda.clone(),
    );

    // The SATA controller, which is what a machine of this decade has and
    // what Windows' installer looks for. `BEEMU_SATA` names an image for it;
    // the IDE channels below stay fitted, because the firmware boots through
    // them and a chipset with both is an ordinary thing.
    let sata = sata_disk();
    let ahci = Rc::new(RefCell::new(
        // Bus 0, device 5, function 0.
        beemu_devices::ahci::Ahci::new(5 << 11, vec![sata])
            .with_irq(pic.clone(), beemu_devices::ahci::DEFAULT_IRQ),
    ));
    pci_hb
        .borrow_mut()
        .register(Box::new(beemu_devices::ahci::AhciPci(ahci.clone())));
    bus.register_mmio(
        beemu_devices::ahci::DEFAULT_BAR,
        beemu_devices::ahci::BAR_LEN,
        ahci.clone(),
    );

    // The secondary channel, carrying a hard disk that outlives the run.
    //
    // The primary channel has the installation medium on it, and an installer
    // needs somewhere to install *to*: two drives, on the two channels a PC
    // has had since it had any. The image grows as it is written, so asking
    // for a large disk costs nothing until something is put on it.
    let hdd = ide_hard_disk(&pic);
    if let Some(hdd) = &hdd {
        pio.register(0x170, 8, hdd.clone());
        pio.register(
            0x376,
            1,
            Rc::new(RefCell::new(beemu_devices::ide::IdeControlPort::new(
                hdd.clone(),
            ))),
        );
    }
    // Bus-master register block advertised by the controller's BAR 4. Both
    // channels live here; unimplemented ports would read as all-ones and make
    // the engine look permanently busy.
    pio.register(
        0xC000,
        16,
        Rc::new(RefCell::new(beemu_devices::ide::IdeBusMaster::new())),
    );

    // POST: bring the onboard chipset up the way firmware does before handing
    // control to the boot sector.
    firmware_pci_post(&mut pio);

    // A20 gate / System Control port A (port 0x92).
    // Uses shared Cell<bool> for A20 state and reset request.
    let a20_state: Rc<Cell<bool>> = Rc::new(Cell::new(true)); // A20 enabled by BIOS
    let a20_port: Rc<RefCell<A20Port>> = Rc::new(RefCell::new(A20Port::new(a20_state.clone())));
    let reset_requested = a20_port.borrow().reset_requested.clone();
    pio.register(0x92, 1, a20_port.clone());

    // Real-time clock and CMOS RAM. The guest has no other source for the wall
    // clock: Linux reads these registers before it mounts anything, and what it
    // finds becomes the system time. It is seeded from the host's clock, and
    // from then on advances on guest time like every other timer.
    // In deterministic mode the power-on time is part of the machine's
    // definition: the guest reads it back through the RTC during clock
    // initialisation, so a wall-clock value here leaked real time into runs
    // that were otherwise replayable — two identical commands minutes apart
    // agreed for nine hundred million instructions and then parted at
    // exactly the kernel's mach_get_cmos_time().
    let host_unix = if env::var("BEEMU_DET_TSC").is_ok() {
        // 2024-01-01 00:00:00 UTC, an arbitrary fixed power-on moment.
        1_704_067_200
    } else {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    };
    let rtc: Rc<RefCell<Rtc>> = Rc::new(RefCell::new(Rtc::new(
        host_unix,
        ram_size as u64,
        pic.clone(),
    )));
    pio.register(Rtc::BASE, Rtc::PORTS, rtc.clone());

    // LAPIC (MMIO at 0xFEE00000).
    let lapic: Rc<RefCell<Lapic>> = Rc::new(RefCell::new(Lapic::new()));
    bus.register_mmio(Lapic::BASE, 0x1000, lapic.clone());

    // IOAPIC (MMIO at 0xFEC00000).
    let ioapic: Rc<RefCell<IoApic>> = Rc::new(RefCell::new(IoApic::new(lapic.clone())));
    bus.register_mmio(IoApic::BASE, 0x1000, ioapic.clone());

    // HPET (MMIO at 0xFED00000).
    let hpet: Rc<RefCell<Hpet>> = Rc::new(RefCell::new(Hpet::new(ioapic.clone())));
    bus.register_mmio(Hpet::BASE, 0x1000, hpet.clone());

    // Set up the CPU and load the boot sector.
    let mut cpu = Interpreter::new();
    let is_iso;
    // If resuming from a snapshot, `instructions` starts here (skips the loader).
    let mut snap_start_instr: u64 = 0;

    if booting_kernel {
        is_iso = false;
        if let Ok(snapf) = env::var("BEEMU_SNAP_LOAD") {
            // Resume a previously-captured state (e.g. right after the guest's
            // self-decompression) instead of re-running the whole boot.
            let (regs, ram, instr) = load_snapshot(&snapf);
            cpu.regs = regs;
            bus.restore_ram(&ram);
            snap_start_instr = instr;
            println!(
                "beemu: resumed from snapshot {snapf} at instr {instr}, rip={:#018x} cr0={:#x}",
                cpu.regs.rip, cpu.regs.cr0
            );
        } else {
            let kpath = kernel_path.as_deref().unwrap();
            let kernel = std::fs::read(kpath).unwrap_or_else(|e| {
                eprintln!("beemu: failed to read kernel {kpath}: {e}");
                std::process::exit(1);
            });
            let initrd = env::var("BEEMU_INITRD").ok().map(|p| {
                std::fs::read(&p).unwrap_or_else(|e| {
                    eprintln!("beemu: failed to read initrd {p}: {e}");
                    std::process::exit(1);
                })
            }).unwrap_or_default();
            let cmdline = env::var("BEEMU_CMDLINE").unwrap_or_else(|_| {
                "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 console=tty0 nokaslr".to_string()
            });
            println!(
                "beemu: loading Linux bzImage {kpath} ({} bytes), initrd {} bytes",
                kernel.len(), initrd.len()
            );
            println!("beemu: cmdline = {cmdline:?}");
            match linux_boot::load_bzimage(&mut cpu, &mut bus, &kernel, &initrd, &cmdline, ram_size) {
                Ok(entry) => println!("beemu: kernel entry {entry:#x}, boot_params 0x10000"),
                Err(e) => {
                    eprintln!("beemu: bzImage load failed: {e}");
                    std::process::exit(1);
                }
            }
        }
    } else if booting_disk {
        // Detect ISO 9660 images (El Torito boot) vs raw disk images.
        let image_path = disk_path.unwrap();
        is_iso = boot_is_optical;

        // Resolve where the boot image lives — but do not load it. Reading it
        // in is the firmware's job, through the disk controller, exactly as
        // it would be on a machine that had no emulator underneath it. The
        // VMM only answers the question firmware cannot: which sector.
        // The El Torito catalogue's own sector and the image's length in
        // 512-byte units, both of which the loader asks the firmware for.
        let mut boot_catalog: u32 = 0;
        let mut boot_virt_sectors: u16 = 0;
        let (boot_image_sector, boot_sector_count) = if is_iso {
            println!("beemu: ISO 9660 image detected, parsing El Torito boot record");
            // Read the two places that matter rather than the whole disc.
            // An installation medium is gigabytes; reading it to look at
            // sixteen bytes is the same mistake the hard-disk path used to
            // make, and on a Windows image it is five gigabytes of it.
            //
            // The Boot Record Volume Descriptor is at sector 17 (0x8800), and
            // names the boot catalogue; the initial entry is 0x20 into that.
            let brvd = read_at(image_path, 0x8800, 0x50).unwrap_or_default();
            let boot_catalog_sector = brvd
                .get(0x47..0x4B)
                .and_then(|b| b.try_into().ok())
                .map(u32::from_le_bytes)
                .unwrap_or(0);
            let entry = read_at(
                image_path,
                boot_catalog_sector as u64 * 0x800 + 0x20,
                0x20,
            )
            .unwrap_or_default();
            let sector = entry
                .get(0x08..0x0C)
                .and_then(|b| b.try_into().ok())
                .map(u32::from_le_bytes)
                .unwrap_or(0);
            // The count is in 512-byte virtual sectors; the medium's own
            // sectors are 2048, which is what the firmware reads.
            let virtual_sectors = entry
                .get(0x06..0x08)
                .and_then(|b| b.try_into().ok())
                .map(u16::from_le_bytes)
                .unwrap_or(0);
            let iso_sectors = (virtual_sectors as u32 * 512).div_ceil(0x800).max(1) as u16;
            println!(
                "beemu: El Torito boot image at ISO sector {sector}, \
                 {iso_sectors} sectors for the firmware to load"
            );
            boot_catalog = boot_catalog_sector;
            boot_virt_sectors = virtual_sectors;
            (sector, iso_sectors)
        } else {
            println!("beemu: raw disk image, the firmware will load its MBR");
            (0, 1)
        };

        // Install the firmware and tell it about the machine. It builds the
        // IVT, the BIOS data area and the video state itself, then loads the
        // boot image through the disk controller — all as guest code, which
        // is what lets the same firmware serve the interpreter, the JIT and
        // hardware virtualisation without any of them intercepting anything.
        beemu::firmware::install(
            &mut bus,
            ram_size as u64,
            Some(beemu::firmware::BootImage {
                lba: boot_image_sector,
                sectors: boot_sector_count,
                drive: if is_iso { 0xE0 } else { 0x80 },
                catalog_sector: boot_catalog,
                virt_sectors: boot_virt_sectors,
            }),
        );

        // Power-on state: the reset vector, exactly where the silicon starts.
        // Selector 0xF000 gives a real-mode base of 0xF0000, so the reset
        // vector is at 0xFFFF0 — the last sixteen bytes of the ROM, which is
        // where the far jump into the firmware sits.
        cpu.regs.seg.cs = 0xF000;
        cpu.regs.rip = 0xFFF0;
        cpu.regs.seg.ds = 0;
        cpu.regs.seg.es = 0;
        cpu.regs.seg.ss = 0;
        cpu.regs.set_gpr16(4, 0x7000);
    } else {
        is_iso = false;
        // Boot the built-in Phase 3 kernel.
        assert!(PHASE3_MBR.len() == 512, "built-in MBR must be 512 bytes");
        bus.load_ram(MBR_LOAD, PHASE3_MBR);

        // Set up PAE page tables for long mode (identity-map first 2MB).
        let pml4e = (0x11000u64 | 0x03).to_le_bytes();
        let pdpe = (0x12000u64 | 0x03).to_le_bytes();
        let pde = (0x83u64).to_le_bytes();
        bus.load_ram(0x10000, &pml4e);
        bus.load_ram(0x11000, &pdpe);
        bus.load_ram(0x12000, &pde);

        cpu.regs.seg.cs = 0;
        cpu.regs.rip = MBR_LOAD;
        cpu.regs.seg.ds = 0;
        cpu.regs.seg.es = 0;
        cpu.regs.seg.ss = 0;
        cpu.regs.set_gpr16(4, 0x7C00); // SP
    }

    // Install BIOS services (INT 10h, 11h, 12h, 13h, 15h, 16h, IRQs).
    let ram_size_for_bios = ram_size;
    let mut bios = BiosServices::new(vga.clone(), kbc.clone(), pic.clone(), ram_size_for_bios);
    if booting_disk {
        let disk_copy = std::fs::read(disk_path.unwrap()).unwrap_or_default();
        let disk_is_iso = is_iso9660(&disk_copy);
        bios.set_disk(disk_copy, disk_is_iso);
    }

    // The direct-kernel path applies BEEMU_SNAP_LOAD before loading the
    // bzImage; do the same for the disk/ISO path now that the firmware and
    // BIOS disk state are in place. The snapshot replaces regs + RAM, so
    // everything loaded above (MBR, IVT, ROM stubs) is superseded by the
    // captured image; device state stays fresh.
    if !booting_kernel {
        if let Ok(snapf) = env::var("BEEMU_SNAP_LOAD") {
            let (regs, ram, instr) = load_snapshot(&snapf);
            cpu.regs = regs;
            bus.restore_ram(&ram);
            snap_start_instr = instr;
            println!(
                "beemu: resumed from snapshot {snapf} at instr {instr}, rip={:#018x} cr0={:#x}",
                cpu.regs.rip, cpu.regs.cr0
            );
        }
    }
    cpu.set_bios_handler(Rc::new(RefCell::new(bios)));

    let mut clock = VirtualClock::new();
    // Waiting out a halted guest in real time is what a boot actually spends
    // its time on. Unless asked for real-time fidelity, hand the guest the time
    // it is waiting for instead of sleeping through it.
    let realtime_idle = env::var("BEEMU_REALTIME").is_ok();
    let mut idle_skip = Duration::ZERO;
    // How often the outer loop runs. Each pass takes a timestamp, ticks four
    // devices and borrows several RefCells, so what matters is not its cost but
    // how many instructions it is amortised over. Blocks end at control flow,
    // so a JIT that returns here per block pays it far more often.
    let mut loop_iters: u64 = 0;
    let phases_on = env::var("BEEMU_PHASES").is_ok();
    let mut next_phase: u64 = 1_000_000_000;
    let phase_t0 = Instant::now();

    // Initialize the PIC.
    {
        use beemu_devices::pic::{ICW1_ICW4, ICW4_8086};
        let mut p = pic.borrow_mut();
        p.pio_write(0, 1, ICW1_ICW4 as u64);
        p.pio_write(1, 1, 0x08);
        p.pio_write(1, 1, ICW4_8086 as u64);
        p.pio_write(1, 1, 0x00);
    }

    // Program the PIT for the default ~18.2 Hz tick, as firmware would:
    // reload 0 = 65536 counts of the 1.193182 MHz input clock (54.9 ms).
    // Offsets are relative to the region base (0x40), matching the Pio contract.
    {
        use beemu_devices::pit::{CH0, MODE_CMD};
        let mut p = pit.borrow_mut();
        p.pio_write(MODE_CMD, 1, 0x34u64); // ch0, lo/hi, mode 2, binary
        p.pio_write(CH0, 1, 0x00);
        p.pio_write(CH0, 1, 0x00);
    }

    // Display: try SDL, fall back to terminal.
    let headless = env::var("BEEMU_HEADLESS").is_ok();
    // Under hardware virtualisation the window is opened by its own thread,
    // beside the guest rather than inside its loop, so none is made here.
    let mut display = if headless || kvm_requested {
        None
    } else {
        match Display::new() {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("beemu: SDL display unavailable ({e}); using terminal.");
                None
            }
        }
    };

    // Interactive run loop.
    let mut instructions: u64 = snap_start_instr;
    // Last RIP an idle HLT was logged at, so a guest idling in its HLT loop
    // (e.g. a shell blocked on read) logs once instead of once per timer wake.
    let mut last_hlt_rip: u64 = u64::MAX;
    // Snapshot save trigger: dump regs+RAM to BEEMU_SNAP_SAVE when the instruction
    // counter first reaches BEEMU_SNAP_AT (decimal), then keep running.
    let snap_save = env::var("BEEMU_SNAP_SAVE").ok();
    let snap_at: Option<u64> = env::var("BEEMU_SNAP_AT").ok().and_then(|s| s.parse().ok());
    let mut snap_done = false;
    let irq_dbg = env::var("BEEMU_IRQDBG").is_ok();
    let mut irqs_delivered: u64 = 0;
    let mut halted = false;
    let mut errored = false;
    // Host time spent rendering and polling since the timers were last
    // advanced. It is taken off the guest's clock rather than handed to it —
    // see `VirtualClock::charge_host_overhead`.
    let mut host_overhead = Duration::ZERO;
    let mut last_frame = Instant::now();
    let mut last_tick = Instant::now();
    let mut last_tick_instr: u64 = snap_start_instr;
    let det_tsc = env::var("BEEMU_DET_TSC").is_ok();
    let mut last_terminal_print = Instant::now();

    // Lightweight always-on ring buffer of (instr#, cs, rip, op0, op1) for crash
    // context — cheap to push, formatted only on a fault. Verbose per-instruction
    // logging is opt-in via BEEMU_TRACE.
    // A fixed ring with a wrapping index: this is written for every retired
    // instruction, and a VecDeque's push/pop pair showed up in the profile as
    // a measurable share of the outer loop.
    let trace_on = env::var("BEEMU_TRACE").is_ok();
    let progress_on = trace_on || env::var("BEEMU_PROGRESS").is_ok();
    let rsp_trap = env::var("BEEMU_RSPTRAP").is_ok();
    let parse_hex = |k: &str, dflt: u64| -> u64 {
        env::var(k).ok().and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()).unwrap_or(dflt)
    };
    let trace_lo = parse_hex("BEEMU_TRACE_LO", 0);
    let trace_hi = parse_hex("BEEMU_TRACE_HI", u64::MAX);
    let valtrap = env::var("BEEMU_VALTRAP").ok()
        .or_else(|| env::var("BEEMU_VALANY").ok())
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
    let valtrap_any = env::var("BEEMU_VALANY").is_ok();
    let rip_trap: Option<u64> = env::var("BEEMU_RIPTRAP").ok()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
    // BEEMU_RIPTRAP_AFTER=<decimal instr count>: only arm the RIPTRAP past this
    // many instructions, so a trap on an address hit in early setup can instead
    // catch a *later* (e.g. stuck-loop) occurrence.
    let riptrap_after: u64 = env::var("BEEMU_RIPTRAP_AFTER").ok()
        .and_then(|s| s.parse().ok()).unwrap_or(0);
    // BEEMU_STACKTRAP: trip the first time user code (CPL 3) tries to execute
    // from the high user-address range (the stack / anonymous mappings). A
    // non-PIE static binary only ever runs from its fixed low text, so reaching
    // 0x7000_0000_0000+ means a corrupted return address or function pointer —
    // the trace ring buffer then shows the control transfer that got there.
    let stack_trap = env::var("BEEMU_STACKTRAP").is_ok();
    let stop_after: Option<u64> = env::var("BEEMU_STOPAFTER")
        .ok()
        .and_then(|s| s.parse().ok());
    let trunc_at: Option<u64> = env::var("BEEMU_TRUNCAT").ok()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
    let mut valtrap_hit = false;
    // BEEMU_CR3LOG: log the first time each distinct address-space PGD is loaded
    // into CR3 (deduped across the PTI kernel/user pair by masking bit 12), with
    // the instruction count, rip and cs. Traces address-space creation across
    // fork/exec — if a fork never produces a NEW PGD, the child shares the
    // parent's mm. BEEMU_CR3LOG_AT (decimal) starts logging only past that
    // instruction count, to skip the boot's setup churn and focus on the fork.
    let cr3log = env::var("BEEMU_CR3LOG").is_ok();
    let cr3log_at: u64 = env::var("BEEMU_CR3LOG_AT").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut seen_pgd: std::collections::HashSet<u64> = std::collections::HashSet::new();
    // Consecutive PGD-base tracking: past cr3log_at, log every time the running
    // address space changes (PTI kernel/user pairs collapsed via bit 12), marking
    // whether that PGD was seen before — so a fork's parent<->child switching is
    // visible even when the child reuses a recycled PGD.
    let mut prev_pgd: u64 = u64::MAX;
    // BEEMU_FAST turns off the crash-context ring and the runaway detector, both
    // of which now live in the CPU — `Interpreter::tracing` reads the switch
    // directly, so there is nothing for the run loop to decide.
    let mut next_progress: u64 = 20_000_000;
    // Whether the CPU may run a whole batch on its own. Each of these debug
    // facilities has to look at every instruction as it retires, so any of them
    // puts the run loop back in charge of stepping one at a time. The crash
    // ring and the runaway detector are not in this list: they moved into the
    // CPU, so they cost nothing here and stay on either way.
    let batched = !cr3log
        && !trace_on
        && !rsp_trap
        && !stack_trap
        && rip_trap.is_none()
        && valtrap.is_none()
        && snap_save.is_none();
    // The bootloader self-reset heuristic is checked inside the batch instead
    // of keeping every disc boot — the case that matters most — stepping one
    // instruction at a time through the run loop.
    cpu.watch_iso_reset = is_iso;

    // Hardware virtualisation runs the guest on the real CPU. Everything
    // above this point is shared — the same devices, the same firmware, the
    // same boot image — because the only thing that changes is what executes
    // instructions. The software engines remain the reference: they are
    // reproducible, and the deterministic differential can be run against
    // them, neither of which is true of silicon.
    if let Some(mem) = guest_mem {
        run_on_hardware(
            mem,
            &mut bus,
            &mut pio,
            ram_size as u64,
            pic.clone(),
            &mut clock,
            vga.clone(),
            headless,
            kbc.clone(),
            keys_text.clone(),
            nic.clone(),
            vram_mem,
            gpu.clone(),
            usb.clone(),
            hda.clone(),
            ahci.clone(),
        );
        return;
    }

    loop {
        // 0. If errored, stop everything.
        if errored {
            break;
        }

        // 1. Deliver pending interrupts (only if not errored).
        if !errored && cpu.regs.get_flag(beemu_cpu::regs::IF) {
            let lapic_vec = lapic.borrow_mut().ack_interrupt();
            let (vec, src) = match lapic_vec {
                Some(v) => (Some(v), "lapic"),
                None => (pic.borrow_mut().ack_interrupt(), "pic"),
            };
            if let Some(vec) = vec {
                if irq_dbg && irqs_delivered < 12 {
                    let (irr, imr, isr) = pic.borrow().debug_state();
                    eprintln!(
                        "beemu: IRQ vector={vec:#04x} src={src} pic(irr={irr:#04x},imr={imr:#04x},isr={isr:#04x}) at instr={instructions} rip={:#018x}",
                        cpu.regs().rip
                    );
                }
                irqs_delivered += 1;
                let cs_before_int = cpu.regs().seg.cs;
                let rip_before_int = cpu.regs().rip;
                if let Err(e) = cpu.interrupt(&mut bus, &mut pio, vec) {
                    eprintln!("beemu: interrupt delivery error: {e}");
                    break;
                }
                let cs_after_int = cpu.regs().seg.cs;
                if irq_dbg && cs_after_int != cs_before_int {
                    eprintln!("beemu: INT vec={:#04x} cs {cs_before_int:#06x}->{cs_after_int:#06x} rip_before={rip_before_int:#018x} rip_after={:#018x}",
                        vec, cpu.regs().rip);
                }
                halted = false;
            }
        }

        // 2. Execute a batch of instructions.
        // Sync A20 state from the shared Cell to the CPU.
        cpu.regs.a20_enabled = a20_state.get();
        if !halted && batched {
            // Nothing here needs to look at every instruction, so let the CPU
            // run a whole run of them without coming back. The checks that do
            // have to happen per instruction — the crash-context ring, the
            // runaway detector, interrupt latency — moved into `run_upto`.
            let mut budget = BATCH_SIZE;
            if let Some(limit) = stop_after {
                budget = budget.min(limit.saturating_sub(instructions));
            }
            budget = budget.min(MAX_INSTRUCTIONS.saturating_sub(instructions));
            if budget == 0 {
                eprintln!("beemu: stopping after {instructions} instructions (BEEMU_STOPAFTER)");
                dump_guest_memory(&mut cpu, &bus);
                // Break, not `halted = true`: the machine is not halted, the
                // run is over. Pretending it halted left the loop live — the
                // next timer interrupt un-halted it, the exhausted budget
                // printed this line again, and the process spun forever. With
                // IF clear it also tripped the dead-halt diagnostic, which
                // made an artificial stop look like a wedged guest.
                break;
            } else {
                let pending = || {
                    pic.borrow().pending_irqs() || lapic.borrow().pending_vector.is_some()
                };
                let (n, res) =
                    cpu.run_upto(&mut bus, &mut pio, &mut clock, budget as u32, &pending);
                instructions += n as u64;
                match res {
                    Ok(StopReason::Done) => {}
                    Ok(StopReason::Hlt) => halted = true,
                    Err(e) => {
                        eprintln!("beemu: CPU error: {e}");
                        dump_trace_paged(&mut cpu, &bus);
                        errored = true;
                    }
                }
                if cpu.iso_reset {
                    cpu.iso_reset = false;
                    eprintln!(
                        "=== ISO bootloader self-reset at instruction {instructions} ==="
                    );
                    errored = true;
                }
                if cpu.runaway {
                    cpu.runaway = false;
                    eprintln!(
                        "beemu: RUNAWAY — executing uniform data @ rip={:#018x} (bad branch). \
                         Trace below shows the offending branch:",
                        cpu.regs().rip
                    );
                    dump_trace_paged(&mut cpu, &bus);
                    errored = true;
                }
            }
        } else if !halted {
            for batch_pos in 0..BATCH_SIZE {
                // Interrupts are delivered by the outer loop, so a full batch
                // between checks would leave a raised line waiting hundreds of
                // thousands of instructions. Devices driven one byte per
                // interrupt — a 16450-style UART, the keyboard — then make no
                // progress at all: the serial driver times out and re-arms
                // forever, and the guest's console output never goes out.
                // Leave the batch as soon as something is pending so delivery
                // stays close to when the device asserted the line.
                if batch_pos & 0xFF == 0
                    && batch_pos != 0
                    && cpu.regs.get_flag(beemu_cpu::regs::IF)
                    && (pic.borrow().pending_irqs()
                        || lapic.borrow().pending_vector.is_some())
                {
                    break;
                }
                if !snap_done {
                    if let (Some(ref f), Some(at)) = (&snap_save, snap_at) {
                        if instructions >= at {
                            save_snapshot(f, cpu.regs(), bus.ram(), instructions);
                            snap_done = true;
                        }
                    }
                }
                // BEEMU_STOPAFTER=<decimal>: stop after this many instructions.
                // Profilers cost tens of times the runtime, so a profiling run
                // needs a slice of the boot rather than all of it.
                if let Some(limit) = stop_after {
                    if instructions >= limit {
                        eprintln!("beemu: stopping after {instructions} instructions (BEEMU_STOPAFTER)");
                        halted = true;
                        break;
                    }
                }
                if instructions >= MAX_INSTRUCTIONS {
                    eprintln!("beemu: instruction cap reached ({MAX_INSTRUCTIONS})");
                    halted = true;
                    break;
                }

                let cs_before = cpu.regs().seg.cs;
                let rip_before = cpu.regs().rip;

                // BEEMU_CR3LOG: trace address-space (PGD) activity. Before the
                // cr3log_at threshold, only log each PGD the first time it runs
                // (a cheap boot-wide overview). Past the threshold, log every
                // consecutive change of the running PGD (the fork window), so the
                // parent<->child switching pattern is visible.
                if cr3log {
                    let pgd = (cpu.regs().cr3 & 0x000F_FFFF_FFFF_F000) & !0x1000;
                    let first = seen_pgd.insert(pgd);
                    if instructions >= cr3log_at {
                        if pgd != prev_pgd {
                            prev_pgd = pgd;
                            eprintln!(
                                "[CR3] instr={instructions} PGD={pgd:#x}{} raw_cr3={:#x} rip={rip_before:#x} cs={cs_before:#x}",
                                if first { " NEW" } else { "" },
                                cpu.regs().cr3
                            );
                        }
                    } else if first {
                        eprintln!(
                            "[CR3] instr={instructions} PGD={pgd:#x} NEW raw_cr3={:#x} rip={rip_before:#x} cs={cs_before:#x}",
                            cpu.regs().cr3
                        );
                    }
                }

                // Verbose trace (opt-in). BEEMU_TRACE_LO/HI restrict tracing to a
                // RIP window (hex), keeping it fast enough to reach deep code.
                if trace_on && rip_before >= trace_lo && rip_before < trace_hi {
                    let r = cpu.regs();
                    eprintln!(
                        "TRACE {instructions}: rip={rip_before:#018x} rax={:#x} rcx={:#x} rdx={:#x} rbx={:#x} rbp={:#x} rsp={:#x} rsi={:#x} rdi={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
                        r.gpr[RAX], r.gpr[RCX], r.gpr[RDX], r.gpr[RBX], r.gpr[RBP], r.gpr[RSP], r.gpr[RSI], r.gpr[RDI], r.gpr[R8], r.gpr[R9], r.gpr[R10], r.gpr[R11], r.gpr[R12], r.gpr[R13], r.gpr[R14], r.gpr[R15]
                    );
                }

                // ISO-boot-only heuristic: a third-party bootloader jumping back
                // to 0x0000:0x7C00 after POST means it self-reset (retry loop).
                if is_iso && rip_before == 0x7C00 && cs_before == 0 && instructions > 100_000 {
                    eprintln!("=== ISO bootloader self-reset at instruction {instructions} ===");
                    errored = true;
                    break;
                }

                match cpu.step(&mut bus, &mut pio, &mut clock) {
                    Ok(StopReason::Done) => {
                        // RSP-sanity trap: during early boot the stack lives in
                        // low RAM; a wild RSP means an instruction corrupted it.
                        if rsp_trap && (cpu.regs.gpr[RSP] < 0x1000 || (cpu.regs.gpr[RSP] >= ram_size as u64 && cpu.regs.gpr[RSP] < 0xFFFF_0000_0000_0000)) {
                            eprintln!(
                                "beemu: RSP went wild ({:#x}) at instr @ cs={cs_before:#06x} rip={rip_before:#018x}",
                                cpu.regs.gpr[RSP]
                            );
                            dump_trace_paged(&mut cpu, &bus);
                            errored = true;
                            break;
                        }
                        // Value trap: catch the instruction that first sets a GPR
                        // to BEEMU_VALTRAP (e.g. a specific error code) — pinpoints
                        // where a computed value first goes wrong.
                        // BEEMU_VALTRAP: fire when a RET returns the value (error
                        // propagation). BEEMU_VALANY: fire when it first appears in
                        // any low GPR (find where a value is computed).
                        // BEEMU_TRUNCTRAP: catch the instruction that truncates a
                        // 64-bit kernel pointer to 32 bits. In long mode a pointer
                        // register holding 0x8xxxxxxx with a zero upper half is
                        // almost always a sign-extension/width bug, so stop there
                        // and dump the trace.
                        // BEEMU_TRUNCAT=<hex rip>: when execution reaches that RIP
                        // with a pointer register holding a truncated kernel address
                        // (upper half zero, bit 31 set), stop and dump the trace so
                        // the ring buffer shows which caller produced it.
                        // BEEMU_RIPTRAP=<hex rip>: stop the first time execution
                        // reaches this address and dump the ring buffer, which shows
                        // the control transfer that got us there.
                        if let Some(at) = rip_trap {
                            if !valtrap_hit && cpu.regs().rip == at && instructions >= riptrap_after {
                                valtrap_hit = true;
                                let r = cpu.regs();
                                eprintln!("beemu: RIPTRAP reached {at:#018x} (instr {instructions})");
                                eprintln!("  rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x} rbp={:#x} rsp={:#x}",
                                    r.gpr[RAX], r.gpr[RBX], r.gpr[RCX], r.gpr[RDX], r.gpr[RSI], r.gpr[RDI], r.gpr[RBP], r.gpr[RSP]);
                                eprintln!("  r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
                                    r.gpr[R8], r.gpr[R9], r.gpr[R10], r.gpr[R11], r.gpr[R12], r.gpr[R13], r.gpr[R14], r.gpr[R15]);
                                let (phys, faulted) = cpu.debug_translate(&bus, at);
                                eprintln!("  cr3={:#x} translate(rip)={phys:#x} faulted={faulted}", cpu.regs().cr3);
                                dump_watch_state(&mut cpu, &bus);
                                dump_pointer_windows(&mut cpu, &bus);
                                dump_guest_memory(&mut cpu, &bus);
                                dump_trace_paged(&mut cpu, &bus);
                                errored = true;
                                break;
                            }
                        }
                        if stack_trap && !valtrap_hit
                            && cpu.regs().seg.cs & 3 == 3
                            && cpu.regs().rip >= 0x7000_0000_0000
                            && cpu.regs().rip < 0x0000_8000_0000_0000
                        {
                            valtrap_hit = true;
                            eprintln!(
                                "beemu: STACKTRAP user code executing at {:#018x} (instr {instructions}) rsp={:#x} cr3={:#x} — corrupted return address/pointer (slot ~= rsp-8)",
                                cpu.regs().rip, cpu.regs().gpr[RSP], cpu.regs().cr3
                            );
                            dump_trace_paged(&mut cpu, &bus);
                            errored = true;
                            break;
                        }
                        if let Some(at) = trunc_at {
                            if !valtrap_hit && cpu.regs().rip == at {
                                let r = cpu.regs();
                                for (name, v) in
                                    [("rdi", r.gpr[RDI]), ("rsi", r.gpr[RSI]), ("rdx", r.gpr[RDX]), ("rcx", r.gpr[RCX])]
                                {
                                    if v >> 32 == 0 && v & 0x8000_0000 != 0 {
                                        valtrap_hit = true;
                                        eprintln!(
                                            "beemu: TRUNCAT {name}={v:#x} entering {at:#018x} (instr {instructions})"
                                        );
                                        dump_trace_paged(&mut cpu, &bus);
                                        errored = true;
                                        break;
                                    }
                                }
                                if errored { break; }
                            }
                        }
                        if let Some(v) = valtrap {
                            let r = cpu.regs();
                            let hit = if valtrap_any {
                                r.gpr[RAX] == v || r.gpr[RCX] == v || r.gpr[RDX] == v || r.gpr[RBX] == v
                                    || r.gpr[RSI] == v || r.gpr[RDI] == v || r.gpr[R8] == v || r.gpr[R9] == v
                                    || r.gpr[R10] == v || r.gpr[R11] == v
                            } else {
                                cpu.debug_read_linear(&bus, rip_before) == 0xC3
                                    && cpu.regs().gpr[RAX] == v
                            };
                            if hit && !valtrap_hit {
                                valtrap_hit = true;
                                eprintln!("beemu: VALTRAP {v:#x} @ rip={rip_before:#018x} (instr {instructions})");
                                dump_trace_paged(&mut cpu, &bus);
                                errored = true;
                                break;
                            }
                        }
                        if bus.take_watch_hit() {
                            eprintln!("WATCH: written by instr {instructions} rip={rip_before:#018x}");
                        }
                        instructions += 1;
                    }
                    Ok(StopReason::Hlt) => {
                        if !halted && rip_before != last_hlt_rip {
                            last_hlt_rip = rip_before;
                            eprintln!(
                                "beemu: HLT @ cs={cs_before:#06x} rip={rip_before:#018x} IF={} instr={instructions}",
                                cpu.regs().get_flag(beemu_cpu::regs::IF)
                            );
                            if let Ok(spec) = env::var("BEEMU_DUMP") {
                                // spec = "addr:len" hex; dump raw bytes to a file for disasm.
                                let parts: Vec<&str> = spec.split(':').collect();
                                let addr = u64::from_str_radix(parts[0].trim_start_matches("0x"), 16).unwrap_or(0);
                                let len = parts.get(1).and_then(|s| s.parse::<u64>().ok()).unwrap_or(64);
                                let mut out = Vec::with_capacity(len as usize);
                                for i in 0..len {
                                    out.push(beemu_mem::Bus::read8(&bus, addr + i));
                                }
                                let _ = std::fs::write("/tmp/beemu_dump.bin", &out);
                                eprintln!("beemu: dumped {len} bytes @ {addr:#x} to /tmp/beemu_dump.bin");
                            }
                            if env::var("BEEMU_HLTTRACE").is_ok() {
                                dump_trace_paged(&mut cpu, &bus);
                            }
                        }
                        halted = true;
                        break;
                    }
                    Err(CpuError::Unimplemented { ip, opcode, note }) => {
                        eprintln!(
                            "beemu: unimplemented @{ip:#018x}: opcode {opcode:#06x} ({note})"
                        );
                        dump_guest_memory(&mut cpu, &bus);
                        dump_trace_paged(&mut cpu, &bus);
                        errored = true;
                        break;
                    }
                    Err(CpuError::TripleFault { first, second, ip }) => {
                        // Real hardware asserts shutdown here and the chipset
                        // resets. Stopping instead is the useful behaviour for
                        // an emulator: a reset loop would bury the guest state
                        // that explains why the machine died.
                        eprintln!(
                            "beemu: TRIPLE FAULT @{ip:#018x} — #{second:#04x} raised while \
                             delivering the double fault caused by #{first:#04x}"
                        );
                        eprintln!(
                            "  the guest's #DF handler could not be entered: check its IDT gate, \
                             its IST stack in the TSS, and cr3={:#x}",
                            cpu.regs().cr3
                        );
                        dump_guest_memory(&mut cpu, &bus);
                        dump_trace_paged(&mut cpu, &bus);
                        errored = true;
                        break;
                    }
                    Err(e) => {
                        eprintln!("beemu: CPU error: {e}");
                        dump_trace_paged(&mut cpu, &bus);
                        halted = true;
                        break;
                    }
                }
            }
        }

        // Periodic progress heartbeat (opt-in) — shows the guest is advancing
        // through code rather than spinning, without gigabytes of trace.
        if progress_on
            && instructions >= next_progress {
                eprintln!(
                    "beemu: progress {}M instrs, cs={:#06x} rip={:#018x} cr0={:#010x}",
                    instructions / 1_000_000, cpu.regs().seg.cs, cpu.regs().rip, cpu.regs().cr0
                );
                if irq_dbg {
                    let (irr, imr, isr) = pic.borrow().debug_state();
                    let (prog, reload, counter, mode) = pit.borrow().debug_channel0();
                    eprintln!(
                        "  IF={} pic irr={irr:#04x} imr={imr:#04x} isr={isr:#04x} | pit ch0 programmed={prog} reload={reload} counter={counter} mode={mode} | irqs={irqs_delivered}",
                        cpu.regs().get_flag(beemu_cpu::regs::IF)
                    );
                }
                next_progress = instructions + 20_000_000;
            }

        // 2b. Handle fast reset via port 0x92.
        if reset_requested.get() {
            reset_requested.set(false);
            eprintln!("beemu: fast reset — reinitializing CPU to real mode");
            // Reset CPU to real mode entry state (BIOS reset vector).
            // RAM contents are preserved (ISOLINUX relies on this —
            // ldlinux.c32 stays loaded in high memory after reset).
            cpu.regs.cr0 = 0;
            cpu.regs.efer = 0;
            cpu.regs.seg.cs = 0;
            cpu.regs.rip = MBR_LOAD;
            cpu.regs.seg.ds = 0;
            cpu.regs.seg.es = 0;
            cpu.regs.seg.ss = 0;
            cpu.regs.set_gpr16(4, 0x7C00); // SP
            cpu.regs.set_gpr8(2, if is_iso { 0xE0 } else { 0x80 }); // DL
            cpu.regs.rflags = 0x0002;
            cpu.regs.set_flag(beemu_cpu::regs::IF, true);
            cpu.regs.a20_enabled = true;
            cpu.tlb.flush();
            // Invalidate all segment caches.
            for i in 0..6u8 {
                cpu.regs.seg_cache_mut(i).valid = false;
            }
            halted = false;
            // Re-populate IVT stubs (they might have been overwritten).
            for vec in 0..256u32 {
                let stub_ip = (vec * 4) as u16;
                let ivt_entry = [
                    (stub_ip & 0xFF) as u8,
                    (stub_ip >> 8) as u8,
                    0x00, 0xF0,
                ];
                bus.load_ram((vec * 4) as u64, &ivt_entry);
                let stub_phys = 0xF0000u64 + stub_ip as u64;
                let stub_code = [0xCD, vec as u8, 0xCF];
                bus.load_ram(stub_phys, &stub_code);
            }
        }

        loop_iters += 1;
        // Where a boot's wall time goes, phase by phase (BEEMU_PHASES): one
        // line per billion instructions with the wall clock beside it, so a
        // gap against another build can be placed in decompression, kernel or
        // userspace instead of argued about.
        if phases_on && instructions >= next_phase {
            next_phase += 1_000_000_000;
            eprintln!(
                "PHASE {}G instrs at {:.0}s wall",
                instructions / 1_000_000_000,
                phase_t0.elapsed().as_secs_f64()
            );
        }
        // 3. Tick timers. In deterministic mode (BEEMU_DET_TSC) the elapsed time
        // is derived from the retired-instruction count instead of wall-clock, so
        // interrupt timing — and thus the whole boot — replays identically. The
        // rate below is a plausible ~1 GHz-equivalent (1 ns per instruction) which
        // keeps timer ticks frequent enough without swamping the guest.
        let now = Instant::now();
        let elapsed_nanos = if det_tsc {
            // Guest time advances with the instructions the guest retires, so
            // a faster emulator finishes the guest's own waits sooner instead
            // of burning more spin iterations inside the same real second.
            // A halted guest retires nothing, which would stop time and mean
            // the timer meant to wake it never fires, so the idle skip is
            // added here too — it is the only thing that moves while halted.
            let d = instructions.saturating_sub(last_tick_instr)
                * beemu_timing::det_rate()
                + idle_skip.as_nanos() as u64;
            last_tick_instr = instructions;
            idle_skip = Duration::ZERO;
            d
        } else {
            let elapsed =
                now.duration_since(last_tick).saturating_sub(host_overhead) + idle_skip;
            last_tick = now;
            host_overhead = Duration::ZERO;
            idle_skip = Duration::ZERO;
            elapsed.as_nanos() as u64
        };
        pit.borrow_mut().tick(elapsed_nanos);
        rtc.borrow_mut().tick(elapsed_nanos);
        lapic.borrow_mut().tick(elapsed_nanos);
        hpet.borrow_mut().tick(elapsed_nanos);

        // 3b. Deliver any scripted keystrokes once the guest has gone quiet.
        if keys_enabled && keys_attempts < KEYS_MAX_ATTEMPTS && instructions >= keys_at {
            if halted {
                keys_idle += 1;
            } else {
                keys_idle = 0;
            }
            if keys_idle >= KEYS_IDLE_SETTLE {
                if let Some(text) = &keys_text {
                    keys_attempts += 1;
                    println!(
                        "beemu: guest idle at {instructions} instructions — typing {} keystrokes (attempt {keys_attempts})",
                        text.chars().count()
                    );
                    type_text(&kbc, text);
                }
                keys_idle = 0;
            }
        }

        // 4. Poll host events.
        let host_t0 = Instant::now();
        let mut should_quit = false;
        if let Some(d) = &mut display {
            for ev in d.poll_events() {
                match ev {
                    InputEvent::Quit => should_quit = true,
                    // Which device gets a keystroke depends on whether a
                    // driver has configured the USB one; the host produces
                    // both forms of every key and only one may be delivered,
                    // or the guest is typed at twice.
                    InputEvent::Scancode(sc) if !usb.borrow().configured() => {
                        kbc.borrow_mut().push_scancode(sc);
                    }
                    InputEvent::KeyboardReport { modifiers, keys }
                        if usb.borrow().configured() =>
                    {
                        let held: Vec<u8> = keys.iter().copied().filter(|&k| k != 0).collect();
                        usb.borrow_mut().keyboard().push_keyboard(modifiers, &held);
                    }
                    InputEvent::MouseMove { dx, dy } => {
                        usb.borrow_mut().mouse().push_mouse_move(dx, dy)
                    }
                    InputEvent::MouseButtons(b) => {
                        usb.borrow_mut().mouse().push_mouse_buttons(b)
                    }
                    InputEvent::MouseWheel(w) => usb.borrow_mut().mouse().push_mouse_wheel(w),
                    InputEvent::Scancode(_) | InputEvent::KeyboardReport { .. } => {}
                }
            }
        }

        // 5. Render.
        if let Some(d) = &mut display {
            if now.duration_since(last_frame) >= FRAME_INTERVAL {
                d.present(&vga.borrow(), bus.ram_view(VGA_TEXT_BASE, VGA_TEXT_LEN as usize));
                last_frame = now;
            }
        } else if headless
            && now.duration_since(last_terminal_print) >= Duration::from_secs(5) {
                run_terminal(&vga.borrow(), bus.ram_view(VGA_TEXT_BASE, VGA_TEXT_LEN as usize));
                last_terminal_print = now;
            }
        // Charged the moment it is incurred, not at the next tick: the TSC is
        // read straight off the clock, so deferring the subtraction would let
        // it run ahead and then step *backwards* when the charge landed. A
        // backwards TSC is worse than a fast one — Linux disqualifies the
        // clocksource over it.
        let host_d = host_t0.elapsed();
        clock.charge_host_overhead(host_d);
        host_overhead += host_d;

        if should_quit {
            break;
        }

        // 6. A HLT with interrupts disabled can only be woken by NMI/SMI, which
        // we don't deliver — treat it as a terminal dead halt (guest errored or
        // finished) and stop immediately rather than busy-looping.
        if halted && !cpu.regs.get_flag(beemu_cpu::regs::IF) {
            eprintln!("beemu: dead halt (HLT with IF=0) @ rip={:#018x} — stopping", cpu.regs().rip);
            let r = cpu.regs();
            eprintln!("  rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x} rbp={:#x} rsp={:#x}",
                r.gpr[RAX], r.gpr[RBX], r.gpr[RCX], r.gpr[RDX], r.gpr[RSI], r.gpr[RDI], r.gpr[RBP], r.gpr[RSP]);
            eprintln!("  r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
                r.gpr[R8], r.gpr[R9], r.gpr[R10], r.gpr[R11], r.gpr[R12], r.gpr[R13], r.gpr[R14], r.gpr[R15]);
            dump_trace_paged(&mut cpu, &bus);
            break;
        }
        // Otherwise, if halted with nothing pending, idle until an interrupt.
        if halted && !pic.borrow().pending_irqs() && lapic.borrow().pending_vector.is_none() {
            // Nothing can run until a timer fires. Either wait for it, or grant
            // the guest that millisecond and let the timers fire now — both
            // the TSC and the device timers move together, so the guest cannot
            // tell the difference from having waited.
            if realtime_idle {
                std::thread::sleep(Duration::from_millis(1));
            } else {
                idle_skip += Duration::from_millis(1);
                clock.skip_idle(Duration::from_millis(1));
            }
        }
    }

    // Translation statistics: the TLB hit rate says whether page walks are
    // where the time goes before any effort is spent making them cheaper.
    if env::var("BEEMU_TLBSTAT").is_ok() {
        let total = cpu.instr_count;
        if total > 0 {
            eprintln!(
                "beemu: rollback points taken for {} of {total} instructions ({:.1}%)",
                cpu.snapshots_taken,
                cpu.snapshots_taken as f64 * 100.0 / total as f64
            );
            eprintln!(
                "beemu: run loop {loop_iters} iterations for {total} instructions ({:.1} per iteration)",
                total as f64 / loop_iters.max(1) as f64
            );
            if cpu.jit.enabled {
                eprintln!(
                    "beemu: jit {} blocks compiled, {} entered, {} native instrs, \
                     {} page invalidations",
                    cpu.jit.compiled,
                    cpu.jit.entered,
                    cpu.jit.native_instrs,
                    cpu.jit.invalidations
                );
                let refused = beemu_cpu::jit::compile::refused_opcodes();
                let top: Vec<String> = refused
                    .iter()
                    .take(12)
                    .map(|&(op, n)| format!("{op:#06x}:{n}"))
                    .collect();
                eprintln!("beemu: jit refused opcodes (commonest first) {}", top.join(" "));
                let ex = beemu_cpu::jit::compile::executed_fallbacks();
                if !ex.is_empty() {
                    let top: Vec<String> =
                        ex.iter().take(12).map(|&(op, n)| format!("{op:#06x}:{n}")).collect();
                    eprintln!("beemu: jit executed fallbacks {}", top.join(" "));
                }
                eprintln!(
                    "beemu: jit segment-prefixed fallbacks {}",
                    beemu_cpu::jit::compile::seg_fallbacks()
                );
                let ran = cpu.jit.ran_native + cpu.jit.ran_fallback;
                eprintln!(
                    "beemu: jit ran {} instrs in blocks ({:.1} per entry, {:.1}% native), \
                     {:.1}% of all instructions",
                    ran,
                    ran as f64 / cpu.jit.entered.max(1) as f64,
                    cpu.jit.ran_native as f64 * 100.0 / ran.max(1) as f64,
                    ran as f64 * 100.0 / total as f64
                );
            }
            eprintln!(
                "beemu: prefetch refills {} ({:.1} instructions per refill)",
                cpu.ifetch_refills,
                total as f64 / cpu.ifetch_refills.max(1) as f64
            );
        }
        let (hits, misses) = cpu.tlb.stats();
        let total = hits + misses;
        let rate = if total == 0 { 0.0 } else { hits as f64 * 100.0 / total as f64 };
        eprintln!(
            "beemu: TLB {hits} hits, {misses} misses ({rate:.2}% hit rate) over {instructions} instructions"
        );
    }

    // Final screen dump.
    if headless {
        run_terminal(&vga.borrow(), bus.ram_view(VGA_TEXT_BASE, VGA_TEXT_LEN as usize));
    }

    println!(
        "beemu: halted after {instructions} instructions, tsc={:#x}, rip={:#018x}",
        clock.tsc(),
        cpu.regs().rip
    );
}

/// Report the full mapping state of the `BEEMU_WATCH` address: which leaf
/// page-table entry maps it, that entry's value, the physical address it
/// resolves to, and the bytes stored there. Printed at a RIPTRAP hit so a
/// value that "reverted" can be traced to either the data being overwritten
/// or the page being remapped — including remaps that install an entirely
/// new page-table page, which a watch on the old entry cannot see.
fn dump_watch_state(cpu: &mut Interpreter, bus: &beemu_mem::PhysBus) {
    let Some(w) = env::var("BEEMU_WATCH")
        .ok()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    else {
        return;
    };
    let pte_addr = cpu.debug_leaf_pte_addr(bus, w);
    let pte_val = pte_addr.map(|p| {
        beemu_mem::Bus::read32(bus, p) as u64 | ((beemu_mem::Bus::read32(bus, p + 4) as u64) << 32)
    });
    let (phys, faulted) = cpu.debug_translate(bus, w);
    let mut bytes = [0u8; 8];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = cpu.debug_read_linear(bus, w + i as u64);
    }
    eprintln!(
        "  [watch {w:#x}] pte@{pte_addr:x?} = {pte_val:x?} phys={phys:#x} faulted={faulted} bytes={}",
        bytes.iter().map(|b| format!("{b:02x} ")).collect::<String>()
    );
    // The reads above translate through the TLB, so they show what the guest
    // *would* see. Re-read straight from the frame named by the page tables:
    // a mismatch means the TLB is serving a mapping the tables no longer have.
    if let Some(pte) = pte_val {
        let true_phys = (pte & 0x000F_FFFF_FFFF_F000) | (w & 0xFFF);
        let raw: String = (0..8)
            .map(|i| format!("{:02x} ", beemu_mem::Bus::read8(bus, true_phys + i)))
            .collect();
        eprintln!("  [watch {w:#x}] page-table frame phys={true_phys:#x} bytes={raw}");
    }
}

/// On a RIPTRAP hit, hexdump a small window at every GPR that looks like a
/// pointer. Chasing pointer arguments (e.g. a string passed on the stack or
/// return addresses in a stack frame) otherwise costs one extra
/// deterministic re-run per hop. With paging enabled the values are treated
/// as linear addresses and read through the guest's page tables.
fn dump_pointer_windows(cpu: &mut Interpreter, bus: &beemu_mem::PhysBus) {
    let paging = cpu.regs().cr0 & (1 << 31) != 0;
    let r = *cpu.regs();
    let ram = bus.ram_size() as u64;
    let named = [
        ("rax", r.gpr[RAX]), ("rbx", r.gpr[RBX]), ("rcx", r.gpr[RCX]), ("rdx", r.gpr[RDX]),
        ("rsi", r.gpr[RSI]), ("rdi", r.gpr[RDI]), ("rbp", r.gpr[RBP]), ("rsp", r.gpr[RSP]),
        ("r8", r.gpr[R8]), ("r9", r.gpr[R9]), ("r10", r.gpr[R10]), ("r11", r.gpr[R11]),
        ("r12", r.gpr[R12]), ("r13", r.gpr[R13]), ("r14", r.gpr[R14]), ("r15", r.gpr[R15]),
    ];
    for (name, v) in named {
        if v == 0 || (!paging && v + 64 > ram) {
            continue;
        }
        let mut bytes = [0u8; 64];
        let mut readable = true;
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = if paging {
                cpu.debug_read_linear(bus, v + i as u64)
            } else {
                beemu_mem::Bus::read8(bus, v + i as u64)
            };
        }
        // With paging, an unmapped pointer reads as all one value — skip it.
        if paging && (bytes.iter().all(|&b| b == 0) || bytes.iter().all(|&b| b == 0xFF)) {
            readable = false;
        }
        if !readable {
            continue;
        }
        let hex: String = bytes.iter().map(|b| format!("{b:02x} ")).collect();
        let ascii: String = bytes
            .iter()
            .map(|&b| if (0x20..0x7f).contains(&b) { b as char } else { '.' })
            .collect();
        eprintln!("  [{name}] {v:#010x}: {hex}");
        eprintln!("  [{name}] ascii: {ascii}");
    }
    // Chase the return address at the top of the stack into a code window:
    // after a wild jump/call the bytes just BEFORE the return address are the
    // call site — dumping them here avoids a re-run, which matters once
    // interrupt-timing entropy makes userspace layout differ between runs.
    if paging {
        let mut ret = 0u64;
        for i in 0..8 {
            ret |= (cpu.debug_read_linear(bus, r.gpr[RSP] + i) as u64) << (i * 8);
        }
        if ret > 0x1000 {
            let start = ret - 32;
            let mut bytes = [0u8; 48];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = cpu.debug_read_linear(bus, start + i as u64);
            }
            let hex: String = bytes.iter().map(|b| format!("{b:02x} ")).collect();
            eprintln!("  [callsite] {start:#010x} (ret-32): {hex}");
        }
    }
}

/// Dump windows of guest memory to `/tmp/beemu_dump_<addr>.bin` for disassembly.
///
/// `BEEMU_DUMP=addr:len[,addr:len...]`  — `addr` is a *physical* address
/// (hex, decimal `len`).
/// `BEEMU_DUMPV=addr:len[,addr:len...]` — `addr` is a *linear/virtual*
/// address, read through the guest's current page tables. Once the guest
/// installs its own page tables the kernel's virtual addresses no longer map
/// at a fixed offset from physical, so this is the only way to see the code
/// actually being executed (including anything the guest has self-patched,
/// such as alternatives and static calls).
/// Run the guest on the physical CPU.
///
/// The machine is already built: devices registered, firmware installed, boot
/// image located. This gives that machine's memory to the kernel, starts a
/// vCPU at the reset vector, and answers every exit out of the guest with the
/// same bus and port map the interpreter uses.
///
/// The interrupt controllers and the timer are the kernel's, not beemu's.
/// That is the single reason this is fast: a timer tick and its
/// acknowledgement cost no exit to userspace at all, where beemu's own models
/// would cost several. It is also the one place the machine is visibly not
/// ours, which is why the software backends stay the reference.
#[allow(clippy::too_many_arguments)]
fn run_on_hardware(
    mem: beemu_kvm::GuestMemory,
    bus: &mut beemu_mem::PhysBus,
    pio: &mut PioBusImpl,
    ram_size: u64,
    pic: Rc<RefCell<beemu_devices::Pic>>,
    clock: &mut VirtualClock,
    vga: Rc<RefCell<VgaText>>,
    headless: bool,
    kbc: Rc<RefCell<Kbc8042>>,
    keys_text: Option<String>,
    nic: Rc<RefCell<beemu_devices::e1000::E1000>>,
    vram: beemu_kvm::GuestMemory,
    gpu: Rc<RefCell<beemu_gpu::vbe::Display>>,
    usb: Rc<RefCell<beemu_devices::xhci::Xhci>>,
    hda: Rc<RefCell<beemu_devices::hda::Hda>>,
    ahci: Rc<RefCell<beemu_devices::ahci::Ahci>>,
) {
    use beemu_kvm::machine::{reset_vcpu, Stop};

    let kvm = match beemu_kvm::Kvm::open() {
        Ok(k) => k,
        Err(e) => {
            eprintln!("beemu: /dev/kvm unavailable: {e}");
            std::process::exit(1);
        }
    };
    let mut vm = kvm.create_vm().expect("create vm");
    vm.create_irqchip().expect("in-kernel irqchip");
    vm.create_pit().expect("in-kernel timer");

    // All of it is memory, including the video window and the ROM area.
    //
    // Leaving the framebuffer unmapped so writes trapped out to the VGA model
    // was the obvious thing and it was badly wrong: every character cost a
    // round trip out of the guest, and a single `rep movsw` scrolling one
    // line — which is how software scrolls — cost 3,840 of them, a read and a
    // write per word. Video memory is memory on real hardware, so it is
    // memory here; the display is drawn by copying it out before a frame.
    // SAFETY: `mem` outlives the VM — both are dropped when this returns, and
    // the vCPU cannot run after that.
    //
    // RAM stops at the 32-bit device hole and resumes above 4 GiB, which is
    // what the memory map handed to the guest already says and what a real
    // machine with more than about three gigabytes does. Mapping it as one
    // flat span instead put guest RAM straight through the device windows: the
    // framebuffer's slot then overlapped it and the kernel refused the second
    // region outright, which is the honest failure — the quiet version would
    // have been RAM and a device answering for the same address.
    let low_len = ram_size.min(beemu::firmware::PCI_HOLE);
    // SAFETY: `mem` outlives the VM — both are dropped when this returns, and
    // the vCPU cannot run after that.
    unsafe {
        vm.set_user_memory_region(0, low_len, mem.as_ptr())
            .expect("map guest memory");
        if ram_size > low_len {
            vm.set_user_memory_region(
                0x1_0000_0000,
                ram_size - low_len,
                mem.as_ptr().add(low_len as usize),
            )
            .expect("map guest memory above 4 GiB");
        }
    }
    if ram_size > low_len {
        // The bus reaches guest RAM by treating a physical address as an
        // offset into one mapping, which stops being true once memory is
        // split. The guest itself is unaffected — it runs on the mappings
        // above — but everything that reaches into its memory from outside
        // does so through the bus: device transfers, and the debug reads.
        // Rather than let those quietly read the wrong bytes, say so.
        eprintln!(
            "beemu: {} MiB is above the 4 GiB line; device transfers to it are \
             not addressable yet and may fail",
            (ram_size - low_len) / (1024 * 1024)
        );
    }

    // Video memory, on the same terms and for the same reason. A framebuffer
    // is written by the processor a pixel at a time; trapping that would put a
    // round trip on every store, and a single full-screen frame at 1080p is
    // two million of them. Handed over as memory, drawing costs the guest
    // exactly what it costs on real hardware, and the window thread reads the
    // result while it happens — which is what scanout is.
    // SAFETY: `vram` outlives the VM, and its only other reader is the window
    // thread, which does not write it.
    unsafe {
        vm.set_user_memory_region(
            beemu_gpu::vbe::LFB_BASE,
            beemu_gpu::vbe::VRAM_BYTES,
            vram.as_ptr(),
        )
        .expect("map video memory");
    }

    // Devices still raise interrupts through beemu's PIC; forward them to the
    // controller that is actually live.
    let irq = vm.irq_handle();
    pic.borrow_mut().set_line_sink(Box::new(move |line| {
        let _ = irq.pulse(line as u32);
    }));

    // The window runs beside the guest, not inside its loop. What crosses is
    // guest video memory (read directly, as a display controller reads it),
    // two integers of CRTC state, and keystrokes coming back — the device
    // models stay here, owned by this thread and unshared.
    let (key_tx, key_rx) = std::sync::mpsc::channel::<beemu_host_ui::InputEvent>();
    // SAFETY: the framebuffer is inside the mapping, which outlives both
    // threads: this function owns it and does not return while the window is
    // up.
    let crtc = std::sync::Arc::new(beemu_gpu::CrtcShare::default());
    vga.borrow_mut().publish_to(crtc.clone());
    let screen = std::sync::Arc::new(unsafe {
        beemu::screen::Screen::new(
            mem.as_ptr().add(VGA_TEXT_BASE as usize),
            crtc,
            vram.as_ptr(),
            vram.len(),
            gpu.borrow().mode_share(),
        )
    });
    let ui = if headless {
        None
    } else {
        let s = screen.clone();
        Some(std::thread::spawn(move || {
            beemu::screen::run(s, key_tx, FRAME_INTERVAL);
        }))
    };

    // Still needed, but only so a halted guest cannot hold the thread for
    // ever — the window no longer depends on it.
    // SAFETY: called once, before any vCPU runs.
    unsafe {
        beemu_kvm::interrupt_periodically(100_000).expect("periodic wakeup");
    }

    // A frame arriving on the wire wakes the machine rather than waiting for
    // the next turn of the run loop. Without this the card is looked at once
    // per periodic wakeup, and the guest's round trip to its own host is the
    // wakeup period rather than the microsecond the wire actually costs.
    //
    // The thread only *waits*; it never touches the card. Reading a frame
    // means writing it into a descriptor the guest owns, which needs the bus,
    // and the bus belongs to the thread running the machine. So this waits for
    // readability, pulls the vCPU out of its guest, and parks until that
    // thread has drained the wire — which stops it spinning on a descriptor
    // that stays readable until someone reads it.
    let vcpu = vm.create_vcpu(0).expect("create vcpu");
    // A vCPU starts with no CPUID at all, and a kernel that asks what it is
    // running on is told so little that it concludes i486 and refuses to
    // boot. Give it the leaves this kernel supports.
    match kvm.supported_cpuid() {
        Ok(leaves) => vcpu.set_cpuid2(&leaves).expect("set cpuid"),
        Err(e) => eprintln!("beemu: could not read supported CPUID: {e}"),
    }

    // A frame arriving on the wire wakes the machine, rather than being found
    // on the next turn of the run loop. Without this the card is looked at
    // once per periodic wakeup, and the guest's round trip to its own host
    // costs the wakeup period rather than the microseconds the wire does.
    //
    // The watching thread never touches the card: a frame has to be written
    // into a descriptor the guest owns, and guest memory belongs to the thread
    // running the machine. It waits for readability, pulls the vCPU out, and
    // parks until that thread has drained the wire.
    if let Err(e) = vcpu.allow_wakeups() {
        eprintln!("beemu: could not arrange vCPU wakeups: {e}");
    }
    let net_waker = nic.borrow().tap_fd().and_then(|fd| {
        beemu_kvm::VcpuWaker::for_current_thread()
            .wake_on_readable(fd)
            .map_err(|e| eprintln!("beemu: could not watch the network: {e}"))
            .ok()
    });
    reset_vcpu(&vcpu).expect("reset state");
    let mut machine = beemu_kvm::machine::Machine::new(vcpu);

    println!("beemu: running on hardware (KVM), {} MiB", ram_size >> 20);
    let start = Instant::now();
    let dbg = env::var("BEEMU_KVMDBG").is_ok();
    let mut rounds: u64 = 0;
    let mut last_draw = Instant::now();
    // Scripted keystrokes go in once the guest has settled — which on
    // hardware means it has halted for a stretch rather than retired a
    // number of instructions, because nothing here counts instructions.
    let mut idle_rounds: u32 = 0;
    let mut exits_seen: u64 = 0;
    let mut keys_sent = 0u32;
    // How long the guest must go without touching a device before scripted
    // keystrokes are sent. A round ends at the periodic wakeup, a tenth of a
    // second, so this is about three seconds.
    //
    // It has to be longer than any pause the boot legitimately makes, and the
    // boot makes one: the loader waits about a second at its own prompt.
    // Typing into that prompt sends "root" as a boot label, which does not
    // exist, and the machine never reaches a kernel at all — so a threshold
    // chosen to make the measurement finish sooner stopped it finishing.
    const KEYS_IDLE_ROUNDS: u32 = 30;
    const KEYS_MAX: u32 = 3;

    loop {
        if dbg && rounds.is_multiple_of(16) {
            let t = start.elapsed().as_secs_f64();
            let ex = machine.pio_exits + machine.mmio_exits;
            eprintln!(
                "beemu: kvm {t:.1}s {ex} exits ({:.0}/s) {rounds} rounds ({:.0}/s)",
                ex as f64 / t.max(1e-9),
                rounds as f64 / t.max(1e-9)
            );
        }
        if dbg && (rounds < 8 || rounds.is_multiple_of(64)) {
            if let (Ok(r), Ok(s)) = (machine.vcpu.regs(), machine.vcpu.sregs()) {
                eprintln!(
                    "beemu: kvm round {rounds} {} cs={:#06x}:{:#x} (base {:#x}) \
                     ax={:#x} sp={:#x} cr0={:#x} pio={} mmio={} hlt={}",
                    beemu_kvm::machine::mode_of(&s),
                    s.cs.selector,
                    r.rip,
                    s.cs.base,
                    r.rax,
                    r.rsp,
                    s.cr0,
                    machine.pio_exits,
                    machine.mmio_exits,
                    machine.halts
                );
                // The bytes under the instruction pointer. A guest that is
                // spinning tells you almost nothing from its registers and
                // everything from the loop it is spinning in, and there is no
                // other way to see that from outside.
                let at = s.cs.base + r.rip;
                let code = bus.ram_view(at, 16);
                let hex: Vec<String> = code.iter().map(|b| format!("{b:02x}")).collect();
                eprintln!("beemu: kvm code @{at:#x} {}", hex.join(" "));
                // What the guest last asked the disk service for. A rejected
                // call touches no device, so this is the only place it shows.
                let t = bus.ram_view(0x5F0, 6);
                let calls = u16::from_le_bytes([t[4], t[5]]);
                let log = bus.ram_view(0x600, 96);
                let seq: Vec<String> = (0..calls.min(24) as usize)
                    .map(|i| {
                        format!(
                            "{:04x}/{:02x}",
                            u16::from_le_bytes([log[i * 4], log[i * 4 + 1]]),
                            log[i * 4 + 2]
                        )
                    })
                    .collect();
                let c = bus.ram_view(0x5F8, 8);
                eprintln!(
                    "beemu: int13={calls} hd={} int10={} int15={} int16={} lastvideo={:#06x}",
                    bus.ram_view(0x5F6, 1)[0],
                    u16::from_le_bytes([c[0], c[1]]),
                    u16::from_le_bytes([c[2], c[3]]),
                    u16::from_le_bytes([c[4], c[5]]),
                    u16::from_le_bytes([c[6], c[7]]),
                );
                let v = bus.ram_view(0x640, 32);
                let vseq: Vec<String> = (0..u16::from_le_bytes([c[0], c[1]]).min(16) as usize)
                    .map(|i| format!("{:04x}", u16::from_le_bytes([v[i * 2], v[i * 2 + 1]])))
                    .collect();
                eprintln!("beemu: int10 seq [{}]", vseq.join(" "));
                eprintln!("beemu: int13 seq [{}]", seq.join(" "));
            }
        }
        rounds += 1;
        // A budget rather than an unbounded run: the host still has a screen
        // to draw and keys to deliver, and a guest that touches no device
        // would otherwise never come back.
        // A doorbell means the guest has queued a frame and expects it to go
        // now. Servicing it inside the round matters because the guest halts
        // immediately afterwards, and a halted guest under an in-kernel
        // interrupt controller does not leave the guest at all — so the next
        // chance to look would be the periodic wakeup, a hundred milliseconds
        // later, which is what the round trip to the host used to cost.
        let nic_for_service = std::rc::Rc::clone(&nic);
        let usb_for_service = std::rc::Rc::clone(&usb);
        let ahci_for_service = std::rc::Rc::clone(&ahci);
        let hda_for_service = std::rc::Rc::clone(&hda);
        let mut serviced = move |bus: &mut dyn beemu_mem::Bus| {
            if beemu_devices::e1000::doorbell_rang() {
                nic_for_service.borrow_mut().kick(bus);
            }
            // A doorbell is how a driver says there is work on a ring, and it
            // is answered here for the same reason as the card's: the write
            // itself has no bus to walk the ring through.
            if usb_for_service.borrow().wants_service() {
                usb_for_service.borrow_mut().service(bus);
            }
            // And the disk controller, for the same reason. Leaving this out
            // is not a slow disk, it is a hung one: the driver sets a slot's
            // bit and waits for the controller to clear it, and a controller
            // that is never asked to run never clears anything. The guest
            // stopped dead while probing storage.
            if ahci_for_service.borrow().wants_service() {
                ahci_for_service.borrow_mut().service(bus);
            }
            // And the sound card, which owes samples whenever a stream is
            // running — that is a debt to the wall clock rather than to
            // anything the guest did, so nothing else would bring the machine
            // round to pay it.
            if hda_for_service.borrow().wants_service() {
                hda_for_service.borrow_mut().service(bus);
            }
        };
        match machine.run(bus, pio, 4096, &mut serviced) {
            Ok(Stop::Halted) => {
                // Halted with interrupts enabled: the guest is idle until a
                // timer tick, which the kernel's PIT will deliver. Nothing to
                // do but re-enter, which blocks in the kernel until then.
            }
            Ok(Stop::Budget) => {}
            Ok(Stop::Shutdown) => {
                println!("beemu: guest shut down");
                break;
            }
            Ok(Stop::Failed(why)) => {
                eprintln!("beemu: {why}");
                break;
            }
            Err(e) => {
                eprintln!("beemu: KVM error: {e}");
                break;
            }
        }
        clock.advance_instructions(4096);

        // "Settled" means the guest has stopped *working*, not that it has gone
        // completely silent. The periodic wakeup makes every round end the same
        // way whether the guest is busy or idle, so the stop reason says
        // nothing and the exit count has to.
        //
        // It is a rate rather than a total. Requiring absolute silence worked
        // only while the machine had no display: a console with a blinking
        // cursor damages a region twice a second, and the driver answers each
        // one by writing the panning registers, so an idle prompt now ticks
        // along at a couple of exits per round forever and never once looks
        // still. A real machine at an idle prompt does the same.
        const IDLE_EXITS_PER_ROUND: u64 = 8;
        let exits_now = machine.pio_exits + machine.mmio_exits;
        if exits_now - exits_seen <= IDLE_EXITS_PER_ROUND {
            idle_rounds += 1;
        } else {
            idle_rounds = 0;
        }
        exits_seen = exits_now;

        if let Some(text) = &keys_text {
            // Settling is the signal, and a deadline is the backstop.
            //
            // "Idle" only ever meant "has stopped touching devices", which an
            // installed system never quite does: sshd, crond and acpid keep a
            // trickle going for ever, so a machine sitting at a login prompt
            // waiting to be typed at looked busy and was never typed at. The
            // deadline makes the harness deterministic on any guest rather
            // than only on the quiet ones.
            const KEYS_DEADLINE: Duration = Duration::from_secs(75);
            let settled = idle_rounds >= KEYS_IDLE_ROUNDS;
            let overdue = keys_sent == 0 && start.elapsed() >= KEYS_DEADLINE;
            if (settled || overdue) && keys_sent < KEYS_MAX {
                keys_sent += 1;
                println!(
                    "beemu: {} — typing {} keystrokes",
                    if settled { "guest idle" } else { "waited long enough" },
                    text.chars().count()
                );
                type_text(&kbc, text);
                idle_rounds = 0;
            }
        }

        // The display state needs no handing over: the device writes it the
        // moment the guest changes it. Only keystrokes come back this way,
        // because the keyboard controller is the machine's and only this
        // thread may touch it.
        beemu::screen::deliver_input(&key_rx, &kbc, &usb);
        // Send what the guest has queued and take in what has arrived. The
        // register write that queues a frame cannot do this itself: it
        // answers a register access and has no bus to read descriptors
        // through.
        nic.borrow_mut().kick(bus);
        // Input and port changes arrive from outside the guest, so nothing the
        // guest does would bring the machine round to deliver them.
        if usb.borrow().wants_service() {
            usb.borrow_mut().service(bus);
        }
        // The wire has been drained, so whoever is watching it may wait again.
        if let Some(t) = &net_waker {
            t.unpark();
        }
        if dbg && rounds.is_multiple_of(16) {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!(
                "beemu: nic regs r={} w={} last={:#x} tx={} rx={}",
                beemu_devices::e1000::REG_READS.load(Relaxed),
                beemu_devices::e1000::REG_WRITES.load(Relaxed),
                beemu_devices::e1000::LAST_REG.load(Relaxed),
                nic.borrow().tx_frames,
                nic.borrow().rx_frames,
            );
            if nic.borrow().tx_dropped > 0 {
                eprintln!("beemu: nic dropped {} frames on write", nic.borrow().tx_dropped);
            }
            if hda.borrow().played_bytes > 0 {
                eprintln!("beemu: audio {} bytes played", hda.borrow().played_bytes);
            }
            if std::env::var("BEEMU_USBDBG").is_ok() {
                eprintln!("beemu: usb {}", beemu_devices::xhci::trace_text());
            }
            eprintln!("beemu: net wakes {}", beemu_kvm::VcpuWaker::wakes());
            eprintln!("beemu: nic {}", nic.borrow().ring_state());
        }
        if screen.quit.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }

        if headless && last_draw.elapsed() >= Duration::from_secs(5) {
            run_terminal(
                &vga.borrow(),
                bus.ram_view(VGA_TEXT_BASE, VGA_TEXT_LEN as usize),
            );
            last_draw = Instant::now();
        }
    }

    // Tell the window to close, and wait for it: it borrows guest memory,
    // which is dropped when this returns.
    screen.quit.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = ui {
        let _ = h.join();
    }

    let secs = start.elapsed().as_secs_f64();
    println!(
        "beemu: hardware run ended after {secs:.1}s, {} port exits, {} MMIO exits, {} halts",
        machine.pio_exits, machine.mmio_exits, machine.halts
    );
}

fn dump_guest_memory(cpu: &mut Interpreter, bus: &beemu_mem::PhysBus) {
    let (specs, virt) = match (env::var("BEEMU_DUMPV"), env::var("BEEMU_DUMP")) {
        (Ok(s), _) => (s, true),
        (_, Ok(s)) => (s, false),
        _ => return,
    };
    for spec in specs.split(',') {
        let parts: Vec<&str> = spec.split(':').collect();
        let addr = u64::from_str_radix(parts[0].trim_start_matches("0x"), 16).unwrap_or(0);
        let len = parts.get(1).and_then(|s| s.parse::<u64>().ok()).unwrap_or(64);
        let mut out = Vec::with_capacity(len as usize);
        for i in 0..len {
            out.push(if virt {
                cpu.debug_read_linear(bus, addr.wrapping_add(i))
            } else {
                beemu_mem::Bus::read8(bus, addr.wrapping_add(i))
            });
        }
        let path = format!("/tmp/beemu_dump_{addr:x}.bin");
        let _ = std::fs::write(&path, &out);
        let kind = if virt { "linear" } else { "physical" };
        eprintln!("beemu: dumped {len} bytes @ {kind} {addr:#x} to {path}");
    }
}

/// Snapshot magic: format v1 = magic, instr#, regs (raw POD bytes), RAM.
const SNAP_MAGIC: &[u8; 8] = b"BEEMUSN1";

/// Serialize CPU registers + RAM to a file so a long boot (e.g. the ~1B-instr
/// self-decompression) can be resumed instantly. `Regs` is `#[derive(Copy)]` POD,
/// so a raw byte view round-trips within the same build. Device state is left
/// fresh — at the snapshot point (kernel entry) the guest re-initializes devices.
fn save_snapshot(path: &str, regs: &beemu_cpu::regs::Regs, ram: &[u8], instrs: u64) {
    let rb = unsafe {
        std::slice::from_raw_parts(
            regs as *const beemu_cpu::regs::Regs as *const u8,
            std::mem::size_of::<beemu_cpu::regs::Regs>(),
        )
    };
    let mut buf = Vec::with_capacity(ram.len() + rb.len() + 32);
    buf.extend_from_slice(SNAP_MAGIC);
    buf.extend_from_slice(&instrs.to_le_bytes());
    buf.extend_from_slice(&(rb.len() as u64).to_le_bytes());
    buf.extend_from_slice(rb);
    buf.extend_from_slice(&(ram.len() as u64).to_le_bytes());
    buf.extend_from_slice(ram);
    match std::fs::write(path, &buf) {
        Ok(_) => eprintln!("beemu: snapshot saved to {path} ({} bytes) at instr {instrs}", buf.len()),
        Err(e) => eprintln!("beemu: snapshot save failed: {e}"),
    }
}

/// Load a snapshot written by [`save_snapshot`]. Returns (regs, ram, instr#).
fn load_snapshot(path: &str) -> (beemu_cpu::regs::Regs, Vec<u8>, u64) {
    let buf = std::fs::read(path).expect("read snapshot");
    assert_eq!(&buf[0..8], SNAP_MAGIC, "bad snapshot magic");
    let instrs = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let regs_len = u64::from_le_bytes(buf[16..24].try_into().unwrap()) as usize;
    assert_eq!(regs_len, std::mem::size_of::<beemu_cpu::regs::Regs>(), "snapshot regs size mismatch (rebuilt?)");
    let mut regs = beemu_cpu::regs::Regs::default();
    unsafe {
        std::ptr::copy_nonoverlapping(
            buf[24..24 + regs_len].as_ptr(),
            &mut regs as *mut beemu_cpu::regs::Regs as *mut u8,
            regs_len,
        );
    }
    let ram_off = 24 + regs_len;
    let ram_len = u64::from_le_bytes(buf[ram_off..ram_off + 8].try_into().unwrap()) as usize;
    let ram = buf[ram_off + 8..ram_off + 8 + ram_len].to_vec();
    (regs, ram, instrs)
}

/// Dump the instruction ring buffer, reading each recorded RIP's opcode bytes
/// through the guest's current page tables. Recording the bytes as the guest
/// ran would cost two page walks per instruction; the addresses are enough,
/// and the code they point at is still there when a fault stops the machine.
fn dump_trace_paged(cpu: &mut Interpreter, bus: &dyn beemu_mem::Bus) {
    // Cloned so the ring can be read while the CPU is borrowed to translate
    // each recorded address. It is a crash path; the copy costs nothing that
    // matters.
    let buf = cpu.trace.clone();
    eprintln!("=== last {} instructions before fault ===", buf.len());
    for (n, cs, rip) in buf.iter() {
        let b0 = cpu.debug_read_linear(bus, rip);
        let b1 = cpu.debug_read_linear(bus, rip.wrapping_add(1));
        eprintln!("  {n}: cs={cs:#06x} rip={rip:#018x} op={b0:02x}{b1:02x}");
    }
    eprintln!("=== end trace ===");
}

/// System Control port A (port 0x92): A20 gate control + fast reset.
/// Bit 0 = A20 enable. Bit 1 = fast reset (resets the CPU).
struct A20Port {
    val: u8,
    a20_state: Rc<Cell<bool>>,
    reset_requested: Rc<Cell<bool>>,
}

impl A20Port {
    fn new(a20_state: Rc<Cell<bool>>) -> Self {
        Self {
            val: 0,
            a20_state,
            reset_requested: Rc::new(Cell::new(false)),
        }
    }
}

impl beemu_mem::Pio for A20Port {
    fn pio_read(&mut self, _port: u16, _len: u8) -> u64 {
        self.val as u64
    }
    fn pio_write(&mut self, _port: u16, _len: u8, val: u64) {
        let v = val as u8;
        let a20 = v & 1 != 0;
        let reset = v & 2 != 0;
        self.val = v;
        self.a20_state.set(a20);
        if reset {
            self.reset_requested.set(true);
            eprintln!("A20: RESET requested (port 0x92 = {:#04x})", v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scancode table has to agree with set 1, or a scripted keystroke
    /// arrives as a different character than the one asked for.
    #[test]
    fn scancodes_match_set_one() {
        assert_eq!(scancode_for('q'), Some((0x10, false)));
        assert_eq!(scancode_for('a'), Some((0x1E, false)));
        assert_eq!(scancode_for('z'), Some((0x2C, false)));
        assert_eq!(scancode_for('1'), Some((0x02, false)));
        assert_eq!(scancode_for('0'), Some((0x0B, false)));
        assert_eq!(scancode_for('R'), Some((0x13, true)), "shifted");
        assert_eq!(scancode_for('\n'), Some((0x1C, false)));
        assert_eq!(scancode_for(' '), Some((0x39, false)));
        assert_eq!(scancode_for('\u{1}'), None);
    }
}
