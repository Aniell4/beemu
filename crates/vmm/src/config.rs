//! What a machine is made of, as a value rather than a pile of environment
//! variables.
//!
//! # Why this exists
//!
//! The machine grew a knob at a time — `BEEMU_KVM`, `BEEMU_RAM_MB`,
//! `BEEMU_DISK`, `BEEMU_DISK_GIB`, `BEEMU_SATA`, `BEEMU_SATA_GIB`,
//! `BEEMU_HEADLESS`, and more — each added where it was needed. Every one is
//! invisible unless you know it is there, none can be written down and kept,
//! and two machines cannot be described at once. That is fine while a project
//! has one developer running one guest and stops being fine the moment anyone
//! wants a second.
//!
//! So a machine is a value. It can be read from a file, overridden on the
//! command line, printed back, and handed to a graphical front end to edit —
//! which is what a manager is, and none of it works while the definition lives
//! in `std::env::var` calls scattered through the code that builds devices.
//!
//! The environment is still read, because everything that exists today uses
//! it and breaking that to make a point would be its own kind of shortcut.
//! It is read *here*, in one place, as the lowest-priority source.

use std::path::PathBuf;

/// How the guest's instructions are executed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Engine {
    /// The interpreter: slowest, and the definition of correct behaviour.
    Interpreter,
    /// The block translator.
    #[default]
    Jit,
    /// The processor itself, through KVM.
    Hardware,
}

/// A disk attached to the machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskSpec {
    pub path: PathBuf,
    /// How large to make it if it is not there yet. An image that already
    /// exists keeps the size it has — the guest has a partition table
    /// describing that size.
    pub size_gib: u64,
    /// Which controller it hangs off.
    pub bus: DiskBus,
    pub read_only: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DiskBus {
    /// The SATA controller, which is what a machine of this decade has.
    Sata,
    /// A second disk, named by `BEEMU_DISK`. It was the IDE controller's
    /// when the machine had one; it is a SATA disk like the other now, and
    /// the name is what existing machine files say.
    Ide,
    /// An NVMe drive in an M.2 slot: where the system disk of a machine
    /// of this decade is, and much the quickest to reach. One, and it is
    /// the disk the machine boots.
    Nvme,
}

/// Which firmware the board starts.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Firmware {
    /// The legacy BIOS in the low megabyte.
    #[default]
    Bios,
    /// beemu's own UEFI, from the flash part. Hardware engine only.
    Uefi,
}

/// Everything about a machine.
#[derive(Clone, Debug, PartialEq)]
pub struct MachineConfig {
    pub name: String,
    pub engine: Engine,
    pub memory_mib: u64,
    /// Processors. Only the hardware engine runs more than one.
    pub cpus: u32,
    pub firmware: Firmware,
    /// Whether a TPM 2.0 is fitted.
    pub tpm: bool,
    /// Secure Boot switched on in the firmware's settings (UEFI only).
    pub secure_boot: bool,
    /// The guest runs the hypervisor for VBS/HVCI. The host's CPUID timing
    /// compensation is switched off for it: the secure kernel's TSC
    /// synchronisation does not survive the compensated clock.
    pub vbs: bool,
    /// The monitor's preferred mode, which the firmware starts the display
    /// in; `None` for the host's own monitor's.
    pub resolution: Option<(u32, u32)>,
    /// A host PCI device handed to the guest whole (`0000:01:00.0`): the
    /// graphics card, on a host booted to give it up.
    pub passthrough: Option<String>,
    /// A monitor for the passed-through card to find on its HDMI port: the
    /// file holding its EDID. For a card with nothing plugged in, or whose
    /// ports are dead — without one its driver lights no display, and the
    /// guest falls back to the firmware's 60 Hz picture.
    pub monitor: Option<PathBuf>,
    /// Show what the passed-through card itself is showing, copied off the
    /// card (see `nvscan`), in place of the firmware display's picture:
    /// the card's own resolution and rate, and the screens nothing in the
    /// guest may capture.
    pub card_screen: bool,
    /// Give each guest processor a host processor of its own, in pairs
    /// that share a core as the guest is told they do. Where the guest has
    /// fewer cores than the host, the rest of the machine's threads are
    /// kept to the cores left over; a guest with all of them — as many as
    /// the processor it reports has — leaves none.
    pub pin_cpus: bool,
    /// A keyboard and a mouse plugged into this host (vendor and product,
    /// `046d:c53f`) for the machine's own to be likenesses of: the same
    /// descriptors, the same reports. Read from the host at each start.
    pub keyboard_like: Option<String>,
    pub mouse_like: Option<String>,
    /// What to boot: an optical image, or nothing.
    pub boot_image: Option<PathBuf>,
    pub disks: Vec<DiskSpec>,
    /// The host interface the guest's network card sits behind.
    pub network: Option<String>,
    /// Whether to open a window at all.
    pub display: bool,
    /// Keystrokes to type once the guest has settled, for unattended runs.
    pub autotype: Option<String>,
}

impl Default for MachineConfig {
    fn default() -> Self {
        Self {
            name: "beemu".into(),
            engine: Engine::default(),
            memory_mib: 256,
            cpus: 4,
            firmware: Firmware::default(),
            tpm: true,
            // A modern Windows refuses to install and an anti-cheat's own
            // pre-check refuses to pass without it. It only takes effect when
            // the host has a platform key to enroll; a host in setup mode
            // leaves the machine in setup mode too.
            secure_boot: true,
            vbs: false,
            resolution: None,
            passthrough: None,
            monitor: None,
            card_screen: false,
            pin_cpus: false,
            keyboard_like: None,
            mouse_like: None,
            boot_image: None,
            disks: Vec::new(),
            network: Some("beemu0".into()),
            display: true,
            autotype: None,
        }
    }
}

impl MachineConfig {
    /// Build a machine from the environment, which is where every knob lives
    /// today.
    ///
    /// Reading them in one place is the point: scattered through the code that
    /// builds devices, they cannot be listed, printed, saved or edited, and
    /// nothing can describe two machines at once.
    pub fn from_env() -> Self {
        Self::from_vars(|k| std::env::var(k).ok())
    }

    /// The same, from any source of variables — another process's
    /// environment, for one, which is how the dashboard describes a machine
    /// that was started from a terminal rather than from its library.
    pub fn from_vars(var: impl Fn(&str) -> Option<String>) -> Self {
        let num = |k: &str| var(k).and_then(|v| v.parse::<u64>().ok());
        let mut c = Self::default();
        if var("BEEMU_KVM").is_some() {
            c.engine = Engine::Hardware;
        }
        if let Some(mib) = num("BEEMU_RAM_MB") {
            c.memory_mib = mib;
        }
        c.display = var("BEEMU_HEADLESS").is_none();
        c.autotype = var("BEEMU_KEYS").map(|s| s.replace("\\n", "\n"));
        if let Some(name) = var("BEEMU_NAME") {
            c.name = name;
        }
        if let Some(n) = num("BEEMU_CPUS") {
            c.cpus = n as u32;
        }
        if var("BEEMU_FIRMWARE").is_some_and(|v| v.eq_ignore_ascii_case("uefi")) {
            c.firmware = Firmware::Uefi;
        }
        c.tpm = var("BEEMU_TPM").is_none_or(|v| v != "off" && v != "0");
        c.secure_boot = var("BEEMU_SECUREBOOT").is_some_and(|v| v == "on" || v == "1");
        c.vbs = var("BEEMU_VBS").is_some_and(|v| v == "on" || v == "1");
        c.resolution = var("BEEMU_RESOLUTION").and_then(|v| parse_resolution(&v));
        c.passthrough = var("BEEMU_PASSTHROUGH").filter(|v| !v.is_empty());
        c.monitor = var("BEEMU_NVEDID").filter(|v| !v.is_empty()).map(PathBuf::from);
        c.card_screen = var("BEEMU_NVSCAN").is_some();
        c.pin_cpus = var("BEEMU_PIN").is_some();
        c.keyboard_like = var("BEEMU_KBDLIKE").filter(|v| !v.is_empty());
        c.mouse_like = var("BEEMU_MOUSELIKE").filter(|v| !v.is_empty());
        if var("BEEMU_NETWORK").is_some_and(|v| v == "none") {
            c.network = None;
        }

        for (bus, path, size) in [
            (DiskBus::Sata, "BEEMU_SATA", "BEEMU_SATA_GIB"),
            (DiskBus::Ide, "BEEMU_DISK", "BEEMU_DISK_GIB"),
        ] {
            if let Some(path) = var(path) {
                // The first disk is the NVMe drive when the machine has one
                // (`BEEMU_NVME`); its path is still the first disk's, which
                // is what the machine's identity is drawn from.
                let bus = if bus == DiskBus::Sata && var("BEEMU_NVME").is_some() { DiskBus::Nvme } else { bus };
                c.disks.push(DiskSpec {
                    path: path.into(),
                    size_gib: num(size).unwrap_or(DEFAULT_DISK_GIB),
                    bus,
                    read_only: false,
                });
            }
        }
        c
    }

    /// Apply command-line arguments over whatever came before.
    ///
    /// Returns the leftovers, which is how the boot image is still given
    /// positionally the way it always has been.
    pub fn apply_args<I: IntoIterator<Item = String>>(&mut self, args: I) -> Vec<String> {
        let mut rest = Vec::new();
        let mut it = args.into_iter();
        // Whether a disk has been named here yet: see the disks below.
        let mut disks_named = false;
        while let Some(a) = it.next() {
            match a.as_str() {
                "--memory" | "-m" => {
                    if let Some(v) = it.next().and_then(|v| v.parse().ok()) {
                        self.memory_mib = v;
                    }
                }
                "--name" => {
                    if let Some(v) = it.next() {
                        self.name = v;
                    }
                }
                "--engine" => match it.next().as_deref() {
                    Some("interpreter") => self.engine = Engine::Interpreter,
                    Some("jit") => self.engine = Engine::Jit,
                    Some("hardware") | Some("kvm") => self.engine = Engine::Hardware,
                    _ => {}
                },
                "--headless" => self.display = false,
                "--cpus" => {
                    if let Some(v) = it.next().and_then(|v| v.parse().ok()) {
                        self.cpus = v;
                    }
                }
                "--firmware" => match it.next().as_deref() {
                    Some("uefi") => self.firmware = Firmware::Uefi,
                    Some("bios") => self.firmware = Firmware::Bios,
                    _ => {}
                },
                "--tpm" => self.tpm = it.next().as_deref() != Some("off"),
                "--secure-boot" => self.secure_boot = it.next().as_deref() == Some("on"),
                "--vbs" => self.vbs = it.next().as_deref() == Some("on"),
                // `WxH`, or `host` for the host's monitor's.
                "--resolution" => self.resolution = it.next().and_then(|v| parse_resolution(&v)),
                // A PCI address, or `none`.
                "--passthrough" => self.passthrough = it.next().filter(|v| v != "none"),
                // An EDID file, or `none`.
                "--monitor" => self.monitor = it.next().filter(|v| v != "none").map(PathBuf::from),
                "--card-screen" => self.card_screen = it.next().as_deref() == Some("on"),
                "--pin-cpus" => self.pin_cpus = it.next().as_deref() == Some("on"),
                // A vendor and product number, or `none`.
                "--keyboard-like" => self.keyboard_like = it.next().filter(|v| v != "none"),
                "--mouse-like" => self.mouse_like = it.next().filter(|v| v != "none"),
                "--no-network" => self.network = None,
                "--network" => self.network = it.next(),
                // `--disk path[:size][:bus]`, so a whole disk is one argument
                // and the common case needs no more than a path.
                "--disk" | "--sata" | "--nvme" => {
                    if let Some(spec) = it.next() {
                        let bus = match a.as_str() {
                            "--sata" => DiskBus::Sata,
                            "--nvme" => DiskBus::Nvme,
                            _ => DiskBus::Ide,
                        };
                        // Disks named here are the machine's disks, in
                        // place of any the environment named. A machine
                        // its guest restarts runs again with the same
                        // arguments and with the environment its first run
                        // set from them: added together, the system disk
                        // was there twice, and the second copy took the
                        // second port — one image, written through two
                        // drives.
                        if !std::mem::replace(&mut disks_named, true) {
                            self.disks.clear();
                        }
                        self.disks.push(parse_disk(&spec, bus));
                    }
                }
                other => rest.push(other.to_string()),
            }
        }
        rest
    }

    /// A one-line summary, so a run says what it is running.
    pub fn summary(&self) -> String {
        let engine = match self.engine {
            Engine::Interpreter => "interpreter",
            Engine::Jit => "jit",
            Engine::Hardware => "hardware",
        };
        let disks = if self.disks.is_empty() {
            "no disks".to_string()
        } else {
            self.disks
                .iter()
                .map(|d| {
                    format!(
                        "{} on {}",
                        d.path.display(),
                        match d.bus {
                            DiskBus::Sata => "sata",
                            DiskBus::Ide => "ide",
                            DiskBus::Nvme => "nvme",
                        }
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            "{}: {} MiB, {engine}, {disks}, network {}, {}",
            self.name,
            self.memory_mib,
            self.network.as_deref().unwrap_or("none"),
            if self.display { "windowed" } else { "headless" }
        )
    }

    /// Hand this machine to the code that builds it, which still reads the
    /// environment.
    ///
    /// The other half of `from_env`. Without it the command line the manager
    /// launches with — `--name`, `--memory`, `--sata` — was parsed by nothing:
    /// the binary took its first argument for a disk image, so a machine
    /// started from the manager tried to boot a file called `--name`.
    ///
    /// Only what the machine can actually be built with is exported: one disk
    /// per variable, as the variables have always been. Anything beyond that
    /// is reported rather than dropped without a word.
    pub fn export_env(&self) {
        fn put(k: &str, v: impl AsRef<std::ffi::OsStr>) {
            std::env::set_var(k, v);
        }
        fn flag(k: &str, on: bool) {
            if on {
                std::env::set_var(k, "1");
            } else {
                std::env::remove_var(k);
            }
        }
        put("BEEMU_NAME", &self.name);
        flag("BEEMU_KVM", self.engine == Engine::Hardware);
        put("BEEMU_RAM_MB", self.memory_mib.to_string());
        put("BEEMU_CPUS", self.cpus.to_string());
        put(
            "BEEMU_FIRMWARE",
            match self.firmware {
                Firmware::Bios => "bios",
                Firmware::Uefi => "uefi",
            },
        );
        put("BEEMU_TPM", if self.tpm { "on" } else { "off" });
        put("BEEMU_SECUREBOOT", if self.secure_boot { "on" } else { "off" });
        put("BEEMU_VBS", if self.vbs { "on" } else { "off" });
        match self.resolution {
            Some((w, h)) => put("BEEMU_RESOLUTION", format!("{w}x{h}")),
            None => std::env::remove_var("BEEMU_RESOLUTION"),
        }
        match &self.passthrough {
            Some(d) => put("BEEMU_PASSTHROUGH", d),
            None => std::env::remove_var("BEEMU_PASSTHROUGH"),
        }
        match &self.monitor {
            Some(m) => put("BEEMU_NVEDID", m.display().to_string()),
            None => std::env::remove_var("BEEMU_NVEDID"),
        }
        flag("BEEMU_NVSCAN", self.card_screen);
        flag("BEEMU_PIN", self.pin_cpus);
        for (k, v) in [("BEEMU_KBDLIKE", &self.keyboard_like), ("BEEMU_MOUSELIKE", &self.mouse_like)] {
            match v {
                Some(id) => put(k, id),
                None => std::env::remove_var(k),
            }
        }
        flag("BEEMU_HEADLESS", !self.display);
        match &self.network {
            None => put("BEEMU_NETWORK", "none"),
            Some(n) => {
                std::env::remove_var("BEEMU_NETWORK");
                if n != "beemu0" {
                    eprintln!("beemu: the network is always beemu0; {n} is not used");
                }
            }
        }
        // Every disk is on the SATA controller now; the "ide" bus only names
        // the second slot, which the machine puts on a port after the
        // optical drive's. So two disks fit whatever bus each says. A second
        // `sata` disk used to be refused, which left a Windows 11 machine's
        // answer-file disk unattached and its unattended setup reading
        // nothing.
        // The NVMe drive first: it takes the first disk's place, name and
        // all, and a flag says which kind of drive that disk is.
        flag("BEEMU_NVME", self.disks_on(DiskBus::Nvme).next().is_some());
        let mut slots = self
            .disks_on(DiskBus::Nvme)
            .chain(self.disks_on(DiskBus::Sata))
            .chain(self.disks_on(DiskBus::Ide));
        for (var, size) in [("BEEMU_SATA", "BEEMU_SATA_GIB"), ("BEEMU_DISK", "BEEMU_DISK_GIB")] {
            match slots.next() {
                Some(d) => {
                    put(var, &d.path);
                    put(size, d.size_gib.to_string());
                    if d.read_only {
                        eprintln!("beemu: {} cannot be attached read-only yet", d.path.display());
                    }
                }
                None => {
                    std::env::remove_var(var);
                    std::env::remove_var(size);
                }
            }
        }
        for d in slots {
            eprintln!("beemu: only two disks are fitted; {} is not attached", d.path.display());
        }
    }

    /// The disks on one controller, in the order they were given.
    pub fn disks_on(&self, bus: DiskBus) -> impl Iterator<Item = &DiskSpec> {
        self.disks.iter().filter(move |d| d.bus == bus)
    }
}

/// How large a disk claims to be when nothing says otherwise. It costs nothing
/// until written, so the number only has to be big enough not to get in the
/// way.
pub const DEFAULT_DISK_GIB: u64 = 16;


/// `1920x1080`; anything else (`host`, say) is the host monitor's.
pub fn parse_resolution(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.trim().split_once('x')?;
    Some((w.parse().ok()?, h.parse().ok()?)).filter(|&(w, h)| w > 0 && h > 0)
}

/// `path`, `path:size`, or `path:size:ro`.
fn parse_disk(spec: &str, bus: DiskBus) -> DiskSpec {
    let mut parts = spec.split(':');
    let path = parts.next().unwrap_or_default();
    let mut d = DiskSpec {
        path: path.into(),
        size_gib: DEFAULT_DISK_GIB,
        bus,
        read_only: false,
    };
    for p in parts {
        if p == "ro" {
            d.read_only = true;
        } else if let Ok(n) = p.parse() {
            d.size_gib = n;
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A machine with nothing said about it is still a machine, and the
    /// defaults are the ones someone would have chosen anyway.
    #[test]
    fn the_default_machine_is_usable() {
        let c = MachineConfig::default();
        assert_eq!(c.memory_mib, 256);
        assert!(c.display, "a window unless told otherwise");
        assert_eq!(c.network.as_deref(), Some("beemu0"));
        assert!(c.disks.is_empty());
    }

    /// Arguments override, and what is left over is still available — the
    /// boot image is positional and always has been.
    #[test]
    fn arguments_override_and_leave_the_rest() {
        let mut c = MachineConfig::default();
        let rest = c.apply_args(
            ["--memory", "4096", "--name", "test", "--headless", "alpine.iso"]
                .map(String::from),
        );
        assert_eq!(c.memory_mib, 4096);
        assert_eq!(c.name, "test");
        assert!(!c.display);
        assert_eq!(rest, vec!["alpine.iso"], "the boot image survives");
    }

    /// What the command line says is what the machine is built from: the
    /// arguments, exported, read back as the same machine. The manager's
    /// launches depended on this half and nothing implemented it.
    #[test]
    fn the_command_line_reaches_the_environment() {
        let mut c = MachineConfig::default();
        let rest = c.apply_args(
            [
                "--name", "win", "--engine", "hardware", "--memory", "4096", "--cpus", "2",
                "--firmware", "uefi", "--tpm", "off", "--secure-boot", "on", "--sata",
                "/vm/w.img:64", "--no-network", "--headless", "x.iso",
            ]
            .map(String::from),
        );
        assert_eq!(rest, ["x.iso"]);
        c.export_env();
        let back = MachineConfig::from_env();
        assert_eq!(back.name, "win");
        assert_eq!(back.engine, Engine::Hardware);
        assert_eq!(back.memory_mib, 4096);
        assert_eq!(back.cpus, 2);
        assert_eq!(back.firmware, Firmware::Uefi);
        assert!(!back.tpm);
        assert!(back.secure_boot);
        assert_eq!(back.network, None);
        assert!(!back.display);
        assert_eq!(back.disks, c.disks);
    }

    /// A disk is one argument, and the common case is just a path.
    #[test]
    fn a_disk_is_one_argument() {
        let mut c = MachineConfig::default();
        c.apply_args(["--sata", "/tmp/a.img:32", "--disk", "/tmp/b.img"].map(String::from));

        assert_eq!(c.disks.len(), 2);
        assert_eq!(c.disks[0].path, PathBuf::from("/tmp/a.img"));
        assert_eq!(c.disks[0].size_gib, 32);
        assert_eq!(c.disks[0].bus, DiskBus::Sata);
        // The one that said nothing gets the default rather than zero, which
        // would be a disk with no room on it.
        assert_eq!(c.disks[1].size_gib, DEFAULT_DISK_GIB);
        assert_eq!(c.disks[1].bus, DiskBus::Ide);
    }

    /// A machine its guest restarts is run again with the arguments it was
    /// given and the environment its first run made of them. Its disks are
    /// the arguments', once: counted from both, the system disk was
    /// attached a second time on the next port.
    #[test]
    fn a_restarted_machine_has_each_disk_once() {
        let mut c = MachineConfig {
            disks: vec![DiskSpec { path: "/tmp/a.img".into(), size_gib: 32, bus: DiskBus::Nvme, read_only: false }],
            ..MachineConfig::default()
        };
        c.apply_args(["--nvme", "/tmp/a.img:32"].map(String::from));
        assert_eq!(c.disks.len(), 1);
        assert_eq!(c.disks[0].bus, DiskBus::Nvme);
    }

    /// Read-only is part of the disk, not a separate flag that could drift
    /// away from the disk it describes.
    #[test]
    fn a_disk_can_be_read_only() {
        let mut c = MachineConfig::default();
        c.apply_args(["--sata", "/tmp/gold.img:8:ro"].map(String::from));
        assert!(c.disks[0].read_only);
        assert_eq!(c.disks[0].size_gib, 8);
    }

    /// Disks are grouped by the controller they hang off, which is what the
    /// machine needs when it builds them.
    #[test]
    fn disks_are_grouped_by_controller() {
        let mut c = MachineConfig::default();
        c.apply_args(
            ["--sata", "/a", "--disk", "/b", "--sata", "/c"].map(String::from),
        );
        let sata: Vec<_> = c.disks_on(DiskBus::Sata).map(|d| &d.path).collect();
        let ide: Vec<_> = c.disks_on(DiskBus::Ide).map(|d| &d.path).collect();
        assert_eq!(sata.len(), 2, "in the order given");
        assert_eq!(ide.len(), 1);
        assert_eq!(sata[0], &PathBuf::from("/a"));
        assert_eq!(sata[1], &PathBuf::from("/c"));
    }

    /// The engine is named rather than implied by the presence of a variable,
    /// so a machine can say it wants the interpreter.
    #[test]
    fn the_engine_can_be_chosen() {
        for (name, want) in [
            ("interpreter", Engine::Interpreter),
            ("jit", Engine::Jit),
            ("hardware", Engine::Hardware),
            ("kvm", Engine::Hardware),
        ] {
            let mut c = MachineConfig::default();
            c.apply_args(["--engine", name].map(String::from));
            assert_eq!(c.engine, want, "{name}");
        }
    }

    /// A run should be able to say what it is running, which is the whole
    /// difference between a value and a scattering of environment reads.
    #[test]
    fn a_machine_can_describe_itself() {
        let mut c = MachineConfig::default();
        c.apply_args(["--name", "win11", "--memory", "8192", "--sata", "/d.img"].map(String::from));
        let s = c.summary();
        assert!(s.contains("win11"), "{s}");
        assert!(s.contains("8192 MiB"), "{s}");
        assert!(s.contains("/d.img on sata"), "{s}");
        assert!(s.contains("beemu0"), "{s}");
    }

    /// An unknown argument is handed back rather than swallowed, so a typo
    /// does not silently do nothing.
    #[test]
    fn unknown_arguments_come_back() {
        let mut c = MachineConfig::default();
        let rest = c.apply_args(["--wat", "--memory", "512"].map(String::from));
        assert_eq!(rest, vec!["--wat"]);
        assert_eq!(c.memory_mib, 512, "and the rest still applies");
    }
}
