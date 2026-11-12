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
}

/// Everything about a machine.
#[derive(Clone, Debug, PartialEq)]
pub struct MachineConfig {
    pub name: String,
    pub engine: Engine,
    pub memory_mib: u64,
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
        let mut c = Self::default();
        if std::env::var("BEEMU_KVM").is_ok() {
            c.engine = Engine::Hardware;
        }
        if let Some(mib) = env_u64("BEEMU_RAM_MB") {
            c.memory_mib = mib;
        }
        c.display = std::env::var("BEEMU_HEADLESS").is_err();
        c.autotype = std::env::var("BEEMU_KEYS").ok().map(|s| s.replace("\\n", "\n"));

        if let Ok(path) = std::env::var("BEEMU_SATA") {
            c.disks.push(DiskSpec {
                path: path.into(),
                size_gib: env_u64("BEEMU_SATA_GIB").unwrap_or(DEFAULT_DISK_GIB),
                bus: DiskBus::Sata,
                read_only: false,
            });
        }
        if let Ok(path) = std::env::var("BEEMU_DISK") {
            c.disks.push(DiskSpec {
                path: path.into(),
                size_gib: env_u64("BEEMU_DISK_GIB").unwrap_or(DEFAULT_DISK_GIB),
                bus: DiskBus::Ide,
                read_only: false,
            });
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
                "--no-network" => self.network = None,
                "--network" => self.network = it.next(),
                // `--disk path[:size][:bus]`, so a whole disk is one argument
                // and the common case needs no more than a path.
                "--disk" | "--sata" => {
                    if let Some(spec) = it.next() {
                        let bus = if a == "--sata" {
                            DiskBus::Sata
                        } else {
                            DiskBus::Ide
                        };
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

    /// The disks on one controller, in the order they were given.
    pub fn disks_on(&self, bus: DiskBus) -> impl Iterator<Item = &DiskSpec> {
        self.disks.iter().filter(move |d| d.bus == bus)
    }
}

/// How large a disk claims to be when nothing says otherwise. It costs nothing
/// until written, so the number only has to be big enough not to get in the
/// way.
pub const DEFAULT_DISK_GIB: u64 = 16;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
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
