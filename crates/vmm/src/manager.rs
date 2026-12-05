//! The machine manager: a window for defining machines and starting them.
//!
//! # What this is for
//!
//! Everything the emulator can do has been reachable only by remembering the
//! right environment variable. That is workable for one person running one
//! guest and stops being workable the moment there are two — nothing can be
//! written down, nothing can be compared, and a machine that worked last week
//! exists only in a shell history.
//!
//! So machines are files. Each is a [`MachineConfig`] on disk under a
//! directory of its own; the manager lists them, edits them, and launches
//! one. The definition is the same value the emulator already builds itself
//! from, so nothing here is a translation layer that can drift out of step
//! with what actually runs.
//!
//! # Why it draws itself
//!
//! The same reason the guest's display does: SDL is already a dependency and
//! already knows how to put a window on the screen with a font in it. Pulling
//! in a widget toolkit for eight rows of text would be a much larger
//! dependency than the thing it draws.
//!
//! The list is the interface. Arrow keys move, typing edits the selected
//! field, Enter launches. There is nothing to discover because there is
//! nothing hidden: every field of a machine is on screen at once.

use crate::config::{DiskBus, DiskSpec, Engine, Firmware, MachineConfig};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Where machines live when nothing says otherwise.
///
/// Under the user's data directory rather than beside the binary: a machine
/// is the user's, it outlives any particular build, and putting it next to
/// the executable means a rebuild in a different directory loses it.
pub fn default_library() -> PathBuf {
    std::env::var("BEEMU_LIBRARY")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
            PathBuf::from(home).join(".local/share/beemu/machines")
        })
}

/// A machine as it sits on disk.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedMachine {
    pub path: PathBuf,
    pub config: MachineConfig,
}

/// Read every machine in a directory, newest name order.
///
/// A file that will not parse is skipped with a complaint rather than
/// stopping the list: one corrupt machine must not hide the others.
pub fn load_library(dir: &Path) -> Vec<SavedMachine> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("machine") {
            continue;
        }
        match fs::read_to_string(&path).map(|t| parse(&t)) {
            Ok(config) => out.push(SavedMachine { path, config }),
            Err(e) => eprintln!("beemu: cannot read {}: {e}", path.display()),
        }
    }
    out.sort_by(|a, b| a.config.name.cmp(&b.config.name));
    out
}

/// Write a machine out.
pub fn save(dir: &Path, config: &MachineConfig) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    // The file is named after the machine, with anything awkward flattened —
    // a machine called "win 11 / test" must not become a path.
    let stem: String = config
        .name
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' })
        .collect();
    let path = dir.join(format!("{stem}.machine"));
    fs::write(&path, render(config))?;
    Ok(path)
}

/// A machine as text.
///
/// Deliberately a flat `key = value` list rather than a nested format: it is
/// meant to be read and edited by hand as readily as by the manager, and
/// every field a machine has is one line.
pub fn render(c: &MachineConfig) -> String {
    let mut s = String::new();
    s.push_str("# a beemu machine\n");
    s.push_str(&format!("name = {}\n", c.name));
    s.push_str(&format!(
        "engine = {}\n",
        match c.engine {
            Engine::Interpreter => "interpreter",
            Engine::Jit => "jit",
            Engine::Hardware => "hardware",
        }
    ));
    s.push_str(&format!("memory = {}\n", c.memory_mib));
    s.push_str(&format!("cpus = {}\n", c.cpus));
    s.push_str(&format!(
        "firmware = {}\n",
        match c.firmware {
            Firmware::Bios => "bios",
            Firmware::Uefi => "uefi",
        }
    ));
    s.push_str(&format!("tpm = {}\n", if c.tpm { "yes" } else { "no" }));
    s.push_str(&format!("secure_boot = {}\n", if c.secure_boot { "yes" } else { "no" }));
    s.push_str(&format!("vbs = {}\n", if c.vbs { "yes" } else { "no" }));
    s.push_str(&format!("resolution = {}\n", resolution_text(c.resolution)));
    if let Some(d) = &c.passthrough {
        s.push_str(&format!("passthrough = {d}\n"));
    }
    if let Some(m) = &c.monitor {
        s.push_str(&format!("monitor = {}\n", m.display()));
    }
    if c.card_screen {
        s.push_str("card_screen = yes\n");
    }
    if c.pin_cpus {
        s.push_str("pin_cpus = yes\n");
    }
    for (key, v) in [("keyboard_like", &c.keyboard_like), ("mouse_like", &c.mouse_like)] {
        if let Some(id) = v {
            s.push_str(&format!("{key} = {id}\n"));
        }
    }
    if let Some(b) = &c.boot_image {
        s.push_str(&format!("boot = {}\n", b.display()));
    }
    for d in &c.disks {
        s.push_str(&format!(
            "disk = {}:{}:{}{}\n",
            d.path.display(),
            d.size_gib,
            match d.bus {
                DiskBus::Sata => "sata",
                DiskBus::Ide => "ide",
                DiskBus::Nvme => "nvme",
            },
            if d.read_only { ":ro" } else { "" }
        ));
    }
    match &c.network {
        Some(n) => s.push_str(&format!("network = {n}\n")),
        None => s.push_str("network = none\n"),
    }
    s.push_str(&format!("display = {}\n", if c.display { "yes" } else { "no" }));
    s
}

/// A monitor mode as text: `1920x1080`, or `host` for the host's monitor's.
pub fn resolution_text(r: Option<(u32, u32)>) -> String {
    r.map_or("host".into(), |(w, h)| format!("{w}x{h}"))
}

/// Read a machine back.
///
/// Unknown keys are ignored rather than rejected: a file written by a later
/// version should still start on an earlier one, minus whatever it did not
/// understand, instead of refusing to run at all.
pub fn parse(text: &str) -> MachineConfig {
    let mut c = MachineConfig {
        // A file lists its disks explicitly, so start from none rather than
        // inheriting whatever the environment happens to say.
        disks: Vec::new(),
        ..MachineConfig::default()
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        match key {
            "name" => c.name = value.to_string(),
            "engine" => {
                c.engine = match value {
                    "interpreter" => Engine::Interpreter,
                    "hardware" | "kvm" => Engine::Hardware,
                    _ => Engine::Jit,
                }
            }
            "memory" => {
                if let Ok(v) = value.parse() {
                    c.memory_mib = v;
                }
            }
            "cpus" => {
                if let Ok(v) = value.parse() {
                    c.cpus = v;
                }
            }
            "firmware" => {
                c.firmware = if value == "uefi" {
                    Firmware::Uefi
                } else {
                    Firmware::Bios
                }
            }
            "tpm" => c.tpm = matches!(value, "yes" | "true" | "1" | "on"),
            "vbs" => c.vbs = matches!(value, "yes" | "true" | "1" | "on"),
            "secure_boot" => c.secure_boot = matches!(value, "yes" | "true" | "1" | "on"),
            "resolution" => c.resolution = crate::config::parse_resolution(value),
            "passthrough" => c.passthrough = Some(value.to_string()).filter(|v| v != "none"),
            "monitor" => c.monitor = Some(value).filter(|v| *v != "none").map(PathBuf::from),
            "card_screen" => c.card_screen = matches!(value, "yes" | "true" | "1" | "on"),
            "pin_cpus" => c.pin_cpus = matches!(value, "yes" | "true" | "1" | "on"),
            "keyboard_like" => c.keyboard_like = Some(value.to_string()).filter(|v| v != "none"),
            "mouse_like" => c.mouse_like = Some(value.to_string()).filter(|v| v != "none"),
            "boot" => c.boot_image = Some(PathBuf::from(value)),
            "disk" => c.disks.push(parse_disk_line(value)),
            "network" => {
                c.network = if value == "none" {
                    None
                } else {
                    Some(value.to_string())
                }
            }
            "display" => c.display = matches!(value, "yes" | "true" | "1"),
            _ => {}
        }
    }
    c
}

/// `path:size:bus[:ro]`, with everything after the path optional.
fn parse_disk_line(spec: &str) -> DiskSpec {
    let mut parts = spec.split(':');
    let mut d = DiskSpec {
        path: parts.next().unwrap_or_default().into(),
        size_gib: crate::config::DEFAULT_DISK_GIB,
        bus: DiskBus::Sata,
        read_only: false,
    };
    for p in parts {
        match p {
            "sata" => d.bus = DiskBus::Sata,
            "ide" => d.bus = DiskBus::Ide,
            "nvme" => d.bus = DiskBus::Nvme,
            "ro" => d.read_only = true,
            n => {
                if let Ok(v) = n.parse() {
                    d.size_gib = v;
                }
            }
        }
    }
    d
}

/// The command line that starts a machine.
///
/// Built from the same value the emulator configures itself from, so what the
/// manager launches and what a person types are the same thing — and a
/// machine can be copied out of the manager into a terminal when something
/// needs debugging.
pub fn launch_command(exe: &Path, c: &MachineConfig) -> Vec<String> {
    let mut v = vec![exe.display().to_string()];
    v.push("--name".into());
    v.push(c.name.clone());
    v.push("--memory".into());
    v.push(c.memory_mib.to_string());
    v.push("--engine".into());
    v.push(
        match c.engine {
            Engine::Interpreter => "interpreter",
            Engine::Jit => "jit",
            Engine::Hardware => "hardware",
        }
        .into(),
    );
    v.push("--cpus".into());
    v.push(c.cpus.to_string());
    v.push("--firmware".into());
    v.push(
        match c.firmware {
            Firmware::Bios => "bios",
            Firmware::Uefi => "uefi",
        }
        .into(),
    );
    v.push("--tpm".into());
    v.push(if c.tpm { "on" } else { "off" }.into());
    v.push("--secure-boot".into());
    v.push(if c.secure_boot { "on" } else { "off" }.into());
    v.push("--vbs".into());
    v.push(if c.vbs { "on" } else { "off" }.into());
    v.push("--resolution".into());
    v.push(resolution_text(c.resolution));
    v.push("--passthrough".into());
    v.push(c.passthrough.clone().unwrap_or_else(|| "none".into()));
    // Said even when there is none: the dashboard's own environment may
    // name one, and a machine without must not inherit it.
    v.push("--monitor".into());
    v.push(c.monitor.as_ref().map_or_else(|| "none".into(), |m| m.display().to_string()));
    v.push("--card-screen".into());
    v.push(if c.card_screen { "on" } else { "off" }.into());
    v.push("--pin-cpus".into());
    v.push(if c.pin_cpus { "on" } else { "off" }.into());
    v.push("--keyboard-like".into());
    v.push(c.keyboard_like.clone().unwrap_or_else(|| "none".into()));
    v.push("--mouse-like".into());
    v.push(c.mouse_like.clone().unwrap_or_else(|| "none".into()));
    for d in &c.disks {
        v.push(
            match d.bus {
                DiskBus::Sata => "--sata",
                DiskBus::Ide => "--disk",
                DiskBus::Nvme => "--nvme",
            }
            .into(),
        );
        v.push(format!(
            "{}:{}{}",
            d.path.display(),
            d.size_gib,
            if d.read_only { ":ro" } else { "" }
        ));
    }
    match &c.network {
        Some(n) => {
            v.push("--network".into());
            v.push(n.clone());
        }
        None => v.push("--no-network".into()),
    }
    if !c.display {
        v.push("--headless".into());
    }
    // The boot image is positional and goes last, as it always has.
    if let Some(b) = &c.boot_image {
        v.push(b.display().to_string());
    }
    v
}

/// Start a machine, and hand back the child so the caller can watch it.
///
/// Deliberately a separate process rather than a thread: a guest that wedges
/// its emulator should not take the manager down with it, and being able to
/// kill one machine without disturbing the others is most of what a manager
/// is for.
pub fn launch(exe: &Path, c: &MachineConfig) -> io::Result<std::process::Child> {
    let argv = launch_command(exe, c);
    std::process::Command::new(&argv[0]).args(&argv[1..]).spawn()
}

/// Run the manager until it is closed.
///
/// Owns the library and the running children; the window owns the selection
/// and the keys. Neither knows what the other is doing beyond the summaries
/// passed one way and the actions passed back, which is what keeps a text
/// interface from growing into a second copy of the machine's state.
pub fn run(dir: &Path, exe: &Path) -> io::Result<()> {
    use beemu_host_ui::manager_ui::{Action, MachineSummary, Manager};
    use beemu_host_ui::Display;

    let mut display = Display::new().map_err(io::Error::other)?;
    let mut ui = Manager::new();
    let mut library = load_library(dir);
    // Children are kept so a machine can be seen to be running and reaped
    // when it exits — a manager whose list says "running" about something
    // that died an hour ago is worse than one that says nothing.
    let mut running: Vec<(String, std::process::Child)> = Vec::new();

    loop {
        running.retain_mut(|(_, child)| !matches!(child.try_wait(), Ok(Some(_))));

        let summaries: Vec<MachineSummary> = library
            .iter()
            .map(|m| MachineSummary {
                name: m.config.name.clone(),
                // Not `summary()`: that leads with the name, which the list
                // has already shown in its own column.
                detail: detail_of(&m.config),
                running: running.iter().any(|(n, _)| *n == m.config.name),
                fields: describe(&m.config),
            })
            .collect();

        for key in display.poll_manager_keys() {
            match ui.key(key, library.len()) {
                Action::Quit => return Ok(()),
                Action::Launch => {
                    if let Some(m) = library.get(ui.selected) {
                        match launch(exe, &m.config) {
                            Ok(child) => {
                                running.push((m.config.name.clone(), child));
                                ui.status = format!("started {}", m.config.name);
                            }
                            Err(e) => ui.status = format!("could not start: {e}"),
                        }
                    }
                }
                Action::Create => {
                    let mut c = MachineConfig {
                        name: unique_name(&library),
                        ..MachineConfig::default()
                    };
                    // A new machine defaults to the fastest engine available,
                    // because that is what someone making one wants and the
                    // slower ones are a deliberate choice.
                    c.engine = Engine::Hardware;
                    match save(dir, &c) {
                        Ok(_) => {
                            library = load_library(dir);
                            ui.selected = library
                                .iter()
                                .position(|m| m.config.name == c.name)
                                .unwrap_or(0);
                            ui.status = format!("made {}", c.name);
                        }
                        Err(e) => ui.status = format!("could not save: {e}"),
                    }
                }
                Action::Delete => {
                    if let Some(m) = library.get(ui.selected) {
                        let _ = fs::remove_file(&m.path);
                        library = load_library(dir);
                        ui.selected = ui.selected.min(library.len().saturating_sub(1));
                    }
                }
                Action::Save => {
                    if let Some(m) = library.get(ui.selected) {
                        if let Err(e) = save(dir, &m.config) {
                            ui.status = format!("could not save: {e}");
                        }
                    }
                }
                Action::None => {
                    // Editing changes the machine in the library, then the
                    // save above writes it. Doing it the other way round
                    // leaves the screen and the file disagreeing.
                    if let Some(m) = library.get_mut(ui.selected) {
                        adjust(&mut m.config, ui.current_field(), key);
                    }
                }
            }
        }

        display.present_rows(&ui.screen(&summaries));
        std::thread::sleep(std::time::Duration::from_millis(16));
    }
}

/// A machine in one line, without its name — the list has a column for that.
///
/// Short enough to sit beside the name on an eighty-column screen, which
/// means naming what is unusual about a machine rather than everything about
/// it: the disks and how much memory, not every default it happens to keep.
fn detail_of(c: &MachineConfig) -> String {
    let engine = match c.engine {
        Engine::Interpreter => "interpreter",
        Engine::Jit => "jit",
        Engine::Hardware => "hardware",
    };
    let mut s = format!("{} MiB  {engine}", c.memory_mib);
    for d in &c.disks {
        // The file's name is what identifies a disk to a person; the
        // directory it sits in is the same for all of them.
        let name = d
            .path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| d.path.display().to_string());
        s.push_str(&format!("  {name} {}G", d.size_gib));
    }
    if c.network.is_none() {
        s.push_str("  no network");
    }
    if !c.display {
        s.push_str("  headless");
    }
    s
}

/// A machine's fields as text, in the order the editor lists them.
fn describe(c: &MachineConfig) -> Vec<String> {
    vec![
        c.name.clone(),
        match c.engine {
            Engine::Interpreter => "interpreter",
            Engine::Jit => "jit",
            Engine::Hardware => "hardware",
        }
        .into(),
        format!("{} MiB", c.memory_mib),
        c.boot_image
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(none)".into()),
        c.network.clone().unwrap_or_else(|| "(none)".into()),
        if c.display { "windowed" } else { "headless" }.into(),
    ]
}

/// Apply a keypress to one field.
///
/// Left and right mean "less" and "more" in whatever way suits the field:
/// memory doubles, the engine cycles, a flag toggles. A single rule would
/// make some of them useless.
fn adjust(c: &mut MachineConfig, field: beemu_host_ui::manager_ui::Field, key: beemu_host_ui::manager_ui::Key) {
    use beemu_host_ui::manager_ui::{Field, Key};
    let forward = matches!(key, Key::Right);
    let backward = matches!(key, Key::Left);
    if !forward && !backward {
        return;
    }
    match field {
        Field::Memory => {
            // Powers of two, and never below what a machine can boot in.
            c.memory_mib = if forward {
                (c.memory_mib * 2).min(64 * 1024)
            } else {
                (c.memory_mib / 2).max(64)
            };
        }
        Field::Engine => {
            let order = [Engine::Interpreter, Engine::Jit, Engine::Hardware];
            let i = order.iter().position(|e| *e == c.engine).unwrap_or(1);
            let n = order.len();
            c.engine = order[if forward { (i + 1) % n } else { (i + n - 1) % n }];
        }
        Field::Display => c.display = !c.display,
        Field::Network => {
            c.network = match c.network.take() {
                Some(_) => None,
                None => Some("beemu0".into()),
            }
        }
        // Text fields are typed rather than stepped; the editor does not
        // invent names or paths.
        Field::Name | Field::BootImage => {}
    }
}

/// A name no machine in the library already has.
fn unique_name(library: &[SavedMachine]) -> String {
    for n in 1.. {
        let name = format!("machine{n}");
        if !library.iter().any(|m| m.config.name == name) {
            return name;
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> MachineConfig {
        let mut c = MachineConfig {
            name: "win11".into(),
            engine: Engine::Hardware,
            memory_mib: 8192,
            // Away from every default, so a field the file forgets shows.
            cpus: 6,
            firmware: Firmware::Uefi,
            tpm: false,
            secure_boot: true,
            resolution: Some((1600, 900)),
            passthrough: Some("0000:01:00.0".into()),
            monitor: Some("/edid/hdmi 240.bin".into()),
            card_screen: true,
            pin_cpus: true,
            keyboard_like: Some("0c45:8009".into()),
            mouse_like: Some("046d:c53f".into()),
            boot_image: Some("/iso/win.iso".into()),
            ..MachineConfig::default()
        };
        c.disks.push(DiskSpec {
            path: "/vm/win.img".into(),
            size_gib: 64,
            bus: DiskBus::Sata,
            read_only: false,
        });
        c
    }

    /// A machine written out and read back is the same machine. Anything less
    /// and the manager quietly changes what it was asked to keep.
    #[test]
    fn a_machine_survives_a_round_trip() {
        let c = sample();
        let back = parse(&render(&c));
        assert_eq!(back, c);
    }

    /// Every field survives, not just the ones that happen to be checked by
    /// equality on a default-heavy value.
    #[test]
    fn every_field_survives_the_round_trip() {
        let mut c = sample();
        c.network = None;
        c.display = false;
        c.disks.push(DiskSpec {
            path: "/vm/data.img".into(),
            size_gib: 500,
            bus: DiskBus::Ide,
            read_only: true,
        });
        let back = parse(&render(&c));
        assert_eq!(back.network, None, "no network stays no network");
        assert!(!back.display);
        assert_eq!(back.disks.len(), 2);
        assert_eq!(back.disks[1].bus, DiskBus::Ide);
        assert!(back.disks[1].read_only);
        assert_eq!(back.disks[1].size_gib, 500);
    }

    /// A file from a later version starts on an earlier one, minus what it
    /// did not understand — rather than refusing to run at all.
    #[test]
    fn unknown_keys_are_ignored() {
        let c = parse("name = x\nmemory = 512\nholographic_display = yes\n");
        assert_eq!(c.name, "x");
        assert_eq!(c.memory_mib, 512);
    }

    /// Comments and blank lines are for the person editing it by hand.
    #[test]
    fn comments_and_blanks_are_skipped() {
        let c = parse("# a machine\n\n  name = spaced  \n\n# end\n");
        assert_eq!(c.name, "spaced");
    }

    /// A machine's disks come from the file, not from whatever the
    /// environment says — a saved machine must be the same machine in any
    /// shell.
    #[test]
    fn a_parsed_machine_has_only_its_own_disks() {
        let c = parse("name = clean\n");
        assert!(c.disks.is_empty());
    }

    /// The launch command is the same one a person would type, so a machine
    /// can be copied out of the manager into a terminal to debug it.
    #[test]
    fn the_launch_command_round_trips_through_the_argument_parser() {
        let c = sample();
        let argv = launch_command(Path::new("/usr/bin/beemu"), &c);

        let mut rebuilt = MachineConfig {
            disks: Vec::new(),
            ..MachineConfig::default()
        };
        let rest = rebuilt.apply_args(argv[1..].to_vec());
        assert_eq!(rebuilt.name, c.name);
        assert_eq!(rebuilt.memory_mib, c.memory_mib);
        assert_eq!(rebuilt.engine, c.engine);
        assert_eq!(rebuilt.disks.len(), 1);
        assert_eq!(rebuilt.disks[0].path, c.disks[0].path);
        assert_eq!(rebuilt.disks[0].size_gib, 64);
        assert_eq!(rebuilt.disks[0].bus, DiskBus::Sata);
        assert_eq!(rebuilt.cpus, 6);
        assert_eq!(rebuilt.firmware, Firmware::Uefi);
        assert!(!rebuilt.tpm);
        assert!(rebuilt.secure_boot);
        assert_eq!(rebuilt.resolution, Some((1600, 900)));
        assert_eq!(rebuilt.passthrough.as_deref(), Some("0000:01:00.0"));
        assert_eq!(rebuilt.monitor.as_deref(), Some(std::path::Path::new("/edid/hdmi 240.bin")));
        assert!(rebuilt.card_screen);
        assert!(rebuilt.pin_cpus);
        assert_eq!(rebuilt.keyboard_like.as_deref(), Some("0c45:8009"));
        assert_eq!(rebuilt.mouse_like.as_deref(), Some("046d:c53f"));
        assert_eq!(rest, vec!["/iso/win.iso"], "the boot image is positional");
    }

    /// A machine with no network says so in a way the argument parser
    /// understands, rather than silently getting the default back.
    #[test]
    fn a_machine_with_no_network_launches_with_none() {
        let mut c = sample();
        c.network = None;
        let argv = launch_command(Path::new("beemu"), &c);
        assert!(argv.iter().any(|a| a == "--no-network"));

        let mut rebuilt = MachineConfig::default();
        rebuilt.apply_args(argv[1..].to_vec());
        assert_eq!(rebuilt.network, None);
    }

    /// A name with a slash in it must not become a path.
    #[test]
    fn awkward_names_do_not_escape_the_library() {
        let dir = std::env::temp_dir().join(format!("beemu-lib-{}", std::process::id()));
        let mut c = sample();
        c.name = "win 11 / test".into();
        let path = save(&dir, &c).expect("saved");
        assert_eq!(path.parent(), Some(dir.as_path()), "stayed in the library");
        assert_eq!(path.file_name().unwrap(), "win_11___test.machine");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Saving and listing a library gives the machines back.
    #[test]
    fn a_library_round_trips() {
        let dir = std::env::temp_dir().join(format!("beemu-lib2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let a = sample();
        let b = MachineConfig {
            name: "alpine".into(),
            memory_mib: 2048,
            ..MachineConfig::default()
        };
        save(&dir, &a).unwrap();
        save(&dir, &b).unwrap();

        let found = load_library(&dir);
        assert_eq!(found.len(), 2);
        // Sorted by name, so the list does not reorder itself between runs.
        assert_eq!(found[0].config.name, "alpine");
        assert_eq!(found[1].config.name, "win11");
        assert_eq!(found[1].config.memory_mib, 8192);
        let _ = fs::remove_dir_all(&dir);
    }

    /// One unreadable machine must not hide the rest of the library.
    #[test]
    fn a_broken_machine_does_not_hide_the_others() {
        let dir = std::env::temp_dir().join(format!("beemu-lib3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        save(&dir, &sample()).unwrap();
        // Not a machine at all, and a machine file full of nonsense.
        fs::write(dir.join("notes.txt"), "ignore me").unwrap();
        fs::write(dir.join("junk.machine"), "\u{0}\u{1}garbage").unwrap();

        let found = load_library(&dir);
        // The junk parses to a default machine rather than stopping the walk;
        // what matters is that the real one is still there.
        assert!(found.iter().any(|m| m.config.name == "win11"));
        let _ = fs::remove_dir_all(&dir);
    }
}
