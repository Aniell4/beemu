//! The dashboard: the machine library, the running machines and the host, in
//! a browser.
//!
//! `beemu --dashboard` serves one page on 127.0.0.1. The page lists the
//! machines in the library and anything else beemu is running on this host,
//! starts them, shows their screens live, takes keyboard and mouse input for
//! them, presses their power buttons, edits their definitions, and shows what
//! they are costing the host.
//!
//! # Why a browser
//!
//! The SDL manager draws eight rows of text, and that is what SDL is good for.
//! A console with a live screen, gauges, a settings form and a device list is
//! layout, and the browser already does layout — with no new dependency,
//! because the server is a few hundred lines over `std::net`.
//!
//! # How it reaches the machines
//!
//! It does not own them. A machine started here runs as its own process, in
//! its own process group, and outlives the dashboard; every running machine,
//! however it was started, keeps its controls in the runtime directory (see
//! `control`). The dashboard finds them there, and a machine started from a
//! terminal shows up beside the library's own.
//!
//! # Who may use it
//!
//! Only this user, from this host. It listens on loopback; it answers only
//! requests addressed to that loopback name, which stops a web page from
//! reaching it through a domain that resolves to 127.0.0.1; and every call
//! carries a token that only the page it served knows. A page from anywhere
//! else cannot read that page, cannot send the header the token travels in
//! without a preflight this server never approves, and so cannot press a
//! power button.

use crate::config::{DiskBus, DiskSpec, Engine, Firmware, MachineConfig};
use crate::control::runtime_dir;
use crate::manager::{self, SavedMachine};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Where the dashboard listens unless told otherwise.
pub const DEFAULT_PORT: u16 = 8642;

const PAGE: &str = include_str!("dashboard.html");

/// Serve until killed.
pub fn serve(library: &Path, exe: &Path, port: u16) -> io::Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    let token = token()?;
    let url = format!("http://127.0.0.1:{port}/");
    println!("beemu: dashboard at {url}");
    println!("beemu: machines in {}", library.display());
    let state = Arc::new(Mutex::new(State {
        library: library.to_path_buf(),
        exe: exe.to_path_buf(),
        port,
        token,
        children: Vec::new(),
        samples: HashMap::new(),
        launched: HashMap::new(),
    }));
    // Machines this dashboard started are its children, and one that powers
    // off stays a zombie until waited for. Waiting only when a page asked for
    // the state left Windows, shut down with no page open, sitting there as
    // a process that looked alive.
    {
        let state = state.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(1));
            if let Ok(mut st) = state.lock() {
                st.children.retain_mut(|c| !matches!(c.try_wait(), Ok(Some(_))));
            }
        });
    }
    for conn in listener.incoming().flatten() {
        let state = state.clone();
        std::thread::spawn(move || {
            let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
            if let Err(e) = handle(conn, &state) {
                if e.kind() != io::ErrorKind::BrokenPipe {
                    eprintln!("beemu: dashboard: {e}");
                }
            }
        });
    }
    Ok(())
}

struct State {
    library: PathBuf,
    exe: PathBuf,
    port: u16,
    token: String,
    /// Machines this dashboard started, kept only to be reaped.
    children: Vec<std::process::Child>,
    /// The last reading of each machine's counters, to turn totals into
    /// rates: when, processor ticks, bytes read, bytes written.
    samples: HashMap<u32, (Instant, u64, u64, u64)>,
    /// When each running machine was started here, by name, so its log can
    /// be found.
    launched: HashMap<String, PathBuf>,
}

/// Sixteen random bytes, in hex.
fn token() -> io::Result<String> {
    let mut b = [0u8; 16];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut b)?;
    Ok(b.iter().fold(String::new(), |mut s, x| {
        let _ = write!(s, "{x:02x}");
        s
    }))
}

// ---------------------------------------------------------------- HTTP

struct Request {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_request(conn: &mut TcpStream) -> io::Result<Request> {
    let mut r = BufReader::new(conn.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut headers = HashMap::new();
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let len: usize = headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut body = vec![0; len.min(1 << 20)];
    r.read_exact(&mut body)?;
    let (path, q) = target.split_once('?').unwrap_or((&target, ""));
    Ok(Request {
        method,
        path: path.to_string(),
        query: form(q.as_bytes()),
        headers,
        body,
    })
}

/// `a=1&b=two`, decoded.
fn form(s: &[u8]) -> HashMap<String, String> {
    String::from_utf8_lossy(s)
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (unescape(k), unescape(v))
        })
        .collect()
}

fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                let hex = |c: u8| (c as char).to_digit(16);
                match (hex(b[i + 1]), hex(b[i + 2])) {
                    (Some(h), Some(l)) => {
                        out.push((h * 16 + l) as u8);
                        i += 2;
                    }
                    _ => out.push(b'%'),
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn respond(conn: &mut TcpStream, status: &str, kind: &str, body: &[u8]) -> io::Result<()> {
    write!(
        conn,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    conn.write_all(body)
}

fn handle(mut conn: TcpStream, state: &Mutex<State>) -> io::Result<()> {
    let req = read_request(&mut conn)?;
    let (port, token) = {
        let s = state.lock().unwrap();
        (s.port, s.token.clone())
    };
    // Only requests addressed to this server by its loopback name: a
    // hostname of someone else's that resolves here is not this server's
    // page, whatever the address says.
    let host = req.headers.get("host").map(String::as_str).unwrap_or_default();
    if host != format!("127.0.0.1:{port}") && host != format!("localhost:{port}") {
        return respond(&mut conn, "403 Forbidden", "text/plain", b"wrong host\n");
    }
    if req.method == "GET" && req.path == "/" {
        let page = PAGE.replace("{{TOKEN}}", &token);
        return respond(&mut conn, "200 OK", "text/html; charset=utf-8", page.as_bytes());
    }
    if req.headers.get("x-beemu-token") != Some(&token) {
        return respond(&mut conn, "403 Forbidden", "text/plain", b"no token\n");
    }
    let f = form(&req.body);
    let arg = |k: &str| f.get(k).or_else(|| req.query.get(k)).cloned().unwrap_or_default();
    let result: Result<(String, Vec<u8>), String> = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/state") => Ok(json(state_json(state))),
        ("GET", "/api/screen") => screen(
            arg("pid").parse().unwrap_or(0),
            arg("scale").parse().unwrap_or(1),
        )
        .map(|b| ("application/octet-stream".to_string(), b)),
        ("GET", "/api/log") => Ok(text(log_tail(state, &arg("name")))),
        ("GET", "/api/media") => Ok(json(media_json())),
        ("POST", "/api/start") => start(state, &arg("name")).map(text),
        ("POST", "/api/control") => control(arg("pid").parse().unwrap_or(0), &arg("cmd")).map(text),
        ("POST", "/api/save") => save(state, &f).map(text),
        ("POST", "/api/new") => create(state).map(text),
        ("POST", "/api/delete") => delete(state, &arg("name")).map(text),
        _ => Err("no such call".into()),
    };
    match result {
        Ok((kind, body)) => respond(&mut conn, "200 OK", &kind, &body),
        Err(e) => respond(&mut conn, "400 Bad Request", "text/plain", e.as_bytes()),
    }
}

fn json(s: String) -> (String, Vec<u8>) {
    ("application/json".into(), s.into_bytes())
}

fn text(s: String) -> (String, Vec<u8>) {
    ("text/plain; charset=utf-8".into(), s.into_bytes())
}

/// A string as JSON.
fn js(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

// ------------------------------------------------------------ machines

/// A beemu process running on this host, as its controls describe it.
struct Running {
    pid: u32,
    name: String,
    /// What it was started with, read back from its environment.
    config: MachineConfig,
    started: u64,
}

fn running() -> Vec<Running> {
    let Ok(entries) = std::fs::read_dir(runtime_dir()) else {
        return Vec::new();
    };
    let boot_secs = boot_time();
    let tick = clock_ticks();
    let mut out = Vec::new();
    for e in entries.flatten() {
        let Ok(pid) = e.file_name().to_string_lossy().parse::<u32>() else { continue };
        let comm = std::fs::read_to_string(format!("/proc/{pid}/comm")).unwrap_or_default();
        // A machine that has exited and not yet been reaped is still called
        // beemu, and is not running.
        let zombie = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|s| s.rfind(')').and_then(|i| s.get(i + 2..i + 3)).map(|c| c == "Z"))
            .unwrap_or(false);
        if comm.trim() != "beemu" || zombie {
            // Gone, and nothing tidied up after it: a machine killed outright
            // leaves its directory behind.
            if !Path::new(&format!("/proc/{pid}")).exists() {
                let _ = std::fs::remove_dir_all(e.path());
            }
            continue;
        }
        let name = std::fs::read_to_string(e.path().join("name")).unwrap_or_default();
        let env = std::fs::read(format!("/proc/{pid}/environ")).unwrap_or_default();
        let vars: HashMap<String, String> = env
            .split(|&b| b == 0)
            .filter_map(|kv| {
                let s = String::from_utf8_lossy(kv);
                let (k, v) = s.split_once('=')?;
                Some((k.to_string(), v.to_string()))
            })
            .collect();
        let mut config = MachineConfig::from_vars(|k| vars.get(k).cloned());
        // The boot image is the positional argument.
        let cmdline = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
        let args: Vec<String> = cmdline
            .split(|&b| b == 0)
            .map(|a| String::from_utf8_lossy(a).into_owned())
            .filter(|a| !a.is_empty())
            .collect();
        let rest = config.apply_args(args.into_iter().skip(1));
        config.boot_image = rest.first().map(PathBuf::from);
        // Field 22, start time in ticks since boot. (21 is an obsolete timer
        // that reads zero, and "started at boot" made every machine look as
        // old as the host.)
        let started = stat_field(pid, 22).map_or(0, |t| boot_secs + t / tick);
        out.push(Running { pid, name: name.trim().to_string(), config, started });
    }
    out
}

/// One field of /proc/<pid>/stat, counted from one as the manual does.
fn stat_field(pid: u32, n: usize) -> Option<u64> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The command can hold spaces and parentheses; everything after its
    // closing parenthesis is plain numbers, starting with field three.
    let rest = &s[s.rfind(')')? + 2..];
    rest.split_whitespace().nth(n - 3)?.parse().ok()
}

fn clock_ticks() -> u64 {
    // SAFETY: sysconf has no preconditions.
    (unsafe { libc::sysconf(libc::_SC_CLK_TCK) }).max(1) as u64
}

fn boot_time() -> u64 {
    std::fs::read_to_string("/proc/stat")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("btime ")?.trim().parse().ok())
        })
        .unwrap_or(0)
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn proc_kv(path: &str, key: &str) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.lines().find_map(|l| {
        let v = l.strip_prefix(key)?.trim_start_matches(':').trim();
        v.split_whitespace().next()?.parse().ok()
    })
}

/// Free and total bytes of the filesystem holding `path`.
fn space(path: &Path) -> Option<(u64, u64)> {
    let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: a zeroed statvfs is a valid out-parameter.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: c is a valid C string and s a valid out-parameter.
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return None;
    }
    let f = s.f_frsize;
    Some((s.f_bavail * f, s.f_blocks * f))
}

fn engine_name(e: Engine) -> &'static str {
    match e {
        Engine::Interpreter => "interpreter",
        Engine::Jit => "jit",
        Engine::Hardware => "hardware",
    }
}

fn config_json(c: &MachineConfig) -> String {
    let disks: Vec<String> = c
        .disks
        .iter()
        .map(|d| {
            let meta = std::fs::metadata(&d.path).ok();
            // Allocated, not apparent: an image is sparse, and what it costs
            // the host is the blocks it holds.
            let used = meta.as_ref().map_or(0, |m| {
                use std::os::unix::fs::MetadataExt;
                m.blocks() * 512
            });
            let mount = d.path.parent().and_then(space);
            format!(
                "{{\"path\":{},\"size_gib\":{},\"bus\":{},\"read_only\":{},\"exists\":{},\"used\":{used},\"host_free\":{},\"host_total\":{}}}",
                js(&d.path.display().to_string()),
                d.size_gib,
                js(match d.bus {
                    DiskBus::Sata => "sata",
                    DiskBus::Ide => "ide",
                    DiskBus::Nvme => "nvme",
                }),
                d.read_only,
                meta.is_some(),
                mount.map_or(0, |m| m.0),
                mount.map_or(0, |m| m.1),
            )
        })
        .collect();
    format!(
        "{{\"card_screen\":{},\"monitor\":{},\"passthrough\":{},\"name\":{},\"resolution\":{},\"engine\":{},\"memory_mib\":{},\"cpus\":{},\"firmware\":{},\"tpm\":{},\"secure_boot\":{},\"boot\":{},\"boot_exists\":{},\"disks\":[{}],\"network\":{},\"display\":{}}}",
        c.card_screen,
        c.monitor.is_some(),
        c.passthrough.as_ref().map_or("null".into(), |d| js(d)),
        js(&c.name),
        js(&manager::resolution_text(c.resolution)),
        js(engine_name(c.engine)),
        c.memory_mib,
        c.cpus,
        js(match c.firmware {
            Firmware::Bios => "bios",
            Firmware::Uefi => "uefi",
        }),
        c.tpm,
        c.secure_boot,
        c.boot_image.as_ref().map_or("null".into(), |b| js(&b.display().to_string())),
        c.boot_image.as_ref().is_some_and(|b| b.exists()),
        disks.join(","),
        c.network.as_ref().map_or("null".into(), |n| js(n)),
        c.display,
    )
}

fn state_json(state: &Mutex<State>) -> String {
    let mut st = state.lock().unwrap();
    st.children.retain_mut(|c| !matches!(c.try_wait(), Ok(Some(_))));
    let library = manager::load_library(&st.library);
    let live = running();
    let tick = clock_ticks();
    let t = now();
    let mut machines = Vec::new();
    let mut seen = Vec::new();

    let describe = |saved: Option<&SavedMachine>, run: Option<&Running>, st: &mut State| {
        let config = saved.map(|s| &s.config).or(run.map(|r| &r.config)).unwrap();
        let mut o = String::from("{");
        let _ = write!(o, "\"config\":{},", config_json(config));
        let _ = write!(
            o,
            "\"file\":{},",
            saved.map_or("null".into(), |s| js(&s.path.display().to_string()))
        );
        let log = log_path(st, &config.name);
        let _ = write!(
            o,
            "\"log\":{},",
            if log.exists() { js(&log.display().to_string()) } else { "null".into() }
        );
        match run {
            None => o.push_str("\"running\":null"),
            Some(r) => {
                let ticks = stat_field(r.pid, 14).unwrap_or(0) + stat_field(r.pid, 15).unwrap_or(0);
                let rd = proc_kv(&format!("/proc/{}/io", r.pid), "read_bytes").unwrap_or(0);
                let wr = proc_kv(&format!("/proc/{}/io", r.pid), "write_bytes").unwrap_or(0);
                let rss = proc_kv(&format!("/proc/{}/status", r.pid), "VmRSS").unwrap_or(0) * 1024;
                let threads = proc_kv(&format!("/proc/{}/status", r.pid), "Threads").unwrap_or(0);
                let now_i = Instant::now();
                let (cpu, rbps, wbps) = match st.samples.insert(r.pid, (now_i, ticks, rd, wr)) {
                    Some((then, t0, r0, w0)) => {
                        let dt = now_i.duration_since(then).as_secs_f64().max(1e-3);
                        (
                            (ticks.saturating_sub(t0)) as f64 / tick as f64 / dt * 100.0,
                            rd.saturating_sub(r0) as f64 / dt,
                            wr.saturating_sub(w0) as f64 / dt,
                        )
                    }
                    None => (0.0, 0.0, 0.0),
                };
                let _ = write!(
                    o,
                    "\"running\":{{\"pid\":{},\"started\":{},\"uptime\":{},\"cpu\":{cpu:.1},\"rss\":{rss},\"read_bps\":{rbps:.0},\"write_bps\":{wbps:.0},\"threads\":{threads},\"read_total\":{rd},\"write_total\":{wr},\"external\":{}}}",
                    r.pid,
                    r.started,
                    t.saturating_sub(r.started),
                    saved.is_none(),
                );
            }
        }
        o.push('}');
        o
    };

    for m in &library {
        let run = live.iter().find(|r| r.name == m.config.name);
        if let Some(r) = run {
            seen.push(r.pid);
        }
        let d = describe(Some(m), run, &mut st);
        machines.push(d);
    }
    for r in live.iter().filter(|r| !seen.contains(&r.pid)) {
        let d = describe(None, Some(r), &mut st);
        machines.push(d);
    }
    let pids: Vec<u32> = live.iter().map(|r| r.pid).collect();
    st.samples.retain(|p, _| pids.contains(p));
    drop(st);
    format!("{{\"host\":{},\"machines\":[{}]}}", host_json(), machines.join(","))
}

fn host_json() -> String {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = cpuinfo
        .lines()
        .find_map(|l| l.strip_prefix("model name")?.split_once(':').map(|x| x.1.trim().to_string()))
        .unwrap_or_default();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let load: Vec<String> = std::fs::read_to_string("/proc/loadavg")
        .unwrap_or_default()
        .split_whitespace()
        .take(3)
        .map(String::from)
        .collect();
    let mem_total = proc_kv("/proc/meminfo", "MemTotal").unwrap_or(0) * 1024;
    let mem_avail = proc_kv("/proc/meminfo", "MemAvailable").unwrap_or(0) * 1024;
    let uptime: f64 = std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse().ok())
        .unwrap_or(0.0);
    let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default();
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    let net = |f: &str| {
        std::fs::read_to_string(format!("/sys/class/net/beemu0/statistics/{f}"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    };
    let tap_up = std::fs::read_to_string("/sys/class/net/beemu0/operstate")
        .map(|s| s.trim().to_string())
        .ok();
    let (free, total) = space(Path::new("/")).unwrap_or((0, 0));
    format!(
        "{{\"gpus\":[{}],\"monitor\":{},\"hostname\":{},\"kernel\":{},\"cpu\":{},\"threads\":{threads},\"load\":[{}],\"mem_total\":{mem_total},\"mem_avail\":{mem_avail},\"uptime\":{uptime:.0},\"kvm\":{},\"tap\":{},\"tap_rx\":{},\"tap_tx\":{},\"root_free\":{free},\"root_total\":{total},\"now\":{}}}",
        gpus_json().join(","),
        // What a machine left on "host" gets.
        crate::uefi::monitor_mode().map_or("null".into(), |(w, h)| js(&format!("{w}x{h}"))),
        js(hostname.trim()),
        js(kernel.trim()),
        js(&model),
        load.join(","),
        Path::new("/dev/kvm").exists(),
        tap_up.map_or("null".into(), |s| js(&s)),
        net("rx_bytes").unwrap_or(0),
        net("tx_bytes").unwrap_or(0),
        now(),
    )
}

/// The host's graphics cards that are not driving its own screens: their PCI
/// address, IDs, and which driver holds them. Only one held by vfio-pci can
/// be given to a machine; the others are the host's until it is booted to
/// let go of them.
fn gpus_json() -> Vec<String> {
    let Ok(rd) = std::fs::read_dir("/sys/bus/pci/devices") else { return Vec::new() };
    let mut out = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        let read = |f: &str| std::fs::read_to_string(p.join(f)).unwrap_or_default().trim().to_string();
        // Display controllers only, and not the one on the processor (the
        // host's own screens): a card in a slot, on a bus of its own.
        let name = e.file_name().to_string_lossy().into_owned();
        if !read("class").starts_with("0x03") || name.ends_with(":00:02.0") {
            continue;
        }
        let driver = std::fs::read_link(p.join("driver"))
            .ok()
            .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()));
        out.push(format!(
            "{{\"address\":{},\"vendor\":{},\"device\":{},\"driver\":{}}}",
            js(&name),
            js(&read("vendor")),
            js(&read("device")),
            driver.as_deref().map_or("null".into(), js),
        ));
    }
    out
}

/// Disc and disk images on the user's drives, to offer instead of a path to
/// type. Two levels down each mounted drive, and the home directory's own
/// usual places: enough to find what is there without walking a terabyte.
fn media_json() -> String {
    let user = std::env::var("USER").unwrap_or_default();
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let mut roots = vec![home.join("Downloads"), home.join("VMs"), home.join("iso")];
    for base in [PathBuf::from("/media").join(&user), PathBuf::from("/mnt")] {
        if let Ok(rd) = std::fs::read_dir(base) {
            roots.extend(rd.flatten().map(|e| e.path()));
        }
    }
    let mut found = Vec::new();
    fn walk(dir: &Path, depth: u32, found: &mut Vec<(PathBuf, u64)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() && depth > 0 && !e.file_name().to_string_lossy().starts_with('.') {
                walk(&p, depth - 1, found);
            } else if ft.is_file() {
                let ext = p.extension().and_then(|x| x.to_str()).unwrap_or_default().to_ascii_lowercase();
                if matches!(ext.as_str(), "iso" | "img" | "raw") {
                    let size = e.metadata().map_or(0, |m| m.len());
                    found.push((p, size));
                }
            }
            if found.len() > 200 {
                return;
            }
        }
    }
    for r in roots {
        walk(&r, 2, &mut found);
    }
    let items: Vec<String> = found
        .iter()
        .map(|(p, s)| format!("{{\"path\":{},\"size\":{s}}}", js(&p.display().to_string())))
        .collect();
    format!("[{}]", items.join(","))
}

fn find(state: &Mutex<State>, name: &str) -> Result<SavedMachine, String> {
    let dir = state.lock().unwrap().library.clone();
    manager::load_library(&dir)
        .into_iter()
        .find(|m| m.config.name == name)
        .ok_or_else(|| format!("no machine called {name}"))
}

fn start(state: &Mutex<State>, name: &str) -> Result<String, String> {
    let m = find(state, name)?;
    if running().iter().any(|r| r.name == name) {
        return Err(format!("{name} is already running"));
    }
    // A missing image is created, which is how a new machine gets its disk —
    // but only where the directory it names exists. A drive that is not
    // mounted leaves its directory missing, or an empty mount point, and a
    // fresh image there would land on the system disk and boot as a blank
    // machine in place of the one on the drive.
    for d in &m.config.disks {
        if !d.path.exists() && !d.path.parent().is_some_and(|p| p.is_dir()) {
            return Err(format!("{} is not there; is its drive mounted?", d.path.display()));
        }
    }
    if let Some(b) = m.config.boot_image.as_ref().filter(|b| !b.exists()) {
        return Err(format!("the disc {} is not there", b.display()));
    }
    let mut st = state.lock().unwrap();
    let logs = st.library.join("logs");
    std::fs::create_dir_all(&logs).map_err(|e| e.to_string())?;
    let log_path = logs.join(format!("{}.log", stem(name)));
    let log = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;
    // A machine meant to be seen in a window gets one, but not the kind it
    // would open itself: that window owns the machine, and closing it cuts
    // the power under a running Windows. Started without one, and given one
    // through its controls once it is up, closing the window only hides it.
    let windowed = m.config.display;
    let mut config = m.config.clone();
    config.display = false;
    let argv = manager::launch_command(&st.exe, &config);
    let mut cmd = std::process::Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .stdin(std::process::Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log);
    // The machine is what its definition says and nothing the dashboard's
    // own environment happens to carry.
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("BEEMU_") {
            cmd.env_remove(k);
        }
    }
    // Its own process group: a machine outlives the dashboard that started
    // it, and a ^C at the dashboard's terminal is not meant for it.
    use std::os::unix::process::CommandExt;
    cmd.process_group(0);
    let child = cmd.spawn().map_err(|e| format!("could not start: {e}"))?;
    let pid = child.id();
    if windowed {
        std::thread::spawn(move || {
            // Its controls appear within a second or two of starting.
            for _ in 0..100 {
                std::thread::sleep(Duration::from_millis(100));
                if control(pid, "window").is_ok() {
                    return;
                }
            }
            eprintln!("beemu: dashboard: machine {pid} never opened its controls");
        });
    }
    st.children.push(child);
    st.launched.insert(name.to_string(), log_path);
    Ok(pid.to_string())
}

fn control(pid: u32, cmd: &str) -> Result<String, String> {
    let mut s = connect(pid)?;
    let mut answers = String::new();
    let mut r = BufReader::new(s.try_clone().map_err(|e| e.to_string())?);
    for line in cmd.lines().filter(|l| !l.trim().is_empty()) {
        writeln!(s, "{line}").map_err(|e| e.to_string())?;
        let mut a = String::new();
        r.read_line(&mut a).map_err(|e| e.to_string())?;
        answers.push_str(&a);
    }
    Ok(answers)
}

fn connect(pid: u32) -> Result<UnixStream, String> {
    let s = UnixStream::connect(runtime_dir().join(pid.to_string()).join("ctl"))
        .map_err(|e| format!("machine {pid} is not answering: {e}"))?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
    Ok(s)
}

/// The machine's screen, ready for a canvas: a sixteen-byte header — kind
/// (1 pixels, 2 text), width, height, and the cursor as row and column in
/// two halves (all ones when off) — then RGBA pixels, or the text page.
fn screen(pid: u32, scale: u32) -> Result<Vec<u8>, String> {
    let s = connect(pid)?;
    let mut w = s.try_clone().map_err(|e| e.to_string())?;
    w.write_all(b"screen\n").map_err(|e| e.to_string())?;
    let mut r = BufReader::new(s);
    let mut head = String::new();
    r.read_line(&mut head).map_err(|e| e.to_string())?;
    let f: Vec<&str> = head.split_whitespace().collect();
    let len: usize = f.last().and_then(|n| n.parse().ok()).ok_or("a frame with no length")?;
    let mut data = vec![0u8; len];
    r.read_exact(&mut data).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    let u32le = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    match f.first().copied() {
        Some("gfx") => {
            let p = |i: usize| f.get(i).and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
            let (width, height, bpp, stride) = (p(1), p(2), p(3), p(4));
            let scale = scale.clamp(1, 8);
            let (ow, oh) = (width / scale, height / scale);
            u32le(&mut out, 1);
            u32le(&mut out, ow);
            u32le(&mut out, oh);
            u32le(&mut out, u32::MAX);
            out.reserve((ow * oh * 4) as usize);
            for y in 0..oh {
                let row = (y * scale * stride) as usize;
                for x in 0..ow {
                    let px = to_rgba(&data, row, (x * scale) as usize, bpp as u16);
                    out.extend_from_slice(&px);
                }
            }
        }
        Some("text") => {
            let cursor = match (f.get(1).and_then(|v| v.parse::<u32>().ok()), f.get(2).and_then(|v| v.parse::<u32>().ok())) {
                (Some(r), Some(c)) => (r << 16) | c,
                _ => u32::MAX,
            };
            u32le(&mut out, 2);
            u32le(&mut out, 80);
            u32le(&mut out, 25);
            u32le(&mut out, cursor);
            out.extend_from_slice(&data);
        }
        _ => return Err(format!("not a frame: {head}")),
    }
    Ok(out)
}

/// One pixel of video memory as RGBA.
fn to_rgba(d: &[u8], row: usize, x: usize, bpp: u16) -> [u8; 4] {
    let get = |i: usize| d.get(i).copied().unwrap_or(0);
    match bpp {
        32 => {
            let i = row + x * 4;
            [get(i + 2), get(i + 1), get(i), 255]
        }
        24 => {
            let i = row + x * 3;
            [get(i + 2), get(i + 1), get(i), 255]
        }
        16 => {
            let i = row + x * 2;
            let v = u16::from_le_bytes([get(i), get(i + 1)]);
            let (r, g, b) = ((v >> 11) & 31, (v >> 5) & 63, v & 31);
            [(r << 3 | r >> 2) as u8, (g << 2 | g >> 4) as u8, (b << 3 | b >> 2) as u8, 255]
        }
        15 => {
            let i = row + x * 2;
            let v = u16::from_le_bytes([get(i), get(i + 1)]);
            let (r, g, b) = ((v >> 10) & 31, (v >> 5) & 31, v & 31);
            [(r << 3 | r >> 2) as u8, (g << 3 | g >> 2) as u8, (b << 3 | b >> 2) as u8, 255]
        }
        _ => {
            let v = get(row + x);
            [v, v, v, 255]
        }
    }
}

/// Where a machine started from here writes what it says.
fn log_path(st: &State, name: &str) -> PathBuf {
    st.launched.get(name).cloned().unwrap_or_else(|| st.library.join("logs").join(format!("{}.log", stem(name))))
}

/// A name made safe to be a file's.
fn stem(name: &str) -> String {
    name.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect()
}

fn log_tail(state: &Mutex<State>, name: &str) -> String {
    let path = log_path(&state.lock().unwrap(), name);
    let Ok(text) = std::fs::read(&path) else {
        return format!("(no log at {})", path.display());
    };
    let text = String::from_utf8_lossy(&text);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(400)..].join("\n")
}

fn save(state: &Mutex<State>, f: &HashMap<String, String>) -> Result<String, String> {
    let get = |k: &str| f.get(k).map(String::as_str).unwrap_or_default();
    let name = get("name").trim().to_string();
    if name.is_empty() {
        return Err("a machine needs a name".into());
    }
    let original = get("original");
    let dir = state.lock().unwrap().library.clone();
    let library = manager::load_library(&dir);
    if name != original && library.iter().any(|m| m.config.name == name) {
        return Err(format!("there is already a machine called {name}"));
    }
    if running().iter().any(|r| r.name == original) {
        return Err(format!("{original} is running; power it off to change its hardware"));
    }
    let mut c = library
        .iter()
        .find(|m| m.config.name == original)
        .map(|m| m.config.clone())
        .unwrap_or_default();
    c.name = name.clone();
    c.engine = match get("engine") {
        "interpreter" => Engine::Interpreter,
        "jit" => Engine::Jit,
        _ => Engine::Hardware,
    };
    c.memory_mib = get("memory_mib").parse().map_err(|_| "memory must be a number")?;
    c.cpus = get("cpus").parse().map_err(|_| "processors must be a number")?;
    c.firmware = if get("firmware") == "uefi" { Firmware::Uefi } else { Firmware::Bios };
    c.tpm = get("tpm") == "true";
    c.card_screen = get("card_screen") == "true";
    c.secure_boot = get("secure_boot") == "true";
    c.resolution = crate::config::parse_resolution(get("resolution"));
    c.passthrough = Some(get("passthrough").trim().to_string()).filter(|d| !d.is_empty());
    c.display = get("display") == "true";
    c.network = match get("network") {
        "" | "none" => None,
        n => Some(n.to_string()),
    };
    c.boot_image = match get("boot").trim() {
        "" => None,
        b => Some(PathBuf::from(b)),
    };
    c.disks = get("disks")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut p = l.split('\t');
            DiskSpec {
                path: p.next().unwrap_or_default().trim().into(),
                size_gib: p.next().and_then(|v| v.trim().parse().ok()).unwrap_or(crate::config::DEFAULT_DISK_GIB),
                bus: match p.next() {
                    Some("ide") => DiskBus::Ide,
                    Some("nvme") => DiskBus::Nvme,
                    _ => DiskBus::Sata,
                },
                read_only: p.next() == Some("ro"),
            }
        })
        .collect();
    if c.firmware == Firmware::Uefi && c.engine != Engine::Hardware {
        return Err("the UEFI firmware runs on the hardware engine only".into());
    }
    if c.memory_mib < 64 || c.cpus == 0 || c.cpus > 64 {
        return Err("memory or processors out of range".into());
    }
    manager::save(&dir, &c).map_err(|e| e.to_string())?;
    if name != original {
        if let Some(old) = library.iter().find(|m| m.config.name == original) {
            let _ = std::fs::remove_file(&old.path);
        }
    }
    Ok(name)
}

fn create(state: &Mutex<State>) -> Result<String, String> {
    let dir = state.lock().unwrap().library.clone();
    let library = manager::load_library(&dir);
    let name = (1..)
        .map(|n| format!("New Machine {n}"))
        .find(|n| !library.iter().any(|m| &m.config.name == n))
        .unwrap();
    let c = MachineConfig {
        name: name.clone(),
        engine: Engine::Hardware,
        memory_mib: 4096,
        firmware: Firmware::Uefi,
        ..MachineConfig::default()
    };
    manager::save(&dir, &c).map_err(|e| e.to_string())?;
    Ok(name)
}

fn delete(state: &Mutex<State>, name: &str) -> Result<String, String> {
    let m = find(state, name)?;
    if running().iter().any(|r| r.name == name) {
        return Err(format!("{name} is running"));
    }
    // The definition only. Its disks are the user's, and removing a machine
    // from a list must never take a disk image with it.
    std::fs::remove_file(&m.path).map_err(|e| e.to_string())?;
    Ok(name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forms_are_decoded() {
        let f = form(b"name=Windows+10&path=%2Fmedia%2Fa%20b.img&empty=&x=100%25");
        assert_eq!(f["name"], "Windows 10");
        assert_eq!(f["path"], "/media/a b.img");
        assert_eq!(f["empty"], "");
        assert_eq!(f["x"], "100%");
        // A stray percent at the end is kept, not a panic.
        assert_eq!(form(b"a=5%")["a"], "5%");
        assert_eq!(form(b"a=%4")["a"], "%4");
    }

    #[test]
    fn strings_are_escaped_for_json() {
        assert_eq!(js("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
    }

    #[test]
    fn pixels_of_every_depth_come_out_as_rgba() {
        assert_eq!(to_rgba(&[0x10, 0x20, 0x30, 0], 0, 0, 32), [0x30, 0x20, 0x10, 255]);
        assert_eq!(to_rgba(&[0, 0, 0, 0x10, 0x20, 0x30], 0, 1, 24), [0x30, 0x20, 0x10, 255]);
        assert_eq!(to_rgba(&0xF800u16.to_le_bytes(), 0, 0, 16), [255, 0, 0, 255]);
        assert_eq!(to_rgba(&0x001Fu16.to_le_bytes(), 0, 0, 15), [0, 0, 255, 255]);
        // Past the end of what the machine sent is black, not a panic.
        assert_eq!(to_rgba(&[], 0, 5, 32), [0, 0, 0, 255]);
    }
}
