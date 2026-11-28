//! The TPM's engine: `swtpm`, on the far side of a socket.
//!
//! A TPM is a cryptographic engine with a manufacturing step behind it —
//! keys, seeds, non-volatile storage that survives power cycles — and
//! writing one is writing a TPM. `swtpm` is one, built on the TCG's own
//! reference code, and it is to this machine's TPM what the tap is to its
//! network card: the thing on the other side, with the interface in front
//! of it ours.
//!
//! It runs as a child process talking over one end of a socket pair, so
//! there is no path in the filesystem to race for and nothing to clean up:
//! when this process ends, for any reason, the socket closes and `swtpm`
//! sees the end of its input and exits. That is also a power cycle as a TPM
//! understands one — its volatile state goes, its non-volatile state stays
//! in the state directory.

use super::Backend;
use std::io::{self, Read, Write};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The file a TPM's state is kept in, which says whether it has been
/// manufactured yet.
const PERMANENT_STATE: &str = "tpm2-00.permall";

/// The running engine, so that a restart can stop it before the next
/// machine starts one on the same state.
static RUNNING: Mutex<Option<(UnixStream, Child)>> = Mutex::new(None);

pub struct Swtpm {
    stream: UnixStream,
}

impl Swtpm {
    /// Start an engine on the state in `dir`, making a TPM there first if
    /// there is none.
    pub fn start(dir: &Path) -> io::Result<Self> {
        let path = dir
            .to_str()
            .filter(|p| !p.contains(','))
            .ok_or_else(|| {
                io::Error::other(format!(
                    "the TPM state directory {} cannot be named to swtpm (a comma, or not UTF-8)",
                    dir.display()
                ))
            })?;
        std::fs::create_dir_all(dir)?;
        if !dir.join(PERMANENT_STATE).exists() {
            manufacture(path)?;
        }

        let (ours, theirs) = UnixStream::pair()?;
        let fd = theirs.as_raw_fd();
        let mut command = Command::new("swtpm");
        command
            .args(["chardev", "--tpm2", "--tpmstate"])
            .arg(format!("dir={path}"))
            .args(["--fd", "3"])
            // Started as a powered-on TPM is: initialised and with
            // TPM2_Startup already done, which is what platform firmware
            // does before anything else is allowed near it.
            .args(["--flags", "not-need-init,startup-clear"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            // It reports the end of its input on the way out, which here is
            // every power-off.
            .stderr(Stdio::null());
        // SAFETY: `dup2` and `fcntl` are async-signal-safe, which is all
        // that may run between fork and exec.
        unsafe {
            command.pre_exec(move || {
                if fd == 3 {
                    // Already where it is wanted, but marked close-on-exec
                    // as every descriptor this program makes is.
                    let flags = libc::fcntl(3, libc::F_GETFD);
                    libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC);
                } else if libc::dup2(fd, 3) < 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = command.spawn().map_err(|e| {
            io::Error::other(format!("cannot start swtpm (is it installed?): {e}"))
        })?;
        drop(theirs);

        // A response that never comes is a TPM that hangs the guest.
        ours.set_read_timeout(Some(Duration::from_secs(120)))?;
        if let Ok(mut running) = RUNNING.lock() {
            if let Some(old) = running.replace((ours.try_clone()?, child)) {
                stop(old);
            }
        }
        Ok(Self { stream: ours })
    }
}

impl Backend for Swtpm {
    fn execute(&mut self, command: &[u8]) -> io::Result<Vec<u8>> {
        self.stream.write_all(command)?;
        let mut header = [0u8; 10];
        self.stream.read_exact(&mut header)?;
        let len = u32::from_be_bytes([header[2], header[3], header[4], header[5]]) as usize;
        if !(10..=64 * 1024).contains(&len) {
            return Err(io::Error::other(format!("a response {len} bytes long")));
        }
        let mut response = header.to_vec();
        response.resize(len, 0);
        self.stream.read_exact(&mut response[10..])?;
        Ok(response)
    }
}

/// Make a TPM: what the factory does once, before anything uses it.
///
/// Only the SHA-256 bank of PCRs is allocated, which is how the firmware TPM
/// on this kind of board comes. A software TPM allocates every bank it has —
/// four of them — and a guest that lists them sees a TPM nobody ships.
fn manufacture(dir: &str) -> io::Result<()> {
    let out = Command::new("swtpm_setup")
        .args(["--tpm2", "--tpmstate", dir, "--pcr-banks", "sha256"])
        .output()
        .map_err(|e| io::Error::other(format!("cannot run swtpm_setup: {e}")))?;
    if !out.status.success() {
        // It reports some failures on its standard output and some on its
        // error output, and says nothing about a confinement that refused
        // it — which is the failure most worth naming.
        let said = [out.stderr.as_slice(), out.stdout.as_slice()]
            .iter()
            .map(|b| String::from_utf8_lossy(b).trim().to_string())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" / ");
        return Err(io::Error::other(format!(
            "swtpm_setup could not make a TPM in {dir} ({}); if the host confines \
             swtpm (AppArmor), it may only write under the home directory and /tmp",
            if said.is_empty() { "it gave no reason" } else { &said }
        )));
    }
    Ok(())
}

/// Power the TPM off: close its input and wait for it to go.
///
/// A machine that restarts replaces this process with a new one, and the new
/// one's engine wants the same state directory — which `swtpm` locks. Left
/// to exit in its own time, the old engine still holds the lock when the new
/// one asks for it, and the restarted machine has no TPM.
pub fn power_off() {
    let running = RUNNING.lock().ok().and_then(|mut r| r.take());
    if let Some(r) = running {
        stop(r);
    }
}

fn stop((stream, mut child): (UnixStream, Child)) {
    let _ = stream.shutdown(std::net::Shutdown::Both);
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
}
