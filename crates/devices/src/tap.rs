//! A TAP interface: the guest's link to the real network.
//!
//! A TAP device is an Ethernet interface on the host whose other end is this
//! process. Frames the guest transmits are written to it and appear on the
//! host's network; frames arriving for the guest are read back out. The guest
//! is a genuine layer-two peer with its own MAC address and its own lease
//! from whatever hands them out — not a NAT translation of one, which is what
//! a user-mode stack would give.
//!
//! Creating the interface needs privileges the emulator does not have and
//! should not want. It is created once and then owned by the user, so this
//! tries to set it up on first run and, failing that, says exactly what to
//! type rather than failing quietly and leaving a machine with no network and
//! no explanation.

use crate::dhcp::{self, Lease};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::io;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::process::Command;

/// The address the host takes on the guest's link, and the network the two
/// share. Deliberately not one of the ranges a home router hands out, so the
/// guest's link cannot collide with the real one this host is on.
pub const HOST_CIDR: &str = "172.20.0.1/24";
pub const GUEST_NET: &str = "172.20.0.0/24";
/// The same network as the DHCP server speaks of it: the host's address, the
/// one address it leases, and the mask. A test holds these to the strings
/// above, since a guest told a gateway the host does not answer at is a guest
/// with an address and nothing else.
pub const HOST_IP: [u8; 4] = [172, 20, 0, 1];
pub const GUEST_IP: [u8; 4] = [172, 20, 0, 2];
pub const NETMASK: [u8; 4] = [255, 255, 255, 0];
/// Handed out only when the host's own configuration names no server a guest
/// could reach. A guest with an address and no resolver looks, to whoever is
/// sitting at it, exactly like a guest with no network.
const FALLBACK_DNS: [u8; 4] = [1, 1, 1, 1];

/// `TUNSETIFF`, from `linux/if_tun.h`.
const TUNSETIFF: libc::c_ulong = 0x4004_54CA;
const IFF_TAP: i16 = 0x0002;
/// No four-byte packet-information header: the guest's frames are the whole
/// of what is written and read.
const IFF_NO_PI: i16 = 0x1000;

/// The kernel's `ifreq`, of which only the name and flags are used here.
#[repr(C)]
struct IfReq {
    name: [u8; 16],
    flags: i16,
    _pad: [u8; 22],
}

pub struct Tap {
    fd: OwnedFd,
    name: String,
    /// What a guest asking for an address is told, once the host end has been
    /// set up as its gateway. `None` until then: an interface that was only
    /// attached to makes no promises about what is on it.
    lease: Option<Lease>,
    /// Answers from the DHCP server, waiting for the card to take them. They
    /// are frames for the guest like any other and leave by `recv`, ahead of
    /// whatever the kernel has queued.
    answers: RefCell<VecDeque<Vec<u8>>>,
}

impl Tap {
    /// Attach to `name`, creating it first if it is not there.
    pub fn open(name: &str) -> io::Result<Self> {
        let tap = match Self::attach(name) {
            Ok(t) => t,
            // Not there yet: make it, then attach. Anything else is a real
            // error and is reported as it is.
            Err(e) if e.kind() == io::ErrorKind::NotFound || is_no_device(&e) => {
                create(name)?;
                Self::attach(name)?
            }
            Err(e) => return Err(e),
        };
        tap.ensure_up();
        Ok(tap)
    }

    /// Set the host end up as the guest's way onto the network: give it the
    /// address the guest talks to, allow forwarding, and translate the guest's
    /// addresses on the way out.
    ///
    /// Deliberately *not* part of opening the interface. Attaching to a TAP
    /// and claiming a subnet on the host are different things, and conflating
    /// them means anything that opens one for any reason reconfigures the
    /// host's routing. That is not hypothetical: the test that checks a frame
    /// reaches the kernel opens an interface of its own, and while this ran
    /// from `open` every test run gave that interface the guest's address —
    /// two routes to the same subnet, with the wrong one winning. The guest's
    /// pings arrived on one interface and the host answered out of the other,
    /// which looks exactly like a network that drops everything.
    ///
    /// Only the machine calls this, and only for the interface it is actually
    /// putting a guest behind.
    pub fn provision_host(&mut self) {
        self.ensure_address();
        self.ensure_route_outward();
        self.serve_addresses();
    }

    /// Start answering the guest's requests for an address.
    ///
    /// The host end has an address and routes outward, but nothing on the
    /// link says so, and a guest does not guess: Windows straight out of its
    /// installer sat on a 169.254 address with a healthy card until somebody
    /// typed 172.20.0.2 into it by hand. So the link answers DHCP itself, as
    /// the router at the far end of a real cable would.
    ///
    /// The answers have to come from the hardware address the host's
    /// interface really has. The guest takes the gateway's address from them
    /// and the kernel only accepts frames sent to its own.
    fn serve_addresses(&mut self) {
        let Some(server_mac) = hardware_address(&self.name) else {
            println!(
                "beemu: cannot read the hardware address of {}; the guest will \
                 have to be given an address by hand",
                self.name
            );
            return;
        };
        let mut dns = host_resolvers();
        if dns.is_empty() {
            dns.push(FALLBACK_DNS);
        }
        self.lease = Some(Lease {
            server: HOST_IP,
            server_mac,
            client: GUEST_IP,
            mask: NETMASK,
            dns,
        });
    }

    /// Give the host end an address on the guest's link, if it has none.
    /// Without one the two ends are wired together but have nothing to say.
    fn ensure_address(&self) {
        if has_address(&self.name) {
            return;
        }
        let args = ["addr", "add", HOST_CIDR, "dev", &self.name];
        if run("ip", &args, false) || run("ip", &args, true) {
            println!("beemu: gave {} the address {HOST_CIDR}", self.name);
            return;
        }
        println!(
            "beemu: {0} has no address, and adding one needs a password.\n\
             beemu: THE GUEST WILL REACH NOTHING. To fix it, once:\n\
             \x20   sudo ip addr add {HOST_CIDR} dev {0}",
            self.name
        );
    }

    /// Let the guest reach past this host.
    ///
    /// Two things are needed and neither is beemu's to assume: the host has to
    /// be willing to forward, and the guest's addresses have to be translated
    /// on the way out, since nothing beyond this machine has a route back to
    /// them. The rule is scoped to the guest's own network and is checked
    /// before it is added, so running beemu repeatedly does not stack up
    /// copies of it.
    fn ensure_route_outward(&self) {
        if !run("sysctl", &["-wq", "net.ipv4.ip_forward=1"], false)
            && !run("sysctl", &["-wq", "net.ipv4.ip_forward=1"], true)
        {
            println!("beemu: could not enable IP forwarding; the guest will not reach past this host");
        }

        let rule = |verb: &str| {
            vec![
                "-t".to_string(),
                "nat".to_string(),
                verb.to_string(),
                "POSTROUTING".to_string(),
                "-s".to_string(),
                GUEST_NET.to_string(),
                "!".to_string(),
                "-o".to_string(),
                self.name.clone(),
                "-j".to_string(),
                "MASQUERADE".to_string(),
            ]
        };

        // `-C` asks whether the rule is already there. It is both the check
        // and the guard against adding a second copy every run.
        let present = rule("-C");
        if run("iptables", &present, false) || run("iptables", &present, true) {
            return;
        }

        let add = rule("-A");
        if run("iptables", &add, false) || run("iptables", &add, true) {
            println!("beemu: added NAT so {GUEST_NET} can reach the outside");
            println!(
                "beemu:   undo with: sudo iptables -t nat -D POSTROUTING \
                 -s {GUEST_NET} ! -o {} -j MASQUERADE",
                self.name
            );
            return;
        }

        println!(
            "beemu: the guest can reach this host but not past it, because \
             adding a NAT rule needs a password.\n\
             beemu: to give it the outside world, once:\n\
             \x20   sudo iptables -t nat -A POSTROUTING -s {GUEST_NET} \
             ! -o {} -j MASQUERADE",
            self.name
        );
    }

    /// Bring the host end up if it is not already.
    ///
    /// An interface that exists but is administratively down carries nothing.
    /// The guest transmits into it and the host never answers, which from
    /// inside the guest is indistinguishable from a card that does not work —
    /// frames leave, replies never come, and every counter on the card looks
    /// healthy. Creating an interface brings it up, but one left over from an
    /// earlier run is attached to rather than created, so the state is checked
    /// every time rather than only on the path that makes it.
    fn ensure_up(&self) {
        if is_up(&self.name) {
            return;
        }
        let args = ["link", "set", &self.name, "up"];
        if run("ip", &args, false) || run("ip", &args, true) {
            return;
        }
        println!(
            "beemu: the network interface {0} is down, and bringing it up needs \
             a password.\n\
             beemu: THE GUEST WILL SEE A CABLE BUT GET NO ANSWERS. To fix it:\n\
             \x20   sudo ip link set {0} up",
            self.name
        );
    }

    fn attach(name: &str) -> io::Result<Self> {
        if name.len() >= 16 {
            return Err(io::Error::other("interface name is too long"));
        }
        // SAFETY: a plain open of a character device.
        let fd = unsafe { libc::open(c"/dev/net/tun".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a fresh, owned descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };

        let mut req = IfReq {
            name: [0; 16],
            flags: IFF_TAP | IFF_NO_PI,
            _pad: [0; 22],
        };
        req.name[..name.len()].copy_from_slice(name.as_bytes());

        // SAFETY: the request takes a pointer to an `ifreq`, which this is.
        let r = unsafe { libc::ioctl(fd.as_raw_fd(), TUNSETIFF, &mut req as *mut IfReq) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }

        // Reads must not block the thread that services the guest.
        // SAFETY: the descriptor is ours and open.
        unsafe {
            let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
            libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK);
        }

        Ok(Self {
            fd,
            name: name.to_string(),
            lease: None,
            answers: RefCell::new(VecDeque::new()),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Send a frame the guest transmitted.
    ///
    /// Retried when a signal cuts it short. The vCPU is interrupted by signals
    /// deliberately — that is how it is pulled out of `KVM_RUN` — and those
    /// signals arrive without `SA_RESTART`, so an unretried write loses a
    /// frame every time one lands in this window.
    pub fn send(&self, frame: &[u8]) -> io::Result<usize> {
        // A request for an address is answered here and goes no further. The
        // host's kernel has nothing listening for it, and if something on the
        // host did answer as well the guest would be choosing between two
        // servers with one address.
        if let Some(reply) = self.lease.as_ref().and_then(|l| dhcp::answer(frame, l)) {
            self.answers.borrow_mut().push_back(reply);
            return Ok(frame.len());
        }
        loop {
            // SAFETY: writing `frame.len()` bytes from a slice we hold.
            let n = unsafe {
                libc::write(
                    self.fd.as_raw_fd(),
                    frame.as_ptr() as *const libc::c_void,
                    frame.len(),
                )
            };
            if n >= 0 {
                return Ok(n as usize);
            }
            let e = io::Error::last_os_error();
            if e.raw_os_error() != Some(libc::EINTR) {
                return Err(e);
            }
        }
    }

    /// Take a frame for the guest, if one is waiting.
    ///
    /// `Ok(None)` means nothing is queued, which is the common case and not
    /// an error.
    pub fn recv(&self, buf: &mut [u8]) -> io::Result<Option<usize>> {
        if let Some(reply) = self.answers.borrow_mut().pop_front() {
            let n = reply.len().min(buf.len());
            buf[..n].copy_from_slice(&reply[..n]);
            return Ok(Some(n));
        }
        // SAFETY: reading into a slice we hold, at most its length.
        let n = unsafe {
            libc::read(
                self.fd.as_raw_fd(),
                buf.as_mut_ptr() as *mut libc::c_void,
                buf.len(),
            )
        };
        if n >= 0 {
            return Ok(Some(n as usize));
        }
        let e = io::Error::last_os_error();
        match e.raw_os_error() {
            Some(libc::EAGAIN) | Some(libc::EINTR) => Ok(None),
            _ => Err(e),
        }
    }

    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

/// Whether attaching failed because the interface is not there yet.
///
/// `EPERM` counts. Attaching to a name that does not exist makes the kernel
/// try to *create* it, which needs a privilege this process does not have —
/// so "not permitted" is what a missing interface actually reports, and
/// reading it as a hard failure meant the setup this module exists to perform
/// was never attempted.
/// Whether the interface is administratively up, read from the flags the
/// kernel publishes for it. A missing interface is not up.
fn is_up(name: &str) -> bool {
    let Ok(s) = std::fs::read_to_string(format!("/sys/class/net/{name}/flags")) else {
        return false;
    };
    let s = s.trim();
    u32::from_str_radix(s.strip_prefix("0x").unwrap_or(s), 16)
        .is_ok_and(|flags| flags & libc::IFF_UP as u32 != 0)
}

fn is_no_device(e: &io::Error) -> bool {
    matches!(
        e.raw_os_error(),
        Some(libc::ENODEV) | Some(libc::ENOENT) | Some(libc::EPERM)
    )
}

/// Create the interface, handing it to the user running this so that no
/// privilege is needed again.
///
/// Two things are attempted, in order: doing it directly, which works if this
/// process already has `CAP_NET_ADMIN`, and doing it through `sudo` without a
/// password prompt. A prompt is deliberately not raised — a VM starting up is
/// not the moment to block on one — so if neither works the caller is told
/// exactly what to run.
fn create(name: &str) -> io::Result<()> {
    let user = std::env::var("USER").unwrap_or_default();
    let args = ["tuntap", "add", "dev", name, "mode", "tap", "user", &user];

    if run("ip", &args, false) {
        let _ = run("ip", &["link", "set", name, "up"], false);
        println!("beemu: created network interface {name}");
        return Ok(());
    }
    if run("ip", &args, true) {
        let _ = run("ip", &["link", "set", name, "up"], true);
        println!("beemu: created network interface {name} (via sudo)");
        return Ok(());
    }

    Err(io::Error::other(format!(
        "the network interface {name} does not exist and could not be created \
         without a password.\n\
         \n\
         beemu: THE GUEST WILL HAVE NO NETWORK.\n\
         \n\
         To fix it, once, run:\n\
         \x20   sudo ip tuntap add dev {name} mode tap user {user}\n\
         \x20   sudo ip link set {name} up\n\
         \n\
         Then give it a route to the outside — bridge it to your own \
         interface, or give it an address and enable forwarding:\n\
         \x20   sudo ip addr add 172.20.0.1/24 dev {name}\n\
         \x20   sudo sysctl -w net.ipv4.ip_forward=1"
    )))
}

/// The interface's own hardware address, as the kernel publishes it.
fn hardware_address(name: &str) -> Option<[u8; 6]> {
    let text = std::fs::read_to_string(format!("/sys/class/net/{name}/address")).ok()?;
    let mut mac = [0u8; 6];
    let mut parts = text.trim().split(':');
    for byte in &mut mac {
        *byte = u8::from_str_radix(parts.next()?, 16).ok()?;
    }
    parts.next().is_none().then_some(mac)
}

/// The name servers the host itself uses, for the guest to use through it.
///
/// The resolver's own list is tried before `/etc/resolv.conf`: where a local
/// resolver runs, the latter names only that resolver's loopback address,
/// which is no use to another machine, and the former has the servers behind
/// it.
fn host_resolvers() -> Vec<[u8; 4]> {
    ["/run/systemd/resolve/resolv.conf", "/etc/resolv.conf"]
        .iter()
        .filter_map(|path| std::fs::read_to_string(path).ok())
        .map(|conf| dhcp::resolvers_in(&conf))
        .find(|found| !found.is_empty())
        .unwrap_or_default()
}

/// Whether the interface has an address of its own yet.
fn has_address(name: &str) -> bool {
    Command::new("ip")
        .args(["-4", "-o", "addr", "show", "dev", name])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some_and(|o| !o.stdout.is_empty())
}

/// Run a command, quietly, and say whether it succeeded. With `sudo`, only
/// non-interactively: `-n` fails rather than asking for a password.
fn run<S: AsRef<std::ffi::OsStr>>(program: &str, args: &[S], with_sudo: bool) -> bool {
    let mut cmd = if with_sudo {
        let mut c = Command::new("sudo");
        c.arg("-n").arg(program);
        c
    } else {
        Command::new(program)
    };
    cmd.args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel's structure, whose layout the ioctl depends on.
    #[test]
    fn ifreq_is_the_size_the_kernel_expects() {
        assert_eq!(std::mem::size_of::<IfReq>(), 40);
    }

    /// The network is written down twice, once for `ip` and once for the DHCP
    /// server. If they part company the guest is leased an address on a
    /// network the host is not on.
    #[test]
    fn the_leased_network_is_the_one_the_host_is_given() {
        let dotted = |a: [u8; 4]| std::net::Ipv4Addr::from(a).to_string();
        assert_eq!(HOST_CIDR, format!("{}/24", dotted(HOST_IP)));
        assert_eq!(GUEST_NET, "172.20.0.0/24");
        assert_eq!(NETMASK, [255, 255, 255, 0], "which is what /24 means");
        assert_eq!(GUEST_IP[..3], HOST_IP[..3], "the guest is on the host's network");
        assert_ne!(GUEST_IP, HOST_IP);
    }

    /// A name that does not fit the field is refused rather than truncated
    /// into a different interface's name.
    #[test]
    fn an_overlong_name_is_refused() {
        let Err(err) = Tap::attach("aninterfacenamethatistoolong") else {
            panic!("an overlong name must be refused");
        };
        assert!(err.to_string().contains("too long"));
    }
}
