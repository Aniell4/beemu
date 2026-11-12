//! The DHCP server on the guest's link.
//!
//! The guest's network card is wired to a TAP interface whose other end is
//! the host, and the host routes for it — but nothing on that link hands out
//! addresses. Every operating system's first act on a new network is to ask
//! for one, so without an answer a freshly installed guest sits on a
//! self-assigned 169.254 address with a working card, a working link and no
//! way to reach anything. From inside it looks like a dead network; the only
//! cure was to type a static address in by hand, which an installer never
//! gives the chance to do.
//!
//! So the link gets the one service it is missing. This is not a device and
//! the guest's card knows nothing about it: it stands where a router's DHCP
//! server would, on the far side of the wire, and speaks only in Ethernet
//! frames. A request the guest transmits is answered with a frame the guest
//! receives, by the same path as any other.
//!
//! There is one guest on the link, so there is one lease, and it is always
//! the same address. A server with one address to give has no pool to track
//! and nothing to expire.

/// What a guest on the link is told.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lease {
    /// The host's end of the link: the server, and the guest's gateway.
    pub server: [u8; 4],
    /// The hardware address the answers come from. It has to be the one the
    /// host's interface really has, or the guest learns a gateway address
    /// that nothing answers to.
    pub server_mac: [u8; 6],
    /// The address the guest is given.
    pub client: [u8; 4],
    pub mask: [u8; 4],
    /// Name servers, in order of preference.
    pub dns: Vec<[u8; 4]>,
}

/// A day. The address never changes, so the length only decides how often
/// the guest asks to be told the same thing again.
const LEASE_SECONDS: u32 = 86_400;

const ETHERTYPE_IPV4: [u8; 2] = [0x08, 0x00];
const PROTO_UDP: u8 = 17;
const PORT_SERVER: u16 = 67;
const PORT_CLIENT: u16 = 68;

const ETH_LEN: usize = 14;
/// The fixed part of a BOOTP message, up to and including the magic cookie.
const BOOTP_FIXED: usize = 240;
/// The smallest BOOTP message a client is required to accept. Shorter ones
/// are legal to send and some clients drop them anyway.
const BOOTP_MIN: usize = 300;
const MAGIC: [u8; 4] = [0x63, 0x82, 0x53, 0x63];
const FLAG_BROADCAST: u16 = 0x8000;

const OP_REQUEST: u8 = 1;
const OP_REPLY: u8 = 2;

mod option {
    pub const PAD: u8 = 0;
    pub const SUBNET_MASK: u8 = 1;
    pub const ROUTER: u8 = 3;
    pub const DNS: u8 = 6;
    pub const REQUESTED_ADDRESS: u8 = 50;
    pub const LEASE_TIME: u8 = 51;
    pub const MESSAGE_TYPE: u8 = 53;
    pub const SERVER_ID: u8 = 54;
    pub const END: u8 = 255;
}

mod message {
    pub const DISCOVER: u8 = 1;
    pub const OFFER: u8 = 2;
    pub const REQUEST: u8 = 3;
    pub const ACK: u8 = 5;
    pub const NAK: u8 = 6;
    pub const INFORM: u8 = 8;
}

/// Find one option's value in the options field.
fn find_option(options: &[u8], wanted: u8) -> Option<&[u8]> {
    let mut i = 0;
    while i < options.len() {
        match options[i] {
            option::PAD => i += 1,
            option::END => return None,
            code => {
                let len = *options.get(i + 1)? as usize;
                let value = options.get(i + 2..i + 2 + len)?;
                if code == wanted {
                    return Some(value);
                }
                i += 2 + len;
            }
        }
    }
    None
}

/// The Internet checksum: the one's complement of the one's complement sum.
fn checksum(parts: &[&[u8]]) -> u16 {
    let mut sum: u32 = 0;
    for part in parts {
        let mut chunks = part.chunks_exact(2);
        for c in &mut chunks {
            sum += u32::from(u16::from_be_bytes([c[0], c[1]]));
        }
        if let [last] = chunks.remainder() {
            sum += u32::from(*last) << 8;
        }
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

/// If `frame` is a DHCP request from the guest, the frame that answers it.
///
/// `None` for everything else, which is nearly every frame there is; the
/// caller sends those on their way untouched.
pub fn answer(frame: &[u8], lease: &Lease) -> Option<Vec<u8>> {
    if frame.get(12..14)? != ETHERTYPE_IPV4 {
        return None;
    }
    let ip = frame.get(ETH_LEN..)?;
    let header_len = usize::from(*ip.first()? & 0x0F) * 4;
    if header_len < 20 || *ip.get(9)? != PROTO_UDP {
        return None;
    }
    let udp = ip.get(header_len..)?;
    if u16::from_be_bytes([*udp.get(2)?, *udp.get(3)?]) != PORT_SERVER {
        return None;
    }
    let bootp = udp.get(8..)?;
    if bootp.len() < BOOTP_FIXED
        || bootp[0] != OP_REQUEST
        || bootp[1] != 1 // Ethernet
        || bootp[2] != 6
        || bootp[236..240] != MAGIC
    {
        return None;
    }
    let options = &bootp[BOOTP_FIXED..];
    let kind = *find_option(options, option::MESSAGE_TYPE)?.first()?;

    let flags = u16::from_be_bytes([bootp[10], bootp[11]]);
    let ciaddr: [u8; 4] = bootp[12..16].try_into().ok()?;
    let client_mac: [u8; 6] = bootp[28..34].try_into().ok()?;

    let (reply_kind, yiaddr) = match kind {
        message::DISCOVER => (message::OFFER, lease.client),
        message::REQUEST => {
            // A request naming some other server is the guest accepting that
            // server's offer. It is not ours to answer, and refusing it would
            // take away an address somebody else just gave.
            if find_option(options, option::SERVER_ID).is_some_and(|id| id != lease.server) {
                return None;
            }
            // The address being asked for is in the option while the guest is
            // still acquiring one, and in the client address field once it
            // has one and is renewing.
            let wanted = find_option(options, option::REQUESTED_ADDRESS).unwrap_or(&ciaddr);
            if wanted == lease.client {
                (message::ACK, lease.client)
            } else {
                // A guest that was configured on another network asks for the
                // address it had there. Saying no is what sends it back to
                // discovery; silence leaves it retrying the old address for
                // the best part of a minute first.
                (message::NAK, [0; 4])
            }
        }
        // The guest has an address already and wants only the rest: the
        // gateway and the name servers.
        message::INFORM => (message::ACK, [0; 4]),
        _ => return None,
    };

    let mut msg = vec![0u8; BOOTP_FIXED];
    msg[0] = OP_REPLY;
    msg[1] = 1;
    msg[2] = 6;
    msg[4..8].copy_from_slice(&bootp[4..8]); // transaction id
    msg[10..12].copy_from_slice(&bootp[10..12]); // flags
    if reply_kind == message::ACK {
        msg[12..16].copy_from_slice(&ciaddr);
    }
    msg[16..20].copy_from_slice(&yiaddr);
    msg[28..44].copy_from_slice(&bootp[28..44]); // client hardware address
    msg[236..240].copy_from_slice(&MAGIC);

    msg.extend_from_slice(&[option::MESSAGE_TYPE, 1, reply_kind]);
    msg.extend_from_slice(&[option::SERVER_ID, 4]);
    msg.extend_from_slice(&lease.server);
    if reply_kind != message::NAK {
        // An answer to INFORM carries no lease: the guest did not get its
        // address here and there is nothing of ours for it to renew.
        if kind != message::INFORM {
            msg.extend_from_slice(&[option::LEASE_TIME, 4]);
            msg.extend_from_slice(&LEASE_SECONDS.to_be_bytes());
        }
        msg.extend_from_slice(&[option::SUBNET_MASK, 4]);
        msg.extend_from_slice(&lease.mask);
        msg.extend_from_slice(&[option::ROUTER, 4]);
        msg.extend_from_slice(&lease.server);
        if !lease.dns.is_empty() {
            msg.extend_from_slice(&[option::DNS, (lease.dns.len() * 4) as u8]);
            for server in &lease.dns {
                msg.extend_from_slice(server);
            }
        }
    }
    msg.push(option::END);
    if msg.len() < BOOTP_MIN {
        msg.resize(BOOTP_MIN, 0);
    }

    // Where the answer goes. A guest that has an address is answered at it. A
    // guest that has none cannot be: it either says it can only hear
    // broadcasts, or it is sent a frame addressed to its hardware address
    // carrying the IP address it is about to have.
    let broadcast = ([0xFF; 6], [255; 4]);
    let (dst_mac, dst_ip) = if reply_kind == message::NAK {
        broadcast
    } else if ciaddr != [0; 4] {
        (client_mac, ciaddr)
    } else if flags & FLAG_BROADCAST != 0 {
        broadcast
    } else {
        (client_mac, yiaddr)
    };

    let udp_len = (8 + msg.len()) as u16;
    let mut udp_header = [0u8; 8];
    udp_header[0..2].copy_from_slice(&PORT_SERVER.to_be_bytes());
    udp_header[2..4].copy_from_slice(&PORT_CLIENT.to_be_bytes());
    udp_header[4..6].copy_from_slice(&udp_len.to_be_bytes());
    let mut pseudo = [0u8; 12];
    pseudo[0..4].copy_from_slice(&lease.server);
    pseudo[4..8].copy_from_slice(&dst_ip);
    pseudo[9] = PROTO_UDP;
    pseudo[10..12].copy_from_slice(&udp_len.to_be_bytes());
    // Zero in this field means "no checksum", so a sum that comes out as zero
    // is sent as its other representation.
    let udp_sum = match checksum(&[&pseudo, &udp_header, &msg]) {
        0 => 0xFFFF,
        s => s,
    };
    udp_header[6..8].copy_from_slice(&udp_sum.to_be_bytes());

    let mut ip_header = [0u8; 20];
    ip_header[0] = 0x45;
    ip_header[2..4].copy_from_slice(&(20 + udp_len).to_be_bytes());
    ip_header[8] = 64; // time to live
    ip_header[9] = PROTO_UDP;
    ip_header[12..16].copy_from_slice(&lease.server);
    ip_header[16..20].copy_from_slice(&dst_ip);
    let ip_sum = checksum(&[&ip_header]);
    ip_header[10..12].copy_from_slice(&ip_sum.to_be_bytes());

    let mut out = Vec::with_capacity(ETH_LEN + 20 + 8 + msg.len());
    out.extend_from_slice(&dst_mac);
    out.extend_from_slice(&lease.server_mac);
    out.extend_from_slice(&ETHERTYPE_IPV4);
    out.extend_from_slice(&ip_header);
    out.extend_from_slice(&udp_header);
    out.extend_from_slice(&msg);
    Some(out)
}

/// Pick the usable name servers out of a `resolv.conf`.
///
/// Loopback addresses are left out. A host running a local resolver lists
/// only `127.0.0.53`, which from inside the guest is the guest itself — hand
/// that over and every lookup is refused instantly by a machine with no
/// resolver, which reads as "the network is up but nothing has a name".
pub fn resolvers_in(conf: &str) -> Vec<[u8; 4]> {
    conf.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            (words.next()? == "nameserver").then_some(())?;
            let addr: std::net::Ipv4Addr = words.next()?.parse().ok()?;
            (!addr.is_loopback() && !addr.is_unspecified()).then(|| addr.octets())
        })
        .take(3)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GUEST_MAC: [u8; 6] = [0x00, 0x1B, 0x21, 0xBE, 0xEE, 0x00];

    fn lease() -> Lease {
        Lease {
            server: [172, 20, 0, 1],
            server_mac: [0x02, 0, 0, 0, 0, 1],
            client: [172, 20, 0, 2],
            mask: [255, 255, 255, 0],
            dns: vec![[192, 168, 1, 1], [9, 9, 9, 9]],
        }
    }

    /// A request as a guest with no address sends it: from nowhere, to
    /// everyone.
    fn request(kind: u8, flags: u16, ciaddr: [u8; 4], extra: &[u8]) -> Vec<u8> {
        let mut msg = vec![0u8; BOOTP_FIXED];
        msg[0] = OP_REQUEST;
        msg[1] = 1;
        msg[2] = 6;
        msg[4..8].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        msg[10..12].copy_from_slice(&flags.to_be_bytes());
        msg[12..16].copy_from_slice(&ciaddr);
        msg[28..34].copy_from_slice(&GUEST_MAC);
        msg[236..240].copy_from_slice(&MAGIC);
        msg.extend_from_slice(&[option::MESSAGE_TYPE, 1, kind]);
        msg.extend_from_slice(extra);
        msg.push(option::END);

        let mut f = vec![0xFF; 6];
        f.extend_from_slice(&GUEST_MAC);
        f.extend_from_slice(&ETHERTYPE_IPV4);
        let mut ip = [0u8; 20];
        ip[0] = 0x45;
        ip[9] = PROTO_UDP;
        ip[16..20].copy_from_slice(&[255; 4]);
        f.extend_from_slice(&ip);
        f.extend_from_slice(&PORT_CLIENT.to_be_bytes());
        f.extend_from_slice(&PORT_SERVER.to_be_bytes());
        f.extend_from_slice(&((8 + msg.len()) as u16).to_be_bytes());
        f.extend_from_slice(&[0, 0]);
        f.extend_from_slice(&msg);
        f
    }

    fn bootp(reply: &[u8]) -> &[u8] {
        &reply[ETH_LEN + 20 + 8..]
    }

    fn kind_of(reply: &[u8]) -> u8 {
        find_option(&bootp(reply)[BOOTP_FIXED..], option::MESSAGE_TYPE).unwrap()[0]
    }

    /// The whole of what a guest needs to get onto the network, in the first
    /// answer it receives.
    #[test]
    fn a_discover_is_offered_the_address_and_the_way_out() {
        let reply = answer(&request(message::DISCOVER, 0, [0; 4], &[]), &lease()).unwrap();
        let b = bootp(&reply);
        assert_eq!(kind_of(&reply), message::OFFER);
        assert_eq!(b[0], OP_REPLY);
        assert_eq!(b[4..8], [0xDE, 0xAD, 0xBE, 0xEF], "the guest's transaction");
        assert_eq!(b[16..20], [172, 20, 0, 2], "the address offered");
        assert_eq!(b[28..34], GUEST_MAC);
        assert!(b.len() >= BOOTP_MIN, "padded to the size clients insist on");

        let opts = &b[BOOTP_FIXED..];
        assert_eq!(find_option(opts, option::SERVER_ID).unwrap(), [172, 20, 0, 1]);
        assert_eq!(find_option(opts, option::SUBNET_MASK).unwrap(), [255, 255, 255, 0]);
        assert_eq!(find_option(opts, option::ROUTER).unwrap(), [172, 20, 0, 1]);
        assert_eq!(
            find_option(opts, option::DNS).unwrap(),
            [192, 168, 1, 1, 9, 9, 9, 9],
            "every name server, in order"
        );
        assert_eq!(
            find_option(opts, option::LEASE_TIME).unwrap(),
            LEASE_SECONDS.to_be_bytes()
        );
    }

    /// A frame with a bad checksum is dropped by the guest's stack without a
    /// word, which is a DHCP server that looks exactly like no DHCP server.
    #[test]
    fn the_answer_carries_checksums_that_verify() {
        let reply = answer(&request(message::DISCOVER, 0, [0; 4], &[]), &lease()).unwrap();
        let ip = &reply[ETH_LEN..ETH_LEN + 20];
        assert_eq!(checksum(&[ip]), 0, "the IP header sums to nothing");
        assert_eq!(
            usize::from(u16::from_be_bytes([ip[2], ip[3]])),
            reply.len() - ETH_LEN,
            "and its length is the frame's"
        );

        let udp = &reply[ETH_LEN + 20..];
        let mut pseudo = [0u8; 12];
        pseudo[0..8].copy_from_slice(&ip[12..20]);
        pseudo[9] = PROTO_UDP;
        pseudo[10..12].copy_from_slice(&udp[4..6]);
        assert_eq!(checksum(&[&pseudo, udp]), 0, "and so does the datagram");
    }

    /// A guest with no address cannot be sent a frame at one. Which of the
    /// two ways round that it wants is its choice, made with one flag.
    #[test]
    fn the_answer_goes_where_the_guest_can_hear_it() {
        let quiet = answer(&request(message::DISCOVER, 0, [0; 4], &[]), &lease()).unwrap();
        assert_eq!(quiet[..6], GUEST_MAC, "to the card");
        assert_eq!(quiet[ETH_LEN + 16..ETH_LEN + 20], [172, 20, 0, 2], "at its new address");
        assert_eq!(quiet[6..12], lease().server_mac);

        let loud = answer(
            &request(message::DISCOVER, FLAG_BROADCAST, [0; 4], &[]),
            &lease(),
        )
        .unwrap();
        assert_eq!(loud[..6], [0xFF; 6], "to everyone");
        assert_eq!(loud[ETH_LEN + 16..ETH_LEN + 20], [255; 4]);
    }

    #[test]
    fn asking_for_the_offered_address_is_acknowledged() {
        let want = [option::REQUESTED_ADDRESS, 4, 172, 20, 0, 2, option::SERVER_ID, 4, 172, 20, 0, 1];
        let reply = answer(&request(message::REQUEST, 0, [0; 4], &want), &lease()).unwrap();
        assert_eq!(kind_of(&reply), message::ACK);
        assert_eq!(bootp(&reply)[16..20], [172, 20, 0, 2]);
    }

    /// Renewal: no option, the address is in the client field, and the
    /// answer goes straight back to it.
    #[test]
    fn a_renewal_is_acknowledged_at_the_address_it_came_from() {
        let reply = answer(&request(message::REQUEST, 0, [172, 20, 0, 2], &[]), &lease()).unwrap();
        assert_eq!(kind_of(&reply), message::ACK);
        assert_eq!(reply[..6], GUEST_MAC);
        assert_eq!(reply[ETH_LEN + 16..ETH_LEN + 20], [172, 20, 0, 2]);
    }

    /// A disk moved from another machine boots asking for the address it had
    /// there. It has to be told no, out loud, or it keeps asking.
    #[test]
    fn asking_for_an_address_from_elsewhere_is_refused() {
        let want = [option::REQUESTED_ADDRESS, 4, 192, 168, 1, 77];
        let reply = answer(&request(message::REQUEST, 0, [0; 4], &want), &lease()).unwrap();
        assert_eq!(kind_of(&reply), message::NAK);
        assert_eq!(reply[..6], [0xFF; 6], "broadcast: the guest has no address to hear it at");
        let opts = &bootp(&reply)[BOOTP_FIXED..];
        assert!(find_option(opts, option::ROUTER).is_none(), "and a refusal configures nothing");
    }

    #[test]
    fn a_request_meant_for_another_server_is_left_alone() {
        let want = [option::REQUESTED_ADDRESS, 4, 172, 20, 0, 2, option::SERVER_ID, 4, 10, 0, 0, 1];
        assert!(answer(&request(message::REQUEST, 0, [0; 4], &want), &lease()).is_none());
    }

    /// A guest with a static address still asks for the name servers.
    #[test]
    fn an_inform_gets_the_settings_and_no_lease() {
        let reply = answer(&request(message::INFORM, 0, [172, 20, 0, 9], &[]), &lease()).unwrap();
        assert_eq!(kind_of(&reply), message::ACK);
        let b = bootp(&reply);
        assert_eq!(b[16..20], [0; 4], "no address is given");
        let opts = &b[BOOTP_FIXED..];
        assert!(find_option(opts, option::LEASE_TIME).is_none());
        assert!(find_option(opts, option::DNS).is_some());
        assert_eq!(reply[ETH_LEN + 16..ETH_LEN + 20], [172, 20, 0, 9]);
    }

    /// Everything that is not a DHCP request has to pass through untouched,
    /// including things that are nearly one.
    #[test]
    fn other_traffic_is_not_answered() {
        let l = lease();
        assert!(answer(&[], &l).is_none());
        assert!(answer(&[0u8; 60], &l).is_none(), "a runt");

        let mut arp = request(message::DISCOVER, 0, [0; 4], &[]);
        arp[12..14].copy_from_slice(&[0x08, 0x06]);
        assert!(answer(&arp, &l).is_none());

        let mut dns = request(message::DISCOVER, 0, [0; 4], &[]);
        dns[ETH_LEN + 20 + 2..ETH_LEN + 20 + 4].copy_from_slice(&53u16.to_be_bytes());
        assert!(answer(&dns, &l).is_none());

        let mut reply = request(message::DISCOVER, 0, [0; 4], &[]);
        reply[ETH_LEN + 20 + 8] = OP_REPLY;
        assert!(answer(&reply, &l).is_none(), "a server's answer is not a question");

        let mut cut = request(message::DISCOVER, 0, [0; 4], &[]);
        cut.truncate(ETH_LEN + 20 + 8 + 100);
        assert!(answer(&cut, &l).is_none(), "truncated");
    }

    #[test]
    fn a_local_resolver_is_not_handed_to_the_guest() {
        let conf = "# comment\nnameserver 127.0.0.53\nnameserver 192.168.1.1\n\
                    nameserver fe80::1\noptions edns0\nnameserver 1.1.1.1\nsearch lan\n";
        assert_eq!(resolvers_in(conf), vec![[192, 168, 1, 1], [1, 1, 1, 1]]);
        assert!(resolvers_in("nameserver 127.0.0.53\n").is_empty());
    }
}
