//! Does the TAP backend actually reach the host's network stack?
//!
//! Skipped, not failed, where the interface cannot be created — a machine
//! without `/dev/net/tun`, or without the privileges to make one, is not a
//! broken build. The point of the test is that when it *can* be created, a
//! frame written by the guest side is a frame the kernel sees.

use beemu_devices::tap::Tap;

#[test]
fn a_frame_written_reaches_the_host_interface() {
    let name = "beemutest0";
    let tap = match Tap::open(name) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("skipping: no TAP available ({e})");
            return;
        }
    };
    assert_eq!(tap.name(), name);

    // A minimal broadcast frame: destination, source, and an EtherType of
    // our own choosing. Nothing will answer it; what is being checked is
    // that the kernel accepts it rather than that anything replies.
    let mut frame = Vec::new();
    frame.extend_from_slice(&[0xFF; 6]); // broadcast
    frame.extend_from_slice(&[0x52, 0x54, 0x00, 0x12, 0x34, 0x56]); // our MAC
    frame.extend_from_slice(&[0x88, 0xB5]); // an EtherType reserved for local use
    frame.extend_from_slice(b"beemu");
    frame.resize(60, 0); // the minimum an Ethernet frame may be

    let sent = tap.send(&frame).expect("the interface takes a frame");
    assert_eq!(sent, frame.len(), "the whole frame went");

    // Reading back is allowed to find nothing: whether anything is queued
    // depends on what else is on the link. It must not fail.
    match tap.recv(&mut [0u8; 2048]) {
        Ok(_) => {}
        Err(e) => panic!("receiving should never fail, got {e}"),
    }

    // Tidy up: the interface was made for this test.
    let _ = std::process::Command::new("ip")
        .args(["link", "del", name])
        .status();
}
