//! The TPM with its real engine behind it.
//!
//! Skipped on a host without `swtpm`, where the machine runs with a TPM that
//! fails every command and says why at start-up.

use beemu_devices::tpm::{self, log, swtpm::Swtpm, Backend, Engine, Identity, Tpm};
use beemu_mem::Mmio;

fn have_swtpm() -> bool {
    std::process::Command::new("swtpm")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn scratch() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("beemu-swtpm-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// A TPM made from nothing, measured as the machine measures it, then asked
/// through its registers who made it and what its PCRs hold.
#[test]
fn a_new_tpm_is_made_measured_and_answers_as_the_boards() {
    if !have_swtpm() {
        eprintln!("swtpm is not installed; skipping");
        return;
    }
    let dir = scratch();
    let mut engine = Swtpm::start(&dir).expect("an engine");
    assert!(dir.join("tpm2-00.permall").exists(), "the TPM was manufactured");

    let measured = log::measure_boot(&mut engine, &[0xEA; 4096], "1410").expect("measured");
    assert!(measured.bytes().len() > 300);

    // PCR_Read of PCR 0 in the SHA-256 bank: not zero, since it was measured.
    let read = [
        0x80, 0x01, 0, 0, 0, 20, 0, 0, 0x01, 0x7E, // PCR_Read
        0, 0, 0, 1, 0, 0x0B, 3, 1, 0, 0, // one selection: sha256, PCR 0
    ];
    let r = engine.execute(&read).unwrap();
    assert_eq!(tpm::response_code(&r), 0);
    assert_ne!(&r[r.len() - 32..], &[0u8; 32], "PCR 0 holds the measurements");

    // And through the interface, with the engine on its own thread.
    let mut device = Tpm::new(Some(Engine::spawn(Box::new(engine))), Identity::intel_ptt());
    device.mmio_write(0x08, 4, 1); // request the locality
    device.mmio_write(0x40, 4, 1); // ready
    let command: [u8; 22] = [
        0x80, 0x01, 0, 0, 0, 22, 0, 0, 0x01, 0x7A, 0, 0, 0, 6, 0, 0, 0x01, 0x05, 0, 0, 0, 1,
    ];
    for (i, b) in command.iter().enumerate() {
        device.mmio_write(0x80 + i as u64, 1, u64::from(*b));
    }
    device.mmio_write(0x4C, 4, 1);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while device.mmio_read(0x4C, 4) & 1 != 0 {
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let response: Vec<u8> = (0..27).map(|i| device.mmio_read(0x80 + i, 1) as u8).collect();
    assert_eq!(tpm::response_code(&response), 0);
    assert_eq!(&response[19..23], &[0, 0, 0x01, 0x05], "TPM_PT_MANUFACTURER");
    assert_eq!(&response[23..27], b"INTC", "the board's TPM, not a software one");

    tpm::swtpm::power_off();
    let _ = std::fs::remove_dir_all(&dir);
}
