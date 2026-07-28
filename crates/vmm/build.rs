// Assemble boot sectors from source so firmware is always built from checked-in
// .S files. Requires nasm on PATH.

use std::path::PathBuf;
use std::process::Command;

fn assemble(src: &str, out_name: &str) {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let src_path = PathBuf::from(&manifest).join("firmware/mbr").join(src);
    let out_path = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join(out_name);

    println!("cargo:rerun-if-changed={}", src_path.display());

    let status = Command::new("nasm")
        .args(["-f", "bin", "-o"])
        .arg(&out_path)
        .arg(&src_path)
        .status()
        .expect("nasm not found on PATH (apt-get install nasm)");
    assert!(status.success(), "nasm failed to assemble {src}");
}

/// The guest firmware, which is real 16-bit x86 code the guest executes
/// rather than anything the emulator interprets on its behalf. Built from
/// source like the boot sectors: a blob nobody can diff is how firmware bugs
/// hide.
fn assemble_bios() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let src_path = PathBuf::from(&manifest).join("firmware/bios.asm");
    let out_path = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("bios.bin");

    println!("cargo:rerun-if-changed={}", src_path.display());

    let status = Command::new("nasm")
        .args(["-f", "bin", "-o"])
        .arg(&out_path)
        .arg(&src_path)
        .status()
        .expect("nasm not found on PATH (apt-get install nasm)");
    assert!(status.success(), "nasm failed to assemble the firmware");

    let len = std::fs::metadata(&out_path).expect("assembled firmware").len();
    assert_eq!(
        len, 0x1_0000,
        "the firmware must fill its 64 KiB segment exactly: the reset vector \
         sits at the very top of it, and the VMM loads it at 0xF0000"
    );
}

fn main() {
    assemble("hello.S", "hello.bin");
    assemble("phase1.S", "phase1.bin");
    assemble("phase2.S", "phase2.bin");
    assemble("phase3.S", "phase3.bin");
    assemble_bios();

    // Expose the firmware output directory so integration tests can locate
    // the assembled .bin files at compile time.
    let out_dir = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rustc-env=BEEMU_FIRMWARE_OUT={out_dir}");
}
