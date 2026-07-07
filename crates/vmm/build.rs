// Assemble the Phase-0 boot sector from source so the firmware is always built
// from its checked-in .S file. Requires nasm on PATH.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let src = PathBuf::from(&manifest).join("firmware/mbr/hello.S");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("hello.bin");

    println!("cargo:rerun-if-changed={}", src.display());

    let status = Command::new("nasm")
        .args(["-f", "bin", "-o"])
        .arg(&out)
        .arg(&src)
        .status()
        .expect("nasm not found on PATH (apt-get install nasm)");
    assert!(status.success(), "nasm failed to assemble hello.S");
}
