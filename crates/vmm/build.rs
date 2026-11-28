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

/// The UEFI firmware: the image, built for bare metal by a cargo of its own,
/// and the reset stub that puts it in memory.
///
/// A second cargo is how a crate gets built for a different target from the
/// one around it. It gets a target directory of its own — sharing this
/// build's would have it wait on a lock this build is holding — and none of
/// this build's flags, which are for the host.
fn build_uefi() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let crate_dir = manifest.join("../uefi");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for watched in ["src", "reset.asm", "Cargo.toml"] {
        println!("cargo:rerun-if-changed={}", crate_dir.join(watched).display());
    }

    let target_dir = out.join("uefi-target");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let status = Command::new(cargo)
        .args([
            "build",
            "--release",
            "--package",
            "beemu-uefi",
            "--bin",
            "firmware",
            "--features",
            "image",
            "--target",
            "x86_64-unknown-none",
        ])
        .arg("--target-dir")
        .arg(&target_dir)
        .current_dir(&crate_dir)
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_BUILD_TARGET")
        .env_remove("CARGO_TARGET_DIR")
        // Segments on page boundaries, so the pages reported as runtime code
        // hold nothing that is written and the ones reported as data hold
        // no code.
        .env(
            "CARGO_ENCODED_RUSTFLAGS",
            "-Clink-arg=-zseparate-loadable-segments",
        )
        .status()
        .expect("cargo, to build the UEFI firmware");
    assert!(
        status.success(),
        "the UEFI firmware did not build (it needs `rustup target add x86_64-unknown-none`)"
    );
    let elf = std::fs::read(target_dir.join("x86_64-unknown-none/release/firmware"))
        .expect("the linked firmware");
    let packed = beemu_uefi::pack::pack(&elf).expect("a firmware image the stub can load");
    assert!(
        (packed.len() as u64)
            < beemu_uefi::layout::RESET_OFFSET - beemu_uefi::layout::IMAGE_OFFSET,
        "the firmware image has outgrown its part of the flash"
    );
    std::fs::write(out.join("uefi.img"), packed).unwrap();

    let reset = out.join("uefi-reset.bin");
    let status = Command::new("nasm")
        .args(["-f", "bin", "-o"])
        .arg(&reset)
        .arg(crate_dir.join("reset.asm"))
        .status()
        .expect("nasm not found on PATH (apt-get install nasm)");
    assert!(status.success(), "nasm failed to assemble the UEFI reset stub");
    assert_eq!(
        std::fs::metadata(&reset).unwrap().len(),
        beemu_uefi::layout::RESET_LEN,
        "the reset stub is the last page of flash, exactly"
    );
}

fn main() {
    build_uefi();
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
