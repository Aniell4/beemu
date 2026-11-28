//! The first serial port, for the firmware's own account of what it is
//! doing. Silent unless the machine was started with firmware debugging on:
//! a board's firmware does not talk on COM1, and a guest that reads the port
//! back should hear what it would hear from one.

use crate::arch::{inb, outb};
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, Ordering};

const COM1: u16 = 0x3F8;
static ENABLED: AtomicBool = AtomicBool::new(false);

pub fn init(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
    if !enabled {
        return;
    }
    outb(COM1 + 1, 0x00);
    outb(COM1 + 3, 0x80);
    outb(COM1, 0x01);
    outb(COM1 + 1, 0x00);
    outb(COM1 + 3, 0x03);
    outb(COM1 + 2, 0xC7);
    outb(COM1 + 4, 0x03);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

fn put(b: u8) {
    let mut spins = 0u32;
    while inb(COM1 + 5) & 0x20 == 0 && spins < 100_000 {
        spins += 1;
    }
    outb(COM1, b);
}

struct Port;
impl Write for Port {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            if b == b'\n' {
                put(b'\r');
            }
            put(b);
        }
        Ok(())
    }
}

pub fn print(args: fmt::Arguments) {
    if enabled() {
        let _ = Port.write_fmt(args);
    }
}

/// Whatever the setting: for the one message that matters on a dead machine.
pub fn force(args: fmt::Arguments) {
    let _ = Port.write_fmt(args);
}

#[macro_export]
macro_rules! log {
    ($($t:tt)*) => {
        $crate::serial::print(format_args!("beemu-uefi: {}\n", format_args!($($t)*)))
    };
}
