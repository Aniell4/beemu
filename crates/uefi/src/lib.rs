//! beemu's UEFI firmware.
//!
//! This library is the part of the firmware that does not need a machine
//! under it, so it is built and tested on the host as well: the memory map,
//! PE images, FAT, partition tables, and the layout the VMM and the firmware
//! agree on. The firmware image (`src/image`) links it for bare metal.

#![no_std]

extern crate alloc;
#[cfg(test)]
extern crate std;

/// A device that could not be read or written. What went wrong is the
/// device's to say; what reaches here is only that it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoError;

pub mod asn1;
pub mod authenticode;
pub mod crc32;
pub mod display;
pub mod rsa;
pub mod fat;
pub mod guid;
pub mod layout;
pub mod memmap;
pub mod pack;
pub mod part;
pub mod pe;
pub mod sha256;
pub mod tcg;
