//! Measured boot: what every image is extended into the TPM as, before it
//! runs. Grows into the TCG2 protocol and its event log.

use crate::efi::DevicePath;
use beemu_uefi::pe;

pub fn measure_image(_file: &[u8], _img: &pe::Image, _base: u64, _path: *mut DevicePath) {}
