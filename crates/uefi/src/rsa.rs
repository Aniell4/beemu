//! RSA signature verification: PKCS #1 v1.5 with SHA-256, which is what
//! signs every certificate and every image in the Secure Boot chain.
//!
//! Only verification, so only the public operation — a modular
//! exponentiation by a small exponent — done with Montgomery multiplication
//! on 64-bit limbs.

use alloc::vec;
use alloc::vec::Vec;

/// Big-endian bytes to little-endian limbs, `len` of them.
fn limbs(be: &[u8], len: usize) -> Vec<u64> {
    let mut out = vec![0u64; len];
    for (i, &b) in be.iter().rev().enumerate() {
        out[i / 8] |= (b as u64) << ((i % 8) * 8);
    }
    out
}

fn to_bytes(l: &[u64], len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for i in 0..len {
        out[len - 1 - i] = (l[i / 8] >> ((i % 8) * 8)) as u8;
    }
    out
}

/// a >= b, both the same length.
fn ge(a: &[u64], b: &[u64]) -> bool {
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

fn sub_in_place(a: &mut [u64], b: &[u64]) {
    let mut borrow = 0u64;
    for i in 0..a.len() {
        let (x, o1) = a[i].overflowing_sub(b[i]);
        let (y, o2) = x.overflowing_sub(borrow);
        a[i] = y;
        borrow = (o1 || o2) as u64;
    }
}

struct Modulus {
    n: Vec<u64>,
    /// -n⁻¹ mod 2⁶⁴.
    n0inv: u64,
    /// R² mod n, R = 2^(64·len).
    r2: Vec<u64>,
}

impl Modulus {
    fn new(n: Vec<u64>) -> Option<Self> {
        if n[0] & 1 == 0 {
            return None;
        }
        // Newton's iteration doubles the correct bits each step: six steps
        // from one correct bit is sixty-four.
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n[0].wrapping_mul(inv)));
        }
        let l = n.len();
        // R² mod n by doubling one, 2·64·len times, reducing as it goes.
        let mut r = vec![0u64; l];
        r[0] = 1;
        for _ in 0..2 * 64 * l {
            let top = r[l - 1] >> 63;
            for i in (1..l).rev() {
                r[i] = r[i] << 1 | r[i - 1] >> 63;
            }
            r[0] <<= 1;
            if top == 1 || ge(&r, &n) {
                sub_in_place(&mut r, &n);
            }
        }
        Some(Modulus {
            n0inv: inv.wrapping_neg(),
            r2: r,
            n,
        })
    }

    /// a·b·R⁻¹ mod n.
    fn mul(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let l = self.n.len();
        let n = &self.n;
        let mut t = vec![0u64; l + 2];
        for &bi in &b[..l] {
            let mut c: u128 = 0;
            for j in 0..l {
                let x = t[j] as u128 + a[j] as u128 * bi as u128 + c;
                t[j] = x as u64;
                c = x >> 64;
            }
            let x = t[l] as u128 + c;
            t[l] = x as u64;
            t[l + 1] = (x >> 64) as u64;
            let m = t[0].wrapping_mul(self.n0inv);
            let x = t[0] as u128 + m as u128 * n[0] as u128;
            let mut c = x >> 64;
            for j in 1..l {
                let x = t[j] as u128 + m as u128 * n[j] as u128 + c;
                t[j - 1] = x as u64;
                c = x >> 64;
            }
            let x = t[l] as u128 + c;
            t[l - 1] = x as u64;
            t[l] = t[l + 1] + (x >> 64) as u64;
            t[l + 1] = 0;
        }
        let mut r = t[..l].to_vec();
        if t[l] != 0 || ge(&r, n) {
            sub_in_place(&mut r, n);
        }
        r
    }

    fn pow(&self, base: &[u64], e: &[u8]) -> Vec<u64> {
        let l = self.n.len();
        let mut one = vec![0u64; l];
        one[0] = 1;
        let b = self.mul(base, &self.r2);
        let mut acc = self.mul(&one, &self.r2);
        for &byte in e {
            for bit in (0..8).rev() {
                acc = self.mul(&acc, &acc);
                if byte >> bit & 1 == 1 {
                    acc = self.mul(&acc, &b);
                }
            }
        }
        self.mul(&acc, &one)
    }
}

/// The DigestInfo a SHA-256 signature wraps its digest in.
const SHA256_DIGEST_INFO: [u8; 19] = [
    0x30, 0x31, 0x30, 0x0D, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05,
    0x00, 0x04, 0x20,
];

/// Whether `signature` is the PKCS #1 v1.5 signature of `digest` under the
/// key (`modulus`, `exponent`), all big-endian.
pub fn verify_sha256(modulus: &[u8], exponent: &[u8], signature: &[u8], digest: &[u8; 32]) -> bool {
    let modulus = {
        let mut m = modulus;
        while m.len() > 1 && m[0] == 0 {
            m = &m[1..];
        }
        m
    };
    let k = modulus.len();
    if !(64..=1024).contains(&k) || signature.len() > k || exponent.is_empty() {
        return false;
    }
    let l = k.div_ceil(8);
    let n = limbs(modulus, l);
    let s = limbs(signature, l);
    if ge(&s, &n) {
        return false;
    }
    let Some(m) = Modulus::new(n) else {
        return false;
    };
    let em = to_bytes(&m.pow(&s, exponent), k);
    let mut want = vec![0xFFu8; k];
    want[0] = 0;
    want[1] = 1;
    let t = k - 19 - 32;
    want[t - 1] = 0;
    want[t..t + 19].copy_from_slice(&SHA256_DIGEST_INFO);
    want[t + 19..].copy_from_slice(digest);
    em == want
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_numbers_come_out_as_by_hand() {
        // 2^65537 mod a 512-bit odd modulus, against a plain square-and-
        // multiply with a schoolbook reduction would be long; instead check
        // the algebra: x^1 = x and (x^2)·R·R⁻¹ round trips.
        let mut nb = vec![0xFFu8; 64];
        nb[63] = 0xC5;
        let n = limbs(&nb, 8);
        let m = Modulus::new(n.clone()).unwrap();
        let x = limbs(&[0x12, 0x34, 0x56], 8);
        assert_eq!(m.pow(&x, &[1]), x);
        // x^2 for a small x is just the square.
        assert_eq!(m.pow(&x, &[2]), limbs(&(0x123456u64 * 0x123456).to_be_bytes(), 8));
        // x^3.
        let cube = 0x123456u128 * 0x123456 * 0x123456;
        assert_eq!(m.pow(&x, &[3]), limbs(&cube.to_be_bytes(), 8));
    }

    /// A signature made by openssl, when the host has it, checked here.
    #[test]
    fn an_openssl_signature_verifies() {
        use std::process::Command;
        let dir = std::env::temp_dir().join(std::format!("beemu-rsa-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let key = dir.join("k.pem");
        let msg = dir.join("m");
        let sig = dir.join("s");
        std::fs::write(&msg, b"measured and signed").unwrap();
        let ok = Command::new("openssl")
            .args(["genrsa", "-out", key.to_str().unwrap(), "2048"])
            .output()
            .is_ok_and(|o| o.status.success())
            && Command::new("openssl")
                .args(["dgst", "-sha256", "-sign", key.to_str().unwrap(), "-out", sig.to_str().unwrap(), msg.to_str().unwrap()])
                .output()
                .is_ok_and(|o| o.status.success());
        if !ok {
            std::eprintln!("skipping: no openssl");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let out = Command::new("openssl")
            .args(["rsa", "-in", key.to_str().unwrap(), "-noout", "-modulus"])
            .output()
            .unwrap();
        let text = std::string::String::from_utf8(out.stdout).unwrap();
        let hex = text.trim().trim_start_matches("Modulus=");
        let modulus: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
            .collect();
        let signature = std::fs::read(&sig).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let digest = crate::sha256::sha256(b"measured and signed");
        assert!(verify_sha256(&modulus, &[1, 0, 1], &signature, &digest));
        let mut wrong = digest;
        wrong[0] ^= 1;
        assert!(!verify_sha256(&modulus, &[1, 0, 1], &signature, &wrong));
        let mut bad = signature.clone();
        bad[100] ^= 1;
        assert!(!verify_sha256(&modulus, &[1, 0, 1], &bad, &digest));
    }
}
