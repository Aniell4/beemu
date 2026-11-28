//! DER, the encoding certificates and signatures are written in: enough of
//! it to walk an X.509 certificate and a PKCS #7 signature.

/// One element: its tag, its contents, and the whole encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Der<'a> {
    pub tag: u8,
    pub body: &'a [u8],
    pub whole: &'a [u8],
}

pub const SEQUENCE: u8 = 0x30;
pub const SET: u8 = 0x31;
pub const INTEGER: u8 = 0x02;
pub const BIT_STRING: u8 = 0x03;
pub const OCTET_STRING: u8 = 0x04;
pub const OID: u8 = 0x06;

/// The element at the start of `b`, and what follows it.
pub fn read(b: &[u8]) -> Option<(Der<'_>, &[u8])> {
    let tag = *b.first()?;
    let first = *b.get(1)? as usize;
    let (len, head) = if first < 0x80 {
        (first, 2)
    } else {
        let n = first & 0x7F;
        if n == 0 || n > 4 {
            return None;
        }
        let mut len = 0usize;
        for i in 0..n {
            len = len << 8 | *b.get(2 + i)? as usize;
        }
        (len, 2 + n)
    };
    let end = head.checked_add(len)?;
    let body = b.get(head..end)?;
    Some((
        Der {
            tag,
            body,
            whole: &b[..end],
        },
        &b[end..],
    ))
}

impl<'a> Der<'a> {
    /// The elements inside a constructed one.
    pub fn children(&self) -> Children<'a> {
        Children(self.body)
    }

    /// The first child, if it has the tag.
    pub fn expect(b: &'a [u8], tag: u8) -> Option<(Der<'a>, &'a [u8])> {
        let (d, rest) = read(b)?;
        (d.tag == tag).then_some((d, rest))
    }

    /// An unsigned integer's magnitude, without the sign byte DER puts in
    /// front of one whose top bit is set.
    pub fn unsigned(&self) -> &'a [u8] {
        let mut b = self.body;
        while b.len() > 1 && b[0] == 0 {
            b = &b[1..];
        }
        b
    }
}

pub struct Children<'a>(&'a [u8]);

impl<'a> Iterator for Children<'a> {
    type Item = Der<'a>;
    fn next(&mut self) -> Option<Der<'a>> {
        if self.0.is_empty() {
            return None;
        }
        let (d, rest) = read(self.0)?;
        self.0 = rest;
        Some(d)
    }
}

/// Object identifiers this firmware recognises, in their encoded form.
pub mod oid {
    pub const SIGNED_DATA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x07, 0x02];
    pub const SPC_INDIRECT_DATA: &[u8] = &[0x2B, 0x06, 0x01, 0x04, 0x01, 0x82, 0x37, 0x02, 0x01, 0x04];
    pub const MESSAGE_DIGEST: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x04];
    pub const SHA256: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01];
    pub const SHA256_WITH_RSA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x0B];
    pub const RSA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x01];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_and_long_lengths() {
        let (d, rest) = read(&[0x04, 0x02, 0xAA, 0xBB, 0xCC]).unwrap();
        assert_eq!(d.tag, OCTET_STRING);
        assert_eq!(d.body, &[0xAA, 0xBB]);
        assert_eq!(rest, &[0xCC]);
        let mut long = alloc::vec![0x04, 0x81, 0x80];
        long.extend_from_slice(&[7u8; 0x80]);
        let (d, rest) = read(&long).unwrap();
        assert_eq!(d.body.len(), 0x80);
        assert!(rest.is_empty());
        // Truncated: not an element.
        assert!(read(&[0x04, 0x05, 1, 2]).is_none());
    }

    #[test]
    fn children_and_integers() {
        let seq = [0x30, 0x06, 0x02, 0x01, 0x05, 0x02, 0x01, 0x80];
        let (d, _) = read(&seq).unwrap();
        let kids: alloc::vec::Vec<_> = d.children().collect();
        assert_eq!(kids.len(), 2);
        assert_eq!(kids[0].unsigned(), &[5]);
        let (padded, _) = read(&[0x02, 0x02, 0x00, 0x80]).unwrap();
        assert_eq!(padded.unsigned(), &[0x80]);
    }
}
