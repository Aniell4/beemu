//! An encoder for AML, the bytecode ACPI's DSDT is written in.
//!
//! The DSDT is a program, not a table. An operating system loads it and runs
//! it to find out what the machine is made of — which is why it cannot be
//! faked with a fixed blob: the contents have to agree with the machine this
//! particular run assembled, down to the interrupt each device was given.
//!
//! So this builds the bytecode. Everything here emits exactly the bytes the
//! specification describes and nothing else; the shapes are named after the
//! source constructs (`device`, `name`, `method`) so that the DSDT next door
//! reads like the ASL it corresponds to.

/// Opcodes, from the AML grammar.
mod op {
    pub const ZERO: u8 = 0x00;
    pub const ONE: u8 = 0x01;
    pub const NAME: u8 = 0x08;
    pub const BYTE_PREFIX: u8 = 0x0A;
    pub const WORD_PREFIX: u8 = 0x0B;
    pub const DWORD_PREFIX: u8 = 0x0C;
    pub const STRING_PREFIX: u8 = 0x0D;
    pub const QWORD_PREFIX: u8 = 0x0E;
    pub const SCOPE: u8 = 0x10;
    pub const BUFFER: u8 = 0x11;
    pub const PACKAGE: u8 = 0x12;
    pub const METHOD: u8 = 0x14;
    pub const EXT_PREFIX: u8 = 0x5B;
    pub const EXT_OP_REGION: u8 = 0x80;
    pub const EXT_FIELD: u8 = 0x81;
    pub const EXT_DEVICE: u8 = 0x82;
    pub const EXT_PROCESSOR: u8 = 0x83;
    pub const ARG0: u8 = 0x68;
    pub const LEQUAL: u8 = 0x93;
    pub const IF: u8 = 0xA0;
    pub const RETURN: u8 = 0xA4;
}

/// A run of AML being assembled.
#[derive(Default, Clone)]
pub struct Aml(Vec<u8>);

impl Aml {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn push(&mut self, byte: u8) {
        self.0.push(byte);
    }

    pub fn extend(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    /// Append another run, consuming it.
    pub fn append(&mut self, other: Aml) {
        self.0.extend_from_slice(&other.0);
    }
}

/// A package length: the size of what follows, including the length itself.
///
/// The encoding is the fiddliest part of AML. The top two bits of the first
/// byte say how many extra bytes follow; when there are none the remaining six
/// bits are the whole length, and when there are, the first byte carries only
/// four bits and the rest come afterwards, low byte first. Getting this wrong
/// does not produce a parse error — it produces a table that describes a
/// different machine than the one intended.
fn pkg_length(len: usize) -> Vec<u8> {
    // The length counts its own encoding, so the encoding's size has to be
    // known before it can be written. One byte covers up to 63 total.
    let total = len + 1;
    if total <= 0x3F {
        return vec![total as u8];
    }
    let total = len + 2;
    if total <= 0xFFF {
        return vec![0x40 | (total & 0x0F) as u8, (total >> 4) as u8];
    }
    let total = len + 3;
    if total <= 0xF_FFFF {
        return vec![
            0x80 | (total & 0x0F) as u8,
            (total >> 4) as u8,
            (total >> 12) as u8,
        ];
    }
    let total = len + 4;
    vec![
        0xC0 | (total & 0x0F) as u8,
        (total >> 4) as u8,
        (total >> 12) as u8,
        (total >> 20) as u8,
    ]
}

/// Wrap `body` in an opcode and its package length.
fn pkg(opcode: &[u8], body: &[u8]) -> Aml {
    let mut out = Vec::from(opcode);
    out.extend(pkg_length(body.len()));
    out.extend_from_slice(body);
    Aml(out)
}

/// A name, as AML spells them.
///
/// Every segment is four characters, padded with underscores; a leading `\`
/// makes it absolute and each leading `^` climbs a level. More than one
/// segment needs a prefix saying how many there are, which is the part that is
/// easy to forget and produces a namespace with the devices in the wrong place
/// rather than an error.
pub fn name_string(name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut rest = name;

    if let Some(stripped) = rest.strip_prefix('\\') {
        out.push(b'\\');
        rest = stripped;
    }
    while let Some(stripped) = rest.strip_prefix('^') {
        out.push(b'^');
        rest = stripped;
    }

    let segs: Vec<&str> = if rest.is_empty() {
        Vec::new()
    } else {
        rest.split('.').collect()
    };

    match segs.len() {
        0 => out.push(op::ZERO), // a null name
        1 => {}
        2 => out.push(0x2E), // DualNamePrefix
        n => {
            out.push(0x2F); // MultiNamePrefix
            out.push(n as u8);
        }
    }
    for seg in segs {
        let mut four = [b'_'; 4];
        for (i, c) in seg.bytes().take(4).enumerate() {
            four[i] = c;
        }
        out.extend_from_slice(&four);
    }
    out
}

/// An integer, in the narrowest form that holds it.
///
/// Zero and one have opcodes of their own; everything else takes a prefix and
/// its bytes. Emitting a wider form than needed is legal and wasteful, but
/// emitting a narrower one silently truncates.
pub fn int(value: u64) -> Aml {
    let mut out = Vec::new();
    match value {
        0 => out.push(op::ZERO),
        1 => out.push(op::ONE),
        v if v <= 0xFF => {
            out.push(op::BYTE_PREFIX);
            out.push(v as u8);
        }
        v if v <= 0xFFFF => {
            out.push(op::WORD_PREFIX);
            out.extend_from_slice(&(v as u16).to_le_bytes());
        }
        v if v <= 0xFFFF_FFFF => {
            out.push(op::DWORD_PREFIX);
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        v => {
            out.push(op::QWORD_PREFIX);
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Aml(out)
}

/// A string constant, terminated as C does it.
pub fn string(s: &str) -> Aml {
    let mut out = vec![op::STRING_PREFIX];
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    Aml(out)
}

/// A reference to something already named.
pub fn name_ref(path: &str) -> Aml {
    Aml(name_string(path))
}

/// `Name(path, value)`.
pub fn name(path: &str, value: Aml) -> Aml {
    let mut out = vec![op::NAME];
    out.extend(name_string(path));
    out.extend_from_slice(value.bytes());
    Aml(out)
}

/// `Scope(path) { ... }`.
pub fn scope(path: &str, body: Aml) -> Aml {
    let mut inner = name_string(path);
    inner.extend_from_slice(body.bytes());
    pkg(&[op::SCOPE], &inner)
}

/// `Device(path) { ... }`.
pub fn device(path: &str, body: Aml) -> Aml {
    let mut inner = name_string(path);
    inner.extend_from_slice(body.bytes());
    pkg(&[op::EXT_PREFIX, op::EXT_DEVICE], &inner)
}

/// `Processor(path, id, 0, 0) {}`: a processor, with no processor control
/// block.
///
/// The older of the two ways to declare one, and the one the firmware of
/// this kind of board uses. It carries the identifier the MADT gives the same
/// processor, which is how the two are matched up.
pub fn processor(path: &str, id: u8) -> Aml {
    let mut inner = name_string(path);
    inner.push(id);
    inner.extend_from_slice(&0u32.to_le_bytes()); // no control block
    inner.push(0);
    pkg(&[op::EXT_PREFIX, op::EXT_PROCESSOR], &inner)
}

/// `Method(path, args) { ... }`, always serialised.
///
/// Serialising costs nothing here — nothing runs concurrently — and a method
/// that is not serialised may be re-entered, which for the ones below would
/// mean answering a question about the machine while already answering it.
pub fn method(path: &str, args: u8, body: Aml) -> Aml {
    let mut inner = name_string(path);
    inner.push(args & 0x07 | 0x08); // serialised, sync level zero
    inner.extend_from_slice(body.bytes());
    pkg(&[op::METHOD], &inner)
}

/// `Return(value)`.
pub fn ret(value: Aml) -> Aml {
    let mut out = vec![op::RETURN];
    out.extend_from_slice(value.bytes());
    Aml(out)
}

/// `ArgN`: one of the method's arguments.
pub fn arg(n: u8) -> Aml {
    assert!(n < 7, "a method has at most seven arguments");
    Aml(vec![op::ARG0 + n])
}

/// `LEqual(a, b)`: true when the two are equal, buffers included.
pub fn lequal(a: Aml, b: Aml) -> Aml {
    let mut out = vec![op::LEQUAL];
    out.extend_from_slice(a.bytes());
    out.extend_from_slice(b.bytes());
    Aml(out)
}

/// `If(predicate) { ... }`.
pub fn if_(predicate: Aml, body: Aml) -> Aml {
    let mut inner = predicate.into_bytes();
    inner.extend_from_slice(body.bytes());
    pkg(&[op::IF], &inner)
}

/// `ToUUID("...")`: a UUID as the sixteen-byte buffer `_DSM` compares its
/// first argument with.
///
/// The first three fields are stored little-endian and the last two as
/// written, which is the mixed order every UUID in ACPI uses — and a `_DSM`
/// whose UUID came out in plain order answers nobody, without complaint.
pub fn uuid(text: &str) -> Aml {
    let hex: Vec<u8> = text
        .split('-')
        .flat_map(|field| {
            let bytes: Vec<u8> = (0..field.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&field[i..i + 2], 16).expect("a hexadecimal UUID"))
                .collect();
            bytes
        })
        .collect();
    assert_eq!(hex.len(), 16, "a UUID is sixteen bytes");
    let mut out = Vec::with_capacity(16);
    out.extend(hex[0..4].iter().rev());
    out.extend(hex[4..6].iter().rev());
    out.extend(hex[6..8].iter().rev());
    out.extend_from_slice(&hex[8..16]);
    buffer(&out)
}

/// `Package() { ... }`.
pub fn package(items: Vec<Aml>) -> Aml {
    let mut inner = vec![items.len() as u8];
    for item in items {
        inner.extend_from_slice(item.bytes());
    }
    pkg(&[op::PACKAGE], &inner)
}

/// `Buffer() { ... }` around raw bytes.
pub fn buffer(data: &[u8]) -> Aml {
    let mut inner = int(data.len() as u64).into_bytes();
    inner.extend_from_slice(data);
    pkg(&[op::BUFFER], &inner)
}

/// An EISA identifier, as `_HID` wants it.
///
/// Three letters and four hexadecimal digits, packed into a dword that is then
/// stored big-endian — the one place in ACPI where byte order flips, and a
/// reliable source of devices that never bind because their identifier came
/// out reversed.
pub fn eisa_id(id: &str) -> Aml {
    let b = id.as_bytes();
    assert_eq!(b.len(), 7, "an EISA id is three letters and four digits");
    let letter = |c: u8| u32::from(c - b'A' + 1) & 0x1F;
    let digit = |c: u8| match c {
        b'0'..=b'9' => u32::from(c - b'0'),
        b'A'..=b'F' => u32::from(c - b'A') + 10,
        b'a'..=b'f' => u32::from(c - b'a') + 10,
        _ => panic!("an EISA id ends in four hexadecimal digits"),
    };
    let packed = (letter(b[0]) << 26)
        | (letter(b[1]) << 21)
        | (letter(b[2]) << 16)
        | (digit(b[3]) << 12)
        | (digit(b[4]) << 8)
        | (digit(b[5]) << 4)
        | digit(b[6]);
    // Stored as a dword whose bytes read in the order the identifier does.
    Aml(
        [op::DWORD_PREFIX]
            .into_iter()
            .chain(packed.to_be_bytes())
            .collect(),
    )
}

/// `OperationRegion(name, SystemIO, base, len)`.
pub fn operation_region_io(path: &str, base: u16, len: u16) -> Aml {
    let mut out = vec![op::EXT_PREFIX, op::EXT_OP_REGION];
    out.extend(name_string(path));
    out.push(0x01); // SystemIO
    out.extend_from_slice(int(u64::from(base)).bytes());
    out.extend_from_slice(int(u64::from(len)).bytes());
    Aml(out)
}

/// One entry of a `Field`: a name and how many bits it takes, or a gap.
pub enum FieldEntry<'a> {
    /// A named run of bits.
    Named(&'a str, u32),
    /// Bits that are skipped over.
    Reserved(u32),
}

/// `Field(region, ByteAcc, NoLock, Preserve) { ... }`.
pub fn field(region: &str, entries: &[FieldEntry]) -> Aml {
    let mut inner = name_string(region);
    inner.push(0x01); // ByteAcc, NoLock, Preserve
    for entry in entries {
        let (name, bits) = match entry {
            FieldEntry::Named(n, b) => (Some(*n), *b),
            FieldEntry::Reserved(b) => (None, *b),
        };
        match name {
            Some(n) => {
                let mut four = [b'_'; 4];
                for (i, c) in n.bytes().take(4).enumerate() {
                    four[i] = c;
                }
                inner.extend_from_slice(&four);
            }
            None => inner.push(0x00), // the reserved-field marker
        }
        inner.extend(pkg_length_raw(bits as usize));
    }
    pkg(&[op::EXT_PREFIX, op::EXT_FIELD], &inner)
}

/// A field's bit count, which uses the package-length encoding but counts only
/// the value rather than the encoding as well.
fn pkg_length_raw(len: usize) -> Vec<u8> {
    if len <= 0x3F {
        vec![len as u8]
    } else if len <= 0xFFF {
        vec![0x40 | (len & 0x0F) as u8, (len >> 4) as u8]
    } else if len <= 0xF_FFFF {
        vec![
            0x80 | (len & 0x0F) as u8,
            (len >> 4) as u8,
            (len >> 12) as u8,
        ]
    } else {
        vec![
            0xC0 | (len & 0x0F) as u8,
            (len >> 4) as u8,
            (len >> 12) as u8,
            (len >> 20) as u8,
        ]
    }
}

/// Resource descriptors, which is what `_CRS` returns.
///
/// These are not AML: they are a byte format of their own that lives inside a
/// buffer, describing the addresses and interrupts a device occupies. An
/// operating system builds its resource map out of them and refuses to start a
/// driver whose device claims something already taken, so a descriptor that
/// says the wrong thing takes a working device offline.
pub mod resource {
    /// A whole template, closed off with its end tag.
    #[derive(Default)]
    pub struct Template(Vec<u8>);

    impl Template {
        pub fn new() -> Self {
            Self(Vec::new())
        }

        /// Bus numbers, as a PCI root bridge reports them.
        pub fn word_bus(mut self, min: u16, max: u16) -> Self {
            self.word(0x02, 0, min, max, 0, max - min + 1);
            self
        }

        /// A window of I/O space forwarded to the bus below.
        pub fn word_io(mut self, min: u16, max: u16, translation: u16) -> Self {
            self.word(0x01, 0x03, min, max, translation, max - min + 1);
            self
        }

        /// A window of memory space forwarded to the bus below.
        pub fn dword_memory(mut self, min: u32, max: u32) -> Self {
            let len = max - min + 1;
            self.0.push(0x87); // DWORD address space descriptor
            self.0.extend_from_slice(&23u16.to_le_bytes());
            self.0.push(0x00); // memory
            self.0.push(0x0C); // subtractive-decode-free: min/max fixed
            self.0.push(0x03); // read-write, non-cacheable
            for v in [0u32, min, max, 0, len] {
                self.0.extend_from_slice(&v.to_le_bytes());
            }
            self
        }

        /// A fixed run of I/O ports a device occupies.
        pub fn io(mut self, base: u16, len: u8) -> Self {
            self.0.push(0x47); // I/O port descriptor, 16-bit decode
            self.0.push(0x01);
            self.0.extend_from_slice(&base.to_le_bytes());
            self.0.extend_from_slice(&base.to_le_bytes());
            self.0.push(0x01); // alignment
            self.0.push(len);
            self
        }

        /// Fixed memory, as the local APIC and its friends occupy.
        pub fn memory32_fixed(mut self, base: u32, len: u32) -> Self {
            self.0.push(0x86); // 32-bit fixed memory range
            self.0.extend_from_slice(&9u16.to_le_bytes());
            self.0.push(0x01); // writable
            self.0.extend_from_slice(&base.to_le_bytes());
            self.0.extend_from_slice(&len.to_le_bytes());
            self
        }

        /// One or more interrupt lines, edge-triggered and active high — the
        /// shape of every legacy ISA interrupt.
        pub fn irq(mut self, lines: &[u8]) -> Self {
            let mut mask: u16 = 0;
            for &l in lines {
                mask |= 1 << l;
            }
            self.0.push(0x22); // IRQ descriptor, two bytes of mask
            self.0.extend_from_slice(&mask.to_le_bytes());
            self
        }

        /// Direct memory access channels.
        pub fn dma(mut self, channels: &[u8]) -> Self {
            let mut mask: u8 = 0;
            for &c in channels {
                mask |= 1 << c;
            }
            self.0.push(0x2A);
            self.0.push(mask);
            self.0.push(0x00); // compatibility mode, 8-bit
            self
        }

        /// Close the template and hand back the bytes, end tag and all.
        pub fn build(mut self) -> Vec<u8> {
            self.0.push(0x79); // end tag
            // The checksum makes the whole descriptor sum to zero. Zero is
            // also accepted as "not checked", but computing it is free.
            let sum = self.0.iter().fold(0u8, |a, &b| a.wrapping_add(b));
            self.0.push(sum.wrapping_neg());
            self.0
        }

        fn word(&mut self, kind: u8, flags: u8, min: u16, max: u16, xlat: u16, len: u16) {
            self.0.push(0x88); // WORD address space descriptor
            self.0.extend_from_slice(&13u16.to_le_bytes());
            self.0.push(kind);
            self.0.push(0x0C); // min and max are fixed, subtractive decode
            self.0.push(flags);
            for v in [0u16, min, max, xlat, len] {
                self.0.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The package length counts its own encoding. An off-by-one here shifts
    /// everything after it and the table describes a different machine.
    #[test]
    fn package_lengths_include_themselves() {
        assert_eq!(pkg_length(0), vec![1]);
        assert_eq!(pkg_length(0x3E), vec![0x3F]);
        // 0x3F would need 0x40 in one byte, which does not fit six bits.
        assert_eq!(pkg_length(0x3F), vec![0x41, 0x04]);
        let long = pkg_length(0x1000);
        assert_eq!(long.len(), 3);
        assert_eq!(long[0] & 0xC0, 0x80);
    }

    /// Names are four characters a segment, and more than one segment needs a
    /// prefix that says how many.
    #[test]
    fn names_are_padded_and_counted() {
        assert_eq!(name_string("PCI0"), b"PCI0");
        assert_eq!(name_string("_SB"), b"_SB_");
        assert_eq!(name_string("\\_SB.PCI0"), b"\\\x2E_SB_PCI0");
        assert_eq!(
            name_string("\\_SB.PCI0.ISA"),
            b"\\\x2F\x03_SB_PCI0ISA_".to_vec()
        );
    }

    /// An EISA identifier reads in order when the dword is laid out, which
    /// means the packed value is stored the other way round from every other
    /// integer in the table.
    #[test]
    fn eisa_ids_read_in_order() {
        // PNP0A03, the PCI root bridge: the value every firmware emits.
        let aml = eisa_id("PNP0A03");
        assert_eq!(aml.bytes(), &[0x0C, 0x41, 0xD0, 0x0A, 0x03]);
    }

    /// A resource template ends with a tag and a checksum that takes the whole
    /// descriptor to zero.
    #[test]
    fn resource_templates_are_closed_and_summed() {
        let bytes = resource::Template::new().io(0x60, 1).build();
        assert_eq!(bytes[bytes.len() - 2], 0x79, "the end tag");
        assert_eq!(bytes.iter().fold(0u8, |a, &b| a.wrapping_add(b)), 0);
    }

    /// Integers take the narrowest form that holds them, and zero and one have
    /// opcodes rather than values.
    /// The mixed byte order ACPI stores UUIDs in, checked against the bytes
    /// a board's firmware has for the Physical Presence Interface.
    #[test]
    fn a_uuid_is_stored_in_acpis_mixed_order() {
        let b = uuid("3dddfaa6-361b-4eb4-a424-8d10089d1653");
        assert_eq!(
            &b.bytes()[4..],
            &[
                0xA6, 0xFA, 0xDD, 0x3D, 0x1B, 0x36, 0xB4, 0x4E, 0xA4, 0x24, 0x8D, 0x10, 0x08,
                0x9D, 0x16, 0x53
            ]
        );
        assert_eq!(&b.bytes()[..4], &[0x11, 0x13, 0x0A, 0x10], "a sixteen-byte buffer");
    }

    #[test]
    fn a_condition_wraps_its_test_and_its_body() {
        let x = if_(lequal(arg(2), int(1)), ret(int(0)));
        assert_eq!(x.bytes(), &[0xA0, 0x06, 0x93, 0x6A, 0x01, 0xA4, 0x00]);
    }

    #[test]
    fn integers_are_encoded_narrowly() {
        assert_eq!(int(0).bytes(), &[0x00]);
        assert_eq!(int(1).bytes(), &[0x01]);
        assert_eq!(int(2).bytes(), &[0x0A, 0x02]);
        assert_eq!(int(0x1234).bytes(), &[0x0B, 0x34, 0x12]);
        assert_eq!(int(0x1234_5678).bytes(), &[0x0C, 0x78, 0x56, 0x34, 0x12]);
        assert_eq!(int(1 << 40).bytes()[0], 0x0E);
    }

    /// A device is an extended opcode, a length, a name and then its body —
    /// and the length has to cover everything after itself.
    #[test]
    fn a_device_wraps_its_body() {
        let d = device("PCI0", name("_UID", int(0)));
        assert_eq!(d.bytes()[0..2], [0x5B, 0x82]);
        // Opcode and package-length byte are not counted by the length; the
        // rest of the run is.
        let len = d.bytes()[2] as usize;
        assert_eq!(len, d.bytes().len() - 2);
    }
}
