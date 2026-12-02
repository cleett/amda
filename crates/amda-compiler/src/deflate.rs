//! Clean-room pure-Rust RFC 1951 DEFLATE, RFC 1950 Zlib, and RFC 1952 Gzip codecs.

use crate::error::CompileError;

/// Maximum decompressed fatbin payload size (256 MiB) to guard against malformed inputs.
const MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

/// RFC 1951 §3.2.7 code-length alphabet permutation order.
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Length base values for literal/length symbols `257..=285` (RFC 1951 §3.2.5).
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// Extra bits for literal/length symbols `257..=285` (RFC 1951 §3.2.5).
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Distance base values for distance symbols `0..=29` (RFC 1951 §3.2.5).
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// Extra bits for distance symbols `0..=29` (RFC 1951 §3.2.5).
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u8,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.bit_cnt <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u8, CompileError> {
        if self.bit_cnt == 0 {
            if self.byte_pos >= self.data.len() {
                return Err(CompileError::InvalidFatbin(
                    "unexpected end of DEFLATE bitstream".to_owned(),
                ));
            }
            self.refill();
        }
        let bit = (self.bit_buf & 1) as u8;
        self.bit_buf >>= 1;
        self.bit_cnt -= 1;
        Ok(bit)
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, CompileError> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_cnt < n {
            self.refill();
            if self.bit_cnt < n {
                return Err(CompileError::InvalidFatbin(
                    "unexpected end of DEFLATE bitstream".to_owned(),
                ));
            }
        }
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn bytes_consumed(&self) -> usize {
        self.byte_pos - usize::from(self.bit_cnt / 8)
    }

    fn read_aligned_bytes(&mut self, len: usize) -> Result<&'a [u8], CompileError> {
        self.align_to_byte();
        let start = self.bytes_consumed();
        let end = start
            .checked_add(len)
            .ok_or_else(|| CompileError::InvalidFatbin("DEFLATE stored length overflow".to_owned()))?;
        let slice = self.data.get(start..end).ok_or_else(|| {
            CompileError::InvalidFatbin("truncated DEFLATE stored block".to_owned())
        })?;
        self.byte_pos = end;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        Ok(slice)
    }
}

struct CanonicalHuffman {
    counts: [u16; 16],
    symbols: [u16; 288],
    has_any: bool,
}

impl CanonicalHuffman {
    fn from_lengths(lengths: &[u8]) -> Result<Self, CompileError> {
        if lengths.len() > 288 {
            return Err(CompileError::InvalidFatbin(
                "DEFLATE Huffman alphabet exceeds 288 symbols".to_owned(),
            ));
        }
        let mut counts = [0u16; 16];
        let mut total_syms = 0usize;
        for &len in lengths {
            if len > 15 {
                return Err(CompileError::InvalidFatbin(
                    "DEFLATE Huffman code length exceeds 15".to_owned(),
                ));
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
                total_syms += 1;
            }
        }

        if total_syms == 0 {
            return Ok(Self {
                counts,
                symbols: [0; 288],
                has_any: false,
            });
        }

        // Verify tree is not oversubscribed (Kraft inequality).
        let mut left = 1i32;
        for &cnt in &counts[1..] {
            left = (left << 1) - i32::from(cnt);
            if left < 0 {
                return Err(CompileError::InvalidFatbin(
                    "oversubscribed DEFLATE Huffman tree".to_owned(),
                ));
            }
        }

        let mut offsets = [0usize; 16];
        for bits in 1..15 {
            offsets[bits + 1] = offsets[bits] + usize::from(counts[bits]);
        }

        let mut symbols = [0u16; 288];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let slot = offsets[usize::from(len)];
                symbols[slot] = sym as u16;
                offsets[usize::from(len)] += 1;
            }
        }

        Ok(Self {
            counts,
            symbols,
            has_any: true,
        })
    }

    fn fixed_lit_len() -> Result<Self, CompileError> {
        let mut lengths = [0u8; 288];
        lengths[0..=143].fill(8);
        lengths[144..=255].fill(9);
        lengths[256..=279].fill(7);
        lengths[280..=287].fill(8);
        Self::from_lengths(&lengths)
    }

    fn fixed_dist() -> Result<Self, CompileError> {
        let lengths = [5u8; 32];
        Self::from_lengths(&lengths)
    }

    #[inline]
    fn decode(&self, bits: &mut BitReader<'_>) -> Result<u16, CompileError> {
        if !self.has_any {
            return Err(CompileError::InvalidFatbin(
                "attempted to decode from empty DEFLATE Huffman tree".to_owned(),
            ));
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=15 {
            code |= i32::from(bits.read_bit()?);
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(CompileError::InvalidFatbin(
            "unmatched code in DEFLATE Huffman stream".to_owned(),
        ))
    }
}

/// Decompresses a raw RFC 1951 DEFLATE stream, returning `(output, consumed_bytes)`.
pub(crate) fn decompress_deflate_with_consumed(
    src: &[u8],
) -> Result<(Vec<u8>, usize), CompileError> {
    let mut bits = BitReader::new(src);
    let mut out = Vec::new();

    loop {
        let bfinal = bits.read_bit()?;
        let btype = bits.read_bits(2)?;

        match btype {
            0 => {
                let hdr = bits.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len ^ nlen) != 0xFFFF {
                    return Err(CompileError::InvalidFatbin(
                        "DEFLATE stored block LEN/NLEN mismatch".to_owned(),
                    ));
                }
                let payload = bits.read_aligned_bytes(usize::from(len))?;
                if out.len().saturating_add(payload.len()) > MAX_DECOMPRESSED_BYTES {
                    return Err(CompileError::InvalidFatbin(
                        "DEFLATE output exceeds maximum allowed size".to_owned(),
                    ));
                }
                out.extend_from_slice(payload);
            }
            1 => {
                let lit_table = CanonicalHuffman::fixed_lit_len()?;
                let dist_table = CanonicalHuffman::fixed_dist()?;
                decode_huffman_block(&mut bits, &lit_table, &dist_table, &mut out)?;
            }
            2 => {
                let hlit = bits.read_bits(5)? as usize + 257;
                let hdist = bits.read_bits(5)? as usize + 1;
                let hclen = bits.read_bits(4)? as usize + 4;
                if hlit > 286 || hdist > 32 {
                    return Err(CompileError::InvalidFatbin(
                        "invalid DEFLATE HLIT/HDIST count".to_owned(),
                    ));
                }

                let mut cl_lengths = [0u8; 19];
                for &ord in CL_ORDER.iter().take(hclen) {
                    cl_lengths[ord] = bits.read_bits(3)? as u8;
                }
                let cl_table = CanonicalHuffman::from_lengths(&cl_lengths)?;

                let total_codes = hlit + hdist;
                let mut lengths = Vec::with_capacity(total_codes);
                while lengths.len() < total_codes {
                    let sym = cl_table.decode(&mut bits)?;
                    match sym {
                        0..=15 => lengths.push(sym as u8),
                        16 => {
                            let prev = *lengths.last().ok_or_else(|| {
                                CompileError::InvalidFatbin(
                                    "DEFLATE code length 16 at start of table".to_owned(),
                                )
                            })?;
                            let repeat = bits.read_bits(2)? as usize + 3;
                            if lengths.len() + repeat > total_codes {
                                return Err(CompileError::InvalidFatbin(
                                    "DEFLATE code length 16 repeat overflow".to_owned(),
                                ));
                            }
                            lengths.resize(lengths.len() + repeat, prev);
                        }
                        17 => {
                            let repeat = bits.read_bits(3)? as usize + 3;
                            if lengths.len() + repeat > total_codes {
                                return Err(CompileError::InvalidFatbin(
                                    "DEFLATE code length 17 repeat overflow".to_owned(),
                                ));
                            }
                            lengths.resize(lengths.len() + repeat, 0);
                        }
                        18 => {
                            let repeat = bits.read_bits(7)? as usize + 11;
                            if lengths.len() + repeat > total_codes {
                                return Err(CompileError::InvalidFatbin(
                                    "DEFLATE code length 18 repeat overflow".to_owned(),
                                ));
                            }
                            lengths.resize(lengths.len() + repeat, 0);
                        }
                        _ => {
                            return Err(CompileError::InvalidFatbin(
                                "invalid DEFLATE code-length symbol".to_owned(),
                            ));
                        }
                    }
                }

                if lengths.get(256).copied().unwrap_or(0) == 0 {
                    return Err(CompileError::InvalidFatbin(
                        "DEFLATE dynamic Huffman block missing EOB symbol 256".to_owned(),
                    ));
                }

                let lit_table = CanonicalHuffman::from_lengths(&lengths[..hlit])?;
                let dist_table = CanonicalHuffman::from_lengths(&lengths[hlit..])?;
                decode_huffman_block(&mut bits, &lit_table, &dist_table, &mut out)?;
            }
            _ => {
                return Err(CompileError::InvalidFatbin(
                    "reserved DEFLATE block type 3".to_owned(),
                ));
            }
        }

        if bfinal != 0 {
            break;
        }
    }

    bits.align_to_byte();
    Ok((out, bits.bytes_consumed()))
}

fn decode_huffman_block(
    bits: &mut BitReader<'_>,
    lit_table: &CanonicalHuffman,
    dist_table: &CanonicalHuffman,
    out: &mut Vec<u8>,
) -> Result<(), CompileError> {
    loop {
        let sym = lit_table.decode(bits)?;
        match sym {
            0..=255 => {
                if out.len() >= MAX_DECOMPRESSED_BYTES {
                    return Err(CompileError::InvalidFatbin(
                        "DEFLATE output exceeds maximum allowed size".to_owned(),
                    ));
                }
                out.push(sym as u8);
            }
            256 => break,
            257..=285 => {
                let l_idx = usize::from(sym - 257);
                let length = usize::from(LEN_BASE[l_idx])
                    + bits.read_bits(LEN_EXTRA[l_idx])? as usize;

                let dist_sym = usize::from(dist_table.decode(bits)?);
                if dist_sym >= 30 {
                    return Err(CompileError::InvalidFatbin(format!(
                        "invalid DEFLATE distance symbol {dist_sym}"
                    )));
                }
                let distance = usize::from(DIST_BASE[dist_sym])
                    + bits.read_bits(DIST_EXTRA[dist_sym])? as usize;

                if distance == 0 || distance > out.len() {
                    return Err(CompileError::InvalidFatbin(format!(
                        "DEFLATE LZ77 distance {distance} exceeds window size {}",
                        out.len()
                    )));
                }
                if out.len().saturating_add(length) > MAX_DECOMPRESSED_BYTES {
                    return Err(CompileError::InvalidFatbin(
                        "DEFLATE match exceeds maximum allowed size".to_owned(),
                    ));
                }

                for _ in 0..length {
                    let b = out[out.len() - distance];
                    out.push(b);
                }
            }
            _ => {
                return Err(CompileError::InvalidFatbin(format!(
                    "invalid DEFLATE literal/length symbol {sym}"
                )));
            }
        }
    }
    Ok(())
}

/// Decompresses a raw RFC 1951 DEFLATE stream.
pub fn decompress_deflate(src: &[u8]) -> Result<Vec<u8>, CompileError> {
    Ok(decompress_deflate_with_consumed(src)?.0)
}

/// Computes the RFC 1950 Adler-32 checksum of `data`.
pub fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Computes the RFC 1952 IEEE 802.3 CRC-32 checksum of `data`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Decompresses an RFC 1950 Zlib-wrapped DEFLATE stream (verifying `CMF`/`FLG` and Adler-32).
pub fn decompress_zlib(src: &[u8]) -> Result<Vec<u8>, CompileError> {
    if src.len() < 6 {
        return Err(CompileError::InvalidFatbin(
            "truncated Zlib stream".to_owned(),
        ));
    }
    let cmf = src[0];
    let flg = src[1];
    let cm = cmf & 0x0F;
    let cinfo = cmf >> 4;
    let check = (u16::from(cmf) << 8) | u16::from(flg);
    if cm != 8 || cinfo > 7 || !check.is_multiple_of(31) {
        return Err(CompileError::InvalidFatbin(
            "invalid Zlib CMF/FLG header".to_owned(),
        ));
    }
    if (flg & 0x20) != 0 {
        return Err(CompileError::InvalidFatbin(
            "Zlib preset dictionary (FDICT) is unsupported in fatbin".to_owned(),
        ));
    }

    let (out, consumed) = decompress_deflate_with_consumed(&src[2..])?;
    let adler_off = 2 + consumed;
    let trailer = src.get(adler_off..adler_off + 4).ok_or_else(|| {
        CompileError::InvalidFatbin("truncated Zlib Adler-32 trailer".to_owned())
    })?;
    let expected = u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let actual = adler32(&out);
    if actual != expected {
        return Err(CompileError::InvalidFatbin(format!(
            "Zlib Adler-32 checksum mismatch: got 0x{actual:08x}, expected 0x{expected:08x}"
        )));
    }
    Ok(out)
}

/// Decompresses an RFC 1952 Gzip stream (supporting single or concatenated members).
pub fn decompress_gzip(src: &[u8]) -> Result<Vec<u8>, CompileError> {
    if src.len() < 18 {
        return Err(CompileError::InvalidFatbin(
            "truncated Gzip stream".to_owned(),
        ));
    }

    let mut pos = 0usize;
    let mut total_out = Vec::new();

    while pos < src.len() {
        // Fatbin payloads are 8-byte aligned and may carry trailing zero pad bytes.
        if pos > 0 && src[pos..].iter().all(|&b| b == 0) {
            break;
        }
        let hdr = src.get(pos..pos + 10).ok_or_else(|| {
            CompileError::InvalidFatbin("truncated Gzip member header".to_owned())
        })?;
        if hdr[0] != 0x1F || hdr[1] != 0x8B || hdr[2] != 8 {
            return Err(CompileError::InvalidFatbin(
                "invalid Gzip magic or compression method".to_owned(),
            ));
        }
        let flg = hdr[3];
        if (flg & 0xE0) != 0 {
            return Err(CompileError::InvalidFatbin(
                "reserved Gzip header flags set".to_owned(),
            ));
        }
        pos += 10;

        // FEXTRA
        if (flg & 0x04) != 0 {
            let xlen_bytes = src.get(pos..pos + 2).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated Gzip FEXTRA length".to_owned())
            })?;
            let xlen = usize::from(u16::from_le_bytes([xlen_bytes[0], xlen_bytes[1]]));
            pos = pos
                .checked_add(2 + xlen)
                .filter(|&end| end <= src.len())
                .ok_or_else(|| CompileError::InvalidFatbin("truncated Gzip FEXTRA".to_owned()))?;
        }

        // FNAME
        if (flg & 0x08) != 0 {
            let nul_rel = src[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| CompileError::InvalidFatbin("unterminated Gzip FNAME".to_owned()))?;
            pos += nul_rel + 1;
        }

        // FCOMMENT
        if (flg & 0x10) != 0 {
            let nul_rel = src[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| {
                    CompileError::InvalidFatbin("unterminated Gzip FCOMMENT".to_owned())
                })?;
            pos += nul_rel + 1;
        }

        // FHCRC
        if (flg & 0x02) != 0 {
            if pos + 2 > src.len() {
                return Err(CompileError::InvalidFatbin(
                    "truncated Gzip FHCRC".to_owned(),
                ));
            }
            pos += 2;
        }

        let (member_out, consumed) = decompress_deflate_with_consumed(&src[pos..])?;
        pos += consumed;

        let trailer = src.get(pos..pos + 8).ok_or_else(|| {
            CompileError::InvalidFatbin("truncated Gzip trailer".to_owned())
        })?;
        let expected_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
        let expected_isize = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
        pos += 8;

        let actual_crc = crc32_ieee(&member_out);
        if actual_crc != expected_crc {
            return Err(CompileError::InvalidFatbin(format!(
                "Gzip CRC-32 mismatch: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}"
            )));
        }
        if (member_out.len() as u32) != expected_isize {
            return Err(CompileError::InvalidFatbin(format!(
                "Gzip ISIZE mismatch: got {}, expected {expected_isize}",
                member_out.len()
            )));
        }

        if total_out.len().saturating_add(member_out.len()) > MAX_DECOMPRESSED_BYTES {
            return Err(CompileError::InvalidFatbin(
                "Gzip output exceeds maximum allowed size".to_owned(),
            ));
        }
        total_out.extend_from_slice(&member_out);
    }

    Ok(total_out)
}

// ============================================================================
// Clean-Room DEFLATE / Zlib / Gzip Encoders (for Fatbin Packaging & Tests)
// ============================================================================

#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u8,
}

impl BitWriter {
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        if n == 0 {
            return;
        }
        let mask = if n >= 32 { u64::MAX } else { (1u64 << n) - 1 };
        self.bit_buf |= (u64::from(val) & mask) << self.bit_cnt;
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.bytes.push(self.bit_buf as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }

    fn write_huff_code(&mut self, code: u16, len: u8) {
        let rev = code.reverse_bits() >> (16 - len);
        self.write_bits_lsb(u32::from(rev), len);
    }

    fn align_to_byte(&mut self) {
        if self.bit_cnt > 0 {
            self.bytes.push(self.bit_buf as u8);
            self.bit_buf = 0;
            self.bit_cnt = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_to_byte();
        self.bytes
    }
}

#[derive(Clone, Copy)]
enum LzToken {
    Lit(u8),
    Match { len: u16, dist: u16 },
}

fn tokenize_lz77(data: &[u8]) -> Vec<LzToken> {
    const HASH_BITS: usize = 13;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut head = [usize::MAX; HASH_SIZE];
    let mut tokens = Vec::with_capacity(data.len());
    let mut pos = 0usize;

    while pos < data.len() {
        if pos + 3 <= data.len() {
            let h = (((usize::from(data[pos]) << 16)
                | (usize::from(data[pos + 1]) << 8)
                | usize::from(data[pos + 2]))
                .wrapping_mul(0x1E35_A7BD)
                >> (32 - HASH_BITS))
                & (HASH_SIZE - 1);
            let prev = head[h];
            head[h] = pos;

            if prev != usize::MAX && pos > prev && (pos - prev) <= 32768 {
                let max_len = (data.len() - pos).min(258);
                let mut mlen = 0usize;
                while mlen < max_len && data[prev + mlen] == data[pos + mlen] {
                    mlen += 1;
                }
                if mlen >= 3 {
                    tokens.push(LzToken::Match {
                        len: mlen as u16,
                        dist: (pos - prev) as u16,
                    });
                    for step in 1..mlen {
                        if pos + step + 3 <= data.len() {
                            let sh = (((usize::from(data[pos + step]) << 16)
                                | (usize::from(data[pos + step + 1]) << 8)
                                | usize::from(data[pos + step + 2]))
                                .wrapping_mul(0x1E35_A7BD)
                                >> (32 - HASH_BITS))
                                & (HASH_SIZE - 1);
                            head[sh] = pos + step;
                        }
                    }
                    pos += mlen;
                    continue;
                }
            }
        }
        tokens.push(LzToken::Lit(data[pos]));
        pos += 1;
    }

    tokens
}

fn encode_length_sym(len: u16) -> (u16, u8, u32) {
    for idx in (0..LEN_BASE.len()).rev() {
        if len >= LEN_BASE[idx] {
            return (
                257 + idx as u16,
                LEN_EXTRA[idx],
                u32::from(len - LEN_BASE[idx]),
            );
        }
    }
    (257, 0, 0)
}

fn encode_dist_sym(dist: u16) -> (u16, u8, u32) {
    for idx in (0..DIST_BASE.len()).rev() {
        if dist >= DIST_BASE[idx] {
            return (
                idx as u16,
                DIST_EXTRA[idx],
                u32::from(dist - DIST_BASE[idx]),
            );
        }
    }
    (0, 0, 0)
}

fn canonical_codes_from_lengths(lengths: &[u8]) -> Vec<u16> {
    let mut counts = [0u16; 16];
    for &l in lengths {
        if l > 0 {
            counts[usize::from(l)] += 1;
        }
    }
    let mut next_code = [0u16; 16];
    let mut code = 0u16;
    for bits in 1..=15 {
        code = (code + counts[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = vec![0u16; lengths.len()];
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            codes[sym] = next_code[usize::from(l)];
            next_code[usize::from(l)] += 1;
        }
    }
    codes
}

fn build_limited_lengths(freqs: &[u32], max_bits: u8) -> Vec<u8> {
    let mut active: Vec<(u32, usize)> = freqs
        .iter()
        .copied()
        .enumerate()
        .filter(|&( _, f)| f > 0)
        .map(|(i, f)| (f, i))
        .collect();

    let mut lengths = vec![0u8; freqs.len()];
    if active.is_empty() {
        return lengths;
    }
    if active.len() == 1 {
        lengths[active[0].1] = 1;
        return lengths;
    }

    // Build standard binary Huffman tree using a simple node array.
    #[derive(Clone, Copy)]
    struct Node {
        freq: u64,
        sym: Option<usize>,
        left: Option<usize>,
        right: Option<usize>,
    }

    let mut nodes: Vec<Node> = active
        .iter()
        .map(|&(f, sym)| Node {
            freq: u64::from(f),
            sym: Some(sym),
            left: None,
            right: None,
        })
        .collect();
    let mut pool: Vec<usize> = (0..nodes.len()).collect();

    while pool.len() > 1 {
        pool.sort_by_key(|&idx| (std::cmp::Reverse(nodes[idx].freq), std::cmp::Reverse(idx)));
        let a = pool.pop().unwrap_or(0);
        let b = pool.pop().unwrap_or(0);
        let parent = nodes.len();
        nodes.push(Node {
            freq: nodes[a].freq + nodes[b].freq,
            sym: None,
            left: Some(a),
            right: Some(b),
        });
        pool.push(parent);
    }

    let mut stack = vec![(pool[0], 0u8)];
    while let Some((idx, depth)) = stack.pop() {
        let node = nodes[idx];
        if let Some(sym) = node.sym {
            lengths[sym] = depth.clamp(1, max_bits);
        } else {
            if let Some(l) = node.left {
                stack.push((l, depth.saturating_add(1)));
            }
            if let Some(r) = node.right {
                stack.push((r, depth.saturating_add(1)));
            }
        }
    }

    // Enforce Kraft equality (`sum 2^(max_bits - len) == 2^max_bits`) when clamping occurred.
    let target_kraft = 1u32 << max_bits;
    let mut kraft: u32 = active
        .iter()
        .map(|&(_, sym)| 1u32 << (max_bits - lengths[sym]))
        .sum();

    // Sort active symbols from least frequent to most frequent for lengthening.
    active.sort_by_key(|&(f, sym)| (f, sym));
    while kraft > target_kraft {
        for &(_, sym) in &active {
            if lengths[sym] < max_bits {
                let old_w = 1u32 << (max_bits - lengths[sym]);
                lengths[sym] += 1;
                kraft -= old_w / 2;
                if kraft <= target_kraft {
                    break;
                }
            }
        }
    }
    while kraft < target_kraft {
        for &(_, sym) in active.iter().rev() {
            if lengths[sym] > 1 {
                let add_w = 1u32 << (max_bits - lengths[sym]);
                if kraft + add_w <= target_kraft {
                    lengths[sym] -= 1;
                    kraft += add_w;
                    if kraft == target_kraft {
                        break;
                    }
                }
            }
        }
    }

    lengths
}

/// Encodes `data` as raw RFC 1951 stored blocks (`BTYPE = 00`).
pub fn compress_deflate_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + (data.len() / 65535 + 1) * 5);
    if data.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
        return out;
    }
    let chunks: Vec<&[u8]> = data.chunks(65535).collect();
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == chunks.len();
        out.push(u8::from(is_last));
        let len = chunk.len() as u16;
        let nlen = !len;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

/// Encodes `data` as a raw RFC 1951 fixed-Huffman + LZ77 block (`BTYPE = 01`).
pub fn compress_deflate_fixed(data: &[u8]) -> Vec<u8> {
    let tokens = tokenize_lz77(data);
    let mut lit_lens = [0u8; 288];
    lit_lens[0..=143].fill(8);
    lit_lens[144..=255].fill(9);
    lit_lens[256..=279].fill(7);
    lit_lens[280..=287].fill(8);
    let lit_codes = canonical_codes_from_lengths(&lit_lens);
    let dist_lens = [5u8; 32];
    let dist_codes = canonical_codes_from_lengths(&dist_lens);

    let mut bw = BitWriter::default();
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    for tok in tokens {
        match tok {
            LzToken::Lit(b) => {
                let s = usize::from(b);
                bw.write_huff_code(lit_codes[s], lit_lens[s]);
            }
            LzToken::Match { len, dist } => {
                let (lsym, lextra, lbits) = encode_length_sym(len);
                bw.write_huff_code(lit_codes[usize::from(lsym)], lit_lens[usize::from(lsym)]);
                bw.write_bits_lsb(lbits, lextra);

                let (dsym, dextra, dbits) = encode_dist_sym(dist);
                bw.write_huff_code(dist_codes[usize::from(dsym)], dist_lens[usize::from(dsym)]);
                bw.write_bits_lsb(dbits, dextra);
            }
        }
    }
    bw.write_huff_code(lit_codes[256], lit_lens[256]);
    bw.finish()
}

/// Encodes `data` as a raw RFC 1951 dynamic-Huffman + LZ77 block (`BTYPE = 10`).
pub fn compress_deflate_dynamic(data: &[u8]) -> Vec<u8> {
    let tokens = tokenize_lz77(data);
    let mut lit_freqs = [0u32; 286];
    let mut dist_freqs = [0u32; 30];
    lit_freqs[256] = 1; // EOB

    for &tok in &tokens {
        match tok {
            LzToken::Lit(b) => lit_freqs[usize::from(b)] += 1,
            LzToken::Match { len, dist } => {
                let (lsym, _, _) = encode_length_sym(len);
                let (dsym, _, _) = encode_dist_sym(dist);
                lit_freqs[usize::from(lsym)] += 1;
                dist_freqs[usize::from(dsym)] += 1;
            }
        }
    }
    if dist_freqs.iter().all(|&f| f == 0) {
        dist_freqs[0] = 1;
    }

    let lit_lens = build_limited_lengths(&lit_freqs, 15);
    let dist_lens = build_limited_lengths(&dist_freqs, 15);
    let lit_codes = canonical_codes_from_lengths(&lit_lens);
    let dist_codes = canonical_codes_from_lengths(&dist_lens);

    let mut hlit = 286usize;
    while hlit > 257 && lit_lens[hlit - 1] == 0 {
        hlit -= 1;
    }
    let mut hdist = 30usize;
    while hdist > 1 && dist_lens[hdist - 1] == 0 {
        hdist -= 1;
    }

    let mut combined = Vec::with_capacity(hlit + hdist);
    combined.extend_from_slice(&lit_lens[..hlit]);
    combined.extend_from_slice(&dist_lens[..hdist]);

    // RLE-encode `combined` using symbols 0..=18 (including 16, 17, 18).
    #[derive(Clone, Copy)]
    struct ClOp {
        sym: u8,
        extra_bits: u8,
        extra_val: u32,
    }
    let mut cl_ops = Vec::with_capacity(combined.len());
    let mut cl_freqs = [0u32; 19];
    let mut i = 0usize;
    while i < combined.len() {
        let cur = combined[i];
        let mut run = 1usize;
        while i + run < combined.len() && combined[i + run] == cur {
            run += 1;
        }
        if cur == 0 {
            while run >= 11 {
                let chunk = run.min(138);
                cl_ops.push(ClOp {
                    sym: 18,
                    extra_bits: 7,
                    extra_val: (chunk - 11) as u32,
                });
                cl_freqs[18] += 1;
                run -= chunk;
                i += chunk;
            }
            if run >= 3 {
                let chunk = run.min(10);
                cl_ops.push(ClOp {
                    sym: 17,
                    extra_bits: 3,
                    extra_val: (chunk - 3) as u32,
                });
                cl_freqs[17] += 1;
                run -= chunk;
                i += chunk;
            }
            while run > 0 {
                cl_ops.push(ClOp {
                    sym: 0,
                    extra_bits: 0,
                    extra_val: 0,
                });
                cl_freqs[0] += 1;
                run -= 1;
                i += 1;
            }
        } else {
            cl_ops.push(ClOp {
                sym: cur,
                extra_bits: 0,
                extra_val: 0,
            });
            cl_freqs[usize::from(cur)] += 1;
            run -= 1;
            i += 1;
            while run >= 3 {
                let chunk = run.min(6);
                cl_ops.push(ClOp {
                    sym: 16,
                    extra_bits: 2,
                    extra_val: (chunk - 3) as u32,
                });
                cl_freqs[16] += 1;
                run -= chunk;
                i += chunk;
            }
            while run > 0 {
                cl_ops.push(ClOp {
                    sym: cur,
                    extra_bits: 0,
                    extra_val: 0,
                });
                cl_freqs[usize::from(cur)] += 1;
                run -= 1;
                i += 1;
            }
        }
    }

    let cl_lens = build_limited_lengths(&cl_freqs, 7);
    let cl_codes = canonical_codes_from_lengths(&cl_lens);
    let mut hclen = 19usize;
    while hclen > 4 && cl_lens[CL_ORDER[hclen - 1]] == 0 {
        hclen -= 1;
    }

    let mut bw = BitWriter::default();
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(2, 2); // BTYPE = 10 (Dynamic Huffman)
    bw.write_bits_lsb((hlit - 257) as u32, 5);
    bw.write_bits_lsb((hdist - 1) as u32, 5);
    bw.write_bits_lsb((hclen - 4) as u32, 4);

    for &ord in CL_ORDER.iter().take(hclen) {
        bw.write_bits_lsb(u32::from(cl_lens[ord]), 3);
    }

    for op in cl_ops {
        let s = usize::from(op.sym);
        bw.write_huff_code(cl_codes[s], cl_lens[s]);
        bw.write_bits_lsb(op.extra_val, op.extra_bits);
    }

    for tok in tokens {
        match tok {
            LzToken::Lit(b) => {
                let s = usize::from(b);
                bw.write_huff_code(lit_codes[s], lit_lens[s]);
            }
            LzToken::Match { len, dist } => {
                let (lsym, lextra, lbits) = encode_length_sym(len);
                bw.write_huff_code(lit_codes[usize::from(lsym)], lit_lens[usize::from(lsym)]);
                bw.write_bits_lsb(lbits, lextra);

                let (dsym, dextra, dbits) = encode_dist_sym(dist);
                bw.write_huff_code(dist_codes[usize::from(dsym)], dist_lens[usize::from(dsym)]);
                bw.write_bits_lsb(dbits, dextra);
            }
        }
    }
    bw.write_huff_code(lit_codes[256], lit_lens[256]);
    bw.finish()
}

/// Wraps a raw RFC 1951 DEFLATE stream in an RFC 1950 Zlib container (`0x78 0x9C` + Adler-32).
pub fn wrap_zlib(deflate_stream: &[u8], uncompressed: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + deflate_stream.len() + 4);
    out.extend_from_slice(&[0x78, 0x9C]); // CM=8, CINFO=7, (0x789C % 31 == 0)
    out.extend_from_slice(deflate_stream);
    out.extend_from_slice(&adler32(uncompressed).to_be_bytes());
    out
}

/// Compresses `data` into an RFC 1950 Zlib stream using dynamic Huffman + LZ77.
pub fn compress_zlib(data: &[u8]) -> Vec<u8> {
    let deflate = compress_deflate_dynamic(data);
    wrap_zlib(&deflate, data)
}

/// Wraps a raw RFC 1951 DEFLATE stream in an RFC 1952 Gzip container (`0x1F 0x8B` + CRC-32 + ISIZE).
pub fn wrap_gzip(deflate_stream: &[u8], uncompressed: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(10 + deflate_stream.len() + 8);
    out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF]);
    out.extend_from_slice(deflate_stream);
    out.extend_from_slice(&crc32_ieee(uncompressed).to_le_bytes());
    out.extend_from_slice(&(uncompressed.len() as u32).to_le_bytes());
    out
}

/// Compresses `data` into an RFC 1952 Gzip stream using dynamic Huffman + LZ77.
pub fn compress_gzip(data: &[u8]) -> Vec<u8> {
    let deflate = compress_deflate_dynamic(data);
    wrap_gzip(&deflate, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deflate_stored_fixed_dynamic_zlib_and_gzip_roundtrip() {
        let mut sample = Vec::new();
        for i in 0..256 {
            sample.extend_from_slice(
                format!("// line {i}: ld.global.f32 %f1, [%rd1 + {}];\n", i * 4).as_bytes(),
            );
        }

        let stored = compress_deflate_stored(&sample);
        assert_eq!(decompress_deflate(&stored).expect("stored deflate"), sample);

        let fixed = compress_deflate_fixed(&sample);
        assert!(fixed.len() < sample.len() / 2);
        assert_eq!(decompress_deflate(&fixed).expect("fixed deflate"), sample);

        let dynamic = compress_deflate_dynamic(&sample);
        assert!(dynamic.len() < fixed.len());
        assert_eq!(decompress_deflate(&dynamic).expect("dynamic deflate"), sample);

        let zlib_stored = wrap_zlib(&stored, &sample);
        assert_eq!(decompress_zlib(&zlib_stored).expect("zlib stored"), sample);

        let zlib_fixed = wrap_zlib(&fixed, &sample);
        assert_eq!(decompress_zlib(&zlib_fixed).expect("zlib fixed"), sample);

        let zlib_dyn = compress_zlib(&sample);
        assert_eq!(decompress_zlib(&zlib_dyn).expect("zlib dynamic"), sample);

        let gzip_dyn = compress_gzip(&sample);
        assert_eq!(decompress_gzip(&gzip_dyn).expect("gzip dynamic"), sample);

        // Corrupt Adler-32 must be rejected
        let mut bad_zlib = zlib_dyn;
        let last = bad_zlib.len() - 1;
        bad_zlib[last] ^= 0x55;
        assert!(decompress_zlib(&bad_zlib).is_err());
    }
}
