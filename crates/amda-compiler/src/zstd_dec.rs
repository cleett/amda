//! Clean-room pure-Rust RFC 8878 Zstandard frame decompressor (and test frame builders).

use crate::error::CompileError;

/// RFC 8878 Zstandard frame magic number (`0xFD2FB528`, little-endian `[0x28, 0xB5, 0x2F, 0xFD]`).
pub const ZSTD_MAGIC: u32 = 0xFD2F_B528;
/// Start of skippable frame magic range (`0x184D2A50..=0x184D2A5F`).
pub const ZSTD_SKIPPABLE_MAGIC_LOW: u32 = 0x184D_2A50;
/// End of skippable frame magic range (`0x184D2A50..=0x184D2A5F`).
pub const ZSTD_SKIPPABLE_MAGIC_HIGH: u32 = 0x184D_2A5F;

const MAX_ZSTD_BLOCK_SIZE: usize = 128 * 1024;
const MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

/// RFC 8878 Table 6: Literals Length baselines (`0..=35`).
const LL_BASE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];

/// RFC 8878 Table 6: Literals Length extra bits (`0..=35`).
const LL_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];

/// RFC 8878 Table 7: Match Length baselines (`0..=52`).
const ML_BASE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];

/// RFC 8878 Table 7: Match Length extra bits (`0..=52`).
const ML_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

/// RFC 8878 §3.1.1.3.2.2.1 Predefined Literals Length FSE distribution (Accuracy_Log = 6).
const LL_DEFAULT_NORM: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];

/// RFC 8878 §3.1.1.3.2.2.1 Predefined Match Length FSE distribution (Accuracy_Log = 6).
const ML_DEFAULT_NORM: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

/// RFC 8878 §3.1.1.3.2.2.1 Predefined Offset Codes FSE distribution (Accuracy_Log = 5).
const OF_DEFAULT_NORM: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

/// Returns `true` if `data` begins with a Zstandard frame or skippable frame magic.
pub fn starts_with_zstd_magic(data: &[u8]) -> bool {
    if data.len() < 4 {
        return false;
    }
    let m = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    m == ZSTD_MAGIC || (ZSTD_SKIPPABLE_MAGIC_LOW..=ZSTD_SKIPPABLE_MAGIC_HIGH).contains(&m)
}

/// Computes the 64-bit XXH64 hash of `input` with `seed` (used for Zstd content checksums).
pub fn xxh64(input: &[u8], seed: u64) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    #[inline]
    const fn round(acc: u64, lane: u64) -> u64 {
        acc.wrapping_add(lane.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    }

    #[inline]
    const fn merge_round(acc: u64, val: u64) -> u64 {
        let v = round(0, val);
        (acc ^ v).wrapping_mul(P1).wrapping_add(P4)
    }

    let mut pos = 0usize;
    let mut h64 = if input.len() >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);

        while pos + 32 <= input.len() {
            v1 = round(v1, read_u64_le_infallible(&input[pos..pos + 8]));
            v2 = round(v2, read_u64_le_infallible(&input[pos + 8..pos + 16]));
            v3 = round(v3, read_u64_le_infallible(&input[pos + 16..pos + 24]));
            v4 = round(v4, read_u64_le_infallible(&input[pos + 24..pos + 32]));
            pos += 32;
        }

        let mut acc = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        acc = merge_round(acc, v1);
        acc = merge_round(acc, v2);
        acc = merge_round(acc, v3);
        acc = merge_round(acc, v4);
        acc
    } else {
        seed.wrapping_add(P5)
    };

    h64 = h64.wrapping_add(input.len() as u64);

    while pos + 8 <= input.len() {
        let k1 = round(0, read_u64_le_infallible(&input[pos..pos + 8]));
        h64 = (h64 ^ k1)
            .rotate_left(27)
            .wrapping_mul(P1)
            .wrapping_add(P4);
        pos += 8;
    }

    if pos + 4 <= input.len() {
        let k32 = u64::from(u32::from_le_bytes([
            input[pos],
            input[pos + 1],
            input[pos + 2],
            input[pos + 3],
        ]));
        h64 = (h64 ^ k32.wrapping_mul(P1))
            .rotate_left(23)
            .wrapping_mul(P2)
            .wrapping_add(P3);
        pos += 4;
    }

    while pos < input.len() {
        h64 = (h64 ^ u64::from(input[pos]).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
        pos += 1;
    }

    h64 ^= h64 >> 33;
    h64 = h64.wrapping_mul(P2);
    h64 ^= h64 >> 29;
    h64 = h64.wrapping_mul(P3);
    h64 ^= h64 >> 32;
    h64
}

#[inline]
fn read_u64_le_infallible(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

struct ForwardBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> ForwardBitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn peek_lsb(&self, n: u8) -> u32 {
        if n == 0 {
            return 0;
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        let mut raw = 0u64;
        for i in 0..8 {
            if let Some(&b) = self.data.get(byte_idx + i) {
                raw |= u64::from(b) << (i * 8);
            }
        }
        let mask = if n >= 32 { u64::MAX } else { (1u64 << n) - 1 };
        ((raw >> bit_off) & mask) as u32
    }

    fn consume(&mut self, n: u8) -> Result<(), CompileError> {
        let next = self.bit_pos + usize::from(n);
        if next > self.data.len() * 8 {
            return Err(CompileError::InvalidFatbin(
                "Zstd FSE table header exceeded buffer".to_owned(),
            ));
        }
        self.bit_pos = next;
        Ok(())
    }

    fn read_lsb(&mut self, n: u8) -> Result<u32, CompileError> {
        let v = self.peek_lsb(n);
        self.consume(n)?;
        Ok(v)
    }

    fn bytes_consumed_aligned(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }
}

struct BackwardBitReader<'a> {
    data: &'a [u8],
    cursor: usize,
}

impl<'a> BackwardBitReader<'a> {
    fn new(data: &'a [u8]) -> Result<Self, CompileError> {
        let &last = data.last().ok_or_else(|| {
            CompileError::InvalidFatbin("empty Zstd backward bitstream".to_owned())
        })?;
        if last == 0 {
            return Err(CompileError::InvalidFatbin(
                "Zstd backward bitstream missing sentinel bit (last byte is 0)".to_owned(),
            ));
        }
        let sentinel_pos = 7 - (last.leading_zeros() as usize);
        let cursor = (data.len() - 1) * 8 + sentinel_pos;
        Ok(Self { data, cursor })
    }

    const fn remaining(&self) -> usize {
        self.cursor
    }

    #[inline]
    fn read_range(&self, start_bit: usize, n: u8) -> u32 {
        if n == 0 {
            return 0;
        }
        let byte_idx = start_bit >> 3;
        let bit_off = start_bit & 7;
        let mut raw = 0u64;
        let max_bytes = (self.data.len().saturating_sub(byte_idx)).min(8);
        for i in 0..max_bytes {
            raw |= u64::from(self.data[byte_idx + i]) << (i * 8);
        }
        let mask = if n >= 32 { u64::MAX } else { (1u64 << n) - 1 };
        ((raw >> bit_off) & mask) as u32
    }

    #[inline]
    fn read_msb(&mut self, n: u8) -> Result<u32, CompileError> {
        let nb = usize::from(n);
        if nb == 0 {
            return Ok(0);
        }
        if self.cursor < nb {
            return Err(CompileError::InvalidFatbin(
                "Zstd backward bitstream underflow".to_owned(),
            ));
        }
        self.cursor -= nb;
        Ok(self.read_range(self.cursor, n))
    }

    #[inline]
    fn peek_msb_padded(&self, n: u8) -> u32 {
        let nb = usize::from(n);
        if nb == 0 || self.cursor == 0 {
            return 0;
        }
        if self.cursor >= nb {
            self.read_range(self.cursor - nb, n)
        } else {
            let avail = self.cursor as u8;
            self.read_range(0, avail) << (n - avail)
        }
    }

    #[inline]
    fn consume(&mut self, n: u8) -> Result<(), CompileError> {
        let nb = usize::from(n);
        if self.cursor < nb {
            return Err(CompileError::InvalidFatbin(
                "Zstd Huffman stream over-consumed bits".to_owned(),
            ));
        }
        self.cursor -= nb;
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct FseEntry {
    symbol: u8,
    num_bits: u8,
    base: u16,
}

#[derive(Clone)]
struct FseTable {
    accuracy_log: u8,
    entries: Vec<FseEntry>,
}

impl FseTable {
    fn rle(symbol: u8) -> Self {
        Self {
            accuracy_log: 0,
            entries: vec![FseEntry {
                symbol,
                num_bits: 0,
                base: 0,
            }],
        }
    }

    fn from_normalized(accuracy_log: u8, norm: &[i16]) -> Result<Self, CompileError> {
        if accuracy_log == 0 || accuracy_log > 15 {
            return Err(CompileError::InvalidFatbin(
                "invalid Zstd FSE accuracy_log".to_owned(),
            ));
        }
        let table_size = 1usize << accuracy_log;
        let mut symbols = vec![0u8; table_size];
        let mut next_state = vec![0u16; norm.len()];

        let mut num_neg1 = 0usize;
        let mut sum_prob = 0usize;
        for (sym, &p) in norm.iter().enumerate() {
            if p == -1 {
                if num_neg1 >= table_size {
                    return Err(CompileError::InvalidFatbin(
                        "too many -1 probabilities in Zstd FSE table".to_owned(),
                    ));
                }
                let high_slot = table_size - 1 - num_neg1;
                symbols[high_slot] = sym as u8;
                next_state[sym] = 1;
                num_neg1 += 1;
                sum_prob += 1;
            } else if p > 0 {
                sum_prob += p as usize;
            }
        }
        if sum_prob != table_size {
            return Err(CompileError::InvalidFatbin(format!(
                "Zstd FSE probabilities sum to {sum_prob}, expected {table_size}"
            )));
        }

        let high_limit = table_size - num_neg1;
        let step = (table_size >> 1) + (table_size >> 3) + 3;
        let mask = table_size - 1;
        let mut pos = 0usize;

        for (sym, &p) in norm.iter().enumerate() {
            if p <= 0 {
                continue;
            }
            next_state[sym] = p as u16;
            for _ in 0..p {
                symbols[pos] = sym as u8;
                loop {
                    pos = (pos + step) & mask;
                    if pos < high_limit {
                        break;
                    }
                }
            }
        }
        if pos != 0 {
            return Err(CompileError::InvalidFatbin(
                "Zstd FSE state table distribution failed to wrap cleanly".to_owned(),
            ));
        }

        let mut entries = vec![FseEntry::default(); table_size];
        for (state, &sym) in symbols.iter().enumerate() {
            let x = next_state[usize::from(sym)];
            next_state[usize::from(sym)] = x + 1;
            let nb = accuracy_log - (x.ilog2() as u8);
            let base = ((usize::from(x) << nb) - table_size) as u16;
            entries[state] = FseEntry {
                symbol: sym,
                num_bits: nb,
                base,
            };
        }

        Ok(Self {
            accuracy_log,
            entries,
        })
    }

    fn decode_header(
        src: &[u8],
        max_symbol: usize,
        max_accuracy_log: u8,
    ) -> Result<(Self, usize), CompileError> {
        if src.is_empty() {
            return Err(CompileError::InvalidFatbin(
                "empty Zstd FSE table description".to_owned(),
            ));
        }
        let mut br = ForwardBitReader::new(src);
        let accuracy_log = (br.read_lsb(4)? as u8) + 5;
        if accuracy_log > max_accuracy_log {
            return Err(CompileError::InvalidFatbin(format!(
                "Zstd FSE accuracy_log {accuracy_log} exceeds max {max_accuracy_log}"
            )));
        }

        let mut remaining = (1i32 << accuracy_log) + 1;
        let mut probs = Vec::with_capacity(max_symbol + 1);

        while remaining > 1 && probs.len() <= max_symbol {
            let max_bits = (32 - (remaining as u32).leading_zeros()) as u8;
            let val = br.peek_lsb(max_bits);
            let low_mask = (1u32 << (max_bits - 1)) - 1;
            let threshold = (1u32 << max_bits) - 1 - (remaining as u32);
            let raw = if (val & low_mask) < threshold {
                br.consume(max_bits - 1)?;
                val & low_mask
            } else {
                br.consume(max_bits)?;
                if val > low_mask {
                    val - threshold
                } else {
                    val
                }
            };

            let prob = (raw as i32) - 1;
            if prob < -1 {
                return Err(CompileError::InvalidFatbin(
                    "invalid Zstd FSE probability".to_owned(),
                ));
            }
            probs.push(prob as i16);

            if prob != 0 {
                let cost = if prob == -1 { 1 } else { prob };
                remaining -= cost;
                if remaining < 1 {
                    return Err(CompileError::InvalidFatbin(
                        "Zstd FSE probability distribution overflowed scale".to_owned(),
                    ));
                }
            } else {
                loop {
                    let repeat = br.read_lsb(2)? as usize;
                    if probs.len() + repeat > max_symbol + 1 {
                        return Err(CompileError::InvalidFatbin(
                            "Zstd FSE zero-repeat exceeded max_symbol".to_owned(),
                        ));
                    }
                    probs.resize(probs.len() + repeat, 0);
                    if repeat < 3 {
                        break;
                    }
                }
            }
        }

        if remaining != 1 {
            return Err(CompileError::InvalidFatbin(
                "Zstd FSE table did not sum to 1 << accuracy_log".to_owned(),
            ));
        }

        let consumed = br.bytes_consumed_aligned();
        if consumed > src.len() {
            return Err(CompileError::InvalidFatbin(
                "Zstd FSE header overran input slice".to_owned(),
            ));
        }
        let table = Self::from_normalized(accuracy_log, &probs)?;
        Ok((table, consumed))
    }
}

#[derive(Clone, Copy, Default)]
struct HufEntry {
    symbol: u8,
    num_bits: u8,
}

#[derive(Clone)]
struct ZstdHufTable {
    max_bits: u8,
    entries: Vec<HufEntry>,
}

impl ZstdHufTable {
    fn from_weights(weights_without_last: &[u8]) -> Result<Self, CompileError> {
        if weights_without_last.is_empty() || weights_without_last.len() >= 256 {
            return Err(CompileError::InvalidFatbin(
                "invalid Zstd Huffman symbol count".to_owned(),
            ));
        }

        let mut weight_sum = 0u32;
        for &w in weights_without_last {
            if w > 11 {
                return Err(CompileError::InvalidFatbin(
                    "Zstd Huffman weight exceeds 11".to_owned(),
                ));
            }
            if w > 0 {
                weight_sum = weight_sum.saturating_add(1u32 << (w - 1));
            }
        }
        if weight_sum == 0 {
            return Err(CompileError::InvalidFatbin(
                "Zstd Huffman weights are all zero".to_owned(),
            ));
        }

        let max_bits = (32 - weight_sum.leading_zeros()) as u8;
        if max_bits == 0 || max_bits > 11 {
            return Err(CompileError::InvalidFatbin(format!(
                "Zstd Huffman max_bits {max_bits} out of valid range 1..=11"
            )));
        }

        let total_space = 1u32 << max_bits;
        let left_over = total_space - weight_sum;
        if !left_over.is_power_of_two() {
            return Err(CompileError::InvalidFatbin(
                "Zstd Huffman leftover weight is not a power of two".to_owned(),
            ));
        }
        let last_weight = (left_over.trailing_zeros() + 1) as u8;

        let mut weighted_syms: Vec<(u8, u8)> = Vec::with_capacity(weights_without_last.len() + 1);
        for (sym, &w) in weights_without_last.iter().enumerate() {
            if w > 0 {
                weighted_syms.push((w, sym as u8));
            }
        }
        weighted_syms.push((last_weight, weights_without_last.len() as u8));
        weighted_syms.sort_unstable();

        let table_size = 1usize << max_bits;
        let mut entries = vec![HufEntry::default(); table_size];
        let mut idx = 0usize;
        for (w, sym) in weighted_syms {
            let num_bits = max_bits + 1 - w;
            let span = 1usize << (w - 1);
            entries[idx..idx + span].fill(HufEntry {
                symbol: sym,
                num_bits,
            });
            idx += span;
        }
        if idx != table_size {
            return Err(CompileError::InvalidFatbin(
                "Zstd Huffman table did not fill 2^max_bits entries".to_owned(),
            ));
        }

        Ok(Self { max_bits, entries })
    }

    fn decode_tree(src: &[u8]) -> Result<(Self, usize), CompileError> {
        let &header = src.first().ok_or_else(|| {
            CompileError::InvalidFatbin("truncated Zstd Huffman tree header".to_owned())
        })?;
        if header >= 128 {
            let num_syms = usize::from(header - 127);
            let byte_len = num_syms.div_ceil(2);
            let payload = src.get(1..1 + byte_len).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated direct Zstd Huffman weights".to_owned())
            })?;
            let mut weights = Vec::with_capacity(num_syms);
            for i in 0..num_syms {
                let b = payload[i / 2];
                let w = if i % 2 == 0 { b >> 4 } else { b & 0x0F };
                weights.push(w);
            }
            let table = Self::from_weights(&weights)?;
            Ok((table, 1 + byte_len))
        } else {
            let comp_size = usize::from(header);
            if comp_size == 0 {
                return Err(CompileError::InvalidFatbin(
                    "zero-length FSE-compressed Zstd Huffman header".to_owned(),
                ));
            }
            let comp_slice = src.get(1..1 + comp_size).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated FSE-compressed Huffman weights".to_owned())
            })?;
            let (fse, fse_hdr_bytes) = FseTable::decode_header(comp_slice, 12, 6)?;
            let stream_bytes = comp_slice.get(fse_hdr_bytes..).ok_or_else(|| {
                CompileError::InvalidFatbin("empty FSE Huffman weights bitstream".to_owned())
            })?;
            let mut bits = BackwardBitReader::new(stream_bytes)?;
            let mut state1 = bits.read_msb(fse.accuracy_log)? as usize;
            let mut state2 = bits.read_msb(fse.accuracy_log)? as usize;
            let mut weights = Vec::with_capacity(255);

            loop {
                if weights.len() >= 255 {
                    return Err(CompileError::InvalidFatbin(
                        "FSE Huffman weights exceeded 255 symbols".to_owned(),
                    ));
                }
                let e1 = fse.entries[state1];
                weights.push(e1.symbol);
                if bits.remaining() < usize::from(e1.num_bits) {
                    weights.push(fse.entries[state2].symbol);
                    break;
                }
                state1 = usize::from(e1.base) + (bits.read_msb(e1.num_bits)? as usize);

                if weights.len() >= 255 {
                    return Err(CompileError::InvalidFatbin(
                        "FSE Huffman weights exceeded 255 symbols".to_owned(),
                    ));
                }
                let e2 = fse.entries[state2];
                weights.push(e2.symbol);
                if bits.remaining() < usize::from(e2.num_bits) {
                    weights.push(fse.entries[state1].symbol);
                    break;
                }
                state2 = usize::from(e2.base) + (bits.read_msb(e2.num_bits)? as usize);
            }

            let table = Self::from_weights(&weights)?;
            Ok((table, 1 + comp_size))
        }
    }

    fn decode_stream(
        &self,
        stream: &[u8],
        expected_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), CompileError> {
        if expected_len == 0 {
            return Ok(());
        }
        let mut bits = BackwardBitReader::new(stream)?;
        for _ in 0..expected_len {
            let idx = bits.peek_msb_padded(self.max_bits) as usize;
            let entry = self.entries[idx];
            bits.consume(entry.num_bits)?;
            out.push(entry.symbol);
        }
        if bits.remaining() != 0 {
            return Err(CompileError::InvalidFatbin(
                "Zstd Huffman literal stream had unconsumed trailing bits".to_owned(),
            ));
        }
        Ok(())
    }
}

struct FrameState {
    rep: [usize; 3],
    huf_table: Option<ZstdHufTable>,
    ll_fse: Option<FseTable>,
    of_fse: Option<FseTable>,
    ml_fse: Option<FseTable>,
}

impl Default for FrameState {
    fn default() -> Self {
        Self {
            rep: [1, 4, 8],
            huf_table: None,
            ll_fse: None,
            of_fse: None,
            ml_fse: None,
        }
    }
}

/// Decompresses one or more concatenated RFC 8878 Zstandard frames (and skippable frames).
pub fn decompress_zstd(src: &[u8]) -> Result<Vec<u8>, CompileError> {
    if src.len() < 4 {
        return Err(CompileError::InvalidFatbin(
            "truncated Zstandard input".to_owned(),
        ));
    }

    let mut pos = 0usize;
    let mut out = Vec::new();
    let mut decoded_any_frame = false;

    while pos < src.len() {
        // Allow trailing zero alignment bytes appended by 8-byte fatbin entry padding.
        if decoded_any_frame && src[pos..].iter().all(|&b| b == 0) {
            break;
        }

        let magic_bytes = src.get(pos..pos + 4).ok_or_else(|| {
            CompileError::InvalidFatbin("truncated Zstandard frame magic".to_owned())
        })?;
        let magic = u32::from_le_bytes([
            magic_bytes[0],
            magic_bytes[1],
            magic_bytes[2],
            magic_bytes[3],
        ]);
        pos += 4;

        if (ZSTD_SKIPPABLE_MAGIC_LOW..=ZSTD_SKIPPABLE_MAGIC_HIGH).contains(&magic) {
            let sz_bytes = src.get(pos..pos + 4).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated Zstandard skippable frame size".to_owned())
            })?;
            let skip_len =
                u32::from_le_bytes([sz_bytes[0], sz_bytes[1], sz_bytes[2], sz_bytes[3]]) as usize;
            pos = pos
                .checked_add(4 + skip_len)
                .filter(|&end| end <= src.len())
                .ok_or_else(|| {
                    CompileError::InvalidFatbin(
                        "Zstandard skippable frame extends past end of buffer".to_owned(),
                    )
                })?;
            decoded_any_frame = true;
            continue;
        }

        if magic != ZSTD_MAGIC {
            return Err(CompileError::InvalidFatbin(format!(
                "unexpected Zstandard frame magic 0x{magic:08x}"
            )));
        }

        let fhd = *src.get(pos).ok_or_else(|| {
            CompileError::InvalidFatbin("truncated Zstandard frame header".to_owned())
        })?;
        pos += 1;

        let fcs_flag = (fhd >> 6) & 3;
        let single_segment = ((fhd >> 5) & 1) != 0;
        let reserved_bit = ((fhd >> 3) & 1) != 0;
        let checksum_flag = ((fhd >> 2) & 1) != 0;
        let dict_id_flag = fhd & 3;

        if reserved_bit {
            return Err(CompileError::InvalidFatbin(
                "Zstandard frame header has non-zero reserved bit".to_owned(),
            ));
        }

        let mut window_size = if !single_segment {
            let wd = *src.get(pos).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated Zstandard Window_Descriptor".to_owned())
            })?;
            pos += 1;
            let exp = wd >> 3;
            let mant = wd & 7;
            let base = 1u64 << (10 + exp);
            base + (base / 8) * u64::from(mant)
        } else {
            0
        };

        let dict_len = match dict_id_flag {
            0 => 0usize,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        if dict_len > 0 {
            let d_slice = src.get(pos..pos + dict_len).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated Zstandard Dictionary_ID".to_owned())
            })?;
            if d_slice.iter().any(|&b| b != 0) {
                return Err(CompileError::InvalidFatbin(
                    "external Zstandard dictionaries are unsupported in fatbins".to_owned(),
                ));
            }
            pos += dict_len;
        }

        let frame_content_size: Option<u64> = match (fcs_flag, single_segment) {
            (0, false) => None,
            (0, true) => {
                let b = *src.get(pos).ok_or_else(|| {
                    CompileError::InvalidFatbin("truncated Zstandard 1-byte FCS".to_owned())
                })?;
                pos += 1;
                Some(u64::from(b))
            }
            (1, _) => {
                let s = src.get(pos..pos + 2).ok_or_else(|| {
                    CompileError::InvalidFatbin("truncated Zstandard 2-byte FCS".to_owned())
                })?;
                pos += 2;
                Some(u64::from(u16::from_le_bytes([s[0], s[1]])) + 256)
            }
            (2, _) => {
                let s = src.get(pos..pos + 4).ok_or_else(|| {
                    CompileError::InvalidFatbin("truncated Zstandard 4-byte FCS".to_owned())
                })?;
                pos += 4;
                Some(u64::from(u32::from_le_bytes([s[0], s[1], s[2], s[3]])))
            }
            _ => {
                let s = src.get(pos..pos + 8).ok_or_else(|| {
                    CompileError::InvalidFatbin("truncated Zstandard 8-byte FCS".to_owned())
                })?;
                pos += 8;
                Some(read_u64_le_infallible(s))
            }
        };

        if single_segment {
            window_size = frame_content_size.unwrap_or(0);
        }
        if let Some(fcs) = frame_content_size {
            if fcs > MAX_DECOMPRESSED_BYTES as u64 {
                return Err(CompileError::InvalidFatbin(
                    "Zstandard Frame_Content_Size exceeds safety limit".to_owned(),
                ));
            }
            out.reserve((fcs as usize).min(4 * 1024 * 1024));
        }

        let frame_out_start = out.len();
        let mut state = FrameState::default();

        loop {
            let bh = src.get(pos..pos + 3).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated Zstandard block header".to_owned())
            })?;
            pos += 3;
            let hdr = u32::from(bh[0]) | (u32::from(bh[1]) << 8) | (u32::from(bh[2]) << 16);
            let last_block = (hdr & 1) != 0;
            let block_type = (hdr >> 1) & 3;
            let block_size = (hdr >> 3) as usize;

            match block_type {
                0 => {
                    // Raw_Block
                    if block_size > MAX_ZSTD_BLOCK_SIZE {
                        return Err(CompileError::InvalidFatbin(
                            "Zstandard Raw_Block exceeds 128 KiB".to_owned(),
                        ));
                    }
                    let raw = src.get(pos..pos + block_size).ok_or_else(|| {
                        CompileError::InvalidFatbin("truncated Zstandard Raw_Block".to_owned())
                    })?;
                    pos += block_size;
                    if out.len().saturating_add(block_size) > MAX_DECOMPRESSED_BYTES {
                        return Err(CompileError::InvalidFatbin(
                            "Zstandard output exceeds safety limit".to_owned(),
                        ));
                    }
                    out.extend_from_slice(raw);
                }
                1 => {
                    // RLE_Block
                    if block_size > MAX_ZSTD_BLOCK_SIZE {
                        return Err(CompileError::InvalidFatbin(
                            "Zstandard RLE_Block exceeds 128 KiB".to_owned(),
                        ));
                    }
                    let b = *src.get(pos).ok_or_else(|| {
                        CompileError::InvalidFatbin("truncated Zstandard RLE_Block".to_owned())
                    })?;
                    pos += 1;
                    if out.len().saturating_add(block_size) > MAX_DECOMPRESSED_BYTES {
                        return Err(CompileError::InvalidFatbin(
                            "Zstandard RLE output exceeds safety limit".to_owned(),
                        ));
                    }
                    out.resize(out.len() + block_size, b);
                }
                2 => {
                    // Compressed_Block
                    if block_size > MAX_ZSTD_BLOCK_SIZE {
                        return Err(CompileError::InvalidFatbin(
                            "Zstandard Compressed_Block exceeds 128 KiB".to_owned(),
                        ));
                    }
                    let block = src.get(pos..pos + block_size).ok_or_else(|| {
                        CompileError::InvalidFatbin(
                            "truncated Zstandard Compressed_Block".to_owned(),
                        )
                    })?;
                    pos += block_size;
                    decode_compressed_block(
                        block,
                        &mut state,
                        &mut out,
                        frame_out_start,
                        window_size,
                    )?;
                }
                _ => {
                    return Err(CompileError::InvalidFatbin(
                        "reserved Zstandard block_type 3".to_owned(),
                    ));
                }
            }

            if last_block {
                break;
            }
        }

        if let Some(expected_fcs) = frame_content_size {
            let actual_fcs = (out.len() - frame_out_start) as u64;
            if actual_fcs != expected_fcs {
                return Err(CompileError::InvalidFatbin(format!(
                    "Zstandard Frame_Content_Size mismatch: got {actual_fcs}, expected {expected_fcs}"
                )));
            }
        }

        if checksum_flag {
            let c_slice = src.get(pos..pos + 4).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated Zstandard Content_Checksum".to_owned())
            })?;
            pos += 4;
            let expected_chk =
                u32::from_le_bytes([c_slice[0], c_slice[1], c_slice[2], c_slice[3]]);
            let actual_chk = xxh64(&out[frame_out_start..], 0) as u32;
            if actual_chk != expected_chk {
                return Err(CompileError::InvalidFatbin(format!(
                    "Zstandard XXH64 checksum mismatch: got 0x{actual_chk:08x}, expected 0x{expected_chk:08x}"
                )));
            }
        }

        decoded_any_frame = true;
    }

    Ok(out)
}

fn decode_compressed_block(
    block: &[u8],
    state: &mut FrameState,
    out: &mut Vec<u8>,
    frame_out_start: usize,
    window_size: u64,
) -> Result<(), CompileError> {
    let (literals, lit_consumed) = decode_literals_section(block, state)?;
    let seq_section = block.get(lit_consumed..).ok_or_else(|| {
        CompileError::InvalidFatbin("Zstd literals section overran block".to_owned())
    })?;

    let (&s0, rest_after_s0) = seq_section.split_first().ok_or_else(|| {
        CompileError::InvalidFatbin("missing Zstd sequences section header".to_owned())
    })?;

    let (num_seq, mut seq_pos) = if s0 == 0 {
        if !rest_after_s0.is_empty() {
            return Err(CompileError::InvalidFatbin(
                "non-empty Zstd sequence section when num_sequences == 0".to_owned(),
            ));
        }
        if out.len().saturating_add(literals.len()) > MAX_DECOMPRESSED_BYTES {
            return Err(CompileError::InvalidFatbin(
                "Zstandard output exceeds safety limit".to_owned(),
            ));
        }
        out.extend_from_slice(&literals);
        return Ok(());
    } else if s0 < 128 {
        (usize::from(s0), 1usize)
    } else if s0 < 255 {
        let b1 = *seq_section.get(1).ok_or_else(|| {
            CompileError::InvalidFatbin("truncated 2-byte Zstd sequence count".to_owned())
        })?;
        ((usize::from(s0 - 128) << 8) | usize::from(b1), 2usize)
    } else {
        let s = seq_section.get(1..3).ok_or_else(|| {
            CompileError::InvalidFatbin("truncated 3-byte Zstd sequence count".to_owned())
        })?;
        (
            usize::from(s[0]) + (usize::from(s[1]) << 8) + 0x7F00,
            3usize,
        )
    };

    let modes = *seq_section.get(seq_pos).ok_or_else(|| {
        CompileError::InvalidFatbin("missing Zstd Symbol_Compression_Modes".to_owned())
    })?;
    seq_pos += 1;
    if (modes & 3) != 0 {
        return Err(CompileError::InvalidFatbin(
            "non-zero reserved bits in Zstd Symbol_Compression_Modes".to_owned(),
        ));
    }

    let ll_mode = (modes >> 6) & 3;
    let of_mode = (modes >> 4) & 3;
    let ml_mode = (modes >> 2) & 3;

    let ll_table = resolve_seq_fse_table(
        ll_mode,
        seq_section,
        &mut seq_pos,
        &mut state.ll_fse,
        6,
        &LL_DEFAULT_NORM,
        35,
        9,
    )?;
    let of_table = resolve_seq_fse_table(
        of_mode,
        seq_section,
        &mut seq_pos,
        &mut state.of_fse,
        5,
        &OF_DEFAULT_NORM,
        31,
        8,
    )?;
    let ml_table = resolve_seq_fse_table(
        ml_mode,
        seq_section,
        &mut seq_pos,
        &mut state.ml_fse,
        6,
        &ML_DEFAULT_NORM,
        52,
        9,
    )?;

    let bitstream = seq_section.get(seq_pos..).ok_or_else(|| {
        CompileError::InvalidFatbin("missing Zstd sequence bitstream".to_owned())
    })?;
    let mut bits = BackwardBitReader::new(bitstream)?;

    let mut ll_state = bits.read_msb(ll_table.accuracy_log)? as usize;
    let mut of_state = bits.read_msb(of_table.accuracy_log)? as usize;
    let mut ml_state = bits.read_msb(ml_table.accuracy_log)? as usize;

    let mut lit_pos = 0usize;
    let block_out_start = out.len();

    for seq_idx in 0..num_seq {
        let ll_code = usize::from(ll_table.entries[ll_state].symbol);
        let of_code = of_table.entries[of_state].symbol;
        let ml_code = usize::from(ml_table.entries[ml_state].symbol);

        if ll_code >= LL_BASE.len() || ml_code >= ML_BASE.len() || of_code > 31 {
            return Err(CompileError::InvalidFatbin(
                "Zstd sequence symbol code out of bounds".to_owned(),
            ));
        }

        // Extra bits order per RFC 8878 §3.1.1.3.2.1: Offset -> Match_Length -> Literals_Length!
        let offset_val = (1usize << of_code) + (bits.read_msb(of_code)? as usize);
        let match_len = (ML_BASE[ml_code] as usize) + (bits.read_msb(ML_BITS[ml_code])? as usize);
        let lit_len = (LL_BASE[ll_code] as usize) + (bits.read_msb(LL_BITS[ll_code])? as usize);

        // State updates (except after the final sequence): LL -> ML -> OF!
        if seq_idx + 1 < num_seq {
            let ll_e = ll_table.entries[ll_state];
            ll_state = usize::from(ll_e.base) + (bits.read_msb(ll_e.num_bits)? as usize);

            let ml_e = ml_table.entries[ml_state];
            ml_state = usize::from(ml_e.base) + (bits.read_msb(ml_e.num_bits)? as usize);

            let of_e = of_table.entries[of_state];
            of_state = usize::from(of_e.base) + (bits.read_msb(of_e.num_bits)? as usize);
        }

        // Resolve repeat offsets (RFC 8878 §3.1.1.5).
        let actual_offset = if offset_val > 3 {
            let off = offset_val - 3;
            state.rep = [off, state.rep[0], state.rep[1]];
            off
        } else if lit_len > 0 {
            match offset_val {
                1 => state.rep[0],
                2 => {
                    let off = state.rep[1];
                    state.rep = [off, state.rep[0], state.rep[2]];
                    off
                }
                _ => {
                    let off = state.rep[2];
                    state.rep = [off, state.rep[0], state.rep[1]];
                    off
                }
            }
        } else {
            match offset_val {
                1 => {
                    let off = state.rep[1];
                    state.rep = [off, state.rep[0], state.rep[2]];
                    off
                }
                2 => {
                    let off = state.rep[2];
                    state.rep = [off, state.rep[0], state.rep[1]];
                    off
                }
                _ => {
                    let off = state.rep[0].checked_sub(1).filter(|&o| o > 0).ok_or_else(|| {
                        CompileError::InvalidFatbin(
                            "Zstd repeat offset_value==3 with rep[0]==1 produced zero offset"
                                .to_owned(),
                        )
                    })?;
                    state.rep = [off, state.rep[0], state.rep[1]];
                    off
                }
            }
        };

        let lit_end = lit_pos.checked_add(lit_len).filter(|&e| e <= literals.len()).ok_or_else(
            || CompileError::InvalidFatbin("Zstd sequence lit_len exceeds literals buffer".to_owned()),
        )?;
        if out.len().saturating_add(lit_len).saturating_add(match_len) > MAX_DECOMPRESSED_BYTES {
            return Err(CompileError::InvalidFatbin(
                "Zstd decompressed output exceeds safety limit".to_owned(),
            ));
        }
        out.extend_from_slice(&literals[lit_pos..lit_end]);
        lit_pos = lit_end;

        let avail_history = out.len() - frame_out_start;
        if actual_offset == 0 || actual_offset > avail_history {
            return Err(CompileError::InvalidFatbin(format!(
                "Zstd match offset {actual_offset} exceeds frame history {avail_history}"
            )));
        }
        if window_size > 0 && (actual_offset as u64) > window_size {
            return Err(CompileError::InvalidFatbin(format!(
                "Zstd match offset {actual_offset} exceeds window_size {window_size}"
            )));
        }

        for _ in 0..match_len {
            let b = out[out.len() - actual_offset];
            out.push(b);
        }
    }

    if bits.remaining() != 0 {
        return Err(CompileError::InvalidFatbin(
            "Zstd sequence bitstream had unconsumed trailing bits".to_owned(),
        ));
    }

    let trailing_lits = &literals[lit_pos..];
    if out.len().saturating_add(trailing_lits.len()) > MAX_DECOMPRESSED_BYTES {
        return Err(CompileError::InvalidFatbin(
            "Zstd trailing literals exceed safety limit".to_owned(),
        ));
    }
    out.extend_from_slice(trailing_lits);

    if out.len() - block_out_start > MAX_ZSTD_BLOCK_SIZE {
        return Err(CompileError::InvalidFatbin(
            "Zstd decompressed Compressed_Block exceeded 128 KiB".to_owned(),
        ));
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn resolve_seq_fse_table(
    mode: u8,
    section: &[u8],
    pos: &mut usize,
    prev_slot: &mut Option<FseTable>,
    default_log: u8,
    default_norm: &[i16],
    max_sym: usize,
    max_log: u8,
) -> Result<FseTable, CompileError> {
    let table = match mode {
        0 => FseTable::from_normalized(default_log, default_norm)?,
        1 => {
            let sym = *section.get(*pos).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated Zstd RLE sequence symbol".to_owned())
            })?;
            if usize::from(sym) > max_sym {
                return Err(CompileError::InvalidFatbin(
                    "Zstd RLE sequence symbol exceeds max_sym".to_owned(),
                ));
            }
            *pos += 1;
            FseTable::rle(sym)
        }
        2 => {
            let (tbl, used) = FseTable::decode_header(&section[*pos..], max_sym, max_log)?;
            *pos += used;
            tbl
        }
        _ => prev_slot.clone().ok_or_else(|| {
            CompileError::InvalidFatbin(
                "Zstd Repeat_Mode used without a prior sequence FSE table".to_owned(),
            )
        })?,
    };
    *prev_slot = Some(table.clone());
    Ok(table)
}

fn decode_literals_section(
    block: &[u8],
    state: &mut FrameState,
) -> Result<(Vec<u8>, usize), CompileError> {
    let &b0 = block.first().ok_or_else(|| {
        CompileError::InvalidFatbin("empty Zstd Compressed_Block".to_owned())
    })?;
    let lit_type = b0 & 3;
    let size_format = (b0 >> 2) & 3;

    match lit_type {
        0 | 1 => {
            // Raw_Literals_Block (0) or RLE_Literals_Block (1)
            let (regen_size, hdr_len) = match size_format {
                0 | 2 => (usize::from(b0 >> 3), 1usize),
                1 => {
                    let b1 = *block.get(1).ok_or_else(|| {
                        CompileError::InvalidFatbin("truncated 2-byte Zstd literals header".to_owned())
                    })?;
                    ((usize::from(b0) >> 4) | (usize::from(b1) << 4), 2usize)
                }
                _ => {
                    let s = block.get(1..3).ok_or_else(|| {
                        CompileError::InvalidFatbin("truncated 3-byte Zstd literals header".to_owned())
                    })?;
                    (
                        (usize::from(b0) >> 4)
                            | (usize::from(s[0]) << 4)
                            | (usize::from(s[1]) << 12),
                        3usize,
                    )
                }
            };
            if regen_size > MAX_ZSTD_BLOCK_SIZE {
                return Err(CompileError::InvalidFatbin(
                    "Zstd literals regenerated_size exceeds 128 KiB".to_owned(),
                ));
            }
            if lit_type == 0 {
                let end = hdr_len + regen_size;
                let slice = block.get(hdr_len..end).ok_or_else(|| {
                    CompileError::InvalidFatbin("truncated Zstd Raw_Literals_Block".to_owned())
                })?;
                Ok((slice.to_vec(), end))
            } else {
                let &rle_b = block.get(hdr_len).ok_or_else(|| {
                    CompileError::InvalidFatbin("truncated Zstd RLE_Literals_Block".to_owned())
                })?;
                Ok((vec![rle_b; regen_size], hdr_len + 1))
            }
        }
        2 | 3 => {
            // Compressed_Literals_Block (2) or Treeless_Literals_Block (3)
            let (num_streams, regen_size, comp_size, hdr_len) = match size_format {
                0 | 1 => {
                    let s = block.get(0..3).ok_or_else(|| {
                        CompileError::InvalidFatbin(
                            "truncated 3-byte Zstd compressed literals header".to_owned(),
                        )
                    })?;
                    let u24 =
                        u32::from(s[0]) | (u32::from(s[1]) << 8) | (u32::from(s[2]) << 16);
                    let streams = if size_format == 0 { 1usize } else { 4usize };
                    (
                        streams,
                        ((u24 >> 4) & 0x3FF) as usize,
                        ((u24 >> 14) & 0x3FF) as usize,
                        3usize,
                    )
                }
                2 => {
                    let s = block.get(0..4).ok_or_else(|| {
                        CompileError::InvalidFatbin(
                            "truncated 4-byte Zstd compressed literals header".to_owned(),
                        )
                    })?;
                    let u32_v = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                    (
                        4usize,
                        ((u32_v >> 4) & 0x3FFF) as usize,
                        ((u32_v >> 18) & 0x3FFF) as usize,
                        4usize,
                    )
                }
                _ => {
                    let s = block.get(0..5).ok_or_else(|| {
                        CompileError::InvalidFatbin(
                            "truncated 5-byte Zstd compressed literals header".to_owned(),
                        )
                    })?;
                    let u40 = u64::from(s[0])
                        | (u64::from(s[1]) << 8)
                        | (u64::from(s[2]) << 16)
                        | (u64::from(s[3]) << 24)
                        | (u64::from(s[4]) << 32);
                    (
                        4usize,
                        ((u40 >> 4) & 0x3FFFF) as usize,
                        ((u40 >> 22) & 0x3FFFF) as usize,
                        5usize,
                    )
                }
            };

            if regen_size > MAX_ZSTD_BLOCK_SIZE {
                return Err(CompileError::InvalidFatbin(
                    "Zstd Huffman literals regenerated_size exceeds 128 KiB".to_owned(),
                ));
            }

            let lit_end = hdr_len + comp_size;
            let lit_payload = block.get(hdr_len..lit_end).ok_or_else(|| {
                CompileError::InvalidFatbin("truncated Zstd Huffman literals payload".to_owned())
            })?;

            let stream_data = if lit_type == 2 {
                let (tbl, tree_used) = ZstdHufTable::decode_tree(lit_payload)?;
                state.huf_table = Some(tbl);
                &lit_payload[tree_used..]
            } else {
                lit_payload
            };

            let huf = state.huf_table.as_ref().ok_or_else(|| {
                CompileError::InvalidFatbin(
                    "Zstd Treeless_Literals_Block used without prior Huffman tree".to_owned(),
                )
            })?;

            let mut literals = Vec::with_capacity(regen_size);
            if num_streams == 1 {
                huf.decode_stream(stream_data, regen_size, &mut literals)?;
            } else {
                if stream_data.len() < 6 {
                    return Err(CompileError::InvalidFatbin(
                        "truncated 4-stream Zstd Huffman jump table".to_owned(),
                    ));
                }
                let s1_len = usize::from(u16::from_le_bytes([stream_data[0], stream_data[1]]));
                let s2_len = usize::from(u16::from_le_bytes([stream_data[2], stream_data[3]]));
                let s3_len = usize::from(u16::from_le_bytes([stream_data[4], stream_data[5]]));
                let used_123 = 6usize
                    .checked_add(s1_len)
                    .and_then(|v| v.checked_add(s2_len))
                    .and_then(|v| v.checked_add(s3_len))
                    .filter(|&v| v <= stream_data.len())
                    .ok_or_else(|| {
                        CompileError::InvalidFatbin(
                            "Zstd 4-stream Huffman jump table exceeds compressed_size".to_owned(),
                        )
                    })?;

                let seg = regen_size.div_ceil(4);
                if seg * 3 > regen_size {
                    return Err(CompileError::InvalidFatbin(
                        "invalid 4-stream Zstd literals regenerated_size".to_owned(),
                    ));
                }
                let s4_regen = regen_size - seg * 3;

                let o1 = 6;
                let o2 = o1 + s1_len;
                let o3 = o2 + s2_len;
                huf.decode_stream(&stream_data[o1..o2], seg, &mut literals)?;
                huf.decode_stream(&stream_data[o2..o3], seg, &mut literals)?;
                huf.decode_stream(&stream_data[o3..used_123], seg, &mut literals)?;
                huf.decode_stream(&stream_data[used_123..], s4_regen, &mut literals)?;
            }

            Ok((literals, lit_end))
        }
        _ => unreachable!(),
    }
}

// ============================================================================
// Clean-Room Zstandard Frame Builders (for Fatbin Packaging & Tests)
// ============================================================================

/// Builds a valid RFC 8878 Zstandard frame using `Raw_Block` chunks and an XXH64 checksum.
pub fn build_zstd_raw_frame(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 24);
    out.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
    // FHD: FCS_Flag=2 (4-byte FCS), Single_Segment=1, Content_Checksum=1 => (2<<6)|(1<<5)|(1<<2) = 0xA4
    out.push(0xA4);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());

    if data.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00]); // last=1, type=Raw(0), size=0
    } else {
        let chunks: Vec<&[u8]> = data.chunks(MAX_ZSTD_BLOCK_SIZE).collect();
        for (idx, chunk) in chunks.iter().enumerate() {
            let last = u32::from(idx + 1 == chunks.len());
            let bh = last | ((chunk.len() as u32) << 3);
            out.push((bh & 0xFF) as u8);
            out.push(((bh >> 8) & 0xFF) as u8);
            out.push(((bh >> 16) & 0xFF) as u8);
            out.extend_from_slice(chunk);
        }
    }

    let chk = xxh64(data, 0) as u32;
    out.extend_from_slice(&chk.to_le_bytes());
    out
}

/// Builds a valid RFC 8878 Zstandard frame using a single `RLE_Block` and XXH64 checksum.
pub fn build_zstd_rle_frame(byte: u8, count: usize) -> Vec<u8> {
    let count = count.min(MAX_ZSTD_BLOCK_SIZE);
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
    out.push(0xA4);
    out.extend_from_slice(&(count as u32).to_le_bytes());

    let bh = 1u32 | (1u32 << 1) | ((count as u32) << 3);
    out.push((bh & 0xFF) as u8);
    out.push(((bh >> 8) & 0xFF) as u8);
    out.push(((bh >> 16) & 0xFF) as u8);
    out.push(byte);

    let expanded = vec![byte; count];
    let chk = xxh64(&expanded, 0) as u32;
    out.extend_from_slice(&chk.to_le_bytes());
    out
}

/// Compresses `data` into a valid RFC 8878 Zstandard frame using `Compressed_Block`s
/// (Huffman-compressed literals + FSE/RLE sequence tables + LZ77 matches + XXH64 checksum).
pub fn compress_zstd(data: &[u8]) -> Vec<u8> {
    if data.len() < 16 {
        return build_zstd_raw_frame(data);
    }

    let mut out = Vec::with_capacity(data.len());
    out.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());
    out.push(0xA4); // FCS_Flag=2 (4B), Single_Segment=1, Checksum=1
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());

    let chunks: Vec<&[u8]> = data.chunks(MAX_ZSTD_BLOCK_SIZE).collect();
    for (idx, chunk) in chunks.iter().enumerate() {
        let last = u32::from(idx + 1 == chunks.len());
        if let Some(cblock) = encode_zstd_compressed_block(chunk) {
            let bh = last | (2u32 << 1) | ((cblock.len() as u32) << 3);
            out.push((bh & 0xFF) as u8);
            out.push(((bh >> 8) & 0xFF) as u8);
            out.push(((bh >> 16) & 0xFF) as u8);
            out.extend_from_slice(&cblock);
        } else {
            let bh = last | ((chunk.len() as u32) << 3);
            out.push((bh & 0xFF) as u8);
            out.push(((bh >> 8) & 0xFF) as u8);
            out.push(((bh >> 16) & 0xFF) as u8);
            out.extend_from_slice(chunk);
        }
    }

    let chk = xxh64(data, 0) as u32;
    out.extend_from_slice(&chk.to_le_bytes());
    out
}

#[derive(Default)]
struct BackwardBitEncoder {
    bits: Vec<u8>, // individual bits in forward read order (`bits[0]` read first from MSB)
}

impl BackwardBitEncoder {
    fn push_msb_bits(&mut self, val: u32, n: u8) {
        for shift in (0..n).rev() {
            self.bits.push(((val >> shift) & 1) as u8);
        }
    }

    fn finish(self) -> Vec<u8> {
        // In `BackwardBitReader`, `bits[0]` is at `total_bits - 1` down to `bits[last]` at bit `0`,
        // followed by sentinel bit `1` at `total_bits`!
        let total_bits = self.bits.len();
        let byte_len = (total_bits + 1).div_ceil(8);
        let mut out = vec![0u8; byte_len];
        for (i, &bit) in self.bits.iter().enumerate() {
            let bit_idx = total_bits - 1 - i;
            if bit != 0 {
                out[bit_idx >> 3] |= 1u8 << (bit_idx & 7);
            }
        }
        // Sentinel `1` bit at `total_bits`
        out[total_bits >> 3] |= 1u8 << (total_bits & 7);
        out
    }
}

fn encode_huffman_single_stream(literals: &[u8]) -> Option<Vec<u8>> {
    // Only single-stream 3-byte header supports `regen_size < 1024` and `comp_size < 1024`.
    if literals.is_empty() || literals.len() >= 1024 {
        return None;
    }

    // Count distinct bytes; build balanced power-of-two Huffman weights (`<= 8` bits) via dyadic tree!
    let mut freqs = [0u32; 256];
    for &b in literals {
        freqs[usize::from(b)] += 1;
    }
    let active: Vec<u8> = (0..=255u8)
        .filter(|&b| freqs[usize::from(b)] > 0)
        .collect();
    if active.len() < 2 {
        return None;
    }

    let last_sym = *active.last()?;
    if last_sym == 0 {
        return None;
    }

    // Assign exact dyadic code lengths (`1..=8`) to `active` symbols (`K` symbols, `2 <= K <= 256`).
    let k = active.len();
    let max_len = (usize::BITS - (k - 1).leading_zeros()) as u8; // ceil(log2(k)), in 1..=8
    let total_leaves = 1usize << max_len;
    let num_short = total_leaves - k; // symbols of length `max_len - 1`, rest have length `max_len`

    // Sort active symbols by descending frequency so frequent symbols get `max_len - 1` bits,
    // keeping `last_sym` in `active` seamlessly!
    let mut by_freq = active.clone();
    by_freq.sort_by_key(|&s| (std::cmp::Reverse(freqs[usize::from(s)]), s));

    let mut weights = vec![0u8; usize::from(last_sym) + 1];
    for (rank, &sym) in by_freq.iter().enumerate() {
        let len = if rank < num_short {
            max_len - 1
        } else {
            max_len
        };
        // Weight = Max_Bits + 1 - len. Observe max code length present is `max_len` -> `Max_Bits = max_len`!
        weights[usize::from(sym)] = max_len + 1 - len;
    }

    // Direct Huffman header (`header = 127 + num_explicit_weights`, where `last_sym` is omitted!)
    let explicit = &weights[..usize::from(last_sym)];
    if explicit.len() > 128 {
        return None;
    }
    let mut payload = Vec::with_capacity(1 + explicit.len().div_ceil(2) + literals.len());
    payload.push(127 + explicit.len() as u8);
    for pair in explicit.chunks(2) {
        let hi = pair[0] & 0x0F;
        let lo = pair.get(1).copied().unwrap_or(0) & 0x0F;
        payload.push((hi << 4) | lo);
    }

    // Build canonical prefix codes matching `ZstdHufTable::from_weights`.
    let huf = ZstdHufTable::from_weights(explicit).ok()?;
    let mut sym_code = [(0u32, 0u8); 256];
    for (code_msb, entry) in huf.entries.iter().enumerate() {
        let s = usize::from(entry.symbol);
        if sym_code[s].1 == 0 && entry.num_bits > 0 {
            let prefix = (code_msb as u32) >> (huf.max_bits - entry.num_bits);
            sym_code[s] = (prefix, entry.num_bits);
        }
    }

    let mut bbe = BackwardBitEncoder::default();
    for &b in literals {
        let (code, nb) = sym_code[usize::from(b)];
        bbe.push_msb_bits(code, nb);
    }
    payload.extend_from_slice(&bbe.finish());

    if payload.len() >= 1024 {
        return None;
    }

    // 3-byte Compressed_Literals_Block header: type=2, size_format=0 (1-stream)
    let hdr24 = 2u32 | ((literals.len() as u32) << 4) | ((payload.len() as u32) << 14);
    let mut sec = Vec::with_capacity(3 + payload.len());
    sec.push((hdr24 & 0xFF) as u8);
    sec.push(((hdr24 >> 8) & 0xFF) as u8);
    sec.push(((hdr24 >> 16) & 0xFF) as u8);
    sec.extend_from_slice(&payload);
    Some(sec)
}

fn encode_raw_literals_section(literals: &[u8]) -> Vec<u8> {
    let n = literals.len();
    let mut out = Vec::with_capacity(3 + n);
    if n < 32 {
        out.push((n as u8) << 3);
    } else if n < 4096 {
        let h = (1u16 << 2) | ((n as u16) << 4);
        out.extend_from_slice(&h.to_le_bytes());
    } else {
        let h = (3u32 << 2) | ((n as u32) << 4);
        out.push((h & 0xFF) as u8);
        out.push(((h >> 8) & 0xFF) as u8);
        out.push(((h >> 16) & 0xFF) as u8);
    }
    out.extend_from_slice(literals);
    out
}

fn find_code_base(table_base: &[u32], table_bits: &[u8], val: u32) -> (u8, u8, u32) {
    for idx in (0..table_base.len()).rev() {
        if val >= table_base[idx] {
            return (idx as u8, table_bits[idx], val - table_base[idx]);
        }
    }
    (0, 0, 0)
}

/// Builds a compressed Zstd block using Huffman-compressed (or Raw) literals + Predefined FSE sequences!
fn encode_zstd_compressed_block(chunk: &[u8]) -> Option<Vec<u8>> {
    // Greedy LZ77 sequence finder (`match_len >= 4`, `offset >= 1`).
    struct Seq {
        lit_len: u32,
        offset: u32,
        match_len: u32,
    }

    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut table = [usize::MAX; HASH_SIZE];
    let mut literals = Vec::with_capacity(chunk.len());
    let mut seqs: Vec<Seq> = Vec::new();

    let mut ip = 0usize;
    let mut anchor = 0usize;
    while ip + 4 <= chunk.len() {
        let w = u32::from_le_bytes([chunk[ip], chunk[ip + 1], chunk[ip + 2], chunk[ip + 3]]);
        let h = ((w.wrapping_mul(2654435761)) >> (32 - HASH_BITS)) as usize;
        let cand = table[h];
        table[h] = ip;

        if cand != usize::MAX && ip > cand && chunk[cand..cand + 4] == chunk[ip..ip + 4] {
            let mut mlen = 4usize;
            while ip + mlen < chunk.len() && chunk[cand + mlen] == chunk[ip + mlen] {
                mlen += 1;
            }
            let lit_len = (ip - anchor) as u32;
            literals.extend_from_slice(&chunk[anchor..ip]);
            seqs.push(Seq {
                lit_len,
                offset: (ip - cand) as u32,
                match_len: mlen as u32,
            });
            ip += mlen;
            anchor = ip;
        } else {
            ip += 1;
        }
    }
    literals.extend_from_slice(&chunk[anchor..]);

    let mut block = encode_huffman_single_stream(&literals)
        .unwrap_or_else(|| encode_raw_literals_section(&literals));

    if seqs.is_empty() {
        block.push(0); // Number_of_Sequences = 0
        return if block.len() < chunk.len() {
            Some(block)
        } else {
            None
        };
    }

    // Encode `Number_of_Sequences`
    let nseq = seqs.len();
    if nseq < 128 {
        block.push(nseq as u8);
    } else if nseq < 0x7F00 {
        block.push((((nseq >> 8) + 128) & 0xFF) as u8);
        block.push((nseq & 0xFF) as u8);
    } else {
        block.push(255);
        let rem = (nseq - 0x7F00) as u16;
        block.extend_from_slice(&rem.to_le_bytes());
    }

    // Use `Predefined_Mode` (`0`) for all three (`LL`, `OF`, `ML`) => `modes = 0x00`!
    block.push(0x00);

    let ll_fse = FseTable::from_normalized(6, &LL_DEFAULT_NORM).ok()?;
    let of_fse = FseTable::from_normalized(5, &OF_DEFAULT_NORM).ok()?;
    let ml_fse = FseTable::from_normalized(6, &ML_DEFAULT_NORM).ok()?;

    // Precompute codes & extra bits for every sequence (using non-repeat `offset_value = offset + 3`).
    struct EncodedSeq {
        ll_code: u8,
        ll_bits: u8,
        ll_extra: u32,
        of_code: u8,
        of_extra: u32,
        ml_code: u8,
        ml_bits: u8,
        ml_extra: u32,
    }
    let mut enc_seqs = Vec::with_capacity(nseq);
    for s in &seqs {
        let (ll_code, ll_bits, ll_extra) = find_code_base(&LL_BASE, &LL_BITS, s.lit_len);
        let (ml_code, ml_bits, ml_extra) = find_code_base(&ML_BASE, &ML_BITS, s.match_len);
        let off_val = s.offset + 3;
        let of_code = off_val.ilog2() as u8;
        if of_code > 28 {
            return None; // Predefined OF table covers 0..=28
        }
        let of_extra = off_val - (1u32 << of_code);
        enc_seqs.push(EncodedSeq {
            ll_code,
            ll_bits,
            ll_extra,
            of_code,
            of_extra,
            ml_code,
            ml_bits,
            ml_extra,
        });
    }

    // Build reverse FSE state transitions: for each sequence `t` from `nseq - 1` down to `0`,
    // pick a state `st` for symbol `code[t]` whose transition range `[base .. base + (1<<nb))`
    // contains `next_state`!
    let find_initial_state = |tbl: &FseTable, sym: u8| -> Option<usize> {
        tbl.entries.iter().position(|e| e.symbol == sym)
    };
    let find_prev_state = |tbl: &FseTable, sym: u8, target_next: usize| -> Option<(usize, u32, u8)> {
        for (st, e) in tbl.entries.iter().enumerate() {
            if e.symbol == sym {
                let start = usize::from(e.base);
                let span = 1usize << e.num_bits;
                if target_next >= start && target_next < start + span {
                    return Some((st, (target_next - start) as u32, e.num_bits));
                }
            }
        }
        None
    };

    let last_s = enc_seqs.last()?;
    let mut ll_st = find_initial_state(&ll_fse, last_s.ll_code)?;
    let mut of_st = find_initial_state(&of_fse, last_s.of_code)?;
    let mut ml_st = find_initial_state(&ml_fse, last_s.ml_code)?;

    let mut trans_bits: Vec<(u32, u8, u32, u8, u32, u8)> = Vec::with_capacity(nseq.saturating_sub(1));
    for s in enc_seqs[..nseq - 1].iter().rev() {
        let (prev_of, of_b, of_nb) = find_prev_state(&of_fse, s.of_code, of_st)?;
        let (prev_ml, ml_b, ml_nb) = find_prev_state(&ml_fse, s.ml_code, ml_st)?;
        let (prev_ll, ll_b, ll_nb) = find_prev_state(&ll_fse, s.ll_code, ll_st)?;
        of_st = prev_of;
        ml_st = prev_ml;
        ll_st = prev_ll;
        trans_bits.push((ll_b, ll_nb, ml_b, ml_nb, of_b, of_nb));
    }
    trans_bits.reverse();

    let mut bbe = BackwardBitEncoder::default();
    bbe.push_msb_bits(ll_st as u32, ll_fse.accuracy_log);
    bbe.push_msb_bits(of_st as u32, of_fse.accuracy_log);
    bbe.push_msb_bits(ml_st as u32, ml_fse.accuracy_log);

    for (idx, s) in enc_seqs.iter().enumerate() {
        bbe.push_msb_bits(s.of_extra, s.of_code);
        bbe.push_msb_bits(s.ml_extra, s.ml_bits);
        bbe.push_msb_bits(s.ll_extra, s.ll_bits);
        if let Some(&(ll_b, ll_nb, ml_b, ml_nb, of_b, of_nb)) = trans_bits.get(idx) {
            bbe.push_msb_bits(ll_b, ll_nb);
            bbe.push_msb_bits(ml_b, ml_nb);
            bbe.push_msb_bits(of_b, of_nb);
        }
    }

    block.extend_from_slice(&bbe.finish());
    if block.len() < chunk.len() {
        Some(block)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstd_raw_rle_compressed_skippable_and_multiframe_roundtrip() {
        let mut ptx_like = Vec::new();
        for i in 0..120 {
            ptx_like.extend_from_slice(
                format!(
                    "    mad.lo.s32 %r{0}, %r1, %r2, {1};\n    ld.global.nc.f32 %f{0}, [%rd1 + {1}];\n",
                    i % 16,
                    i * 4
                )
                .as_bytes(),
            );
        }

        // 1. Raw frame
        let raw_f = build_zstd_raw_frame(&ptx_like);
        assert_eq!(decompress_zstd(&raw_f).expect("zstd raw"), ptx_like);

        // 2. RLE frame
        let rle_f = build_zstd_rle_frame(b'Z', 4096);
        assert_eq!(decompress_zstd(&rle_f).expect("zstd rle"), vec![b'Z'; 4096]);

        // 3. Compressed frame (Huffman literals + Predefined FSE sequences + XXH64)
        let comp_f = compress_zstd(&ptx_like);
        assert!(
            comp_f.len() < ptx_like.len() / 2,
            "expected strong Zstd compression ({} vs {})",
            comp_f.len(),
            ptx_like.len()
        );
        assert_eq!(decompress_zstd(&comp_f).expect("zstd compressed"), ptx_like);

        // 4. Multi-frame + skippable frame stream
        let mut multi = Vec::new();
        multi.extend_from_slice(&0x184D_2A55u32.to_le_bytes());
        multi.extend_from_slice(&4u32.to_le_bytes());
        multi.extend_from_slice(b"SKIP");
        multi.extend_from_slice(&comp_f);
        multi.extend_from_slice(&rle_f);
        let mut expected_multi = ptx_like.clone();
        expected_multi.extend_from_slice(&vec![b'Z'; 4096]);
        assert_eq!(
            decompress_zstd(&multi).expect("zstd multiframe + skippable"),
            expected_multi
        );

        // 5. Corrupted XXH64 checksum must fail
        let mut bad = comp_f;
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        assert!(decompress_zstd(&bad).is_err());
    }

    #[test]
    fn zstd_interoperability_across_fse_weights_4stream_huffman_treeless_and_repeat_offsets() {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let zstd_bin = ["zstd", "/usr/local/bin/zstd", "/opt/homebrew/bin/zstd"]
            .into_iter()
            .find(|cand| {
                Command::new(cand)
                    .arg("--version")
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success())
            });
        let Some(zstd_bin) = zstd_bin else {
            return;
        };

        // Large 300 KiB multi-block PTX corpus forcing multi-block Treeless literals,
        // 4-stream Huffman literals, FSE-compressed Huffman weights, FSE-compressed LL/ML/OF,
        // Repeat_Mode FSE tables, and repeat offsets (incl. lit_len == 0).
        let mut corpus = Vec::with_capacity(320 * 1024);
        for i in 0..4500 {
            corpus.extend_from_slice(
                format!(
                    ".visible .entry ggml_mul_mat_q4_0_{i}(.param .u64 src0, .param .u64 src1, .param .u64 dst) {{\n\
                     \t.reg .b32 %r<32>; .reg .b64 %rd<16>; .reg .f32 %f<16>;\n\
                     \tmov.u32 %r1, %tid.x;\n\
                     \tshfl.sync.down.b32 %r2, %r1, 4, 0x181f, 0xffffffff;\n\
                     \tlop3.b32 %r3, %r1, %r2, 0x0f0f0f0f, 0xe2;\n\
                     \tmul.hi.s32 %r4, %r3, 1431655766;\n\
                     \tret;\n}}\n"
                )
                .as_bytes(),
            );
        }

        for level in ["-1", "-3", "-9", "-19"] {
            let mut child = Command::new(zstd_bin)
                .args([level, "--check", "-c"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn zstd");
            child
                .stdin
                .as_mut()
                .expect("zstd stdin")
                .write_all(&corpus)
                .expect("write corpus to zstd");
            let out = child.wait_with_output().expect("wait zstd");
            assert!(out.status.success(), "zstd {level} failed");
            let decoded = decompress_zstd(&out.stdout)
                .unwrap_or_else(|e| panic!("decompress_zstd failed on zstd {level}: {e}"));
            assert_eq!(decoded, corpus, "mismatch on zstd {level}");
        }

        // Also verify external `zstd -d` accepts frames produced by our `compress_zstd`!
        let our_frame = compress_zstd(&corpus[..8192]);
        let mut dchild = Command::new(zstd_bin)
            .args(["-d", "-c"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn zstd -d");
        dchild
            .stdin
            .as_mut()
            .expect("zstd -d stdin")
            .write_all(&our_frame)
            .expect("write our_frame");
        let dout = dchild.wait_with_output().expect("wait zstd -d");
        assert!(dout.status.success(), "external zstd -d rejected our_frame");
        assert_eq!(dout.stdout, &corpus[..8192]);
    }
}
