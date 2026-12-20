//! LZW as used in TIFF: 9 to 12 bit codes over bytes.
//!
//! Modern TIFF stores codes MSB-first with an early bit-width switch; pre-TIFF
//! 6.0 writers stored them LSB-first without the early switch. The table lives
//! inside [`LzwDecoder`] so strips reuse it without allocating.

use std::io;

const MAX_CODES: usize = 4096;
const MIN_CODE_BITS: u32 = 9;
const MAX_CODE_BITS: u32 = 12;
const CLEAR: u32 = 256;
const END: u32 = 257;
const FIRST_FREE: u32 = 258;
const NONE: usize = usize::MAX;
const COPY_SIZE: usize = 16;

trait CodeReader {
    /// Codes before the table fills at which the reader widens its bit width.
    const EARLY_CHANGE: u32;
    fn new() -> Self;
    fn next(&mut self, data: &[u8], bits: u32) -> Option<u32>;
}

/// MSB-first reader using direct 64-bit loads on the hot path.
struct MsbReader {
    bit_pos: usize,
}

impl CodeReader for MsbReader {
    const EARLY_CHANGE: u32 = 1;

    #[inline(always)]
    fn new() -> Self {
        Self { bit_pos: 0 }
    }

    #[inline(always)]
    fn next(&mut self, data: &[u8], bits: u32) -> Option<u32> {
        let byte = self.bit_pos >> 3;
        let shift = (self.bit_pos & 7) as u32;
        if let Some(chunk) = data.get(byte..byte + 8) {
            let word = u64::from_be_bytes(chunk.try_into().unwrap());
            let code = ((word << shift) >> (64 - bits)) as u32;
            self.bit_pos += bits as usize;
            return Some(code);
        }
        let avail_bits = (data.len().saturating_sub(byte) * 8).saturating_sub(shift as usize);
        if avail_bits < bits as usize {
            return None;
        }
        let mut tail = [0u8; 8];
        let rest = &data[byte..];
        tail[..rest.len()].copy_from_slice(rest);
        let word = u64::from_be_bytes(tail);
        let code = ((word << shift) >> (64 - bits)) as u32;
        self.bit_pos += bits as usize;
        Some(code)
    }
}

/// LSB-first reader for pre-TIFF 6.0 streams.
struct LsbReader {
    buffer: u64,
    available: u32,
    position: usize,
}

impl CodeReader for LsbReader {
    const EARLY_CHANGE: u32 = 0;

    fn new() -> Self {
        Self {
            buffer: 0,
            available: 0,
            position: 0,
        }
    }

    #[inline(always)]
    fn next(&mut self, data: &[u8], bits: u32) -> Option<u32> {
        while self.available < bits {
            let byte = *data.get(self.position)?;
            self.buffer |= u64::from(byte) << self.available;
            self.available += 8;
            self.position += 1;
        }
        let code = (self.buffer & ((1 << bits) - 1)) as u32;
        self.buffer >>= bits;
        self.available -= bits;
        Some(code)
    }
}

/// Reusable TIFF LZW decoder.
pub(super) struct LzwDecoder {
    start: [u32; MAX_CODES],
    length: [u32; MAX_CODES],
}

impl LzwDecoder {
    pub(super) fn new() -> Self {
        Self {
            start: [0; MAX_CODES],
            length: [0; MAX_CODES],
        }
    }

    /// Decompresses `data` directly into `out`, returning bytes written.
    pub(super) fn decode_into(&mut self, data: &[u8], out: &mut [u8]) -> io::Result<usize> {
        if out.len() > u32::MAX as usize {
            return Err(io::Error::other("an LZW strip is larger than 4 GB"));
        }
        // Streams start with CLEAR (256) in 9 bits: 0x80 MSB-first, or 0x00
        // followed by an odd byte LSB-first.
        let old = matches!(data, [0, second, ..] if second & 1 == 1);
        if old {
            self.decode_with::<LsbReader>(data, out)
        } else {
            self.decode_with::<MsbReader>(data, out)
        }
    }

    fn decode_with<R: CodeReader>(&mut self, data: &[u8], out: &mut [u8]) -> io::Result<usize> {
        let mut reader = R::new();
        let mut bits = MIN_CODE_BITS;
        let mut next = FIRST_FREE;
        let mut previous = NONE;
        let mut position = 0;

        while position < out.len() {
            let Some(code) = reader.next(data, bits) else {
                break;
            };
            let this = position;

            if code < CLEAR {
                out[position] = code as u8;
                position += 1;
            } else if code == CLEAR {
                bits = MIN_CODE_BITS;
                next = FIRST_FREE;
                previous = NONE;
                continue;
            } else if code == END {
                break;
            } else {
                let (from, len) = if code < next {
                    let idx = code as usize;
                    (self.start[idx] as usize, self.length[idx] as usize)
                } else if code == next && previous != NONE {
                    (previous, this - previous + 1)
                } else {
                    return Err(io::Error::other("invalid code in LZW stream"));
                };
                let write = len.min(out.len() - position);
                copy_string(out, from, position, write);
                position += write;
            }

            if previous != NONE && (next as usize) < MAX_CODES {
                let idx = next as usize;
                self.start[idx] = previous as u32;
                self.length[idx] = (this - previous + 1) as u32;
                next += 1;
                if next + R::EARLY_CHANGE >= (1 << bits) && bits < MAX_CODE_BITS {
                    bits += 1;
                }
            }
            previous = this;
        }
        Ok(position)
    }
}

/// Copies `len` bytes from `out[from..]` to `out[to..]`, handling overlapping
/// run-length strings. Caller ensures `to + len <= out.len()`.
#[inline(always)]
fn copy_string(out: &mut [u8], from: usize, to: usize, len: usize) {
    let dist = to - from;
    if dist >= COPY_SIZE && to + COPY_SIZE <= out.len() && len <= COPY_SIZE {
        let (written, rest) = out.split_at_mut(to);
        rest[..COPY_SIZE].copy_from_slice(&written[from..from + COPY_SIZE]);
        return;
    }
    if dist >= COPY_SIZE {
        let (written, rest) = out.split_at_mut(to);
        let src = &written[from..];
        let mut i = 0;
        while i + COPY_SIZE <= len && i + COPY_SIZE <= src.len() {
            rest[i..i + COPY_SIZE].copy_from_slice(&src[i..i + COPY_SIZE]);
            i += COPY_SIZE;
        }
        for j in i..len {
            out[to + j] = out[from + j];
        }
        return;
    }
    // Short/overlapping repeat: scalar byte copy propagates newly written bytes.
    for i in 0..len {
        out[to + i] = out[from + i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_msb(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buffer = 0u32;
        let mut used = 0u32;
        let mut emit = |code: u32, bits: u32| {
            buffer |= code << (32 - bits - used);
            used += bits;
            while used >= 8 {
                out.push((buffer >> 24) as u8);
                buffer <<= 8;
                used -= 8;
            }
        };
        let mut table = std::collections::HashMap::<(u32, u8), u32>::new();
        let mut bits = MIN_CODE_BITS;
        let mut next = FIRST_FREE;
        emit(CLEAR, bits);
        if let Some((&first, rest)) = data.split_first() {
            let mut prefix = u32::from(first);
            for &byte in rest {
                if let Some(&code) = table.get(&(prefix, byte)) {
                    prefix = code;
                    continue;
                }
                emit(prefix, bits);
                table.insert((prefix, byte), next);
                next += 1;
                if next == (1 << bits) && bits < MAX_CODE_BITS {
                    bits += 1;
                }
                if next as usize == MAX_CODES - 1 {
                    emit(CLEAR, bits);
                    table.clear();
                    bits = MIN_CODE_BITS;
                    next = FIRST_FREE;
                }
                prefix = u32::from(byte);
            }
            emit(prefix, bits);
            if next + 1 == (1 << bits) && bits < MAX_CODE_BITS {
                bits += 1;
            }
        }
        emit(END, bits);
        if used > 0 {
            out.push((buffer >> 24) as u8);
        }
        out
    }

    fn encode_lsb(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut buffer = 0u32;
        let mut used = 0u32;
        let mut emit = |code: u32, bits: u32| {
            buffer |= code << used;
            used += bits;
            while used >= 8 {
                out.push(buffer as u8);
                buffer >>= 8;
                used -= 8;
            }
        };
        let mut table = std::collections::HashMap::<(u32, u8), u32>::new();
        let mut bits = MIN_CODE_BITS;
        let mut next = FIRST_FREE;
        emit(CLEAR, bits);
        if let Some((&first, rest)) = data.split_first() {
            let mut prefix = u32::from(first);
            for &byte in rest {
                if let Some(&code) = table.get(&(prefix, byte)) {
                    prefix = code;
                    continue;
                }
                emit(prefix, bits);
                table.insert((prefix, byte), next);
                next += 1;
                if next == (1 << bits) + 1 && bits < MAX_CODE_BITS {
                    bits += 1;
                }
                if next as usize == MAX_CODES {
                    emit(CLEAR, bits);
                    table.clear();
                    bits = MIN_CODE_BITS;
                    next = FIRST_FREE;
                }
                prefix = u32::from(byte);
            }
            emit(prefix, bits);
            if next == (1 << bits) && bits < MAX_CODE_BITS {
                bits += 1;
            }
        }
        emit(END, bits);
        if used > 0 {
            out.push(buffer as u8);
        }
        out
    }

    #[test]
    fn round_trips_msb_and_lsb_across_width_switches() {
        let mut state = 1u32;
        let noise: Vec<u8> = (0..18_000)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (state >> 16) as u8
            })
            .collect();
        let repeats = vec![42u8; 6000];
        let mut decoder = LzwDecoder::new();
        for sample in [
            &noise[..0],
            &noise[..17],
            &noise[..511],
            &noise[..512],
            &noise[..2050],
            &noise[..],
            &repeats[..],
        ] {
            let msb = encode_msb(sample);
            let mut out = vec![0u8; sample.len()];
            let n = decoder.decode_into(&msb, &mut out).unwrap();
            assert_eq!(n, sample.len());
            assert_eq!(out, sample);

            let lsb = encode_lsb(sample);
            let mut out = vec![0u8; sample.len()];
            let n = decoder.decode_into(&lsb, &mut out).unwrap();
            assert_eq!(n, sample.len());
            assert_eq!(out, sample);
        }
    }

    #[test]
    fn rejects_code_not_in_table() {
        let mut decoder = LzwDecoder::new();
        // CLEAR (256), then code 300 which has no entry.
        let bad = [0x80, 0x4B, 0x00, 0x00];
        let mut out = [0u8; 8];
        assert!(decoder.decode_into(&bad, &mut out).is_err());
    }
}
