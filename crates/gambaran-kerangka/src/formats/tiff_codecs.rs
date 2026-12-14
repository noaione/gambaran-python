//! The decompressors a tiff strip or tile goes through.
//!
//! The container is read by `gamut-ifd`; every codec is decoded here or by the
//! crate that owns it, so the reader above never depends on a decoder it cannot
//! name. LZW, Deflate, LZMA and Zstandard use their own crates, CCITT fax uses
//! `hayro-ccitt`, JPEG uses `zune-jpeg`, JPEG 2000 uses `hayro-jpeg2000`, and
//! PackBits is small enough to be written out. WebP stays with `wpd`, through
//! the webp module's `decode_packed`.

use std::io::Read;

/// No compression: the chunk is its own bytes, cut at the stated size.
const NONE: u16 = 1;
/// LZW, as TIFF spells it.
const LZW: u16 = 5;
/// Deflate, both the current code and Adobe's older one.
const DEFLATE: [u16; 2] = [8, 32946];
/// PackBits.
const PACKBITS: u16 = 32773;
/// LZMA, either the `.xz` stream `tifffile` writes or libtiff's own header.
const LZMA: u16 = 34925;
/// Zstandard.
const ZSTD: u16 = 50000;

/// At most `limit` bytes of what a chunk holds.
pub(super) fn unpack(compression: u16, data: &[u8], limit: usize) -> std::io::Result<Vec<u8>> {
    let drain = |reader: &mut dyn Read| -> std::io::Result<Vec<u8>> {
        let mut out = Vec::new();
        reader.take(limit as u64).read_to_end(&mut out)?;
        Ok(out)
    };
    match compression {
        NONE => Ok(data[..data.len().min(limit)].to_vec()),
        LZW => {
            let mut decoder =
                weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
            let mut out = vec![0; limit];
            let (mut read, mut written) = (0, 0);
            while written < limit {
                let step = decoder.decode_bytes(&data[read..], &mut out[written..]);
                read += step.consumed_in;
                written += step.consumed_out;
                match step.status.map_err(std::io::Error::other)? {
                    weezl::LzwStatus::Ok if step.consumed_in + step.consumed_out > 0 => {}
                    _ => break,
                }
            }
            out.truncate(written);
            Ok(out)
        }
        c if DEFLATE.contains(&c) => drain(&mut flate2::read::ZlibDecoder::new(data)),
        PACKBITS => Ok(packbits(data, limit)),
        LZMA => {
            // A `.xz` stream is what `tifffile` writes; libtiff writes the
            // `.lzma` header (properties, dictionary size, uncompressed size)
            // in front of a raw stream.
            if data.starts_with(&[0xfd, b'7', b'z', b'X', b'Z', 0]) {
                let mut reader = lzma_rust2::XzReader::new_mem_limit(data, false, 256 * 1024);
                drain(&mut reader)
            } else {
                let mut reader = lzma_rust2::LzmaReader::new_mem_limit(data, 256 * 1024, None)
                    .map_err(std::io::Error::other)?;
                drain(&mut reader)
            }
        }
        ZSTD => {
            let mut reader =
                ruzstd::decoding::StreamingDecoder::new(data).map_err(std::io::Error::other)?;
            drain(&mut reader)
        }
        other => Err(std::io::Error::other(format!(
            "compression {other} cannot be unpacked here"
        ))),
    }
}

/// Unpacks a chunk directly into the slice the frame will be written from.
///
/// Only the codecs whose output is the chunk's bytes in order are here; the
/// predictors and byte-order swaps still run on the destination afterwards.
pub(super) fn unpack_into(compression: u16, data: &[u8], dest: &mut [u8]) -> std::io::Result<()> {
    match compression {
        NONE => {
            let source = data
                .get(..dest.len())
                .ok_or_else(|| std::io::Error::other("a chunk holds less than the page states"))?;
            dest.copy_from_slice(source);
            Ok(())
        }
        c if DEFLATE.contains(&c) => {
            let mut decoder = flate2::read::ZlibDecoder::new(data);
            decoder.read_exact(dest)?;
            Ok(())
        }
        PACKBITS => packbits_into(data, dest),
        other => Err(std::io::Error::other(format!(
            "compression {other} cannot be unpacked into a slice"
        ))),
    }
}

fn packbits_into(data: &[u8], dest: &mut [u8]) -> std::io::Result<()> {
    let mut at = 0;
    let mut out = 0;
    while at < data.len() && out < dest.len() {
        let header = data[at] as i8;
        at += 1;
        if header >= 0 {
            let count = header as usize + 1;
            let take = count
                .min(data.len().saturating_sub(at))
                .min(dest.len() - out);
            dest[out..out + take].copy_from_slice(&data[at..at + take]);
            out += take;
            at += take;
            if take < count {
                break;
            }
        } else if header != -128 {
            let Some(&value) = data.get(at) else {
                break;
            };
            let count = 1 + usize::from(header.unsigned_abs());
            let take = count.min(dest.len() - out);
            dest[out..out + take].fill(value);
            out += take;
            at += 1;
            if take < count {
                break;
            }
        }
    }
    if out == dest.len() {
        Ok(())
    } else {
        Err(std::io::Error::other("a packbits chunk is short"))
    }
}

fn packbits(data: &[u8], limit: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < data.len() && out.len() < limit {
        let header = data[at] as i8;
        at += 1;
        if header >= 0 {
            let end = (at + header as usize + 1).min(data.len());
            out.extend_from_slice(&data[at..end]);
            at = end;
        } else if header != -128 {
            let Some(&value) = data.get(at) else { break };
            out.resize(out.len() + 1 + usize::from(header.unsigned_abs()), value);
            at += 1;
        }
    }
    out.truncate(limit);
    out
}

/// What one fax chunk is coded as.
pub(super) struct Fax {
    pub compression: u16,
    pub options: u32,
    pub columns: u32,
}

/// Packs the decoder's rows into bits, a black pixel being one.
struct Bits {
    out: Vec<u8>,
    columns: usize,
    rows: u32,
    wanted: u32,
}

impl hayro_ccitt::Decoder for Bits {
    fn push_row(&mut self, changes: &[u32]) {
        if self.rows == self.wanted {
            return;
        }
        let start = self.out.len();
        self.out.resize(start + self.columns.div_ceil(8), 0);
        // The row starts white, so every other run between changes is black.
        for run in changes.chunks(2) {
            let from = (run[0] as usize).min(self.columns);
            let to = run.get(1).map_or(self.columns, |&to| to as usize);
            for x in from..to.min(self.columns) {
                self.out[start + x / 8] |= 0x80 >> (x % 8);
            }
        }
        self.rows += 1;
    }
}

/// At most `rows` rows of packed black-and-white bits.
pub(super) fn unfax(data: &[u8], fax: &Fax, rows: u32) -> Option<Vec<u8>> {
    use hayro_ccitt::{DecodeSettings, EncodingMode};
    let encoding = match fax.compression {
        4 => EncodingMode::Group4,
        // Bit 0 of T4Options says some lines are coded against the one above.
        3 if fax.options & 1 != 0 => EncodingMode::Group3_2D,
        _ => EncodingMode::Group3_1D,
    };
    let settings = DecodeSettings {
        columns: fax.columns,
        rows,
        end_of_block: false,
        end_of_line: fax.compression == 3,
        // Compression 2 starts every row on a byte and marks no line ends.
        rows_are_byte_aligned: fax.compression == 2,
        encoding,
        strict: false,
        cancel: None,
    };
    let mut bits = Bits {
        out: Vec::new(),
        columns: fax.columns as usize,
        rows: 0,
        wanted: rows,
    };
    // A stream may complain about what follows its last row.
    let _ = hayro_ccitt::decode(data, &mut bits, &settings);
    (bits.rows == rows).then_some(bits.out)
}

/// Takes the horizontal or floating point predictor off a row.
///
/// `size` is the width of one sample in bytes and `samples` the number of
/// samples a pixel holds in this chunk, which is one for a separate plane. The
/// floating point predictor always stores its shuffled bytes most significant
/// first, whatever order the samples themselves are in, so that arm writes
/// native-endian floats and the caller must not swap them again.
pub(super) fn unpredict(
    row: &mut [u8],
    predictor: u16,
    size: usize,
    samples: usize,
    little: bool,
    scratch: &mut Vec<u8>,
) -> bool {
    match (predictor, size) {
        (1, _) => true,
        (2, 1) => {
            for index in samples..row.len() {
                row[index] = row[index].wrapping_add(row[index - samples]);
            }
            true
        }
        (2, 2 | 4) => {
            let count = row.len() / size;
            for index in samples..count {
                let previous = read_sample(&row[(index - samples) * size..], size, little);
                let value = read_sample(&row[index * size..], size, little).wrapping_add(previous);
                write_sample(&mut row[index * size..], size, little, value);
            }
            true
        }
        (3, 2 | 4) => {
            if !row.len().is_multiple_of(size) {
                return false;
            }
            for index in samples..row.len() {
                row[index] = row[index].wrapping_add(row[index - samples]);
            }
            let plane = row.len() / size;
            scratch.clear();
            scratch.extend_from_slice(row);
            if size == 4 {
                for (index, target) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let value = u32::from_be_bytes([
                        scratch[index],
                        scratch[plane + index],
                        scratch[2 * plane + index],
                        scratch[3 * plane + index],
                    ]);
                    *target = value.to_ne_bytes();
                }
            } else {
                for (index, target) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let value = u16::from_be_bytes([scratch[index], scratch[plane + index]]);
                    *target = value.to_ne_bytes();
                }
            }
            true
        }
        _ => false,
    }
}

fn read_sample(bytes: &[u8], size: usize, little: bool) -> u64 {
    let bytes = &bytes[..size];
    if little {
        bytes.iter().enumerate().fold(0, |value, (index, byte)| {
            value | (u64::from(*byte) << (8 * index))
        })
    } else {
        bytes
            .iter()
            .fold(0, |value, byte| value << 8 | u64::from(*byte))
    }
}

fn write_sample(bytes: &mut [u8], size: usize, little: bool, value: u64) {
    for (index, slot) in bytes[..size].iter_mut().enumerate() {
        let shift = if little {
            8 * index
        } else {
            8 * (size - 1 - index)
        };
        *slot = (value >> shift) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictors_come_off() {
        // One sample a pixel, sixteen bit, both byte orders.
        let mut row = [1u8, 0, 2, 0, 255, 255];
        let mut scratch = Vec::new();
        assert!(unpredict(&mut row, 2, 2, 1, true, &mut scratch));
        assert_eq!(row, [1, 0, 3, 0, 2, 0]);
        let mut row = [0u8, 1, 0, 2];
        assert!(unpredict(&mut row, 2, 2, 1, false, &mut scratch));
        assert_eq!(row, [0, 1, 0, 3]);

        // Three samples a pixel, one byte each: the first sample of the second
        // pixel adds to the first sample of the first, not to the byte before it.
        let mut row = [10u8, 20, 30, 1, 2, 3];
        assert!(unpredict(&mut row, 2, 1, 3, true, &mut scratch));
        assert_eq!(row, [10, 20, 30, 11, 22, 33]);

        assert_eq!(
            packbits(&[1, 5, 6, 254, 9, 128, 0, 4], 64),
            [5, 6, 9, 9, 9, 4]
        );
    }

    #[test]
    fn the_floating_point_predictor_assembles_big_endian() {
        // The shuffled plan for 1.0f32 is 3f 80 00 00, most significant byte
        // plane first; horizontal differencing with one sample a pixel turns
        // that into 3f 41 80 00.
        let mut row = [0x3fu8, 0x41, 0x80, 0x00];
        let mut scratch = Vec::new();
        assert!(unpredict(&mut row, 3, 4, 1, true, &mut scratch));
        assert_eq!(f32::from_ne_bytes(row), 1.0);
    }

    #[test]
    fn a_short_chunk_is_not_read_past() {
        assert!(unpack(NONE, &[1, 2], 8).is_ok_and(|out| out == [1, 2]));
        assert!(unpack(ZSTD, &[0; 4], 8).is_err());
    }
}
