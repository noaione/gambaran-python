//! TIFF pages the `tiff` crate cannot read, rewritten into ones it can.
//!
//! The crate has no decoder for fax G3, Zstandard or LZMA, ignores a reversed
//! bit order (and so reads wrong pixels), fails on LZW tiles it reads a row at a
//! time, and panics on planar tiles. For those the chunks are unpacked here and
//! appended to a copy of the file, with a new directory that points at them.
//! Everything else about the page is then read the ordinary way.

use std::{
    io::{Read, Seek},
    path::Path,
};

use tiff::{decoder::Decoder, tags::Tag};

use crate::{
    decoder::image_error,
    error::{ImgSeqError, Result},
};

const COMPRESSION: u16 = 259;
const PHOTOMETRIC: u16 = 262;
const FILL_ORDER: u16 = 266;
const STRIP_OFFSETS: u16 = 273;
const ROWS_PER_STRIP: u16 = 278;
const STRIP_COUNTS: u16 = 279;
const PREDICTOR: u16 = 317;
const TILE_WIDTH: u16 = 322;
const TILE_LENGTH: u16 = 323;
const TILE_OFFSETS: u16 = 324;
const TILE_COUNTS: u16 = 325;

/// A copy of `data` whose only directory is the one at `ifd`, with the `set`
/// tags replaced and the `drop` ones gone.
fn rewrite(mut data: Vec<u8>, ifd: u64, set: &[(u16, Vec<u64>)], drop: &[u16]) -> Option<Vec<u8>> {
    let little = data.starts_with(b"II");
    let bytes = |value: u64, size: usize| -> Vec<u8> {
        if little {
            value.to_le_bytes()[..size].to_vec()
        } else {
            value.to_be_bytes()[8 - size..].to_vec()
        }
    };
    let number = |data: &[u8], at: usize, size: usize| -> Option<u64> {
        let bytes = data.get(at..at.checked_add(size)?)?;
        let add = |value: u64, byte: &u8| value << 8 | u64::from(*byte);
        Some(if little {
            bytes.iter().rev().fold(0, add)
        } else {
            bytes.iter().fold(0, add)
        })
    };
    // BigTIFF has a wider count, wider entries and wider offsets.
    let big = number(&data, 2, 2)? == 43;
    let (count_size, entry_size, wide) = if big { (8, 20, 8) } else { (2, 12, 4) };
    let start = usize::try_from(ifd).ok()?;
    let count = usize::try_from(number(&data, start, count_size)?).ok()?;
    let mut entries = Vec::new();
    for index in 0..count.min(data.len() / entry_size) {
        let at = start + count_size + index * entry_size;
        let tag = number(&data, at, 2)? as u16;
        if !drop.contains(&tag) && !set.iter().any(|(set, _)| *set == tag) {
            entries.push((tag, data.get(at..at + entry_size)?.to_vec()));
        }
    }
    for (tag, values) in set {
        let long = matches!(
            *tag,
            STRIP_OFFSETS | ROWS_PER_STRIP | STRIP_COUNTS | TILE_OFFSETS | TILE_COUNTS
        );
        // SHORT, LONG or LONG8.
        let (kind, size) = match (long, big) {
            (false, _) => (3, 2),
            (true, false) => (4, 4),
            (true, true) => (16, 8),
        };
        let mut payload: Vec<u8> = values.iter().flat_map(|&v| bytes(v, size)).collect();
        if payload.len() > wide {
            data.resize(data.len().next_multiple_of(2), 0);
            let at = data.len() as u64;
            data.append(&mut payload);
            payload = bytes(at, wide);
        }
        payload.resize(wide, 0);
        let mut entry = bytes(u64::from(*tag), 2);
        entry.extend(bytes(kind, 2));
        entry.extend(bytes(values.len() as u64, wide));
        entry.extend(payload);
        entries.push((*tag, entry));
    }
    entries.sort_by_key(|(tag, _)| *tag);
    data.resize(data.len().next_multiple_of(2), 0);
    let new = data.len() as u64;
    if !big && u32::try_from(new).is_err() {
        return None;
    }
    data.extend(bytes(entries.len() as u64, count_size));
    entries
        .into_iter()
        .for_each(|(_, entry)| data.extend(entry));
    data.extend(bytes(0, wide));
    let header = if big { 8 } else { 4 };
    data.get_mut(header..header + wide)?
        .copy_from_slice(&bytes(new, wide));
    Some(data)
}

/// The page at `ifd` calling itself gray, which is how a palette page is stored.
pub(super) fn as_gray(data: &[u8], ifd: u64) -> Option<Vec<u8>> {
    rewrite(data.to_vec(), ifd, &[(PHOTOMETRIC, vec![1])], &[])
}

/// What one fax chunk is coded as.
struct Fax {
    compression: u16,
    options: u32,
    columns: u32,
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

fn unfax(data: &[u8], fax: &Fax, rows: u32) -> Option<Vec<u8>> {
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

/// At most `limit` bytes of what a chunk holds.
fn unpack(data: &[u8], compression: u16, limit: usize) -> std::io::Result<Vec<u8>> {
    let drain = |reader: &mut dyn Read| {
        let mut out = Vec::new();
        reader.take(limit as u64).read_to_end(&mut out)?;
        Ok(out)
    };
    match compression {
        1 => Ok(data[..data.len().min(limit)].to_vec()),
        5 => {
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
        8 | 32946 => drain(&mut flate2::read::ZlibDecoder::new(data)),
        32773 => Ok(packbits(data, limit)),
        34925 => drain(&mut lzma_rust2::XzReader::new_mem_limit(
            data,
            false,
            256 * 1024,
        )),
        50000 => drain(
            &mut ruzstd::decoding::StreamingDecoder::new(data).map_err(std::io::Error::other)?,
        ),
        _ => Err(std::io::Error::other(format!(
            "compression {compression} cannot be unpacked here"
        ))),
    }
}

/// Takes the horizontal or floating point predictor off a row of one plane.
fn unpredict(row: &mut [u8], predictor: u32, size: usize, little: bool) -> bool {
    match (predictor, size) {
        (1, _) => true,
        (2, 1 | 2 | 4) => {
            let read = |bytes: &[u8]| {
                let add = |value: u32, byte: &u8| value << 8 | u32::from(*byte);
                if little {
                    bytes.iter().rev().fold(0, add)
                } else {
                    bytes.iter().fold(0, add)
                }
            };
            let mut sum = 0u32;
            for sample in row.chunks_exact_mut(size) {
                sum = sum.wrapping_add(read(sample));
                let value = if little {
                    sum.to_le_bytes()
                } else {
                    (sum << (32 - 8 * size)).to_be_bytes()
                };
                sample.copy_from_slice(&value[..size]);
            }
            true
        }
        (3, 2 | 4 | 8) => {
            for at in 1..row.len() {
                row[at] = row[at].wrapping_add(row[at - 1]);
            }
            // The bytes of every sample, most significant first, then the next.
            let shuffled = row.to_vec();
            let samples = row.len() / size;
            for (index, sample) in row.chunks_exact_mut(size).enumerate() {
                for (byte, slot) in sample.iter_mut().enumerate() {
                    let byte = if little { size - 1 - byte } else { byte };
                    *slot = shuffled[byte * samples + index];
                }
            }
            true
        }
        _ => false,
    }
}

fn numbers<R: Read + Seek>(decoder: &mut Decoder<R>, tag: u16) -> Vec<u64> {
    decoder
        .get_tag_u64_vec(Tag::from_u16_exhaustive(tag))
        .unwrap_or_default()
}

fn number<R: Read + Seek>(decoder: &mut Decoder<R>, tag: u16, default: u64) -> u64 {
    numbers(decoder, tag).first().copied().unwrap_or(default)
}

/// The page the decoder is at, rewritten if the crate could not read it as it
/// stands. `None` when it can.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the page needs rewriting and its chunks cannot
/// be unpacked.
pub(super) fn plain<R: Read + Seek>(
    decoder: &mut Decoder<R>,
    data: &[u8],
    path: &Path,
) -> Result<Option<Vec<u8>>> {
    let compression = number(decoder, COMPRESSION, 1) as u16;
    // JPEG and WebP chunks are streams of their own with no bit order to undo.
    let opaque = matches!(compression, 6 | 7 | 50001);
    let reversed = number(decoder, FILL_ORDER, 1) == 2 && !opaque;
    let tiled = !numbers(decoder, TILE_OFFSETS).is_empty();
    let samples = number(decoder, 277, 1).max(1);
    let planar = number(decoder, 284, 1) == 2 && samples > 1;
    // YCbCr keeps its chroma in units, so its chunks have no simple size, and
    // only plain strips of them are read.
    let units = number(decoder, PHOTOMETRIC, 0) == 6;
    let needed = reversed
        || matches!(compression, 2 | 3 | 34925 | 50000)
        || (tiled && (compression == 5 || planar))
        || (units && !opaque && (tiled || compression != 1));
    if !needed {
        return Ok(None);
    }
    let broken = |what: &str| image_error("decode", path, what.to_owned());
    if opaque {
        return Err(broken("planar tiles compressed this way are not decoded"));
    }

    let (width, height) = decoder
        .dimensions()
        .map_err(|error| image_error("decode", path, error))?;
    let (width, height) = (width as usize, height as usize);
    let bits = number(decoder, 258, 1) as usize;
    let predictor = number(decoder, PREDICTOR, 1) as u32;
    let (chunk_width, chunk_height, offsets, counts) = if tiled {
        (
            number(decoder, TILE_WIDTH, 0) as usize,
            number(decoder, TILE_LENGTH, 0) as usize,
            numbers(decoder, TILE_OFFSETS),
            numbers(decoder, TILE_COUNTS),
        )
    } else {
        (
            width,
            (number(decoder, ROWS_PER_STRIP, height as u64) as usize).min(height),
            numbers(decoder, STRIP_OFFSETS),
            numbers(decoder, STRIP_COUNTS),
        )
    };
    // A tile is no business being far larger than its picture.
    if chunk_width == 0
        || chunk_height == 0
        || chunk_width > width.saturating_mul(4).max(4096)
        || chunk_height > height.saturating_mul(4).max(4096)
        || !(1..=64).contains(&bits)
        || samples > 64
    {
        return Err(broken("the page states chunks of an impossible size"));
    }
    let planes = if planar { samples as usize } else { 1 };
    let per_chunk = if planar { 1 } else { samples as usize };
    let across = if tiled {
        width.div_ceil(chunk_width)
    } else {
        1
    };
    let down = height.div_ceil(chunk_height);
    let expected = across * down * planes;
    if offsets.len() < expected || counts.len() < expected {
        return Err(broken("the page lists fewer chunks than it needs"));
    }
    let row_bytes = (chunk_width * per_chunk * bits).div_ceil(8);

    let mut chunks = Vec::with_capacity(expected);
    for index in 0..expected {
        let rows = if tiled {
            chunk_height
        } else {
            chunk_height.min(height - (index % down) * chunk_height)
        };
        let at = usize::try_from(offsets[index]).unwrap_or(usize::MAX);
        let length = usize::try_from(counts[index]).unwrap_or(usize::MAX);
        let mut raw = data
            .get(at..at.saturating_add(length))
            .ok_or_else(|| broken("a chunk runs past the end of the file"))?
            .to_vec();
        if reversed {
            raw.iter_mut().for_each(|byte| *byte = byte.reverse_bits());
        }
        let full = row_bytes
            .checked_mul(rows)
            .filter(|&size| size <= isize::MAX as usize / 2)
            .ok_or_else(|| broken("a chunk is larger than this platform can hold"))?;
        let chunk = if matches!(compression, 2..=4) {
            let fax = Fax {
                compression,
                options: number(decoder, 292, 0) as u32,
                columns: chunk_width as u32,
            };
            unfax(&raw, &fax, rows as u32).ok_or_else(|| broken("a fax chunk is cut short"))?
        } else {
            let limit = if units { full * 2 + 64 } else { full };
            unpack(&raw, compression, limit).map_err(|error| image_error("decode", path, error))?
        };
        if !units && chunk.len() < full {
            return Err(broken("a chunk holds less than the page states"));
        }
        chunks.push(chunk);
    }

    let little = data.starts_with(b"II");
    let ifd = decoder
        .ifd_pointer()
        .ok_or_else(|| broken("the page has no directory"))?
        .0;
    let mut drop = vec![FILL_ORDER];
    let mut set = vec![(COMPRESSION, vec![1])];
    let untiled = tiled && (planar || units);
    if tiled && units {
        // The units of every tile, row by row, into one strip.
        let (h, v) = match numbers(decoder, 530)[..] {
            [h, v] if (1..=4).contains(&h) && (1..=4).contains(&v) => (h as usize, v as usize),
            _ => (2, 2),
        };
        if !chunk_width.is_multiple_of(h) || !chunk_height.is_multiple_of(v) || planar {
            return Err(broken("the tiles do not hold whole chroma units"));
        }
        let unit = h * v + 2;
        let line = width.div_ceil(h) * unit;
        let tile_line = chunk_width / h * unit;
        let lines = height.div_ceil(v);
        let mut whole = vec![0u8; line * lines];
        for (index, tile) in chunks.iter().enumerate() {
            let (x, y) = (
                index % across * tile_line,
                index / across * (chunk_height / v),
            );
            for (row, from) in tile.chunks_exact(tile_line).enumerate() {
                if y + row >= lines || x >= line {
                    break;
                }
                let used = tile_line.min(line - x);
                let to = (y + row) * line + x;
                whole[to..to + used].copy_from_slice(&from[..used]);
            }
        }
        chunks = vec![whole];
        drop.extend([TILE_WIDTH, TILE_LENGTH, TILE_OFFSETS, TILE_COUNTS]);
        set.push((ROWS_PER_STRIP, vec![height as u64]));
    } else if untiled {
        // Each plane becomes one strip, the predictor taken off tile by tile as
        // it starts again in every one.
        if !bits.is_multiple_of(8) {
            return Err(broken("planar tiles of packed samples are not decoded"));
        }
        let size = bits / 8;
        let line = width * size;
        let mut joined = Vec::with_capacity(planes);
        for plane in 0..planes {
            let mut whole = vec![0u8; line * height];
            for index in 0..across * down {
                let (x, y) = (index % across * chunk_width, index / across * chunk_height);
                let tile = &mut chunks[plane * across * down + index];
                for (row, from) in tile.chunks_exact_mut(row_bytes).enumerate() {
                    if y + row >= height {
                        break;
                    }
                    if !unpredict(from, predictor, size, little) {
                        return Err(broken("the predictor is not one this reader undoes"));
                    }
                    let used = (chunk_width * size).min(line - x * size);
                    let to = (y + row) * line + x * size;
                    whole[to..to + used].copy_from_slice(&from[..used]);
                }
            }
            joined.push(whole);
        }
        chunks = joined;
        drop.extend([TILE_WIDTH, TILE_LENGTH, TILE_OFFSETS, TILE_COUNTS]);
        set.push((ROWS_PER_STRIP, vec![height as u64]));
        set.push((PREDICTOR, vec![1]));
    }

    let mut out = data.to_vec();
    let mut places = Vec::with_capacity(chunks.len());
    let mut sizes = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        out.try_reserve(chunk.len())
            .map_err(ImgSeqError::from_display)?;
        places.push(out.len() as u64);
        sizes.push(chunk.len() as u64);
        out.extend(chunk);
    }
    if tiled && !untiled {
        set.extend([(TILE_OFFSETS, places), (TILE_COUNTS, sizes)]);
    } else {
        set.extend([(STRIP_OFFSETS, places), (STRIP_COUNTS, sizes)]);
    }
    rewrite(out, ifd, &set, &drop)
        .map(Some)
        .ok_or_else(|| broken("the page cannot be rewritten"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictors_come_off() {
        let mut row = [1u8, 0, 2, 0, 255, 255];
        assert!(unpredict(&mut row, 2, 2, true));
        assert_eq!(row, [1, 0, 3, 0, 2, 0]);
        let mut row = [0u8, 1, 0, 2];
        assert!(unpredict(&mut row, 2, 2, false));
        assert_eq!(row, [0, 1, 0, 3]);
        assert_eq!(
            packbits(&[1, 5, 6, 254, 9, 128, 0, 4], 64),
            [5, 6, 9, 9, 9, 4]
        );
    }

    #[test]
    fn a_short_chunk_is_not_read_past() {
        assert!(unpack(&[1, 2], 1, 8).is_ok_and(|out| out == [1, 2]));
        assert!(unpack(&[0; 4], 50000, 8).is_err());
    }
}
