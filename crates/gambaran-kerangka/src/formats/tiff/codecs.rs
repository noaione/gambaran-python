//! The decompressors and predictors a TIFF strip or tile goes through.
//!
//! The container is read by `gamut-ifd`; LZW and CCITT fax use this module's
//! own reusable decoders, Deflate reuses a `flate2::Decompress` (`zlib-rs`),
//! LZMA and Zstandard use their own crates, JPEG uses `zune-jpeg`, JPEG 2000
//! uses `hayro-jpeg2000`, LERC uses `lerc-reader`, and WebP stays with `wpd`.

use std::io::{self, Read};

use super::{
    fax::{self, FaxKind},
    lzw,
};

/// No compression: the chunk is its own bytes, cut at the stated size.
pub(super) const NONE: u16 = 1;
/// LZW, as TIFF spells it (modern MSB-first and pre-6.0 LSB-first).
pub(super) const LZW: u16 = 5;
/// Deflate, both the current code and Adobe's older one.
pub(super) const DEFLATE: [u16; 2] = [8, 32946];
/// PackBits.
pub(super) const PACKBITS: u16 = 32773;
/// LZMA, either the `.xz` stream `tifffile` writes or libtiff's own header.
pub(super) const LZMA: u16 = 34925;
/// Zstandard.
pub(super) const ZSTD: u16 = 50000;

/// Per-worker reusable decompression and predictor buffers.
#[derive(Default)]
pub(super) struct DecompressState {
    lzw: Option<lzw::LzwDecoder>,
    fax: Option<fax::FaxDecoder>,
    zlib: Option<flate2::Decompress>,
    pub(super) predictor_scratch: Vec<u8>,
    flip_scratch: Vec<u8>,
    pub(super) jpeg_scratch: Vec<u8>,
}

fn orient_bits<'a>(flip_scratch: &'a mut Vec<u8>, data: &'a [u8], fill_order: u16) -> &'a [u8] {
    if fill_order != 2 {
        return data;
    }
    flip_scratch.clear();
    flip_scratch.extend(data.iter().map(|byte| byte.reverse_bits()));
    flip_scratch.as_slice()
}

impl DecompressState {
    /// Unpacks a chunk directly into `dest`, returning the number of bytes written.
    pub(super) fn unpack_into(
        &mut self,
        compression: u16,
        fill_order: u16,
        predictor: u16,
        data: &[u8],
        dest: &mut [u8],
    ) -> io::Result<usize> {
        let data = orient_bits(&mut self.flip_scratch, data, fill_order);
        match compression {
            NONE => {
                let len = data.len().min(dest.len());
                dest[..len].copy_from_slice(&data[..len]);
                Ok(len)
            }
            LZW => self
                .lzw
                .get_or_insert_with(lzw::LzwDecoder::new)
                .decode_into(data, dest),
            c if DEFLATE.contains(&c) => inflate_into(&mut self.zlib, data, dest, predictor),
            PACKBITS => packbits_into(data, dest),
            LZMA => {
                let mut out = if data.starts_with(&[0xfd, b'7', b'z', b'X', b'Z', 0]) {
                    let mut reader = lzma_rust2::XzReader::new_mem_limit(data, false, 256 * 1024);
                    read_up_to(&mut reader, dest)?
                } else {
                    let mut reader = lzma_rust2::LzmaReader::new_mem_limit(data, 256 * 1024, None)
                        .map_err(io::Error::other)?;
                    read_up_to(&mut reader, dest)?
                };
                if out > dest.len() {
                    out = dest.len();
                }
                Ok(out)
            }
            ZSTD => {
                let mut reader =
                    ruzstd::decoding::StreamingDecoder::new(data).map_err(io::Error::other)?;
                read_up_to(&mut reader, dest)
            }
            other => Err(io::Error::other(format!(
                "compression {other} cannot be unpacked here"
            ))),
        }
    }

    /// Decodes a fax chunk directly into one-byte-per-pixel output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unfax_bytes(
        &mut self,
        compression: u16,
        fill_order: u16,
        options: u32,
        data: &[u8],
        width: usize,
        rows: usize,
        white: u8,
        black: u8,
        dest: &mut [u8],
    ) -> Option<usize> {
        let data = orient_bits(&mut self.flip_scratch, data, fill_order);
        let kind = FaxKind::from_tags(compression, options);
        let written = self
            .fax
            .get_or_insert_with(fax::FaxDecoder::new)
            .decode_bytes(kind, data, width, rows, white, black, dest);
        (written == rows).then_some(written)
    }

    /// Decodes a fax chunk into packed 1-bit rows (black = 1).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unfax_bits(
        &mut self,
        compression: u16,
        fill_order: u16,
        options: u32,
        data: &[u8],
        width: usize,
        rows: usize,
        dest: &mut [u8],
    ) -> Option<usize> {
        let data = orient_bits(&mut self.flip_scratch, data, fill_order);
        let kind = FaxKind::from_tags(compression, options);
        let written = self
            .fax
            .get_or_insert_with(fax::FaxDecoder::new)
            .decode_bits(kind, data, width, rows, dest);
        (written == rows).then_some(written)
    }
}

/// Inflates a zlib-wrapped or raw deflate chunk directly into `dest`.
///
/// Horizontal-predictor streams have small literal alphabets and long repeated
/// match distances where `zune-inflate` outperforms `zlib-rs`; dense streams
/// stay on `flate2`/`zlib-rs`. Both run on raw deflate without Adler-32
/// checksum overhead, matching `zune-tiff`.
fn inflate_into(
    zlib: &mut Option<flate2::Decompress>,
    data: &[u8],
    dest: &mut [u8],
    predictor: u16,
) -> io::Result<usize> {
    let raw = match data {
        [a, b, rest @ ..]
            if a & 0x0f == 8 && (u16::from(*a) << 8 | u16::from(*b)).is_multiple_of(31) =>
        {
            rest
        }
        _ => data,
    };
    if predictor == 2 {
        let mut decoder = zune_inflate::StreamingDecoder::new();
        decoder.set_limit(dest.len());
        let status = decoder.decode_chunk(raw, true, dest);
        let written = decoder.current_dest_offset().min(dest.len());
        if written == dest.len() || matches!(status, zune_inflate::DecodeStatus::Finished) {
            return Ok(written);
        }
    }
    let decompressor = zlib.get_or_insert_with(|| flate2::Decompress::new(false));
    decompressor.reset(false);
    let status = decompressor.decompress(raw, dest, flate2::FlushDecompress::Finish);
    let written = decompressor.total_out() as usize;
    match status {
        Ok(flate2::Status::StreamEnd | flate2::Status::Ok | flate2::Status::BufError)
            if written == dest.len() =>
        {
            Ok(written)
        }
        Ok(flate2::Status::StreamEnd) => Ok(written),
        Ok(status) => Err(io::Error::other(format!(
            "deflate stream stopped early ({status:?}, {written}/{})",
            dest.len()
        ))),
        Err(error) => Err(io::Error::other(error)),
    }
}

fn read_up_to(reader: &mut dyn Read, dest: &mut [u8]) -> io::Result<usize> {
    let mut written = 0;
    while written < dest.len() {
        match reader.read(&mut dest[written..])? {
            0 => break,
            n => written += n,
        }
    }
    Ok(written)
}

fn packbits_into(data: &[u8], dest: &mut [u8]) -> io::Result<usize> {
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
    Ok(out)
}

/// Converts multi-byte samples in `row` from file endianness to native order.
#[inline]
pub(super) fn to_native_in_place(row: &mut [u8], size: usize, little: bool) {
    if size <= 1 || little == cfg!(target_endian = "little") {
        return;
    }
    match size {
        2 => {
            for sample in row.as_chunks_mut::<2>().0 {
                *sample = u16::from_ne_bytes(*sample).swap_bytes().to_ne_bytes();
            }
        }
        4 => {
            for sample in row.as_chunks_mut::<4>().0 {
                *sample = u32::from_ne_bytes(*sample).swap_bytes().to_ne_bytes();
            }
        }
        8 => {
            for sample in row.as_chunks_mut::<8>().0 {
                *sample = u64::from_ne_bytes(*sample).swap_bytes().to_ne_bytes();
            }
        }
        _ => {}
    }
}

/// Undoes TIFF predictor 2 (horizontal differencing) or 3 (floating-point byte
/// shuffle + horizontal differencing) in place.
///
/// For predictor 2, samples must already be in native byte order.
/// For predictor 3, the output is always native-endian (`size` in `{2, 4, 8}`;
/// `size == 3` stays in file-native order for `f24` unpacking).
pub(super) fn unpredict_native(
    row: &mut [u8],
    predictor: u16,
    size: usize,
    samples: usize,
    scratch: &mut Vec<u8>,
) -> bool {
    match predictor {
        1 => true,
        2 => undo_horizontal(row, size, samples),
        3 => undo_float_predictor(row, size, samples, scratch),
        _ => false,
    }
}

/// Undoes horizontal differencing on native-endian samples of `size` bytes.
pub(super) fn undo_horizontal(row: &mut [u8], size: usize, samples: usize) -> bool {
    macro_rules! sums {
        ($t:ty, $n:literal, $s:literal) => {{
            let mut acc = [0 as $t; $s];
            for pixel in row.chunks_exact_mut($n * $s) {
                for (left, slot) in acc.iter_mut().zip(pixel.chunks_exact_mut($n)) {
                    let diff = <$t>::from_ne_bytes((&*slot).try_into().unwrap());
                    *left = left.wrapping_add(diff);
                    slot.copy_from_slice(&left.to_ne_bytes());
                }
            }
        }};
        ($t:ty, $n:literal) => {{
            match samples {
                1 => sums!($t, $n, 1),
                2 => sums!($t, $n, 2),
                3 => sums!($t, $n, 3),
                4 => sums!($t, $n, 4),
                0 => return false,
                _ => {
                    let stride = samples * $n;
                    let limit = row.len() / $n * $n;
                    for i in (stride..limit).step_by($n) {
                        let prev = <$t>::from_ne_bytes(
                            row[i - stride..i - stride + $n].try_into().unwrap(),
                        );
                        let cur = <$t>::from_ne_bytes(row[i..i + $n].try_into().unwrap());
                        row[i..i + $n].copy_from_slice(&prev.wrapping_add(cur).to_ne_bytes());
                    }
                }
            }
            true
        }};
    }
    match size {
        1 => sums!(u8, 1),
        2 => sums!(u16, 2),
        4 => sums!(u32, 4),
        8 => sums!(u64, 8),
        _ => false,
    }
}

/// Undoes the TIFF floating-point predictor (3), writing native-endian floats
/// (or big-endian bytes for 24-bit floats, matching MSB-first byte planes).
fn undo_float_predictor(
    row: &mut [u8],
    size: usize,
    samples: usize,
    scratch: &mut Vec<u8>,
) -> bool {
    if !matches!(size, 2 | 3 | 4 | 8) || !row.len().is_multiple_of(size) {
        return false;
    }
    if !undo_horizontal(row, 1, samples) {
        return false;
    }
    let count = row.len() / size;
    scratch.clear();
    scratch.extend_from_slice(row);
    match size {
        4 => {
            let p0 = &scratch[..count];
            let p1 = &scratch[count..2 * count];
            let p2 = &scratch[2 * count..3 * count];
            let p3 = &scratch[3 * count..4 * count];
            for (i, target) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let value = u32::from_be_bytes([p0[i], p1[i], p2[i], p3[i]]);
                *target = value.to_ne_bytes();
            }
            true
        }
        2 => {
            let p0 = &scratch[..count];
            let p1 = &scratch[count..2 * count];
            for (i, target) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let value = u16::from_be_bytes([p0[i], p1[i]]);
                *target = value.to_ne_bytes();
            }
            true
        }
        8 => {
            for (i, target) in row.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let value = u64::from_be_bytes([
                    scratch[i],
                    scratch[count + i],
                    scratch[2 * count + i],
                    scratch[3 * count + i],
                    scratch[4 * count + i],
                    scratch[5 * count + i],
                    scratch[6 * count + i],
                    scratch[7 * count + i],
                ]);
                *target = value.to_ne_bytes();
            }
            true
        }
        3 => {
            // Leave assembled f24 triples in big-endian order; the f24 unpacker reads BE.
            for (i, target) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *target = [scratch[i], scratch[count + i], scratch[2 * count + i]];
            }
            true
        }
        _ => false,
    }
}

/// Inverts `Photometric::WhiteIsZero` native-endian samples in place.
#[inline]
pub(super) fn invert_in_place(row: &mut [u8], size: usize, float: bool, signed: bool) {
    if signed && !float {
        return;
    }
    match (size, float) {
        (1, false) => {
            for byte in row.iter_mut() {
                *byte = !*byte;
            }
        }
        (2, false) => {
            for sample in row.as_chunks_mut::<2>().0 {
                let value = u16::from_ne_bytes(*sample);
                *sample = (u16::MAX - value).to_ne_bytes();
            }
        }
        (4, false) => {
            for sample in row.as_chunks_mut::<4>().0 {
                let value = u32::from_ne_bytes(*sample);
                *sample = (u32::MAX - value).to_ne_bytes();
            }
        }
        (4, true) => {
            for sample in row.as_chunks_mut::<4>().0 {
                let value = f32::from_ne_bytes(*sample);
                *sample = (1.0 - value).to_ne_bytes();
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictors_come_off() {
        let mut scratch = Vec::new();
        let mut row = [1u8, 0, 2, 0, 255, 255];
        to_native_in_place(&mut row, 2, true);
        assert!(unpredict_native(&mut row, 2, 2, 1, &mut scratch));
        assert_eq!(row, [1, 0, 3, 0, 2, 0]);

        let mut row = [0u8, 1, 0, 2];
        to_native_in_place(&mut row, 2, false);
        assert!(unpredict_native(&mut row, 2, 2, 1, &mut scratch));
        assert_eq!(row, [1, 0, 3, 0]);

        let mut row = [10u8, 20, 30, 1, 2, 3];
        assert!(unpredict_native(&mut row, 2, 1, 3, &mut scratch));
        assert_eq!(row, [10, 20, 30, 11, 22, 33]);

        let mut out = [0u8; 6];
        let n = packbits_into(&[1, 5, 6, 254, 9, 128, 0, 4], &mut out).unwrap();
        assert_eq!(&out[..n], [5, 6, 9, 9, 9, 4]);
    }

    #[test]
    fn the_floating_point_predictor_assembles_big_endian() {
        let mut row = [0x3fu8, 0x41, 0x80, 0x00];
        let mut scratch = Vec::new();
        assert!(unpredict_native(&mut row, 3, 4, 1, &mut scratch));
        assert_eq!(f32::from_ne_bytes(row), 1.0);
    }

    #[test]
    fn a_short_chunk_is_not_read_past() {
        let mut state = DecompressState::default();
        let mut out = [0u8; 8];
        assert_eq!(state.unpack_into(NONE, 1, 1, &[1, 2], &mut out).unwrap(), 2);
        assert_eq!(&out[..2], &[1, 2]);
        assert!(state.unpack_into(ZSTD, 1, 1, &[0; 4], &mut out).is_err());
    }
}
