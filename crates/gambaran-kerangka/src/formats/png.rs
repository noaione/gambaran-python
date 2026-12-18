//! The probe and decode for a png, read with the `zune-png` crate.
//!
//! A png states its own colour in the `cICP` chunk, with the H.273 code points
//! the other containers use, and the crate does not expose it; the chunk is a
//! handful of bytes in the metadata at the front, so a small chunk walk reads
//! it and the source IHDR the palette layout needs. See
//! `docs/improvements/08-color-metadata.md`.
//!
//! The crate decodes every PNG layout to interleaved samples, expanding
//! palettes and tRNS the way the rest of the readers hand out pixels. A page
//! whose palette the caller keeps is read from its chunks and IDAT here, since
//! zune-png only hands out expanded RGB; that path also covers Adam7.

use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::{Duration, Instant},
};

use crate::layout::ColorType;

use crate::{
    color::Cicp,
    decoder::{
        DecodeTimings, DecodedImage, Demand, ImageInfo, InputReader, Pixels, Source as ImageSource,
        image_error,
    },
    error::{ImgSeqError, Result},
    exif::{dpi_of, orientation_of},
    formats::identify::{self, Format},
    layout::{Orientation, SourceColorType},
    pixel::{Palette, PaletteFormat, PixelFormat, Transform},
};
use zune_core::{bit_depth::BitDepth, colorspace::ColorSpace, options::DecoderOptions};
use zune_png::PngDecoder;

/// The bytes every png starts with, which is also how a file that is not one is
/// declined without reading further.
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Bytes of the checksum that follows every chunk payload.
const CRC_LENGTH: usize = 4;

/// How far into a file the chunks are read. Every writer that writes a `cICP`
/// writes it among the chunks that come before the image data, and this is far
/// past the metadata any real file holds.
const CHUNK_LIMIT: usize = 1024 * 1024;

/// The three-bit colour type an indexed page states in its IHDR.
const INDEXED_COLOR_TYPE: u8 = 3;

/// One Adam7 pass as `(x start, y start, x step, y step)`.
const ADAM7_PASSES: [(u32, u32, u32, u32); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

/// The deflate window fdeflate needs kept behind the current output.
const LOOKBACK_SIZE: usize = 32 * 1024;

/// The options every zune-png decoder here is built with.
///
/// zune-png's default limits refuse an image wider or taller than 16384 pixels,
/// and a png has no such bound. Samples stay big-endian, which is what [`decode`]
/// swaps and what the APNG canvas keeps.
pub(crate) fn options() -> DecoderOptions {
    DecoderOptions::default()
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX)
}

/// Whether `path` names a png.
///
/// The extension is what selects this module, the same way it selects the
/// still-image `cICp` reader and the animation adapter above it.
#[must_use]
pub fn owns(path: &Path) -> bool {
    // Content first: a file whose bytes say it is something else is that
    // something else however it is named, and the extension is the hint a
    // format with no signature of its own has to fall back on. See
    // [`identify::owns`](crate::formats::identify::owns).
    crate::formats::identify::owns(crate::formats::identify::Format::Png, path)
}

/// What the header chunks state that zune-png does not hand out.
#[derive(Default)]
struct HeaderFacts {
    bit_depth: Option<u8>,
    color_type: Option<u8>,
    cicp: Option<Cicp>,
    content_light_level: Option<u32>,
    mastering_max_luminance: Option<u32>,
}

/// Reads chunks until the image data starts, collecting the IHDR colour, the
/// `cICP` and the HDR light levels.
///
/// A chunk written after the image data is not what a png states about its
/// samples, so the walk stops there rather than reading the whole file. A
/// truncated or malformed chunk ends it too, which leaves that file with the
/// properties its decoded color type alone describes.
fn header_facts(mut file: impl Read) -> HeaderFacts {
    let mut facts = HeaderFacts::default();
    let mut signature = [0; 8];
    if file.read_exact(&mut signature).is_err() || signature != SIGNATURE {
        return facts;
    }
    let mut read = signature.len();
    loop {
        let mut header = [0; 8];
        if file.read_exact(&mut header).is_err() {
            break;
        }
        let Ok(length) = usize::try_from(u32::from_be_bytes([
            header[0], header[1], header[2], header[3],
        ])) else {
            break;
        };
        let kind = &header[4..];
        if kind == b"IDAT" || kind == b"IEND" {
            break;
        }
        let Some(next) = read
            .checked_add(header.len())
            .and_then(|read| read.checked_add(length))
            .and_then(|read| read.checked_add(CRC_LENGTH))
        else {
            break;
        };
        if next > CHUNK_LIMIT {
            break;
        }
        read = next;
        let wanted = match kind {
            b"IHDR" if length == 13 => Some(13),
            b"cICP" if length == 4 && facts.cicp.is_none() => Some(4),
            b"cLLI" if length == 8 => Some(8),
            b"mDCv" if length == 24 => Some(24),
            _ => None,
        };
        let mut payload = [0u8; 24];
        if let Some(wanted) = wanted {
            if file.read_exact(&mut payload[..wanted]).is_err() {
                break;
            }
            match kind {
                b"IHDR" => {
                    facts.bit_depth = Some(payload[8]);
                    facts.color_type = Some(payload[9]);
                }
                b"cICP" => facts.cicp = cicp_chunk(&payload[..4]),
                b"cLLI" => {
                    facts.content_light_level = Some(u32::from_be_bytes([
                        payload[0], payload[1], payload[2], payload[3],
                    ]));
                }
                b"mDCv" => {
                    facts.mastering_max_luminance = Some(u32::from_be_bytes([
                        payload[16],
                        payload[17],
                        payload[18],
                        payload[19],
                    ]));
                }
                _ => {}
            }
        } else if discard(&mut file, length).is_err() {
            break;
        }
        if file.read_exact(&mut [0; CRC_LENGTH]).is_err() {
            break;
        }
    }
    facts
}

fn discard(file: &mut impl Read, mut remaining: usize) -> std::io::Result<()> {
    let mut scratch = [0u8; 1024];
    while remaining > 0 {
        let take = remaining.min(scratch.len());
        file.read_exact(&mut scratch[..take])?;
        remaining -= take;
    }
    Ok(())
}

/// The colour a `cICP` chunk among the header chunks states, if any.
#[cfg(test)]
fn cicp_from(file: impl Read) -> Option<Cicp> {
    header_facts(file).cicp
}

/// The colour description a `cICP` chunk payload states.
///
/// The payload is four bytes: the primaries, transfer and matrix code points,
/// then the video full range flag, each of them the parameter of the same name
/// in h.273. The code points are single bytes here, unlike the 16 bit fields an
/// `nclx` box holds, so a file that states one this module has no property for
/// states it as it is: the mapping in [`Cicp`] is what turns a code point into a
/// property, or leaves it unset.
///
/// The flag is a whole byte that conforming files write as `0` or `1` (the png
/// specification's own examples are `09 12 00 01` and `01 01 00 00`), so it is
/// read as a flag rather than as the top bit of a bit field the way an `nclx`
/// box stores it. Any nonzero byte is the full range, which reads a file that
/// carried the `nclx` convention into this chunk as the writer meant it.
fn cicp_chunk(payload: &[u8]) -> Option<Cicp> {
    let [primaries, transfer, matrix, full_range, ..] = payload else {
        return None;
    };
    Some(Cicp {
        primaries: *primaries,
        transfer: *transfer,
        matrix: *matrix,
        full_range: *full_range != 0,
    })
}

/// Probes a png without decoding its picture, from the zune-png header.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file cannot be read or its header cannot be
/// parsed.
pub fn image_info(
    source: &ImageSource,
    apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
    file: &mut InputReader,
) -> Result<Option<ImageInfo>> {
    let label = source.label_path();
    // The content decides, not the name. This asked the extension, which is the
    // one thing plan 34 is about: the decode next door answered from the bytes, so
    // a renamed page was *described* by one reader and *decoded* by another, and
    // that only ever worked while the generic decoder could describe it too.
    if !identify::route_agrees_source(route, crate::formats::identify::Format::Png, source) {
        return Ok(None);
    }
    // The decoder borrows the open it is handed, so what it states is copied
    // out of it before the chunk walk below wants the same handle again.
    let (width, height, color_type, has_icc_profile, icc_profile, dpi, exif, orientation) = {
        let mut decoder = PngDecoder::new_with_options(&mut *file, options());
        decoder
            .decode_headers()
            .map_err(|error| image_error("create decoder for", label, error))?;
        let header = decoder
            .info()
            .ok_or_else(|| image_error("create decoder for", label, "the png has no header"))?;
        let color_type = expanded_color_type(decoder.colorspace(), decoder.depth(), label)?;
        let width = u32::try_from(header.width)
            .map_err(|_| image_error("create decoder for", label, "png width does not fit"))?;
        let height = u32::try_from(header.height)
            .map_err(|_| image_error("create decoder for", label, "png height does not fit"))?;
        let exif: Option<std::sync::Arc<[u8]>> =
            header.exif.as_deref().map(std::sync::Arc::<[u8]>::from);
        let dpi = header
            .phys_info
            .and_then(|dims| {
                if dims.unit_specifier == 1 && dims.ppu_x > 0 && dims.ppu_y > 0 {
                    Some((
                        f64::from(dims.ppu_x) * 0.0254,
                        f64::from(dims.ppu_y) * 0.0254,
                    ))
                } else {
                    None
                }
            })
            .or_else(|| exif.as_deref().and_then(dpi_of));
        let orientation = exif
            .as_deref()
            .and_then(orientation_of)
            .unwrap_or(Orientation::NoTransforms);
        (
            width,
            height,
            color_type,
            header.icc_profile.is_some(),
            header
                .icc_profile
                .as_ref()
                .map(|profile| std::sync::Arc::from(profile.as_slice())),
            dpi,
            exif,
            orientation,
        )
    };
    file.seek(SeekFrom::Start(0))
        .map_err(|error| image_error("read", label, error))?;
    let facts = header_facts(&mut *file);
    let palette_bits = if facts.color_type == Some(INDEXED_COLOR_TYPE) {
        facts.bit_depth
    } else {
        None
    };
    // `cLLi`, else the mastering display, in units of 0.0001 cd/m².
    let content_peak = facts
        .content_light_level
        .filter(|&peak| peak > 0)
        .or_else(|| facts.mastering_max_luminance.filter(|&peak| peak > 0))
        .map(|peak| peak as f32 / 10000.0);

    Ok(Some(ImageInfo {
        extra: gambaran_dasar::decoder::Extra {
            palette_bits,
            content_peak,
            ..Default::default()
        },
        route: None,
        subimage: None,
        source: source.clone(),
        width,
        height,
        color_type,
        // The label a png reports is the name of the layout its samples decode
        // to, except for a palette page, whose indices can be handed out as
        // they are.
        original_color_type: if palette_bits.is_some() {
            SourceColorType::Palette
        } else {
            SourceColorType::from(color_type)
        },
        has_icc_profile,
        icc_profile,
        dpi,
        has_exif: exif.is_some(),
        exif,
        cicp: facts.cicp,
        // A png states no chroma sample position: it is grey or r,g,b.
        chroma_location: None,
        orientation,
        transform: if apply_rotation {
            Transform::from_orientation(orientation)
        } else {
            Transform::IDENTITY
        },
        format: PixelFormat::from_color_type(color_type).ok_or_else(|| {
            ImgSeqError::new(format!(
                "image '{}' has a colour type this plugin has no format for",
                label.display()
            ))
        })?,
    }))
}

/// The layout zune-png's decoded samples are written as.
///
/// The eight arms are the eight layouts an expanded png can produce: a palette
/// index widened to r,g,b, a `tRNS` turned into an alpha channel, and a one,
/// two or four bit grey page widened to eight bits.
fn expanded_color_type(
    space: Option<ColorSpace>,
    depth: Option<BitDepth>,
    path: &Path,
) -> Result<ColorType> {
    let Some(space) = space else {
        return Err(image_error(
            "create decoder for",
            path,
            "the png states no colour space",
        ));
    };
    let Some(depth) = depth else {
        return Err(image_error(
            "create decoder for",
            path,
            "the png states no bit depth",
        ));
    };
    Ok(match (space, depth) {
        (ColorSpace::Luma, BitDepth::Eight) => ColorType::L8,
        (ColorSpace::Luma, BitDepth::Sixteen) => ColorType::L16,
        (ColorSpace::LumaA, BitDepth::Eight) => ColorType::La8,
        (ColorSpace::LumaA, BitDepth::Sixteen) => ColorType::La16,
        (ColorSpace::RGB, BitDepth::Eight) => ColorType::Rgb8,
        (ColorSpace::RGB, BitDepth::Sixteen) => ColorType::Rgb16,
        (ColorSpace::RGBA, BitDepth::Eight) => ColorType::Rgba8,
        (ColorSpace::RGBA, BitDepth::Sixteen) => ColorType::Rgba16,
        (space, depth) => {
            return Err(image_error(
                "create decoder for",
                path,
                format!("a {space:?} page of {depth:?} bits is not a layout this plugin reads"),
            ));
        }
    })
}

/// The fields of an indexed png's chunks that the streaming reader needs.
struct IndexedHeader {
    width: u32,
    height: u32,
    bit_depth: u8,
    interlaced: bool,
    palette: Vec<u8>,
    trns: Option<Vec<u8>>,
}

fn read_exact_or(reader: &mut InputReader, buf: &mut [u8], path: &Path) -> Result<()> {
    reader
        .read_exact(buf)
        .map_err(|error| image_error("decode", path, error))
}

fn skip_crc(reader: &mut InputReader, path: &Path) -> Result<()> {
    let mut crc = [0u8; CRC_LENGTH];
    read_exact_or(reader, &mut crc, path)
}

/// Reads chunk headers and payloads before the first IDAT, leaving the reader
/// at that chunk's payload.
fn parse_indexed_header(reader: &mut InputReader, path: &Path) -> Result<(IndexedHeader, u64)> {
    let mut signature = [0u8; 8];
    read_exact_or(reader, &mut signature, path)?;
    if signature != SIGNATURE {
        return Err(image_error("decode", path, "the file is not a png"));
    }
    let mut width = None;
    let mut height = None;
    let mut bit_depth = None;
    let mut interlaced = false;
    let mut palette = None;
    let mut trns = None;
    loop {
        let mut header = [0u8; 8];
        read_exact_or(reader, &mut header, path)?;
        let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let kind = [header[4], header[5], header[6], header[7]];
        match &kind {
            b"IHDR" => {
                if length != 13 {
                    return Err(image_error("decode", path, "png IHDR is not 13 bytes"));
                }
                let mut data = [0u8; 13];
                read_exact_or(reader, &mut data, path)?;
                width = Some(u32::from_be_bytes([data[0], data[1], data[2], data[3]]));
                height = Some(u32::from_be_bytes([data[4], data[5], data[6], data[7]]));
                bit_depth = Some(data[8]);
                if data[9] != INDEXED_COLOR_TYPE {
                    return Err(image_error(
                        "decode",
                        path,
                        format!("png colour type {} is not indexed", data[9]),
                    ));
                }
                if data[10] != 0 || data[11] != 0 {
                    return Err(image_error(
                        "decode",
                        path,
                        "png uses an unsupported compression or filter method",
                    ));
                }
                interlaced = match data[12] {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(image_error(
                            "decode",
                            path,
                            format!("png interlace method {other} is unsupported"),
                        ));
                    }
                };
                skip_crc(reader, path)?;
            }
            b"PLTE" => {
                let size = usize::try_from(length)
                    .map_err(|_| image_error("decode", path, "png palette is too large"))?;
                let mut entries = vec![0u8; size];
                read_exact_or(reader, &mut entries, path)?;
                skip_crc(reader, path)?;
                palette = Some(entries);
            }
            b"tRNS" => {
                let size = usize::try_from(length)
                    .map_err(|_| image_error("decode", path, "png transparency is too large"))?;
                let mut entries = vec![0u8; size];
                read_exact_or(reader, &mut entries, path)?;
                skip_crc(reader, path)?;
                trns = Some(entries);
            }
            b"IDAT" => {
                let Some(width) = width else {
                    return Err(image_error("decode", path, "png has no IHDR chunk"));
                };
                let Some(height) = height else {
                    return Err(image_error("decode", path, "png has no IHDR chunk"));
                };
                let Some(bit_depth) = bit_depth else {
                    return Err(image_error("decode", path, "png has no IHDR bit depth"));
                };
                let Some(palette) = palette else {
                    return Err(image_error("decode", path, "indexed PNG has no PLTE chunk"));
                };
                if palette.is_empty() || !palette.len().is_multiple_of(3) {
                    return Err(image_error(
                        "decode",
                        path,
                        "indexed PNG has malformed PLTE",
                    ));
                }
                return Ok((
                    IndexedHeader {
                        width,
                        height,
                        bit_depth,
                        interlaced,
                        palette,
                        trns,
                    },
                    u64::from(length),
                ));
            }
            b"IEND" => break,
            _ => {
                let skip = i64::from(length) + i64::from(CRC_LENGTH as u32);
                reader
                    .seek(SeekFrom::Current(skip))
                    .map_err(|error| image_error("decode", path, error))?;
            }
        }
    }
    Err(image_error("decode", path, "png has no IDAT chunk"))
}

/// Reads the concatenated IDAT payloads, skipping the chunk headers and
/// checksums between them.
struct IdatReader<'a> {
    reader: &'a mut InputReader,
    remaining: u64,
    done: bool,
}

impl<'a> IdatReader<'a> {
    fn new(reader: &'a mut InputReader, first_length: u64) -> Self {
        Self {
            reader,
            remaining: first_length,
            done: false,
        }
    }
}

impl Read for IdatReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.done {
                return Ok(0);
            }
            if self.remaining == 0 {
                let mut crc = [0u8; CRC_LENGTH];
                if self.reader.read_exact(&mut crc).is_err() {
                    self.done = true;
                    return Ok(0);
                }
                let mut header = [0u8; 8];
                if self.reader.read_exact(&mut header).is_err() {
                    self.done = true;
                    return Ok(0);
                }
                let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
                if &header[4..] != b"IDAT" {
                    self.done = true;
                    return Ok(0);
                }
                self.remaining = u64::from(length);
                continue;
            }
            let limit = usize::try_from(self.remaining.min(buf.len() as u64)).unwrap_or(buf.len());
            let read = self.reader.read(&mut buf[..limit])?;
            if read == 0 {
                self.done = true;
                return Ok(0);
            }
            self.remaining -= read as u64;
            return Ok(read);
        }
    }
}

fn pass_dimensions(width: u32, height: u32, index: usize) -> (u32, u32) {
    let (x0, y0, dx, dy) = ADAM7_PASSES[index];
    let pass_width = width.saturating_sub(x0).div_ceil(dx);
    let pass_height = height.saturating_sub(y0).div_ceil(dy);
    (pass_width, pass_height)
}

fn row_bytes_for(width: usize, bits: usize) -> Option<usize> {
    width
        .checked_mul(bits)
        .and_then(|value| value.checked_add(7))
        .map(|value| value / 8)
}

fn unpack_line(line: &[u8], dest: &mut [u8], bits: usize) {
    match bits {
        4 => {
            let pairs = dest.len() / 2;
            for (index, &byte) in line.iter().take(pairs).enumerate() {
                dest[index * 2] = byte >> 4;
                dest[index * 2 + 1] = byte & 0x0F;
            }
            if dest.len() % 2 == 1 {
                dest[dest.len() - 1] = line[pairs] >> 4;
            }
        }
        2 => {
            let groups = dest.len() / 4;
            for (index, &byte) in line.iter().take(groups).enumerate() {
                let base = index * 4;
                dest[base] = byte >> 6;
                dest[base + 1] = (byte >> 4) & 0b11;
                dest[base + 2] = (byte >> 2) & 0b11;
                dest[base + 3] = byte & 0b11;
            }
            let base = groups * 4;
            if base < dest.len() {
                let byte = line[groups];
                for (offset, index) in (base..dest.len()).enumerate() {
                    dest[index] = (byte >> (6 - 2 * offset)) & 0b11;
                }
            }
        }
        _ => {
            let groups = dest.len() / 8;
            for (index, &byte) in line.iter().take(groups).enumerate() {
                let base = index * 8;
                for bit in 0..8 {
                    dest[base + bit] = (byte >> (7 - bit)) & 1;
                }
            }
            let base = groups * 8;
            if base < dest.len() {
                let byte = line[groups];
                for (offset, index) in (base..dest.len()).enumerate() {
                    dest[index] = (byte >> (7 - offset)) & 1;
                }
            }
        }
    }
}

fn paeth(left: u8, up: u8, upper_left: u8) -> u8 {
    let p = i32::from(left) + i32::from(up) - i32::from(upper_left);
    let pa = (p - i32::from(left)).abs();
    let pb = (p - i32::from(up)).abs();
    let pc = (p - i32::from(upper_left)).abs();
    if pa <= pb && pa <= pc {
        left
    } else if pb <= pc {
        up
    } else {
        upper_left
    }
}

fn unfilter_into(
    filter: u8,
    source: &[u8],
    previous: &[u8],
    dest: &mut [u8],
    bpp: usize,
    path: &Path,
) -> Result<()> {
    match filter {
        0 => dest.copy_from_slice(source),
        1 => {
            for i in 0..source.len() {
                let left = if i >= bpp { dest[i - bpp] } else { 0 };
                dest[i] = source[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..source.len() {
                dest[i] = source[i].wrapping_add(previous[i]);
            }
        }
        3 => {
            for i in 0..source.len() {
                let left = if i >= bpp {
                    u16::from(dest[i - bpp])
                } else {
                    0
                };
                let up = u16::from(previous[i]);
                dest[i] = source[i].wrapping_add(((left + up) / 2) as u8);
            }
        }
        4 => {
            for i in 0..source.len() {
                let left = if i >= bpp { dest[i - bpp] } else { 0 };
                let upper_left = if i >= bpp { previous[i - bpp] } else { 0 };
                dest[i] = source[i].wrapping_add(paeth(left, previous[i], upper_left));
            }
        }
        other => {
            return Err(image_error(
                "decode",
                path,
                format!("png filter type {other} is unsupported"),
            ));
        }
    }
    Ok(())
}

/// Streams scanlines out of the IDAT stream through fdeflate, keeping the
/// decompression window intact.
struct IdatInflater<'a> {
    decompressor: fdeflate::Decompressor,
    idat: IdatReader<'a>,
    input: Vec<u8>,
    input_start: usize,
    input_end: usize,
    eof: bool,
    window: Vec<u8>,
    filled: usize,
    start: usize,
}

impl<'a> IdatInflater<'a> {
    fn new(reader: &'a mut InputReader, first_idat: u64, max_row: usize, total: usize) -> Self {
        let mut decompressor = fdeflate::Decompressor::new();
        decompressor.ignore_adler32();
        let preferred = LOOKBACK_SIZE.max(max_row).saturating_add(64 * 1024);
        let window_len = total.min(preferred).max(max_row).max(1);
        Self {
            decompressor,
            idat: IdatReader::new(reader, first_idat),
            input: vec![0u8; 32 * 1024],
            input_start: 0,
            input_end: 0,
            eof: false,
            window: vec![0u8; window_len],
            filled: 0,
            start: 0,
        }
    }

    fn compact(&mut self) {
        let keep_from = self.filled.saturating_sub(LOOKBACK_SIZE);
        let discard = self.start.min(keep_from);
        if discard > 0 {
            self.window.copy_within(discard..self.filled, 0);
            self.filled -= discard;
            self.start -= discard;
        }
    }

    /// Makes at least `needed` bytes available from `start`; answers `false`
    /// when the stream ends first.
    fn ensure(&mut self, needed: usize, path: &Path) -> Result<bool> {
        while self.filled - self.start < needed {
            self.compact();
            if self.filled >= self.window.len() {
                return Ok(false);
            }
            if self.input_start == self.input_end && !self.eof {
                let read = self
                    .idat
                    .read(&mut self.input)
                    .map_err(|error| image_error("decode", path, error))?;
                if read == 0 {
                    self.eof = true;
                } else {
                    self.input_start = 0;
                    self.input_end = read;
                }
            }
            let end_of_input = self.eof && self.input_start == self.input_end;
            let input = &self.input[self.input_start..self.input_end];
            let window_len = self.window.len();
            let (consumed, produced) = self
                .decompressor
                .read(
                    input,
                    &mut self.window[..window_len],
                    self.filled,
                    end_of_input,
                )
                .map_err(|error| {
                    image_error(
                        "decode",
                        path,
                        format!("png image data is corrupt: {error:?}"),
                    )
                })?;
            self.input_start += consumed;
            self.filled += produced;
            if self.decompressor.is_done() {
                if self.filled - self.start < needed {
                    return Ok(false);
                }
                break;
            }
            if consumed == 0 && produced == 0 {
                if end_of_input {
                    return Ok(false);
                }
                if self.input_start == self.input_end {
                    continue;
                }
                return Err(image_error(
                    "decode",
                    path,
                    "png image data made no progress",
                ));
            }
        }
        Ok(true)
    }

    fn row(&self, needed: usize) -> &[u8] {
        &self.window[self.start..self.start + needed]
    }

    fn advance(&mut self, amount: usize) {
        self.start += amount;
    }
}

fn ensure_row(
    inflater: &mut IdatInflater<'_>,
    needed: usize,
    path: &Path,
    allow_truncated: bool,
) -> Result<bool> {
    match inflater.ensure(needed, path) {
        Ok(true) => Ok(true),
        Ok(false) if allow_truncated => Ok(false),
        Ok(false) => Err(image_error(
            "decode",
            path,
            "png image data is shorter than its header states",
        )),
        Err(_) if allow_truncated => Ok(false),
        Err(error) => Err(error),
    }
}

/// Decodes an indexed png into palette indices, keeping the palette and reading
/// the packed samples zune-png does not hand out.
///
/// zune-png expands every palette to r,g,b and offers no identity transform, so
/// the IDAT stream is inflated here one scanline at a time with fdeflate and
/// unfiltered and deinterlaced. The packed rows are unpacked straight into the
/// one index buffer, which is the shape [`Pixels::Indexed`] hands out.
fn decode_indexed_png(
    reader: &mut InputReader,
    info: &ImageInfo,
    open: Duration,
) -> Result<DecodedImage> {
    let label = info.label_path();
    let (header, first_idat) = parse_indexed_header(reader, label)?;
    let IndexedHeader {
        width,
        height,
        bit_depth,
        interlaced,
        palette: entries,
        trns,
    } = header;
    if (width, height) != (info.width, info.height) {
        return Err(image_error(
            "decode",
            label,
            "image dimensions changed after probing",
        ));
    }
    let bits = bit_depth as usize;
    if !matches!(bits, 1 | 2 | 4 | 8) {
        return Err(image_error(
            "decode",
            label,
            format!("unsupported indexed PNG bit depth {bits}"),
        ));
    }
    let palette = if let Some(trns) = trns.as_deref() {
        let count = entries.len() / 3;
        let mut rgba = Vec::with_capacity(count * 4);
        for (i, rgb) in entries.as_chunks::<3>().0.iter().enumerate() {
            rgba.extend_from_slice(rgb);
            rgba.push(trns.get(i).copied().unwrap_or(255));
        }
        Palette::new(PaletteFormat::Rgba8, rgba)?
    } else {
        Palette::new(PaletteFormat::Rgb8, entries)?
    };

    let width = width as usize;
    let height = height as usize;
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| ImgSeqError::new("image is too large"))?;
    let mut max_row = 0usize;
    let mut total_raw = 0usize;
    if interlaced {
        for index in 0..ADAM7_PASSES.len() {
            let (pass_width, pass_height) = pass_dimensions(width as u32, height as u32, index);
            if pass_width == 0 || pass_height == 0 {
                continue;
            }
            let row_bytes = row_bytes_for(pass_width as usize, bits)
                .ok_or_else(|| ImgSeqError::new("image is too large"))?;
            let stride = row_bytes
                .checked_add(1)
                .ok_or_else(|| ImgSeqError::new("image is too large"))?;
            max_row = max_row.max(stride);
            let rows =
                usize::try_from(pass_height).map_err(|_| ImgSeqError::new("image is too large"))?;
            total_raw = total_raw
                .checked_add(
                    rows.checked_mul(stride)
                        .ok_or_else(|| ImgSeqError::new("image is too large"))?,
                )
                .ok_or_else(|| ImgSeqError::new("image is too large"))?;
        }
    } else {
        let row_bytes =
            row_bytes_for(width, bits).ok_or_else(|| ImgSeqError::new("image is too large"))?;
        max_row = row_bytes
            .checked_add(1)
            .ok_or_else(|| ImgSeqError::new("image is too large"))?;
        total_raw = height
            .checked_mul(max_row)
            .ok_or_else(|| ImgSeqError::new("image is too large"))?;
    }

    let read_started = Instant::now();
    let mut inflater = IdatInflater::new(reader, first_idat, max_row, total_raw);
    let mut indices = vec![0u8; pixel_count];

    if interlaced {
        'passes: for (index, &(x0, y0, dx, dy)) in ADAM7_PASSES.iter().enumerate() {
            let (pass_width, pass_height) = pass_dimensions(width as u32, height as u32, index);
            if pass_width == 0 || pass_height == 0 {
                continue;
            }
            let row_bytes = row_bytes_for(pass_width as usize, bits)
                .ok_or_else(|| ImgSeqError::new("image is too large"))?;
            let mut previous = vec![0u8; row_bytes];
            let mut line = vec![0u8; row_bytes];
            for pass_row in 0..pass_height as usize {
                if !ensure_row(
                    &mut inflater,
                    row_bytes + 1,
                    label,
                    info.extra.allow_truncated,
                )? {
                    break 'passes;
                }
                let raw = inflater.row(row_bytes + 1);
                unfilter_into(raw[0], &raw[1..], &previous, &mut line, 1, label)?;
                inflater.advance(row_bytes + 1);
                let y = y0 as usize + pass_row * dy as usize;
                let row_start = y * width;
                let columns = pass_width as usize;
                match bits {
                    8 => {
                        for (column, &value) in line.iter().take(columns).enumerate() {
                            let x = x0 as usize + column * dx as usize;
                            indices[row_start + x] = value;
                        }
                    }
                    4 => {
                        for column in 0..columns {
                            let byte = line[column / 2];
                            let value = if column.is_multiple_of(2) {
                                byte >> 4
                            } else {
                                byte & 0x0F
                            };
                            let x = x0 as usize + column * dx as usize;
                            indices[row_start + x] = value;
                        }
                    }
                    2 => {
                        for column in 0..columns {
                            let byte = line[column / 4];
                            let value = (byte >> (6 - 2 * (column % 4))) & 0b11;
                            let x = x0 as usize + column * dx as usize;
                            indices[row_start + x] = value;
                        }
                    }
                    _ => {
                        for column in 0..columns {
                            let byte = line[column / 8];
                            let value = (byte >> (7 - (column % 8))) & 1;
                            let x = x0 as usize + column * dx as usize;
                            indices[row_start + x] = value;
                        }
                    }
                }
                std::mem::swap(&mut previous, &mut line);
            }
        }
    } else {
        let row_bytes =
            row_bytes_for(width, bits).ok_or_else(|| ImgSeqError::new("image is too large"))?;
        if bits == 8 {
            let zero_row = vec![0u8; width];
            for row in 0..height {
                if !ensure_row(&mut inflater, width + 1, label, info.extra.allow_truncated)? {
                    break;
                }
                let raw = inflater.row(width + 1);
                let filter = raw[0];
                let source = &raw[1..];
                let (before, after) = indices.split_at_mut(row * width);
                let current = &mut after[..width];
                let previous = if row == 0 {
                    &zero_row[..]
                } else {
                    &before[(row - 1) * width..]
                };
                unfilter_into(filter, source, previous, current, 1, label)?;
                inflater.advance(width + 1);
            }
        } else {
            let mut previous = vec![0u8; row_bytes];
            let mut line = vec![0u8; row_bytes];
            for row in 0..height {
                if !ensure_row(
                    &mut inflater,
                    row_bytes + 1,
                    label,
                    info.extra.allow_truncated,
                )? {
                    break;
                }
                let raw = inflater.row(row_bytes + 1);
                unfilter_into(raw[0], &raw[1..], &previous, &mut line, 1, label)?;
                inflater.advance(row_bytes + 1);
                unpack_line(&line, &mut indices[row * width..(row + 1) * width], bits);
                std::mem::swap(&mut previous, &mut line);
            }
        }
    }
    let read = read_started.elapsed();

    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Indexed { palette, indices },
        timings: DecodeTimings {
            open,
            metadata: Duration::ZERO,
            buffer: Duration::ZERO,
            read,
        },
        cicp: None,
    })
}

/// Decodes a png, handing an indexed page back as indices when the caller keeps
/// the palette and every other page as the interleaved samples zune-png
/// produces.
///
/// Returns `None` for a file this module's route does not claim, or one whose
/// decoded colour type disagrees with the probe.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the picture cannot be decoded.
#[inline(never)]
pub fn decode(info: &ImageInfo, demand: Demand) -> Result<Option<DecodedImage>> {
    let label = info.label_path();
    if !identify::route_agrees_source(info.route, Format::Png, &info.source) {
        return Ok(None);
    }
    let open_started = Instant::now();
    let mut reader = info.source.open_reader()?;
    if demand.preserve_palette {
        let mut head = [0u8; 26];
        if reader.read_exact(&mut head).is_ok()
            && head[..8] == SIGNATURE
            && &head[12..16] == b"IHDR"
            && head[25] == INDEXED_COLOR_TYPE
        {
            reader
                .seek(SeekFrom::Start(0))
                .map_err(|error| image_error("decode", label, error))?;
            let open = open_started.elapsed();
            return decode_indexed_png(&mut reader, info, open).map(Some);
        }
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|error| image_error("decode", label, error))?;
    }
    let mut decoder = PngDecoder::new_with_options(reader, options());
    decoder
        .decode_headers()
        .map_err(|error| image_error("create decoder for", label, error))?;
    let color_type = expanded_color_type(decoder.colorspace(), decoder.depth(), label)?;
    if color_type != info.color_type {
        return Ok(None);
    }
    let open = open_started.elapsed();
    let size = decoder.output_buffer_size().ok_or_else(|| {
        ImgSeqError::new(format!(
            "image '{}' states a picture too large to hold",
            label.display()
        ))
    })?;
    let mut buffer = vec![0u8; size];
    let read_started = Instant::now();
    if let Err(error) = decoder.decode_into(&mut buffer)
        && !info.extra.allow_truncated
    {
        return Err(image_error("decode", label, error));
    }
    // The file's sixteen bit samples are big endian.
    if color_type.bytes_per_sample() == 2 {
        for sample in buffer.as_chunks_mut::<2>().0 {
            *sample = u16::from_be_bytes(*sample).to_ne_bytes();
        }
    }
    let read = read_started.elapsed();
    Ok(Some(DecodedImage {
        width: info.width,
        height: info.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Interleaved { color_type, buffer },
        timings: DecodeTimings {
            open,
            metadata: Duration::ZERO,
            buffer: Duration::ZERO,
            read,
        },
        cicp: None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A png signature, then `chunks`, each `(kind, payload)`.
    fn file(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut file = SIGNATURE.to_vec();
        for (kind, payload) in chunks {
            file.extend_from_slice(
                &u32::try_from(payload.len())
                    .expect("chunk size")
                    .to_be_bytes(),
            );
            file.extend_from_slice(*kind);
            file.extend_from_slice(payload);
            file.extend_from_slice(&[0; CRC_LENGTH]);
        }
        file
    }

    #[test]
    fn a_cicp_chunk_states_the_colour() {
        // The png specification's own example of a bt.2100 hlg full range
        // image, whose matrix is 0 because rgb is the only colour model a png
        // has.
        let bytes = file(&[(b"cICP", &[9, 18, 0, 1])]);
        let cicp = cicp_from(&bytes[..]).expect("a stated colour");
        assert_eq!(cicp.primaries, 9);
        assert_eq!(cicp.transfer, 18);
        assert_eq!(cicp.matrix, 0);
        assert!(cicp.full_range);
    }

    #[test]
    fn the_full_range_flag_is_a_byte_not_a_bit() {
        for (flags, full_range) in [(0u8, false), (1, true)] {
            let bytes = file(&[(b"cICP", &[1, 1, 0, flags])]);
            assert_eq!(
                cicp_from(&bytes[..]).expect("a stated colour").full_range,
                full_range,
                "flag {flags}"
            );
        }
        // A writer that carried the `nclx` convention into this chunk set the
        // top bit instead, and meant the same thing by it.
        let bytes = file(&[(b"cICP", &[9, 10, 0, 0x80])]);
        assert!(cicp_from(&bytes[..]).expect("a stated colour").full_range);
    }

    #[test]
    fn chunks_before_the_cicp_chunk_are_skipped() {
        let bytes = file(&[
            (b"IHDR", &[0; 13]),
            (b"sRGB", &[0]),
            (b"cICP", &[1, 13, 0, 1]),
        ]);
        assert!(cicp_from(&bytes[..]).is_some());
    }

    #[test]
    fn a_png_without_a_cicp_chunk_states_nothing() {
        let bytes = file(&[(b"IHDR", &[0; 13]), (b"IDAT", &[0; 4])]);
        assert!(cicp_from(&bytes[..]).is_none());
    }

    #[test]
    fn a_cicp_chunk_after_the_image_data_states_nothing() {
        let bytes = file(&[(b"IHDR", &[0; 13]), (b"IDAT", &[0; 4])]);
        let mut with_trailing = bytes.clone();
        with_trailing.extend_from_slice(&file(&[(b"cICP", &[1, 13, 0, 1])])[8..]);
        assert!(cicp_from(&with_trailing[..]).is_none());
    }

    #[test]
    fn a_file_that_is_not_a_png_states_nothing() {
        let mut bytes = b"GIF89a".to_vec();
        bytes.extend_from_slice(&[0; 64]);
        assert!(cicp_from(&bytes[..]).is_none());
    }

    #[test]
    fn a_short_cicp_chunk_states_nothing() {
        let bytes = file(&[(b"cICP", &[1, 13, 0])]);
        assert!(cicp_from(&bytes[..]).is_none());
    }

    #[test]
    fn a_truncated_chunk_states_nothing() {
        let bytes = file(&[(b"IHDR", &[0; 13])]);
        let truncated = &bytes[..bytes.len() - CRC_LENGTH];
        assert!(cicp_from(truncated).is_none());
    }

    #[test]
    fn a_png_is_read_from_its_bytes_not_its_name() {
        // The extension is the fallback for a path whose bytes say nothing.
        for path in ["a.png", "b.PNG"] {
            assert!(owns(Path::new(path)), "{path}");
        }
        // `.apng` is one of this format's extensions, so it is a hint like any
        // other.
        assert!(owns(Path::new("b.apng")));
        for path in ["a.jpg", "c", "d.pngx"] {
            assert!(!owns(Path::new(path)), "{path}");
        }
        // And the content wins when there is one: a page under a name that says
        // nothing about it is still this module's. This is the case that was
        // described by the generic decoder and decoded here.
        assert!(owns(&crate::fixture("cicp-rgb8.png")));
    }
}
