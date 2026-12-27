//! TIFF, read from its directory by `gamut-ifd` and decoded here.
//!
//! `gamut-ifd` owns the container: the byte order, the IFD chain, the tags and
//! their values. Everything above that line is this module's: what the samples
//! mean, which strip holds which rows, and which decoder turns one chunk into
//! samples. That split is deliberate. The reader this replaces took its
//! decompressors from a crate that also owned the directory, so a codec it did
//! not have could only be reached by rewriting the file; here a chunk is bytes
//! from an offset, whichever codec produced them.
//!
//! The rules that survive from the old adapter:
//!
//! - **A four channel file maps to the format of its own depth.** `Rgba8` is
//!   `Rgb8` and `Rgba16` is `Rgb16`; only `Rgba32F` is a float frame. The alpha
//!   itself lands on its own clip, so the colour frame is three channels
//!   whatever the file held.
//! - **A palette page is refused by name**, which is what the reader this
//!   replaces did. The refusal happens at *identify*, so the probe cannot
//!   promise a frame the decode would refuse to produce.
//! - **A probe refuses what the decode refuses.** The compression, the sample
//!   width, the signedness and the layouts this reader does not take are all
//!   checked in [`layout_of`], which both the probe and the decode call.
//!
//! A gray page whose second sample is alpha is read, at eight, sixteen and
//! thirty-two bits; the shape is read from the directory rather than from a
//! colour type, because TIFF has no colour type beyond the tags. An extra
//! sample marked unspecified (zero) is dropped, for gray and RGB alike, as
//! Pillow does.
//!
//! The sample count is checked against the header before anything is handed out:
//! a chunk table that covers fewer pixels than the directory states is an error
//! rather than a picture of the right shape with the wrong samples.

use std::{borrow::Cow, path::Path, sync::Arc};

use gamut_ifd::{ByteOrder, Ifd, IfdReader, StreamSource, Value};
use half::f16;

use crate::{
    color::Cicp,
    decoder::{
        DecodeTimings, DecodedImage, Demand, ImageInfo, InputReader, Pixels, Source, image_error,
    },
    error::{ImgSeqError, Result},
    layout::{ColorType, Orientation, SourceColorType},
    pixel::{Palette, PaletteFormat, PixelFormat, Transform, cmyk_to_rgb_interleaved},
};

mod codecs;
mod fax;
mod lab;
mod lzw;

const IMAGE_WIDTH: u16 = 256;
const IMAGE_LENGTH: u16 = 257;
const BITS_PER_SAMPLE: u16 = 258;
const COMPRESSION: u16 = 259;
const PHOTOMETRIC: u16 = 262;
const FILL_ORDER: u16 = 266;
const STRIP_OFFSETS: u16 = 273;
const ORIENTATION: u16 = 274;
const SAMPLES_PER_PIXEL: u16 = 277;
const ROWS_PER_STRIP: u16 = 278;
const STRIP_BYTE_COUNTS: u16 = 279;
const X_RESOLUTION: u16 = 282;
const Y_RESOLUTION: u16 = 283;
const PLANAR_CONFIGURATION: u16 = 284;
const RESOLUTION_UNIT: u16 = 296;
const T4_OPTIONS: u16 = 292;
const PREDICTOR: u16 = 317;
const COLOR_MAP: u16 = 320;
const TILE_WIDTH: u16 = 322;
const TILE_LENGTH: u16 = 323;
const TILE_OFFSETS: u16 = 324;
const TILE_BYTE_COUNTS: u16 = 325;
const EXTRA_SAMPLES: u16 = 338;
const SAMPLE_FORMAT: u16 = 339;
const JPEG_TABLES: u16 = 347;
const JPEG_INTERCHANGE_FORMAT: u16 = 513;
const JPEG_INTERCHANGE_FORMAT_LENGTH: u16 = 514;
const JPEG_RESTART_INTERVAL: u16 = 515;
const JPEG_Q_TABLES: u16 = 519;
const JPEG_DC_TABLES: u16 = 520;
const JPEG_AC_TABLES: u16 = 521;
const YCBCR_COEFFICIENTS: u16 = 529;
const YCBCR_SUBSAMPLING: u16 = 530;
const YCBCR_POSITIONING: u16 = 531;
const REFERENCE_BLACK_WHITE: u16 = 532;
const ICC_PROFILE: u16 = 34675;

const OLD_JPEG: u16 = 6;
const MODERN_JPEG: u16 = 7;
const CCITT_RLEW: u16 = 32771;
const JPEG2000: u16 = 34712;
const LERC: u16 = 34887;
const WEBP: u16 = 50001;

/// What a header's colour type says the samples are.
struct Layout {
    /// Channels one pixel holds in the buffer this reader fills, which is not
    /// the frame's own count when the samples are separated inks.
    channels: usize,
    /// Bytes one sample occupies in that buffer.
    sample_bytes: usize,
    /// The layout a frame is written from.
    color_type: ColorType,
    /// The label property's value.
    source: SourceColorType,
    /// Whether the samples are floats rather than integers.
    float: bool,
    /// Whether the integer samples are signed.
    signed: bool,
    /// Whether the samples are separated inks rather than channels, which a
    /// frame holds as rgb and, when there is a fifth sample, as alpha.
    separated: bool,
    /// The width of one index, when the samples are indices into a colour table
    /// rather than colours. This reader expands the table itself.
    palette: Option<u8>,
    /// The width of one gray sample when the file states fewer than eight bits,
    /// which this reader widens as it reads. `None` for every page whose samples
    /// are already a whole number of bytes.
    narrow: Option<u8>,
    /// The chroma sampling of a ycbcr page, as the two numbers the file states:
    /// how many pixels share one chroma pair.
    ycbcr: Option<(u8, u8)>,
    /// The colour description a ycbcr page's coefficients and reference levels
    /// state, which is what `_Matrix` and `_Range` come from.
    cicp: Option<Cicp>,
    /// L*a*b* photometric code (8 = CIE, 9 = ICC, 10 = ITU) when converting to sRGB.
    lab: Option<u16>,
    /// Per-sample bit widths (expanded to `samples` entries).
    bits_per_sample: Vec<u8>,
    /// Stored width in bits for uniform non-byte-aligned or wide float samples
    /// (`3 | 5 | 6 | 7`, `9..=15`, `24`, `64`).
    wide_bits: Option<u8>,
    /// Source sample index of the kept alpha channel, if any. Colour channels
    /// always occupy source indices `0..base`.
    alpha_sample: Option<usize>,
    /// Whether the kept alpha sample is associated (premultiplied).
    associated_alpha: bool,
}

/// Resolution of a page's `ExtraSamples` tag.
struct ExtraPlan {
    alpha_sample: Option<usize>,
    associated: bool,
}

/// Resolves `ExtraSamples` for a page with `base` colour samples and `samples`
/// total samples per pixel. Unspecified samples (`0`) are dropped; the first
/// associated (`1`) or unassociated (`2`) sample is kept as alpha. Any other
/// value is refused rather than guessed at.
fn extra_samples_plan(
    ifd: &Ifd,
    base: usize,
    samples: usize,
    allow_untagged_alpha: bool,
    path: &Path,
    action: &str,
) -> Result<ExtraPlan> {
    if samples <= base {
        return Ok(ExtraPlan {
            alpha_sample: None,
            associated: false,
        });
    }
    let extra = numbers(ifd, EXTRA_SAMPLES);
    if extra.iter().any(|&v| !matches!(v, 0..=2)) {
        return Err(image_error(
            action,
            path,
            format!("an extra sample of {extra:?} is not one this reader decodes"),
        ));
    }
    if extra.is_empty() {
        if allow_untagged_alpha && samples == base + 1 {
            return Ok(ExtraPlan {
                alpha_sample: Some(base),
                associated: false,
            });
        }
        return Err(image_error(
            action,
            path,
            format!("a page of {samples} samples states no extra sample meaning"),
        ));
    }
    for (i, &kind) in extra.iter().enumerate() {
        if base + i < samples && matches!(kind, 1 | 2) {
            return Ok(ExtraPlan {
                alpha_sample: Some(base + i),
                associated: kind == 1,
            });
        }
    }
    Ok(ExtraPlan {
        alpha_sample: None,
        associated: false,
    })
}

/// Expands `BitsPerSample` to `samples` entries (repeating the last value, as
/// libtiff allows).
fn sample_bits(ifd: &Ifd, samples: usize) -> Vec<u8> {
    let raw = numbers(ifd, BITS_PER_SAMPLE);
    if raw.is_empty() {
        return vec![1; samples.max(1)];
    }
    let last = *raw.last().unwrap();
    raw.into_iter()
        .chain(std::iter::repeat(last))
        .take(samples.max(1))
        .map(|b| u8::try_from(b).unwrap_or(0))
        .collect()
}

/// Whether this module reads `path`.
#[must_use]
pub fn owns(path: &Path) -> bool {
    crate::formats::identify::owns(crate::formats::identify::Format::Tiff, path)
}

/// One tag's first value, at whichever width the file wrote it.
fn number(ifd: &Ifd, tag: u16, default: u64) -> u64 {
    numbers(ifd, tag).first().copied().unwrap_or(default)
}

/// One tag's first value as `u16`, returning `u16::MAX` when a wider tag overflows.
fn number_u16(ifd: &Ifd, tag: u16, default: u64) -> u16 {
    u16::try_from(number(ifd, tag, default)).unwrap_or(u16::MAX)
}

/// One tag's values, at whichever width the file wrote them.
fn numbers(ifd: &Ifd, tag: u16) -> Vec<u64> {
    ifd.get_u64_vec(tag).unwrap_or_default()
}

/// The predictor a page applies. Only stream codecs that TIFF specifies or
/// common writers pair with a predictor honour the tag; uncompressed strips,
/// PackBits, fax, JPEG, JPEG 2000 and WebP carry their samples as they are.
fn predictor(ifd: &Ifd) -> u16 {
    if !matches!(number(ifd, COMPRESSION, 1), 5 | 8 | 32946 | 34925 | 50000) {
        return 1;
    }
    number_u16(ifd, PREDICTOR, 1)
}

/// The formats the decoder above accepts.
const COMPRESSIONS: &[u16] = &[
    1,
    2,
    3,
    4,
    5,
    OLD_JPEG,
    MODERN_JPEG,
    8,
    CCITT_RLEW,
    32773,
    32946,
    JPEG2000,
    34925,
    34887,
    50000,
    WEBP,
];

/// The layout a directory states.
///
/// # Errors
///
/// Returns [`ImgSeqError`] for a directory this reader cannot describe.
fn layout_of(ifd: &Ifd, path: &Path, action: &str) -> Result<Layout> {
    let compression = number_u16(ifd, COMPRESSION, 1);
    if !COMPRESSIONS.contains(&compression) {
        return Err(image_error(
            action,
            path,
            format!("a page compressed with {compression} is not one this reader decodes"),
        ));
    }
    let Some(photometric) = numbers(ifd, PHOTOMETRIC).first().copied() else {
        return Err(image_error(
            action,
            path,
            "the directory states no photometric interpretation",
        ));
    };
    let photometric = u16::try_from(photometric).unwrap_or(u16::MAX);
    let samples = number_u16(ifd, SAMPLES_PER_PIXEL, 1);
    let bits = number(ifd, BITS_PER_SAMPLE, 1);
    let sample_format = numbers(ifd, SAMPLE_FORMAT).first().copied().unwrap_or(1);
    let float = sample_format == 3;
    let signed = sample_format == 2;
    if signed && !matches!(photometric, 0 | 1) {
        return Err(image_error(
            action,
            path,
            format!(
                "a page of signed samples with photometric {photometric} is not one this reader decodes"
            ),
        ));
    }
    let pred = predictor(ifd);
    if !matches!(pred, 1..=3) {
        return Err(image_error(
            action,
            path,
            format!("a page with predictor {pred} is not one this reader decodes"),
        ));
    }
    if pred == 3 && (!float || !matches!(bits, 16 | 24 | 32 | 64)) {
        return Err(image_error(
            action,
            path,
            format!(
                "a floating point predictor over {bits}-bit samples is not one this reader decodes"
            ),
        ));
    }
    let planar = number(ifd, PLANAR_CONFIGURATION, 1) == 2 && samples > 1;
    // A codec that carries its own channel count cannot be asked for a layout
    // it does not have. YCbCr is handled by `layout_ycbcr` below.
    match compression {
        OLD_JPEG | MODERN_JPEG
            if planar || !matches!(photometric, 0 | 1 | 2 | 6) || samples > 3 || bits != 8 =>
        {
            return Err(image_error(
                action,
                path,
                format!(
                    "a jpeg page of {samples} samples with photometric {photometric} is not one this reader decodes"
                ),
            ));
        }
        LERC if !matches!(bits, 8 | 16 | 32)
            || photometric == 6
            || number(ifd, PREDICTOR, 1) != 1
            || number(ifd, FILL_ORDER, 1) != 1 =>
        {
            return Err(image_error(
                action,
                path,
                format!(
                    "a lerc page of {bits} bits with photometric {photometric}, predictor {}, fill order {} is not one this reader decodes",
                    number(ifd, PREDICTOR, 1),
                    number(ifd, FILL_ORDER, 1),
                ),
            ));
        }
        WEBP if planar || photometric != 2 || samples > 4 || bits != 8 => {
            return Err(image_error(
                action,
                path,
                format!(
                    "a webp page of {samples} samples with photometric {photometric} is not one this reader decodes"
                ),
            ));
        }
        JPEG2000
            if planar
                || !matches!(photometric, 0..=2)
                || samples > 4
                || !(bits == 8 || bits == 16 || (float && bits == 32)) =>
        {
            return Err(image_error(
                action,
                path,
                format!(
                    "a jpeg 2000 page of {samples} samples with photometric {photometric} is not one this reader decodes"
                ),
            ));
        }
        2..=4 | CCITT_RLEW if bits != 1 || samples != 1 => {
            return Err(image_error(
                action,
                path,
                format!(
                    "a fax page of {samples} samples at {bits} bits is not one this reader decodes"
                ),
            ));
        }
        _ => {}
    }
    match photometric {
        3 => return layout_palette(ifd, path, action),
        6 => return layout_ycbcr(ifd, path, action),
        8..=10 => return layout_lab(ifd, photometric, path, action),
        0 | 1 => {
            // The two sample case comes first: `BitsPerSample` is a two value
            // tag there, and `layout_gray` reads it as a single one.
            if let Some(layout) = layout_gray_alpha(ifd, path, action)? {
                return Ok(layout);
            }
            if let Some(layout) = layout_gray(ifd, path, action)? {
                return Ok(layout);
            }
        }
        _ => {}
    }
    layout_general(ifd, path, action)
}

/// The layout of a CIE / ICC / ITU L*a*b* page, converted to sRGB.
fn layout_lab(ifd: &Ifd, photometric: u16, path: &Path, action: &str) -> Result<Layout> {
    let samples = number(ifd, SAMPLES_PER_PIXEL, 3) as usize;
    if samples < 3 {
        return Err(image_error(
            action,
            path,
            format!("a lab page of {samples} samples is not one this reader decodes"),
        ));
    }
    let extra = extra_samples_plan(ifd, 3, samples, true, path, action)?;
    let bits_vec = sample_bits(ifd, samples);
    let bits = bits_vec[0];
    if !matches!(bits, 8 | 16) || bits_vec.iter().any(|&b| b != bits) {
        return Err(image_error(
            action,
            path,
            format!("a lab page of {bits_vec:?} bits is not one this reader decodes"),
        ));
    }
    let has_alpha = extra.alpha_sample.is_some();
    let channels = 3 + usize::from(has_alpha);
    let (color_type, source, sample_bytes) = match (has_alpha, bits) {
        (false, 8) => (ColorType::Rgb8, SourceColorType::Rgb8, 1),
        (true, 8) => (ColorType::Rgba8, SourceColorType::Rgba8, 1),
        (false, 16) => (ColorType::Rgb16, SourceColorType::Rgb16, 2),
        _ => (ColorType::Rgba16, SourceColorType::Rgba16, 2),
    };
    Ok(Layout {
        channels,
        sample_bytes,
        color_type,
        source,
        float: false,
        signed: false,
        separated: false,
        palette: None,
        narrow: None,
        ycbcr: None,
        cicp: None,
        lab: Some(photometric),
        bits_per_sample: bits_vec,
        wide_bits: None,
        alpha_sample: extra.alpha_sample,
        associated_alpha: extra.associated,
    })
}

/// The layout of a gray page with extra samples.
///
/// Unspecified extra samples are dropped, as Pillow does; the first associated
/// or unassociated extra sample is kept as alpha.
fn layout_gray_alpha(ifd: &Ifd, path: &Path, action: &str) -> Result<Option<Layout>> {
    let samples = number(ifd, SAMPLES_PER_PIXEL, 1) as usize;
    if samples < 2 {
        return Ok(None);
    }
    let extra = extra_samples_plan(ifd, 1, samples, false, path, action)?;
    let bits = sample_bits(ifd, samples);
    if extra.alpha_sample.is_none() {
        return layout_gray_without_extra(ifd, bits, path, action).map(Some);
    }
    let width = bits[0];
    if bits.iter().any(|&b| b != width) {
        return Err(image_error(
            action,
            path,
            format!("a gray page with alpha of {bits:?} bits is not one this reader takes"),
        ));
    }
    let sample_format = numbers(ifd, SAMPLE_FORMAT).first().copied().unwrap_or(1);
    // `SampleFormat` defaults to unsigned when the file states none. A half
    // float is widened to `f32` exactly; a signed sample has no gray and alpha
    // mode, so the probe refuses it.
    let (color_type, source, sample_bytes, wide_bits) = match (width, sample_format) {
        (8, 1) => (ColorType::La8, SourceColorType::La8, 1, None),
        (16, 1) => (ColorType::La16, SourceColorType::La16, 2, None),
        (b @ 9..=15, 1) => (ColorType::La16, SourceColorType::La16, 2, Some(b)),
        (16 | 32, 3) => (ColorType::La32F, SourceColorType::La32F, 4, None),
        (24, 3) => (ColorType::La32F, SourceColorType::La32F, 4, Some(24)),
        (64, 3) => (ColorType::La32F, SourceColorType::La32F, 4, Some(64)),
        (8 | 16 | 32, 2) => {
            return Err(image_error(
                action,
                path,
                "a gray page with alpha of signed samples is not one this reader decodes"
                    .to_owned(),
            ));
        }
        _ => {
            return Err(image_error(
                action,
                path,
                format!("a gray page with alpha of {bits:?} bits is not one this reader takes"),
            ));
        }
    };
    Ok(Some(Layout {
        channels: 2,
        sample_bytes,
        color_type,
        source,
        float: sample_format == 3,
        signed: false,
        separated: false,
        palette: None,
        narrow: None,
        ycbcr: None,
        cicp: None,
        lab: None,
        bits_per_sample: bits,
        wide_bits,
        alpha_sample: extra.alpha_sample,
        associated_alpha: extra.associated,
    }))
}

/// The layout of a gray page whose extra samples are all unspecified: the
/// extra samples are dropped, leaving a plain gray page.
fn layout_gray_without_extra(
    ifd: &Ifd,
    bits: Vec<u8>,
    path: &Path,
    action: &str,
) -> Result<Layout> {
    let width = bits[0];
    if bits.iter().any(|&b| b != width) {
        return Err(image_error(
            action,
            path,
            format!(
                "a gray page with an extra sample of {bits:?} bits is not one this reader takes"
            ),
        ));
    }
    let width = u16::from(width);
    let mut layout = if matches!(width, 1 | 2 | 4) {
        narrow_gray_layout(ifd, width, path, action)?
    } else {
        let sample_format = numbers(ifd, SAMPLE_FORMAT).first().copied().unwrap_or(1);
        gray_layout(width, sample_format == 3, sample_format == 2, path, action)?
    };
    layout.bits_per_sample = bits;
    Ok(layout)
}

/// The layout of a gray page of one, two or four bits a sample.
///
/// Returns `None` for a page eight bits or wider, which is left to
/// [`layout_general`].
fn layout_gray(ifd: &Ifd, path: &Path, action: &str) -> Result<Option<Layout>> {
    let bits = number_u16(ifd, BITS_PER_SAMPLE, 1);
    if !matches!(bits, 1 | 2 | 4) {
        return Ok(None);
    }
    let samples = number_u16(ifd, SAMPLES_PER_PIXEL, 1);
    if samples != 1 {
        return Err(image_error(
            action,
            path,
            format!("a gray page of {samples} samples at {bits} bits is not one this reader reads"),
        ));
    }
    narrow_gray_layout(ifd, bits, path, action).map(Some)
}

/// The layout of a packed one, two or four bit gray page.
fn narrow_gray_layout(ifd: &Ifd, bits: u16, path: &Path, action: &str) -> Result<Layout> {
    let predictor = predictor(ifd);
    if !matches!(predictor, 1 | 2) {
        return Err(image_error(
            action,
            path,
            format!(
                "a gray page of {bits} bits with predictor {predictor} is not one this reader decodes"
            ),
        ));
    }
    Ok(Layout {
        channels: 1,
        sample_bytes: 1,
        color_type: ColorType::L8,
        source: match bits {
            1 => SourceColorType::L1,
            2 => SourceColorType::L2,
            _ => SourceColorType::L4,
        },
        float: false,
        signed: false,
        separated: false,
        palette: None,
        narrow: Some(bits as u8),
        ycbcr: None,
        cicp: None,
        lab: None,
        bits_per_sample: vec![bits as u8],
        wide_bits: None,
        alpha_sample: None,
        associated_alpha: false,
    })
}

/// The layout of a palette page, from the two tags that describe it.
fn layout_palette(ifd: &Ifd, path: &Path, action: &str) -> Result<Layout> {
    let bits = number(ifd, BITS_PER_SAMPLE, 1);
    let bits = u8::try_from(bits).unwrap_or(0);
    if !palette_supported(bits) {
        return Err(image_error(
            action,
            path,
            format!("a palette of {bits} bit indices is not a width this reader takes"),
        ));
    }
    let entries = 1usize << bits;
    let colour_map = numbers(ifd, COLOR_MAP);
    if colour_map.len() != 3 * entries {
        return Err(image_error(
            action,
            path,
            format!(
                "a palette of {entries} entries states {} colour values",
                colour_map.len()
            ),
        ));
    }
    let depth = palette_depth(bits);
    let (color_type, source) = if depth == 8 {
        (ColorType::Rgb8, SourceColorType::Rgb8)
    } else {
        (ColorType::Rgb16, SourceColorType::Rgb16)
    };
    Ok(Layout {
        channels: 1,
        sample_bytes: 1,
        color_type,
        source,
        float: false,
        signed: false,
        separated: false,
        palette: Some(bits),
        narrow: None,
        ycbcr: None,
        cicp: None,
        lab: None,
        bits_per_sample: vec![bits],
        wide_bits: None,
        alpha_sample: None,
        associated_alpha: false,
    })
}

/// The widths of one index this reader takes.
fn palette_supported(bits: u8) -> bool {
    matches!(bits, 1 | 2 | 3 | 4 | 8)
}

/// The depth a palette of `bits`-wide indices is handed out at.
fn palette_depth(bits: u8) -> u32 {
    match bits {
        0..=8 => 8,
        9..=10 => 10,
        11..=12 => 12,
        _ => 16,
    }
}

/// The layout of a ycbcr page, from the tags that describe its raster.
fn layout_ycbcr(ifd: &Ifd, path: &Path, action: &str) -> Result<Layout> {
    let bits = numbers(ifd, BITS_PER_SAMPLE);
    let samples = number_u16(ifd, SAMPLES_PER_PIXEL, 1);
    if bits.is_empty() || bits.iter().any(|width| *width != 8) || samples != 3 {
        return Err(image_error(
            action,
            path,
            format!(
                "a ycbcr page of {samples} samples at {bits:?} bits is not one this reader takes"
            ),
        ));
    }
    let planar = number(ifd, PLANAR_CONFIGURATION, 1);
    if planar != 1 {
        return Err(image_error(
            action,
            path,
            "a planar ycbcr page is not one this reader takes",
        ));
    }
    let compression = number_u16(ifd, COMPRESSION, 1);
    // Anything but JPEG is unpacked into plain units, which the predictor would
    // still have to be taken off, and is not.
    let predicted = predictor(ifd) != 1;
    let unpacked = matches!(compression, 5 | 8 | 32773 | 32946 | 34925 | 50000) && !predicted;
    if !matches!(compression, 1 | OLD_JPEG | MODERN_JPEG) && !unpacked {
        return Err(image_error(
            action,
            path,
            format!("a ycbcr page compressed with {compression} is not one this reader decodes"),
        ));
    }
    // A jpeg page's chroma is upsampled by the decoder, so the sampling this
    // reader hands out is one sample a pixel whatever the page states its
    // encoder used.
    let subsampling = if matches!(compression, OLD_JPEG | MODERN_JPEG) {
        (1, 1)
    } else {
        let stated = numbers(ifd, YCBCR_SUBSAMPLING);
        match stated.as_slice() {
            // The specification's default for a page that states nothing.
            [] => (2, 2),
            [horiz, vert] => (
                u8::try_from(*horiz).unwrap_or(0),
                u8::try_from(*vert).unwrap_or(0),
            ),
            _ => {
                return Err(image_error(
                    action,
                    path,
                    "the chroma subsampling of a ycbcr page is not two numbers",
                ));
            }
        }
    };
    if !matches!(
        subsampling,
        (1, 1) | (1, 2) | (1, 4) | (2, 1) | (2, 2) | (4, 1) | (4, 2) | (4, 4)
    ) {
        return Err(image_error(
            action,
            path,
            format!(
                "a ycbcr page subsampled {}x{} is not one this reader takes",
                subsampling.0, subsampling.1
            ),
        ));
    }
    let width = number(ifd, IMAGE_WIDTH, 0) as u32;
    let height = number(ifd, IMAGE_LENGTH, 0) as u32;
    let (across, down) = (u32::from(subsampling.0), u32::from(subsampling.1));
    let native_sampling = matches!(subsampling, (1, 1) | (2, 1) | (2, 2))
        && width.is_multiple_of(across)
        && height.is_multiple_of(down);
    let cicp = if native_sampling {
        ycbcr_cicp(ifd, path, action)?
    } else {
        None
    };
    // A page whose coefficients cannot be named is converted here, and that
    // conversion is the coefficients applied to a full range byte. A page that
    // leaves headroom would need a rescaling this reader has no reference for,
    // so the pair is refused rather than converted at the wrong range.
    if cicp.is_none() {
        let levels = tag_fractions(ifd, REFERENCE_BLACK_WHITE);
        let headroom = match levels.as_slice() {
            [y_black, y_white, ..] => {
                fraction(y_black.0, y_black.1) != 0.0 || fraction(y_white.0, y_white.1) != 255.0
            }
            _ => false,
        };
        if headroom {
            return Err(image_error(
                action,
                path,
                "a ycbcr page whose coefficients cannot be named and whose reference levels leave headroom is not one this reader converts",
            ));
        }
    }
    Ok(Layout {
        channels: 3,
        sample_bytes: 1,
        color_type: ColorType::Rgb8,
        source: SourceColorType::Rgb8,
        float: false,
        signed: false,
        separated: false,
        palette: None,
        narrow: None,
        ycbcr: Some(subsampling),
        cicp,
        lab: None,
        bits_per_sample: vec![8; 3],
        wide_bits: None,
        alpha_sample: None,
        associated_alpha: false,
    })
}

/// The colour description a ycbcr page's coefficients and reference levels state.
fn ycbcr_cicp(ifd: &Ifd, path: &Path, action: &str) -> Result<Option<Cicp>> {
    let coefficients = tag_fractions(ifd, YCBCR_COEFFICIENTS);
    let matrix = match coefficients.as_slice() {
        // The specification's default is the bt.601 pair of equations.
        [] => 5,
        [(red, red_den), (green, green_den), (blue, blue_den)] => {
            let (red, green, blue) = (
                fraction(*red, *red_den),
                fraction(*green, *green_den),
                fraction(*blue, *blue_den),
            );
            // The rounded spellings of both sets are written by real encoders,
            // so the comparison is to a thousandth rather than to equality.
            if near(red, 0.299) && near(green, 0.587) && near(blue, 0.114) {
                5
            } else if near(red, 0.2126) && near(green, 0.7152) && near(blue, 0.0722) {
                1
            } else {
                return Ok(None);
            }
        }
        _ => {
            return Err(image_error(
                action,
                path,
                "the ycbcr coefficients of a page are not three numbers",
            ));
        }
    };
    let levels = tag_fractions(ifd, REFERENCE_BLACK_WHITE);
    let full_range = if levels.is_empty() {
        true
    } else if levels.len() == 6 {
        fraction(levels[0].0, levels[0].1) == 0.0 && fraction(levels[1].0, levels[1].1) == 255.0
    } else {
        return Err(image_error(
            action,
            path,
            "the reference levels of a ycbcr page are not three pairs",
        ));
    };
    Ok(Some(Cicp {
        primaries: 2,
        transfer: 2,
        matrix,
        full_range,
    }))
}

/// One rational tag's values, in the order the file wrote them.
fn tag_fractions(ifd: &Ifd, tag: u16) -> Vec<(u32, u32)> {
    ifd.get(tag)
        .and_then(Value::as_rationals)
        .map(<[(u32, u32)]>::to_vec)
        .unwrap_or_default()
}

/// One rational value as the number it stands for.
fn fraction(numerator: u32, denominator: u32) -> f64 {
    if denominator == 0 {
        return 0.0;
    }
    f64::from(numerator) / f64::from(denominator)
}

/// Whether a coefficient is the one a name is given for.
fn near(value: f64, named: f64) -> bool {
    (value - named).abs() < 0.005
}

/// The layout of a page whose photometric is a colour model.
fn layout_general(ifd: &Ifd, path: &Path, action: &str) -> Result<Layout> {
    let samples = number_u16(ifd, SAMPLES_PER_PIXEL, 1);
    let bits_vec = sample_bits(ifd, usize::from(samples));
    let bits = u16::from(bits_vec[0]);
    let uniform = bits_vec.iter().all(|&b| u16::from(b) == bits);
    let photometric = number_u16(ifd, PHOTOMETRIC, 1);
    let sample_format = numbers(ifd, SAMPLE_FORMAT).first().copied().unwrap_or(1);
    let float = sample_format == 3;
    let signed = sample_format == 2;
    if signed && !matches!(photometric, 0 | 1) {
        return Err(image_error(
            action,
            path,
            format!(
                "a page of signed samples with photometric {photometric} is not one this reader decodes"
            ),
        ));
    }
    match photometric {
        0 | 1 => {
            if samples != 1 {
                return Err(image_error(
                    action,
                    path,
                    format!(
                        "a gray page of {samples} samples at {bits} bits is not one this reader reads"
                    ),
                ));
            }
            gray_layout(bits, float, signed, path, action)
        }
        2 => {
            if samples < 3 {
                return Err(image_error(
                    action,
                    path,
                    format!("an rgb page of {samples} samples is not one this reader reads"),
                ));
            }
            let extra = extra_samples_plan(ifd, 3, usize::from(samples), true, path, action)?;
            if extra.alpha_sample.is_none() {
                rgb_layout(&bits_vec, uniform, bits, float, path, action)
            } else {
                rgba_layout(&bits_vec, uniform, bits, float, extra, path, action)
            }
        }
        5 => {
            if samples < 4 {
                return Err(image_error(
                    action,
                    path,
                    format!("a cmyk page of {samples} samples is not one this reader reads"),
                ));
            }
            if !uniform {
                return Err(image_error(
                    action,
                    path,
                    format!("a cmyk page of {bits_vec:?} bits is not one this reader decodes"),
                ));
            }
            let extra = extra_samples_plan(ifd, 4, usize::from(samples), true, path, action)?;
            if extra.alpha_sample.is_none() {
                cmyk_layout(&bits_vec, bits, path, action)
            } else {
                cmyka_layout(&bits_vec, bits, extra, path, action)
            }
        }
        other => Err(image_error(
            action,
            path,
            format!("a page with photometric {other} is not one this reader reads"),
        )),
    }
}

fn gray_layout(bits: u16, float: bool, signed: bool, path: &Path, action: &str) -> Result<Layout> {
    let (color_type, source, sample_bytes, wide_bits) = match (bits, float, signed) {
        (3 | 5 | 6 | 7, false, false) => (ColorType::L8, SourceColorType::L8, 1, Some(bits as u8)),
        (8, false, false) => (ColorType::L8, SourceColorType::L8, 1, None),
        (9..=15, false, false) => (ColorType::L16, SourceColorType::L16, 2, Some(bits as u8)),
        (16, false, false) => (ColorType::L16, SourceColorType::L16, 2, None),
        (16, false, true) => (ColorType::L16S, SourceColorType::L16S, 2, None),
        (32, false, false) => (ColorType::L32, SourceColorType::L32, 4, None),
        (32, false, true) => (ColorType::L32S, SourceColorType::L32S, 4, None),
        // A half float is widened, and a float gray page carries the label the
        // old adapter gave it.
        (16, true, false) | (32, true, false) => (ColorType::L32F, SourceColorType::L16, 4, None),
        (24 | 64, true, false) => (ColorType::L32F, SourceColorType::L16, 4, Some(bits as u8)),
        _ => {
            return Err(image_error(
                action,
                path,
                format!("a gray page of {bits} bits is not one this reader decodes"),
            ));
        }
    };
    Ok(Layout {
        channels: 1,
        sample_bytes,
        color_type,
        source,
        float,
        signed,
        separated: false,
        palette: None,
        narrow: None,
        ycbcr: None,
        cicp: None,
        lab: None,
        bits_per_sample: vec![bits as u8],
        wide_bits,
        alpha_sample: None,
        associated_alpha: false,
    })
}

fn rgb_layout(
    bits_vec: &[u8],
    uniform: bool,
    bits: u16,
    float: bool,
    path: &Path,
    action: &str,
) -> Result<Layout> {
    if !uniform {
        if !float && bits_vec.iter().all(|&b| (1..=8).contains(&b)) {
            return Ok(Layout {
                channels: 3,
                sample_bytes: 1,
                color_type: ColorType::Rgb8,
                source: SourceColorType::Rgb8,
                float: false,
                signed: false,
                separated: false,
                palette: None,
                narrow: None,
                ycbcr: None,
                cicp: None,
                lab: None,
                bits_per_sample: bits_vec.to_vec(),
                wide_bits: None,
                alpha_sample: None,
                associated_alpha: false,
            });
        }
        return Err(image_error(
            action,
            path,
            format!("an rgb page of {bits_vec:?} bits is not one this reader decodes"),
        ));
    }
    let (color_type, source, sample_bytes, wide_bits) = match (bits, float) {
        (1..=7, false) => (ColorType::Rgb8, SourceColorType::Rgb8, 1, Some(bits as u8)),
        (8, false) => (ColorType::Rgb8, SourceColorType::Rgb8, 1, None),
        (9..=15, false) => (
            ColorType::Rgb16,
            SourceColorType::Rgb16,
            2,
            Some(bits as u8),
        ),
        (16, false) => (ColorType::Rgb16, SourceColorType::Rgb16, 2, None),
        (32, false) => (ColorType::Rgb32, SourceColorType::Rgb32, 4, None),
        (16, true) | (32, true) => (ColorType::Rgb32F, SourceColorType::Rgb32F, 4, None),
        (24 | 64, true) => (
            ColorType::Rgb32F,
            SourceColorType::Rgb32F,
            4,
            Some(bits as u8),
        ),
        _ => {
            return Err(image_error(
                action,
                path,
                format!("an rgb page of {bits} bits is not one this reader decodes"),
            ));
        }
    };
    Ok(Layout {
        channels: 3,
        sample_bytes,
        color_type,
        source,
        float,
        signed: false,
        separated: false,
        palette: None,
        narrow: None,
        ycbcr: None,
        cicp: None,
        lab: None,
        bits_per_sample: bits_vec.to_vec(),
        wide_bits,
        alpha_sample: None,
        associated_alpha: false,
    })
}

fn rgba_layout(
    bits_vec: &[u8],
    uniform: bool,
    bits: u16,
    float: bool,
    extra: ExtraPlan,
    path: &Path,
    action: &str,
) -> Result<Layout> {
    if !uniform {
        if !float && bits_vec.iter().all(|&b| (1..=8).contains(&b)) {
            return Ok(Layout {
                channels: 4,
                sample_bytes: 1,
                color_type: ColorType::Rgba8,
                source: SourceColorType::Rgba8,
                float: false,
                signed: false,
                separated: false,
                palette: None,
                narrow: None,
                ycbcr: None,
                cicp: None,
                lab: None,
                bits_per_sample: bits_vec.to_vec(),
                wide_bits: None,
                alpha_sample: extra.alpha_sample,
                associated_alpha: extra.associated,
            });
        }
        return Err(image_error(
            action,
            path,
            format!("an rgba page of {bits_vec:?} bits is not one this reader decodes"),
        ));
    }
    let (color_type, source, sample_bytes, wide_bits) = match (bits, float) {
        (1..=7, false) => (
            ColorType::Rgba8,
            SourceColorType::Rgba8,
            1,
            Some(bits as u8),
        ),
        (8, false) => (ColorType::Rgba8, SourceColorType::Rgba8, 1, None),
        (9..=15, false) => (
            ColorType::Rgba16,
            SourceColorType::Rgba16,
            2,
            Some(bits as u8),
        ),
        (16, false) => (ColorType::Rgba16, SourceColorType::Rgba16, 2, None),
        (32, false) => (ColorType::Rgba32, SourceColorType::Rgba32, 4, None),
        (16, true) | (32, true) => (ColorType::Rgba32F, SourceColorType::Rgba32F, 4, None),
        (24 | 64, true) => (
            ColorType::Rgba32F,
            SourceColorType::Rgba32F,
            4,
            Some(bits as u8),
        ),
        _ => {
            return Err(image_error(
                action,
                path,
                format!("an rgba page of {bits} bits is not one this reader decodes"),
            ));
        }
    };
    Ok(Layout {
        channels: 4,
        sample_bytes,
        color_type,
        source,
        float,
        signed: false,
        separated: false,
        palette: None,
        narrow: None,
        ycbcr: None,
        cicp: None,
        lab: None,
        bits_per_sample: bits_vec.to_vec(),
        wide_bits,
        alpha_sample: extra.alpha_sample,
        associated_alpha: extra.associated,
    })
}

fn cmyk_layout(bits_vec: &[u8], bits: u16, path: &Path, action: &str) -> Result<Layout> {
    let (color_type, source, sample_bytes) = match bits {
        8 => (ColorType::Rgb8, SourceColorType::Cmyk8, 1),
        16 => (ColorType::Rgb16, SourceColorType::Cmyk16, 2),
        _ => {
            return Err(image_error(
                action,
                path,
                format!("a cmyk page of {bits} bits is not one this reader decodes"),
            ));
        }
    };
    Ok(Layout {
        channels: 4,
        sample_bytes,
        color_type,
        source,
        float: false,
        signed: false,
        separated: true,
        palette: None,
        narrow: None,
        ycbcr: None,
        cicp: None,
        lab: None,
        bits_per_sample: bits_vec.to_vec(),
        wide_bits: None,
        alpha_sample: None,
        associated_alpha: false,
    })
}

fn cmyka_layout(
    bits_vec: &[u8],
    bits: u16,
    extra: ExtraPlan,
    path: &Path,
    action: &str,
) -> Result<Layout> {
    let (color_type, source, sample_bytes) = match bits {
        8 => (ColorType::Rgba8, SourceColorType::Cmyk8, 1),
        16 => (ColorType::Rgba16, SourceColorType::Cmyk16, 2),
        _ => {
            return Err(image_error(
                action,
                path,
                format!("a cmyka page of {bits} bits is not one this reader decodes"),
            ));
        }
    };
    Ok(Layout {
        channels: 5,
        sample_bytes,
        color_type,
        source,
        float: false,
        signed: false,
        separated: true,
        palette: None,
        narrow: None,
        ycbcr: None,
        cicp: None,
        lab: None,
        bits_per_sample: bits_vec.to_vec(),
        wide_bits: None,
        alpha_sample: extra.alpha_sample,
        associated_alpha: extra.associated,
    })
}

/// The format a frame is written from.
fn format(layout: &Layout) -> PixelFormat {
    if let Some(bits) = layout.narrow {
        return match bits {
            1 => PixelFormat::Gray1,
            2 => PixelFormat::Gray2,
            _ => PixelFormat::Gray4,
        };
    }
    if let (Some((horiz, vert)), Some(_)) = (layout.ycbcr, layout.cicp) {
        return match (horiz, vert) {
            (1, _) => PixelFormat::Yuv444P8,
            (2, 1) => PixelFormat::Yuv422P8,
            _ => PixelFormat::Yuv420P8,
        };
    }
    let base = match (layout.color_type, layout.sample_bytes) {
        (ColorType::L8 | ColorType::La8, _) => PixelFormat::Gray8,
        (ColorType::L16 | ColorType::La16, _) => PixelFormat::Gray16,
        (ColorType::L16S, _) => PixelFormat::Gray16S,
        (ColorType::L32, _) => PixelFormat::Gray32,
        (ColorType::L32S, _) => PixelFormat::Gray32S,
        (ColorType::L32F | ColorType::La32F, _) => PixelFormat::Gray32F,
        (ColorType::Rgb8 | ColorType::Rgba8, _) => PixelFormat::Rgb8,
        (ColorType::Rgb16 | ColorType::Rgba16, _) => PixelFormat::Rgb16,
        (ColorType::Rgb32 | ColorType::Rgba32, _) => PixelFormat::Rgb32,
        _ => PixelFormat::Rgb32F,
    };
    if let Some(bits) = layout.palette {
        base.at_depth(palette_depth(bits))
    } else if let Some(bits) = layout.wide_bits
        && (9..=15).contains(&bits)
    {
        base.at_depth(u32::from(bits))
    } else {
        base
    }
}

/// Opens a tiff and reports what it states.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file is one of ours and cannot be read.
pub fn image_info(
    source: &Source,
    apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
    file: &mut InputReader,
) -> Result<Option<ImageInfo>> {
    let label = source.label_path();
    if !crate::formats::identify::route_agrees_source(
        route,
        crate::formats::identify::Format::Tiff,
        source,
    ) {
        return Ok(None);
    }
    use std::io::{Read, Seek};
    file.rewind()
        .map_err(|error| image_error("open", label, error))?;
    let mut signature = [0u8; 4];
    let _ = file.read(&mut signature);
    file.rewind()
        .map_err(|error| image_error("open", label, error))?;
    if crate::formats::identify::identify(&signature)
        != Some(crate::formats::identify::Format::Tiff)
    {
        return Ok(None);
    }

    // The directory, not the picture: `IfdReader` reads the header, one
    // directory body per page, and the values this probe asks for, so a large
    // file costs kilobytes rather than its own size.
    let mut reader = IfdReader::open(StreamSource::new(&mut *file))
        .map_err(|error| image_error("identify", label, error))?;
    let first = reader.first_ifd_offset();
    let raw = reader
        .read_ifd(first)
        .map_err(|error| image_error("identify", label, error))?;
    let ifd = reader
        .decode_ifd(&raw)
        .map_err(|error| image_error("identify", label, error))?;
    let mut info = describe(&ifd, source, apply_rotation)?;
    // The crate refuses a chain that loops; the limit bounds a very long one.
    let mut count = 1usize;
    let mut next = raw.next;
    while count < 65_536 && next != 0 {
        let page = reader
            .read_ifd(next)
            .map_err(|error| image_error("identify", label, error))?;
        next = page.next;
        count += 1;
    }
    info.extra.pages = if count > 1 { count } else { 0 };
    Ok(Some(info))
}

/// What page `index` of the file `first` describes states. Pages are pictures of
/// their own, with their own size and layout.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the page cannot be read.
pub fn page_info(first: &ImageInfo, index: usize, apply_rotation: bool) -> Result<ImageInfo> {
    let label = first.label_path();
    let mut file = first.source.open_reader()?;
    let mut reader = IfdReader::open(StreamSource::new(&mut file))
        .map_err(|error| image_error("identify", label, error))?;
    let mut raw = reader
        .read_ifd(reader.first_ifd_offset())
        .map_err(|error| image_error("identify", label, error))?;
    for _ in 0..index {
        if raw.next == 0 {
            return Err(image_error(
                "identify",
                label,
                format!("the file has no page {index}"),
            ));
        }
        raw = reader
            .read_ifd(raw.next)
            .map_err(|error| image_error("identify", label, error))?;
    }
    let ifd = reader
        .decode_ifd(&raw)
        .map_err(|error| image_error("identify", label, error))?;
    let mut info = describe(&ifd, &first.source, apply_rotation)?;
    info.route = first.route;
    info.subimage = Some(index);
    info.extra.pages = first.extra.pages;
    info.extra.max_pixels = first.extra.max_pixels;
    info.extra.allow_truncated = first.extra.allow_truncated;
    Ok(info)
}

/// What the directory states.
fn describe(ifd: &Ifd, source: &Source, apply_rotation: bool) -> Result<ImageInfo> {
    let label = source.label_path();
    let width = ifd
        .get_u32(IMAGE_WIDTH)
        .ok_or_else(|| image_error("identify", label, "the directory states no width"))?;
    let height = ifd
        .get_u32(IMAGE_LENGTH)
        .ok_or_else(|| image_error("identify", label, "the directory states no height"))?;
    if width == 0 || height == 0 {
        return Err(ImgSeqError::new("the header states no pixels"));
    }
    let layout = layout_of(ifd, label, "identify")?;

    let orientation = ifd
        .get_u32(ORIENTATION)
        .and_then(|code| u8::try_from(code).ok())
        .and_then(Orientation::from_exif)
        .unwrap_or(Orientation::NoTransforms);
    // 34675 is `InterColorProfile`, which is an `UNDEFINED` byte array.
    let icc_profile: Option<Arc<[u8]>> = ifd
        .get(ICC_PROFILE)
        .and_then(Value::as_bytes)
        .filter(|bytes| !bytes.is_empty())
        .map(Arc::from);
    let dpi = tiff_dpi(ifd);

    Ok(ImageInfo {
        extra: Default::default(),
        route: None,
        subimage: None,
        source: source.clone(),
        width,
        height,
        color_type: layout.color_type,
        original_color_type: if layout.palette.is_some_and(|bits| bits <= 8) {
            SourceColorType::Palette
        } else {
            layout.source
        },
        has_icc_profile: icc_profile.is_some(),
        icc_profile,
        dpi,
        has_exif: false,
        exif: None,
        cicp: layout.cicp,
        // 531 is `YCbCrPositioning`: 2 is cosited, and centred is the default.
        chroma_location: Some(if let Some(2) = ifd.get_u32(YCBCR_POSITIONING) {
            crate::color::ChromaLocation::TopLeft
        } else {
            crate::color::ChromaLocation::Center
        }),
        orientation,
        transform: if apply_rotation {
            Transform::from_orientation(orientation)
        } else {
            Transform::IDENTITY
        },
        format: format(&layout),
    })
}

/// Reads horizontal and vertical DPI from the resolution tags.
fn tiff_dpi(ifd: &Ifd) -> Option<(f64, f64)> {
    let resolution = |tag| -> Option<f64> {
        let (numerator, denominator) = *ifd.get(tag)?.as_rationals()?.first()?;
        (denominator != 0).then(|| f64::from(numerator) / f64::from(denominator))
    };
    let x = resolution(X_RESOLUTION)?;
    let y = resolution(Y_RESOLUTION)?;
    if !(x > 0.0 && y > 0.0 && x.is_finite() && y.is_finite()) {
        return None;
    }
    let unit = ifd.get_u32(RESOLUTION_UNIT).unwrap_or(2);
    let factor = match unit {
        2 => 1.0,
        3 => 2.54,
        _ => return None,
    };
    Some((x * factor, y * factor))
}

/// The same, from an open of its own, which is what a caller that did not come
/// through a probe has.
#[cfg(test)]
pub fn image_info_at(
    path: &Path,
    apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
) -> Result<Option<ImageInfo>> {
    let source = Source::from_path(path);
    let mut reader = source.open_reader()?;
    image_info(&source, apply_rotation, route, &mut reader)
}

/// Decodes a tiff into one interleaved buffer, or the planes it already holds.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file cannot be read or is malformed.
#[inline(never)]
pub fn decode(info: &ImageInfo, demand: Demand) -> Result<DecodedImage> {
    let label = info.label_path();
    let open_started = std::time::Instant::now();
    let data = info.source.read_all()?;
    let open = open_started.elapsed();

    let mut reader =
        IfdReader::open(&data[..]).map_err(|error| image_error("decode", label, error))?;
    let mut raw = reader
        .read_ifd(reader.first_ifd_offset())
        .map_err(|error| image_error("decode", label, error))?;
    let page = info.subimage.unwrap_or(0);
    for _ in 0..page {
        if raw.next == 0 {
            return Err(image_error(
                "decode",
                label,
                format!("the file has no page {page}"),
            ));
        }
        raw = reader
            .read_ifd(raw.next)
            .map_err(|error| image_error("decode", label, error))?;
    }
    let ifd = reader
        .decode_ifd(&raw)
        .map_err(|error| image_error("decode", label, error))?;

    let width = ifd
        .get_u32(IMAGE_WIDTH)
        .ok_or_else(|| image_error("decode", label, "the directory states no width"))?;
    let height = ifd
        .get_u32(IMAGE_LENGTH)
        .ok_or_else(|| image_error("decode", label, "the directory states no height"))?;
    let layout = layout_of(&ifd, label, "decode")?;
    if (width, height) != (info.width, info.height) {
        return Err(ImgSeqError::new(format!(
            "image '{}' changed after probing (was {}x{}, now {}x{})",
            label.display(),
            info.width,
            info.height,
            width,
            height,
        )));
    }

    let read_started = std::time::Instant::now();
    // A ycbcr page is handed out as its own planes at the sampling it holds,
    // which is a different shape of answer from the interleaved one below.
    if let (Some((horiz, vert)), None) = (layout.ycbcr, layout.cicp) {
        let planes = ycbcr_planes(&ifd, &data, label, width, height, horiz, vert)?;
        let coefficients = tag_fractions(&ifd, YCBCR_COEFFICIENTS);
        let buffer = ycbcr_to_rgb(
            &planes,
            width as usize,
            height as usize,
            usize::from(horiz),
            usize::from(vert),
            &coefficients,
        );
        return Ok(DecodedImage {
            width,
            height,
            format: info.format,
            transform: info.transform,
            pixels: Pixels::Interleaved {
                color_type: ColorType::Rgb8,
                buffer,
            },
            timings: DecodeTimings {
                open,
                metadata: std::time::Duration::ZERO,
                buffer: std::time::Duration::ZERO,
                read: read_started.elapsed(),
            },
            cicp: None,
        });
    }
    if let Some((horiz, vert)) = layout.ycbcr {
        let planes = ycbcr_planes(&ifd, &data, label, width, height, horiz, vert)?;
        return Ok(DecodedImage {
            width,
            height,
            format: info.format,
            transform: info.transform,
            pixels: Pixels::Planar {
                planes,
                alpha: None,
            },
            timings: DecodeTimings {
                open,
                metadata: std::time::Duration::ZERO,
                buffer: std::time::Duration::ZERO,
                read: read_started.elapsed(),
            },
            cicp: None,
        });
    }
    if let Some(bits) = layout.palette
        && demand.preserve_palette
        && bits <= 8
    {
        let pixels = palette_indexed(&ifd, &data, reader.order(), label, width, height, bits)?;
        let read = read_started.elapsed();
        return Ok(DecodedImage {
            width,
            height,
            format: info.format,
            transform: info.transform,
            pixels,
            timings: DecodeTimings {
                open,
                metadata: std::time::Duration::ZERO,
                buffer: std::time::Duration::ZERO,
                read,
            },
            cicp: None,
        });
    }
    let (mut buffer, planes, stride) = if let Some(bits) = layout.palette {
        (
            palette_buffer(&ifd, &data, reader.order(), label, width, height, bits)?,
            1,
            0,
        )
    } else {
        read_samples(&ifd, &data, reader.order(), &layout, label, width, height)?
    };
    let is_wide_int = layout
        .wide_bits
        .is_some_and(|bits| (9..=15).contains(&bits));
    if planes > 1 {
        // A frame is written from either planes or one interleaved buffer. The
        // planes are already one per channel, so a three channel file is handed
        // over with the reader's own stride: the frame writer takes each plane
        // out of the buffer where it already is.
        if layout.channels == 3 && !layout.separated && layout.lab.is_none() && !is_wide_int {
            let in_place = planes_in_place(&buffer, &layout, stride, height)
                .map_err(|error| image_error("decode", label, error))?;
            return Ok(DecodedImage {
                width,
                height,
                format: info.format,
                transform: info.transform,
                pixels: Pixels::Strided {
                    planes: layout.channels,
                    alpha: false,
                    buffer,
                    row_stride: in_place.row_stride,
                    plane_stride: in_place.plane_stride,
                },
                timings: DecodeTimings {
                    open,
                    metadata: std::time::Duration::ZERO,
                    buffer: std::time::Duration::ZERO,
                    read: read_started.elapsed(),
                },
                cicp: None,
            });
        }
        buffer = interleave(&buffer, &layout, stride)
            .map_err(|error| image_error("decode", label, error))?;
    }
    if let Some(photometric) = layout.lab {
        let bits = u16::from(layout.bits_per_sample[0]);
        lab::convert_in_place(&mut buffer, photometric, layout.channels, bits);
    }
    // Associated alpha has the colour multiplied into it already, and every
    // image here carries the two apart.
    if layout.associated_alpha && layout.alpha_sample.is_some() {
        unassociate(&mut buffer, &layout);
    }
    let color_type = if layout.separated && demand.preserve_cmyk {
        match (layout.sample_bytes, layout.channels) {
            (1, 5) => ColorType::Cmyka8,
            (1, _) => ColorType::Cmyk8,
            (2, 5) => ColorType::Cmyka16,
            _ => ColorType::Cmyk16,
        }
    } else if layout.separated {
        buffer = inks_to_channels(&buffer, &layout)
            .map_err(|error| image_error("decode", label, error))?;
        layout.color_type
    } else {
        layout.color_type
    };
    let read = read_started.elapsed();

    Ok(DecodedImage {
        width,
        height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Interleaved { color_type, buffer },
        timings: DecodeTimings {
            open,
            metadata: std::time::Duration::ZERO,
            buffer: std::time::Duration::ZERO,
            read,
        },
        cicp: None,
    })
}

/// One strip or tile table, in the order the directory lists the chunks.
struct Chunks {
    offsets: Vec<u64>,
    counts: Vec<u64>,
    tiled: bool,
    chunk_width: u32,
    chunk_height: u32,
    across: u32,
    down: u32,
    height: u32,
}

impl Chunks {
    fn new(
        ifd: &Ifd,
        width: u32,
        height: u32,
        samples: usize,
        planar: bool,
        file_data: &[u8],
    ) -> Result<Self> {
        let compression = number_u16(ifd, COMPRESSION, 1);
        if compression == OLD_JPEG {
            let offset = number(ifd, JPEG_INTERCHANGE_FORMAT, 0);
            let length = number(ifd, JPEG_INTERCHANGE_FORMAT_LENGTH, 0);
            let start = usize::try_from(offset).ok();
            let end = start.and_then(|s| s.checked_add(2));
            if offset != 0
                && let (Some(start), Some(end)) = (start, end)
                && file_data
                    .get(start..end)
                    .is_some_and(|magic| magic == [0xff, 0xd8])
            {
                let count = if length > 0 {
                    length.min(file_data.len().saturating_sub(offset as usize) as u64)
                } else {
                    file_data.len().saturating_sub(offset as usize) as u64
                };
                return Ok(Self {
                    offsets: vec![offset],
                    counts: vec![count],
                    tiled: false,
                    chunk_width: width,
                    chunk_height: height,
                    across: 1,
                    down: 1,
                    height,
                });
            }
        }
        let tiled = ifd.get(TILE_OFFSETS).is_some();
        let (offsets, mut counts, chunk_width, chunk_height) = if tiled {
            (
                numbers(ifd, TILE_OFFSETS),
                numbers(ifd, TILE_BYTE_COUNTS),
                number(ifd, TILE_WIDTH, 0) as u32,
                number(ifd, TILE_LENGTH, 0) as u32,
            )
        } else {
            let rows = number(ifd, ROWS_PER_STRIP, u64::from(height)).max(1) as u32;
            (
                numbers(ifd, STRIP_OFFSETS),
                numbers(ifd, STRIP_BYTE_COUNTS),
                width,
                rows.min(height).max(1),
            )
        };
        // A tile is no business being far larger than its picture.
        if chunk_width == 0
            || chunk_height == 0
            || chunk_width > width.saturating_mul(4).max(4096)
            || chunk_height > height.saturating_mul(4).max(4096)
        {
            return Err(ImgSeqError::new(
                "the page states chunks of an impossible size",
            ));
        }
        let across = if tiled {
            width.div_ceil(chunk_width)
        } else {
            1
        };
        let down = height.div_ceil(chunk_height);
        let planes = if planar { samples } else { 1 };
        let expected = u64::from(across) * u64::from(down) * planes as u64;
        let expected = usize::try_from(expected)
            .map_err(|_| ImgSeqError::new("the page states more chunks than fit in memory"))?;
        if offsets.len() < expected {
            return Err(ImgSeqError::new(
                "the page lists fewer chunks than it needs",
            ));
        }
        let offsets = offsets[..expected].to_vec();
        counts.resize(expected, 0);
        let file_len = file_data.len() as u64;
        for i in 0..expected {
            let offset = offsets[i];
            if offset == 0 {
                // Sparse chunk: zero-filled by the reader.
                counts[i] = 0;
            } else if counts[i] == 0 {
                let next = offsets[i + 1..]
                    .iter()
                    .copied()
                    .find(|&next| next > offset)
                    .unwrap_or(file_len);
                counts[i] = next
                    .saturating_sub(offset)
                    .min(file_len.saturating_sub(offset));
            }
        }
        Ok(Self {
            offsets,
            counts,
            tiled,
            chunk_width,
            chunk_height,
            across,
            down,
            height,
        })
    }

    fn is_sparse(&self, index: usize) -> bool {
        self.offsets[index] == 0 && self.counts[index] == 0
    }

    fn len(&self) -> usize {
        self.offsets.len()
    }

    /// `(plane, x, y, stored rows, used rows, width)` for one chunk.
    fn chunk(&self, index: usize) -> (usize, u32, u32, u32, u32, u32) {
        let per_plane = self.across as usize * self.down as usize;
        let plane = index / per_plane;
        let within = index % per_plane;
        let across = self.across as usize;
        let x0 = (within % across) as u32 * self.chunk_width;
        let y0 = (within / across) as u32 * self.chunk_height;
        let used_rows = self.chunk_height.min(self.height.saturating_sub(y0));
        let stored_rows = if self.tiled {
            self.chunk_height
        } else {
            used_rows
        };
        (plane, x0, y0, stored_rows, used_rows, self.chunk_width)
    }
}

/// The bytes one chunk points at.
fn chunk_bytes<'a>(data: &'a [u8], chunks: &Chunks, index: usize, path: &Path) -> Result<&'a [u8]> {
    let offset = usize::try_from(chunks.offsets[index])
        .map_err(|_| image_error("decode", path, "a chunk offset does not fit in memory"))?;
    let count = usize::try_from(chunks.counts[index])
        .map_err(|_| image_error("decode", path, "a chunk length does not fit in memory"))?;
    let end = offset
        .checked_add(count)
        .ok_or_else(|| image_error("decode", path, "a chunk runs past the end of the file"))?;
    data.get(offset..end)
        .ok_or_else(|| image_error("decode", path, "a chunk runs past the end of the file"))
}

/// The bytes one row of a chunk occupies at the file's sample width.
fn row_bytes(chunk_width: u32, samples: usize, bits: u32) -> Result<usize> {
    let bits = u64::from(chunk_width) * samples as u64 * u64::from(bits);
    usize::try_from(bits.div_ceil(8))
        .map_err(|_| ImgSeqError::new("a chunk row is larger than this platform can count"))
}

/// The bytes one row occupies when samples may have different bit widths.
fn row_bytes_for(chunk_width: u32, sample_bits: &[u8]) -> Result<usize> {
    let pixel_bits: u64 = sample_bits.iter().map(|&b| u64::from(b)).sum();
    let total = u64::from(chunk_width) * pixel_bits;
    usize::try_from(total.div_ceil(8))
        .map_err(|_| ImgSeqError::new("a chunk row is larger than this platform can count"))
}

/// How many threads a TIFF decode may use for independent chunk bands.
fn decode_threads(bands: usize, output_bytes: usize, compression: u16) -> usize {
    if compression == 1 || bands <= 1 || output_bytes < (1 << 18) {
        return 1;
    }
    let limit = gambaran_dasar::threads::requested().unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    });
    limit.min(bands).max(1)
}

/// The state one chunk decoder needs, gathered so the call sites stay legible.
struct ChunkDecoder<'a> {
    data: &'a [u8],
    chunks: &'a Chunks,
    path: &'a Path,
    compression: u16,
    fill_order: u16,
    options: u32,
}

impl<'a> ChunkDecoder<'a> {
    /// One chunk's bytes after its codec, reversed for `FillOrder` if needed.
    ///
    /// An uncompressed chunk with normal bit order is borrowed from the file
    /// rather than copied.
    fn decode<'s>(
        &self,
        state: &'s mut codecs::DecompressState,
        index: usize,
        limit: usize,
        columns: u32,
        rows: u32,
    ) -> Result<Cow<'a, [u8]>> {
        let slice = chunk_bytes(self.data, self.chunks, index, self.path)?;
        if self.compression == 1 && self.fill_order != 2 {
            if slice.len() < limit {
                return Err(image_error(
                    "decode",
                    self.path,
                    "a chunk holds less than the page states",
                ));
            }
            return Ok(Cow::Borrowed(&slice[..limit]));
        }
        let mut unpacked = vec![0u8; limit];
        let written = if matches!(self.compression, 2..=4 | CCITT_RLEW) {
            state
                .unfax_bits(
                    self.compression,
                    self.fill_order,
                    self.options,
                    slice,
                    columns as usize,
                    rows as usize,
                    &mut unpacked,
                )
                .ok_or_else(|| image_error("decode", self.path, "a fax chunk is cut short"))?;
            limit
        } else {
            state
                .unpack_into(self.compression, self.fill_order, slice, &mut unpacked)
                .map_err(|error| image_error("decode", self.path, error))?
        };
        if written < limit {
            return Err(image_error(
                "decode",
                self.path,
                "a chunk holds less than the page states",
            ));
        }
        unpacked.truncate(limit);
        Ok(Cow::Owned(unpacked))
    }
}

/// The shape one chunk's samples have, as the directory and the layout state.
struct SampleShape<'a> {
    row_bytes: usize,
    bits: u32,
    sample_bits: &'a [u8],
    float: bool,
    signed: bool,
    narrow: Option<u8>,
    photometric: u16,
    predictor: u16,
    little: bool,
    chunk_width: u32,
    chunk_samples: usize,
    out_bytes: usize,
}

/// Converts a 24-bit TIFF float (1 sign, 7 exponent, 16 mantissa) to `f32`.
#[inline]
fn f24_to_f32(bits: u32) -> f32 {
    let magnitude = bits & 0x7f_ffff;
    let sign = (bits >> 23 & 1) << 31;
    let value = if magnitude >= (0x7f << 16) {
        f32::from_bits(0x7f80_0000 | (magnitude << 7))
    } else {
        // Bias difference: 127 - 63 = 64.
        f32::from_bits(magnitude << 7) * f32::from_bits((127 + 64) << 23)
    };
    f32::from_bits(value.to_bits() | sign)
}

/// Scales an integer in `0..=max` to `0..=255` with nearest rounding.
#[inline]
fn scale_to_u8(value: u32, bits: u8) -> u8 {
    let max = (1u32 << bits) - 1;
    ((value * 255 + max / 2) / max) as u8
}

/// Reads MSB-first packed bit samples into `out` as 8-bit scaled or 16-bit
/// left-aligned values.
fn unpack_bits_row(
    row: &[u8],
    sample_bits: &[u8],
    count: usize,
    out_bytes: usize,
    photometric: u16,
    predictor: u16,
    out: &mut Vec<u8>,
) {
    let uniform = sample_bits.iter().all(|&b| b == sample_bits[0]);
    let samples = sample_bits.len();
    if out_bytes == 2 && uniform {
        let bits = u32::from(sample_bits[0]);
        let max = (1u32 << bits) - 1;
        let shift = 16 - bits;
        let start = out.len();
        out.resize(start + count * 2, 0);
        let mut acc_stack = [0u32; 8];
        let mut acc_heap =
            (predictor == 2 && samples > acc_stack.len()).then(|| vec![0u32; samples]);
        let acc = acc_heap.as_deref_mut().unwrap_or(&mut acc_stack);
        for i in 0..count {
            let bit = i * bits as usize;
            let byte = bit >> 3;
            let word = if let Some(slice) = row.get(byte..byte + 4) {
                u32::from_be_bytes(slice.try_into().unwrap())
            } else {
                let mut buf = [0u8; 4];
                if let Some(rest) = row.get(byte..) {
                    buf[..rest.len()].copy_from_slice(rest);
                }
                u32::from_be_bytes(buf)
            };
            let mut value = (word << (bit & 7)) >> (32 - bits);
            if predictor == 2 {
                let ch = i % samples;
                acc[ch] = (acc[ch].wrapping_add(value)) & max;
                value = acc[ch];
            }
            if photometric == 0 {
                value = max - value;
            }
            // Left-align in the 16-bit word: `write_decoded_planes` shifts right by `16 - bits`.
            let aligned = (value << shift) as u16;
            let slot = start + i * 2;
            out[slot..slot + 2].copy_from_slice(&aligned.to_ne_bytes());
        }
        return;
    }

    let start = out.len();
    out.resize(start + count, 0);
    let mut bit_buf = 0u64;
    let mut avail = 0u32;
    let mut input = row.iter();
    let mut accum_stack = [0u32; 8];
    let mut accum_heap =
        (predictor == 2 && samples > accum_stack.len()).then(|| vec![0u32; samples]);
    let accum = accum_heap.as_deref_mut().unwrap_or(&mut accum_stack);
    for (i, &b) in sample_bits.iter().cycle().take(count).enumerate() {
        let bw = u32::from(b);
        while avail < bw {
            bit_buf = (bit_buf << 8) | u64::from(*input.next().unwrap_or(&0));
            avail += 8;
        }
        avail -= bw;
        let max = (1u32 << bw) - 1;
        let mut value = ((bit_buf >> avail) as u32) & max;
        if predictor == 2 {
            let channel = i % samples;
            accum[channel] = (accum[channel].wrapping_add(value)) & max;
            value = accum[channel];
        }
        if photometric == 0 {
            value = max - value;
        }
        out[start + i] = scale_to_u8(value, b);
    }
}

/// Expands and byte-swaps one chunk's samples into the bytes a frame holds.
fn convert_samples(raw: &[u8], shape: &SampleShape) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len() / shape.out_bytes.max(1) * shape.out_bytes);
    let count = shape.chunk_width as usize * shape.chunk_samples;
    let uniform = shape.sample_bits.iter().all(|&b| b == shape.sample_bits[0]);
    for row in raw.chunks_exact(shape.row_bytes) {
        if !shape.float && !uniform {
            unpack_bits_row(
                row,
                shape.sample_bits,
                count,
                shape.out_bytes,
                shape.photometric,
                shape.predictor,
                &mut out,
            );
            continue;
        }
        if !shape.float && shape.narrow.is_none() && matches!(shape.bits, 1..=7 | 9..=15) {
            unpack_bits_row(
                row,
                shape.sample_bits,
                count,
                shape.out_bytes,
                shape.photometric,
                shape.predictor,
                &mut out,
            );
            continue;
        }
        match (shape.bits, shape.float) {
            (8, false) => {
                let start = out.len();
                out.extend_from_slice(&row[..count]);
                if shape.photometric == 0 && !shape.signed {
                    out[start..].iter_mut().for_each(|byte| *byte = !*byte);
                }
            }
            (16, false) => {
                if shape.little == cfg!(target_endian = "little") {
                    let start = out.len();
                    out.extend_from_slice(&row[..count * 2]);
                    if shape.photometric == 0 && !shape.signed {
                        for sample in out[start..].as_chunks_mut::<2>().0 {
                            let value = u16::from_ne_bytes(*sample);
                            *sample = (0xffff - value).to_ne_bytes();
                        }
                    }
                } else {
                    let start = out.len();
                    out.resize(start + count * 2, 0);
                    for (target, source) in out[start..]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(row[..count * 2].as_chunks::<2>().0)
                    {
                        let value = if shape.little {
                            u16::from_le_bytes(*source)
                        } else {
                            u16::from_be_bytes(*source)
                        };
                        let value = if shape.photometric == 0 && !shape.signed {
                            0xffff - value
                        } else {
                            value
                        };
                        *target = value.to_ne_bytes();
                    }
                }
            }
            (16, true) => {
                // The floating point predictor already assembled a native
                // half; without it the half is in the file's order. Either way
                // a half widens, so this arm always writes.
                let order_little = if shape.predictor == 3 {
                    cfg!(target_endian = "little")
                } else {
                    shape.little
                };
                let start = out.len();
                out.resize(start + count * 4, 0);
                for (target, source) in out[start..]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(row[..count * 2].as_chunks::<2>().0)
                {
                    let value = if order_little {
                        u16::from_le_bytes(*source)
                    } else {
                        u16::from_be_bytes(*source)
                    };
                    let mut v = f16::from_bits(value).to_f32();
                    if shape.photometric == 0 {
                        v = 1.0 - v;
                    }
                    *target = v.to_ne_bytes();
                }
            }
            (24, true) => {
                let order_little = shape.predictor != 3 && shape.little;
                let start = out.len();
                out.resize(start + count * 4, 0);
                for (target, source) in out[start..]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(row[..count * 3].as_chunks::<3>().0)
                {
                    let bits = if order_little {
                        u32::from_le_bytes([source[0], source[1], source[2], 0])
                    } else {
                        u32::from_be_bytes([0, source[0], source[1], source[2]])
                    };
                    let mut v = f24_to_f32(bits);
                    if shape.photometric == 0 {
                        v = 1.0 - v;
                    }
                    *target = v.to_ne_bytes();
                }
            }
            (64, true) => {
                let order_little = if shape.predictor == 3 {
                    cfg!(target_endian = "little")
                } else {
                    shape.little
                };
                let start = out.len();
                out.resize(start + count * 4, 0);
                for (target, source) in out[start..]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(row[..count * 8].as_chunks::<8>().0)
                {
                    let value = if order_little {
                        f64::from_le_bytes(*source)
                    } else {
                        f64::from_be_bytes(*source)
                    };
                    let mut v = value as f32;
                    if shape.photometric == 0 {
                        v = 1.0 - v;
                    }
                    *target = v.to_ne_bytes();
                }
            }
            (32, false) => {
                if shape.little == cfg!(target_endian = "little") {
                    let start = out.len();
                    out.extend_from_slice(&row[..count * 4]);
                    if shape.photometric == 0 && !shape.signed {
                        for sample in out[start..].as_chunks_mut::<4>().0 {
                            let value = u32::from_ne_bytes(*sample);
                            *sample = (u32::MAX - value).to_ne_bytes();
                        }
                    }
                } else {
                    let start = out.len();
                    out.resize(start + count * 4, 0);
                    for (target, source) in out[start..]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(row[..count * 4].as_chunks::<4>().0)
                    {
                        let value = if shape.little {
                            u32::from_le_bytes(*source)
                        } else {
                            u32::from_be_bytes(*source)
                        };
                        let value = if shape.photometric == 0 && !shape.signed {
                            u32::MAX - value
                        } else {
                            value
                        };
                        *target = value.to_ne_bytes();
                    }
                }
            }
            (32, true) => {
                let native = shape.predictor == 3 || shape.little == cfg!(target_endian = "little");
                if native {
                    let start = out.len();
                    out.extend_from_slice(&row[..count * 4]);
                    if shape.photometric == 0 {
                        for sample in out[start..].as_chunks_mut::<4>().0 {
                            let value = f32::from_ne_bytes(*sample);
                            *sample = (1.0 - value).to_ne_bytes();
                        }
                    }
                } else {
                    let start = out.len();
                    out.resize(start + count * 4, 0);
                    for (target, source) in out[start..]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(row[..count * 4].as_chunks::<4>().0)
                    {
                        let value = if shape.little {
                            u32::from_le_bytes(*source)
                        } else {
                            u32::from_be_bytes(*source)
                        };
                        let value = f32::from_bits(value);
                        let value = if shape.photometric == 0 {
                            1.0 - value
                        } else {
                            value
                        };
                        *target = value.to_ne_bytes();
                    }
                }
            }
            (1 | 2 | 4, false) => {
                let bits = shape.narrow.unwrap_or(shape.bits as u8);
                let start = out.len();
                out.resize(start + count, 0);
                let max = (1u16 << bits) - 1;
                let channels = shape.sample_bits.len().max(1);
                let mut accum = vec![0u16; channels];
                let mut at = 0usize;
                for pixel in 0..count {
                    let mut value = 0u16;
                    for _ in 0..bits {
                        let byte = row.get(at / 8).copied().unwrap_or(0);
                        value = (value << 1) | u16::from((byte >> (7 - (at % 8))) & 1);
                        at += 1;
                    }
                    if shape.predictor == 2 {
                        let channel = pixel % channels;
                        value = accum[channel].wrapping_add(value) & max;
                        accum[channel] = value;
                    }
                    out[start + pixel] = if shape.photometric == 0 {
                        (max - value) as u8
                    } else {
                        value as u8
                    };
                }
            }
            _ => {
                return Err(ImgSeqError::new(
                    "the page's samples are a width this reader cannot expand",
                ));
            }
        }
    }
    let rows = raw.len() / shape.row_bytes.max(1);
    let expected = rows * shape.chunk_width as usize * shape.chunk_samples * shape.out_bytes;
    if out.len() != expected {
        return Err(ImgSeqError::new(
            "the samples do not fill the shape the header states",
        ));
    }
    Ok(out)
}

/// A raster a codec decoded for itself, already interleaved and native-endian.
struct Raster {
    width: u32,
    height: u32,
    channels: usize,
    sample_bytes: usize,
    bytes: Vec<u8>,
}

/// Reads every strip or tile into the buffer a frame is written from.
///
/// The answer is `(buffer, planes, plane stride)`: one interleaved buffer for a
/// chunky page, and one plane after another for a separate-planar one.
fn read_samples(
    ifd: &Ifd,
    data: &[u8],
    order: ByteOrder,
    layout: &Layout,
    path: &Path,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, usize, usize)> {
    let samples = number(ifd, SAMPLES_PER_PIXEL, 1).max(1) as usize;
    let planar = number(ifd, PLANAR_CONFIGURATION, 1) == 2 && samples > 1;
    let compression = number_u16(ifd, COMPRESSION, 1);
    let bits = number(ifd, BITS_PER_SAMPLE, 1) as u32;
    let fill_order = number_u16(ifd, FILL_ORDER, 1);
    let predictor = predictor(ifd);
    if predictor == 3 && !layout.float {
        return Err(image_error(
            "decode",
            path,
            "the floating point predictor over integer samples is not one this reader undoes",
        ));
    }
    if !matches!(predictor, 1..=3) {
        return Err(image_error(
            "decode",
            path,
            "the predictor is not one this reader undoes",
        ));
    }
    let photometric = number_u16(ifd, PHOTOMETRIC, 1);
    let little = order == ByteOrder::LittleEndian;
    let chunks = Chunks::new(ifd, width, height, samples, planar, data)?;
    let chunk_samples = if planar { 1 } else { samples };
    let out_bytes = layout.sample_bytes;
    let kept = layout.channels;
    let (plane_bytes, buffer_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| {
            let plane_bytes = pixels.checked_mul(out_bytes)?;
            let buffer_len = plane_bytes.checked_mul(kept)?;
            Some((plane_bytes, buffer_len))
        })
        .ok_or_else(|| {
            image_error(
                "decode",
                path,
                "a page is larger than this platform can hold",
            )
        })?;
    let base_channels = kept - usize::from(layout.alpha_sample.is_some());
    let out_samples = if planar { 1 } else { kept };
    let planes = if planar { kept } else { 1 };
    let stride = if planar { plane_bytes } else { 0 };
    let mut buffer = vec![0u8; buffer_len];
    let t4_options = number(ifd, T4_OPTIONS, 0) as u32;
    let uniform_bits = layout
        .bits_per_sample
        .iter()
        .all(|&b| b == layout.bits_per_sample[0]);
    let decoder = ChunkDecoder {
        data,
        chunks: &chunks,
        path,
        compression,
        fill_order,
        options: t4_options,
    };

    // Full-width strips write into disjoint slices of `buffer`, so bands can
    // decode directly in place and across threads with zero extra copies.
    let direct_byte_aligned = uniform_bits
        && !chunks.tiled
        && chunks.chunk_width == width
        && (planar
            || (chunk_samples == out_samples
                && layout.alpha_sample.is_none_or(|a| a == out_samples - 1)))
        && matches!(compression, 1 | 5 | 8 | 32773 | 32946 | 34925 | 50000)
        && ((bits == 8 && !layout.float)
            || (bits == 16 && !layout.float)
            || (bits == 32 && !layout.float)
            || (bits == 32 && layout.float));
    let direct_fax = !chunks.tiled
        && chunks.chunk_width == width
        && !planar
        && samples == 1
        && bits == 1
        && matches!(compression, 2..=4 | CCITT_RLEW);
    let direct_jpeg = !chunks.tiled
        && chunks.chunk_width == width
        && !planar
        && chunk_samples == out_samples
        && layout.alpha_sample.is_none_or(|a| a == out_samples - 1)
        && bits == 8
        && uniform_bits
        && matches!(compression, OLD_JPEG | MODERN_JPEG);

    if direct_byte_aligned || direct_fax || direct_jpeg {
        let row_bytes_out = width as usize * chunk_samples * out_bytes;
        let down = chunks.down as usize;
        let total_bands = planes * down;
        let threads = decode_threads(total_bands, buffer.len(), compression);
        let mut jobs: Vec<(usize, &mut [u8])> = Vec::with_capacity(total_bands);
        let total_len = buffer.len();
        let mut rest = buffer.as_mut_slice();
        for out_plane in 0..planes {
            let src_plane = if !planar || out_plane < base_channels {
                out_plane
            } else {
                layout.alpha_sample.expect("extra plane is alpha")
            };
            let (plane_buf, next_plane) =
                rest.split_at_mut(if planar { plane_bytes } else { total_len });
            rest = next_plane;
            let mut p_rest = plane_buf;
            for band in 0..down {
                let index = src_plane * down + band;
                let (_, _, _, _, used_rows, _) = chunks.chunk(index);
                let len = used_rows as usize * row_bytes_out;
                let (band_buf, next_band) = p_rest.split_at_mut(len);
                p_rest = next_band;
                jobs.push((index, band_buf));
            }
        }
        let sample_size = (bits / 8) as usize;
        let old_tables = if direct_jpeg && compression == OLD_JPEG {
            assemble_old_jpeg_tables(ifd, data, path)?
        } else {
            None
        };
        let tables = if direct_jpeg {
            ifd.get(JPEG_TABLES)
                .and_then(Value::as_bytes)
                .or(old_tables.as_deref())
        } else {
            None
        };
        let old_subsampling = if direct_jpeg && compression == OLD_JPEG {
            old_jpeg_subsampling(ifd)
        } else {
            (1, 1)
        };
        let work_one =
            |index: usize, dest: &mut [u8], state: &mut codecs::DecompressState| -> Result<()> {
                let (_, _, _, stored_rows, used_rows, chunk_width) = chunks.chunk(index);
                debug_assert_eq!(stored_rows, used_rows);
                if chunks.is_sparse(index) {
                    dest.fill(0);
                    return Ok(());
                }
                let source = chunk_bytes(data, &chunks, index, path)?;
                if direct_fax {
                    let (white, black) = if photometric == 0 {
                        (1u8, 0u8)
                    } else {
                        (0u8, 1u8)
                    };
                    state
                        .unfax_bytes(
                            compression,
                            fill_order,
                            t4_options,
                            source,
                            chunk_width as usize,
                            used_rows as usize,
                            white,
                            black,
                            dest,
                        )
                        .ok_or_else(|| image_error("decode", path, "a fax chunk is cut short"))?;
                    return Ok(());
                }
                if direct_jpeg {
                    if jpeg_raster_into(
                        tables,
                        compression == OLD_JPEG,
                        old_subsampling,
                        source,
                        photometric,
                        chunk_width,
                        used_rows,
                        samples,
                        dest,
                        &mut state.jpeg_scratch,
                        path,
                    )? {
                        return Ok(());
                    }
                    // Strip dimensions differed from JPEG frame: fall back to buffered decode.
                    let raster = jpeg_raster(
                        ifd,
                        data,
                        source,
                        photometric,
                        chunk_width,
                        used_rows,
                        samples,
                        path,
                    )?;
                    if raster.channels != samples
                        || raster.sample_bytes != out_bytes
                        || raster.width < chunk_width
                        || raster.height < used_rows
                    {
                        return Err(image_error(
                            "decode",
                            path,
                            "a chunk decoded to a layout the directory did not describe",
                        ));
                    }
                    let src_row = raster.width as usize * samples * out_bytes;
                    for r in 0..used_rows as usize {
                        dest[r * row_bytes_out..(r + 1) * row_bytes_out].copy_from_slice(
                            &raster.bytes[r * src_row..r * src_row + row_bytes_out],
                        );
                    }
                    return Ok(());
                }
                let written = state
                    .unpack_into(compression, fill_order, source, dest)
                    .map_err(|error| image_error("decode", path, error))?;
                if written < dest.len() {
                    return Err(image_error(
                        "decode",
                        path,
                        "a chunk holds less than the page states",
                    ));
                }
                if predictor == 2 {
                    for row in dest.chunks_exact_mut(row_bytes_out) {
                        codecs::to_native_in_place(row, sample_size, little);
                        if !codecs::unpredict_native(
                            row,
                            2,
                            sample_size,
                            chunk_samples,
                            &mut state.predictor_scratch,
                        ) {
                            return Err(image_error(
                                "decode",
                                path,
                                "the predictor is not one this reader undoes",
                            ));
                        }
                        if photometric == 0 {
                            codecs::invert_in_place(row, sample_size, layout.float, layout.signed);
                        }
                    }
                } else if predictor == 3 {
                    for row in dest.chunks_exact_mut(row_bytes_out) {
                        if !codecs::unpredict_native(
                            row,
                            3,
                            sample_size,
                            chunk_samples,
                            &mut state.predictor_scratch,
                        ) {
                            return Err(image_error(
                                "decode",
                                path,
                                "the predictor is not one this reader undoes",
                            ));
                        }
                        if photometric == 0 {
                            codecs::invert_in_place(row, sample_size, layout.float, layout.signed);
                        }
                    }
                } else if sample_size > 1 && little != cfg!(target_endian = "little") {
                    codecs::to_native_in_place(dest, sample_size, little);
                    if photometric == 0 {
                        codecs::invert_in_place(dest, sample_size, layout.float, layout.signed);
                    }
                } else if photometric == 0 {
                    codecs::invert_in_place(dest, sample_size, layout.float, layout.signed);
                }
                Ok(())
            };
        run_jobs(jobs, threads, work_one)?;
        return Ok((buffer, planes, stride));
    }

    let mut state = codecs::DecompressState::default();
    let mut scratch = Vec::new();

    for index in 0..chunks.len() {
        let (plane, x0, y0, stored_rows, used_rows, chunk_width) = chunks.chunk(index);
        let out_plane = if planar {
            if plane < base_channels {
                plane
            } else if layout.alpha_sample == Some(plane) {
                base_channels
            } else {
                continue;
            }
        } else {
            0
        };
        if chunks.is_sparse(index) {
            continue;
        }
        let used_columns = chunk_width.min(width - x0);
        if compression == LERC {
            if fill_order != 1 || predictor != 1 {
                return Err(image_error(
                    "decode",
                    path,
                    "a lerc page with a fill order or predictor is not one this reader decodes",
                ));
            }
            let blob = chunk_bytes(data, &chunks, index, path)?;
            let decoded =
                lerc_reader::decode(blob).map_err(|error| image_error("decode", path, error))?;
            let info = &decoded.info;
            if info.width != chunk_width
                || info.height != stored_rows
                || info.depth != chunk_samples as u32
            {
                return Err(image_error(
                    "decode",
                    path,
                    "a lerc blob does not match the strip it fills",
                ));
            }
            if info.has_mask() {
                return Err(image_error(
                    "decode",
                    path,
                    "a masked lerc page is not one this reader decodes",
                ));
            }
            let samples_in_blob = chunk_width as usize * stored_rows as usize * chunk_samples;
            let converted = lerc_native(
                &decoded.pixels,
                bits,
                layout.float,
                layout.signed,
                photometric,
                samples_in_blob,
                out_bytes,
            )?;
            let source_row = chunk_width as usize * chunk_samples * out_bytes;
            let target_row = width as usize * out_samples * out_bytes;
            let target_base = if planar { out_plane * plane_bytes } else { 0 };
            for row in 0..used_rows as usize {
                let from = &converted[row * source_row..];
                let to = target_base
                    + (y0 as usize + row) * target_row
                    + x0 as usize * out_samples * out_bytes;
                store_row(
                    &mut buffer,
                    from,
                    used_columns as usize,
                    chunk_samples,
                    if planar { 1 } else { base_channels },
                    if planar { None } else { layout.alpha_sample },
                    out_bytes,
                    to,
                );
            }
            continue;
        }
        if matches!(compression, OLD_JPEG | MODERN_JPEG | JPEG2000 | WEBP) {
            if planar {
                return Err(image_error(
                    "decode",
                    path,
                    "a planar page compressed this way is not decoded",
                ));
            }
            let skip = chunk_bytes(data, &chunks, index, path)?;
            let raster = match compression {
                OLD_JPEG | MODERN_JPEG => jpeg_raster(
                    ifd,
                    data,
                    skip,
                    photometric,
                    chunk_width,
                    stored_rows,
                    samples,
                    path,
                )?,
                JPEG2000 => jpeg2000_raster(skip, samples, bits, layout.float, path)?,
                _ => {
                    let (strip_width, strip_height, pixels) =
                        crate::formats::webp::bits::decode_packed(
                            skip,
                            samples,
                            chunk_width.saturating_mul(stored_rows),
                        )
                        .map_err(|error| image_error("decode", path, error))?;
                    Raster {
                        width: strip_width,
                        height: strip_height,
                        channels: samples,
                        sample_bytes: 1,
                        bytes: pixels,
                    }
                }
            };
            if raster.channels != samples || raster.sample_bytes != out_bytes {
                return Err(image_error(
                    "decode",
                    path,
                    "a chunk decoded to a layout the directory did not describe",
                ));
            }
            if raster.width < used_columns || raster.height < used_rows {
                return Err(image_error(
                    "decode",
                    path,
                    "a chunk decoded to fewer samples than the page states",
                ));
            }
            let source_row = raster.width as usize * samples * out_bytes;
            let target_row = width as usize * out_samples * out_bytes;
            for row in 0..used_rows as usize {
                let from = &raster.bytes[row * source_row..];
                let to = (y0 as usize + row) * target_row + x0 as usize * out_samples * out_bytes;
                store_row(
                    &mut buffer,
                    from,
                    used_columns as usize,
                    samples,
                    base_channels,
                    layout.alpha_sample,
                    out_bytes,
                    to,
                );
            }
            continue;
        }

        let chunk_bits: &[u8] = if planar {
            &layout.bits_per_sample[plane..=plane]
        } else {
            &layout.bits_per_sample
        };
        let bytes = if uniform_bits {
            row_bytes(chunk_width, chunk_samples, bits)?
        } else {
            row_bytes_for(chunk_width, chunk_bits)?
        };
        let limit = bytes.checked_mul(stored_rows as usize).ok_or_else(|| {
            image_error(
                "decode",
                path,
                "a chunk is larger than this platform can hold",
            )
        })?;
        let mut raw = decoder.decode(&mut state, index, limit, chunk_width, stored_rows)?;
        let byte_aligned_pred = (uniform_bits && matches!(bits, 8 | 16 | 32 | 64))
            || (layout.float && uniform_bits && bits == 24);
        if predictor != 1 && byte_aligned_pred {
            let size = (bits / 8) as usize;
            let native_bytes = predictor == 3;
            for row in raw.to_mut().chunks_exact_mut(bytes) {
                if predictor == 2 {
                    codecs::to_native_in_place(row, size, little);
                }
                if !codecs::unpredict_native(row, predictor, size, chunk_samples, &mut scratch) {
                    return Err(image_error(
                        "decode",
                        path,
                        "the predictor is not one this reader undoes",
                    ));
                }
            }
            let native_order = match (bits, layout.float) {
                (16, false) => true,
                (32, false) => true,
                (32, true) => native_bytes || true,
                _ => false,
            };
            let raw = raw.as_ref();
            let converted: Cow<'_, [u8]> = if photometric != 0 && (bits == 8 || native_order) {
                Cow::Borrowed(raw)
            } else {
                Cow::Owned(
                    convert_samples(
                        raw,
                        &SampleShape {
                            row_bytes: bytes,
                            bits,
                            sample_bits: chunk_bits,
                            float: layout.float,
                            signed: layout.signed,
                            narrow: layout.narrow,
                            photometric,
                            predictor,
                            little: if predictor == 2 || predictor == 3 {
                                cfg!(target_endian = "little")
                            } else {
                                little
                            },
                            chunk_width,
                            chunk_samples,
                            out_bytes,
                        },
                    )
                    .map_err(|error| image_error("decode", path, error))?,
                )
            };
            let source_row = chunk_width as usize * chunk_samples * out_bytes;
            let target_row = width as usize * out_samples * out_bytes;
            let target_base = if planar { out_plane * plane_bytes } else { 0 };
            for row in 0..used_rows as usize {
                let from = &converted[row * source_row..];
                let to = target_base
                    + (y0 as usize + row) * target_row
                    + x0 as usize * out_samples * out_bytes;
                store_row(
                    &mut buffer,
                    from,
                    used_columns as usize,
                    chunk_samples,
                    if planar { 1 } else { base_channels },
                    if planar { None } else { layout.alpha_sample },
                    out_bytes,
                    to,
                );
            }
            continue;
        }
        let native_order = uniform_bits
            && match (bits, layout.float) {
                (16, false) => little == cfg!(target_endian = "little"),
                (32, true) => little == cfg!(target_endian = "little"),
                _ => false,
            };
        let raw = raw.as_ref();
        let converted: Cow<'_, [u8]> =
            if photometric != 0 && ((bits == 8 && uniform_bits) || native_order) {
                Cow::Borrowed(raw)
            } else {
                Cow::Owned(
                    convert_samples(
                        raw,
                        &SampleShape {
                            row_bytes: bytes,
                            bits,
                            sample_bits: chunk_bits,
                            float: layout.float,
                            signed: layout.signed,
                            narrow: layout.narrow,
                            photometric,
                            predictor,
                            little,
                            chunk_width,
                            chunk_samples,
                            out_bytes,
                        },
                    )
                    .map_err(|error| image_error("decode", path, error))?,
                )
            };
        let source_row = chunk_width as usize * chunk_samples * out_bytes;
        let target_row = width as usize * out_samples * out_bytes;
        let target_base = if planar { out_plane * plane_bytes } else { 0 };
        for row in 0..used_rows as usize {
            let from = &converted[row * source_row..];
            let to = target_base
                + (y0 as usize + row) * target_row
                + x0 as usize * out_samples * out_bytes;
            store_row(
                &mut buffer,
                from,
                used_columns as usize,
                chunk_samples,
                if planar { 1 } else { base_channels },
                if planar { None } else { layout.alpha_sample },
                out_bytes,
                to,
            );
        }
    }
    Ok((buffer, planes, stride))
}

/// Runs `work` over `jobs`, executing on the current thread plus `threads - 1`
/// scoped workers.
fn run_jobs<T, F>(jobs: Vec<(usize, &mut [T])>, threads: usize, work: F) -> Result<()>
where
    T: Send,
    F: Fn(usize, &mut [T], &mut codecs::DecompressState) -> Result<()> + Sync,
{
    if threads <= 1 {
        let mut state = codecs::DecompressState::default();
        for (index, dest) in jobs {
            work(index, dest, &mut state)?;
        }
        return Ok(());
    }
    let queue = std::sync::Mutex::new(jobs.into_iter());
    let first_error = std::sync::Mutex::new(None::<ImgSeqError>);
    let worker = || {
        let mut state = codecs::DecompressState::default();
        loop {
            if first_error.lock().unwrap().is_some() {
                break;
            }
            let next = queue.lock().unwrap().next();
            let Some((index, dest)) = next else {
                break;
            };
            if let Err(err) = work(index, dest, &mut state) {
                let mut slot = first_error.lock().unwrap();
                if slot.is_none() {
                    *slot = Some(err);
                }
                break;
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..threads - 1 {
            scope.spawn(worker);
        }
        worker();
    });
    match first_error.into_inner().unwrap() {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Expands LERC's native typed samples into the frame's bytes.
fn lerc_native(
    pixels: &lerc_core::PixelData,
    bits: u32,
    float: bool,
    signed: bool,
    photometric: u16,
    expected_samples: usize,
    out_bytes: usize,
) -> Result<Vec<u8>> {
    use lerc_core::PixelData;
    let cap = expected_samples
        .checked_mul(out_bytes)
        .ok_or_else(|| ImgSeqError::new("a lerc blob is larger than this platform can hold"))?;
    let mut out = Vec::with_capacity(cap);
    match (bits, float, pixels) {
        (8, false, PixelData::U8(values)) => {
            if values.len() != expected_samples {
                return Err(ImgSeqError::new("a lerc blob has the wrong sample count"));
            }
            out.extend(
                values
                    .iter()
                    .map(|value| if photometric == 0 { !*value } else { *value }),
            );
        }
        (8, false, PixelData::I8(values)) => {
            if values.len() != expected_samples {
                return Err(ImgSeqError::new("a lerc blob has the wrong sample count"));
            }
            out.extend(values.iter().map(|value| {
                let value = *value as u8;
                if photometric == 0 { !value } else { value }
            }));
        }
        (16, false, PixelData::U16(values)) => {
            if values.len() != expected_samples {
                return Err(ImgSeqError::new("a lerc blob has the wrong sample count"));
            }
            for &value in values {
                let value = if photometric == 0 {
                    0xffff - value
                } else {
                    value
                };
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        (16, false, PixelData::I16(values)) if signed => {
            if values.len() != expected_samples {
                return Err(ImgSeqError::new("a lerc blob has the wrong sample count"));
            }
            for &value in values {
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        (16, false, PixelData::I16(values)) => {
            if values.len() != expected_samples {
                return Err(ImgSeqError::new("a lerc blob has the wrong sample count"));
            }
            for &value in values {
                let value = if photometric == 0 {
                    0xffff - (value as u16)
                } else {
                    value as u16
                };
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        (32, false, PixelData::U32(values)) => {
            if values.len() != expected_samples {
                return Err(ImgSeqError::new("a lerc blob has the wrong sample count"));
            }
            for &value in values {
                let value = if photometric == 0 && !signed {
                    u32::MAX - value
                } else {
                    value
                };
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        (32, false, PixelData::I32(values)) => {
            if values.len() != expected_samples {
                return Err(ImgSeqError::new("a lerc blob has the wrong sample count"));
            }
            for &value in values {
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        (32, true, PixelData::F32(values)) => {
            if values.len() != expected_samples {
                return Err(ImgSeqError::new("a lerc blob has the wrong sample count"));
            }
            for &value in values {
                let value = if photometric == 0 { 1.0 - value } else { value };
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
        _ => {
            return Err(ImgSeqError::new(
                "a lerc blob's sample type is not one this reader decodes",
            ));
        }
    }
    Ok(out)
}

fn old_jpeg_subsampling(ifd: &Ifd) -> (u8, u8) {
    match numbers(ifd, YCBCR_SUBSAMPLING).as_slice() {
        [h @ 1..=4, v @ 1..=4, ..] => (*h as u8, *v as u8),
        _ => (2, 2),
    }
}

/// Builds SOI + DQT + DHT + DRI segments from TIFF 6.0 OldJPEG table tags.
fn assemble_old_jpeg_tables(ifd: &Ifd, file_data: &[u8], path: &Path) -> Result<Option<Vec<u8>>> {
    let q_offsets = numbers(ifd, JPEG_Q_TABLES);
    if q_offsets.is_empty() {
        return Ok(None);
    }
    let mut out = vec![0xff, 0xd8];
    for (i, &offset) in q_offsets.iter().take(4).enumerate() {
        let start = usize::try_from(offset)
            .map_err(|_| image_error("decode", path, "an old jpeg table offset overflows"))?;
        let end = start
            .checked_add(64)
            .ok_or_else(|| image_error("decode", path, "an old jpeg table offset overflows"))?;
        let table = file_data.get(start..end).ok_or_else(|| {
            image_error(
                "decode",
                path,
                "an old jpeg quantization table is cut short",
            )
        })?;
        out.extend_from_slice(&[0xff, 0xdb, 0, 67, i as u8]);
        out.extend_from_slice(table);
    }
    for (class, tag) in [(0u8, JPEG_DC_TABLES), (1u8, JPEG_AC_TABLES)] {
        for (i, &offset) in numbers(ifd, tag).iter().take(4).enumerate() {
            let start = usize::try_from(offset)
                .map_err(|_| image_error("decode", path, "an old jpeg table offset overflows"))?;
            let lengths_end = start
                .checked_add(16)
                .ok_or_else(|| image_error("decode", path, "an old jpeg table offset overflows"))?;
            let lengths = file_data.get(start..lengths_end).ok_or_else(|| {
                image_error("decode", path, "an old jpeg huffman table is cut short")
            })?;
            let codes: usize = lengths.iter().map(|&v| usize::from(v)).sum();
            if codes > 256 {
                return Err(image_error(
                    "decode",
                    path,
                    "an old jpeg huffman table is too large",
                ));
            }
            let table_end = lengths_end
                .checked_add(codes)
                .ok_or_else(|| image_error("decode", path, "an old jpeg table offset overflows"))?;
            let table = file_data.get(start..table_end).ok_or_else(|| {
                image_error("decode", path, "an old jpeg huffman table is cut short")
            })?;
            out.extend_from_slice(&[0xff, 0xc4]);
            out.extend_from_slice(&(3 + table.len() as u16).to_be_bytes());
            out.push((class << 4) | i as u8);
            out.extend_from_slice(table);
        }
    }
    let restart = number(ifd, JPEG_RESTART_INTERVAL, 0) as u16;
    if restart != 0 {
        out.extend_from_slice(&[0xff, 0xdd, 0, 4]);
        out.extend_from_slice(&restart.to_be_bytes());
    }
    Ok(Some(out))
}

fn write_old_jpeg_frame(
    width: u32,
    height: u32,
    samples: usize,
    subsampling: (u8, u8),
    out: &mut Vec<u8>,
) {
    let s = samples as u8;
    let sof_len = 8 + 3 * u16::from(s);
    out.extend_from_slice(&[0xff, 0xc0]);
    out.extend_from_slice(&sof_len.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.push(s);
    let (h, v) = subsampling;
    for i in 0..s {
        let samp = if i == 0 && s == 3 { (h << 4) | v } else { 0x11 };
        out.extend_from_slice(&[i + 1, samp, i]);
    }
    let sos_len = 6 + 2 * u16::from(s);
    out.extend_from_slice(&[0xff, 0xda]);
    out.extend_from_slice(&sos_len.to_be_bytes());
    out.push(s);
    for i in 0..s {
        out.extend_from_slice(&[i + 1, (i << 4) | i]);
    }
    out.extend_from_slice(&[0, 63, 0]);
}

/// Decodes one jpeg strip directly into `dest` when dimensions match.
/// Returns `Ok(false)` if the JPEG frame is larger/smaller than `(width, height)`.
#[allow(clippy::too_many_arguments)]
fn jpeg_raster_into(
    tables: Option<&[u8]>,
    old_jpeg: bool,
    old_subsampling: (u8, u8),
    strip: &[u8],
    photometric: u16,
    width: u32,
    height: u32,
    samples: usize,
    dest: &mut [u8],
    scratch: &mut Vec<u8>,
    path: &Path,
) -> Result<bool> {
    use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    use zune_jpeg::JpegDecoder;

    let data: &[u8] = match tables {
        Some(tables) if tables.len() >= 2 => {
            scratch.clear();
            let body = tables.strip_suffix(&[0xff, 0xd9]).unwrap_or(tables);
            scratch.extend_from_slice(body);
            if let Some(rest) = strip.strip_prefix(&[0xff, 0xd8]) {
                scratch.extend_from_slice(rest);
            } else {
                if old_jpeg {
                    write_old_jpeg_frame(width, height, samples, old_subsampling, scratch);
                }
                scratch.extend_from_slice(strip);
            }
            scratch.as_slice()
        }
        _ => strip,
    };
    let options = DecoderOptions::default()
        .set_strict_mode(false)
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(data), options);
    decoder
        .decode_headers()
        .map_err(|error| image_error("decode", path, error))?;
    let (jw, jh) = decoder
        .dimensions()
        .ok_or_else(|| image_error("decode", path, "the jpeg states no dimensions"))?;
    let output = match photometric {
        6 => ColorSpace::YCbCr,
        0 | 1 => ColorSpace::Luma,
        _ => ColorSpace::RGB,
    };
    let channels = if output == ColorSpace::Luma { 1 } else { 3 };
    if jw != width as usize || jh != height as usize || channels != samples {
        return Ok(false);
    }
    decoder.set_options(decoder.options().jpeg_set_out_colorspace(output));
    decoder
        .decode_into(dest)
        .map_err(|error| image_error("decode", path, error))?;
    Ok(true)
}

/// Decodes one jpeg strip into interleaved samples.
#[allow(clippy::too_many_arguments)]
fn jpeg_raster(
    ifd: &Ifd,
    file_data: &[u8],
    strip: &[u8],
    photometric: u16,
    width: u32,
    height: u32,
    samples: usize,
    path: &Path,
) -> Result<Raster> {
    use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    use zune_jpeg::JpegDecoder;

    let is_old = number_u16(ifd, COMPRESSION, 1) == OLD_JPEG;
    let old_tables = if is_old && ifd.get(JPEG_TABLES).is_none() {
        assemble_old_jpeg_tables(ifd, file_data, path)?
    } else {
        None
    };
    let tables = ifd
        .get(JPEG_TABLES)
        .and_then(Value::as_bytes)
        .or(old_tables.as_deref());
    let data = match tables {
        Some(tables) if tables.len() >= 2 => {
            let body = tables.strip_suffix(&[0xff, 0xd9]).unwrap_or(tables);
            let mut joined = Vec::with_capacity(body.len() + strip.len() + 64);
            joined.extend_from_slice(body);
            if let Some(rest) = strip.strip_prefix(&[0xff, 0xd8]) {
                joined.extend_from_slice(rest);
            } else {
                if is_old {
                    write_old_jpeg_frame(
                        width,
                        height,
                        samples,
                        old_jpeg_subsampling(ifd),
                        &mut joined,
                    );
                }
                joined.extend_from_slice(strip);
            }
            joined
        }
        _ => strip.to_vec(),
    };
    let options = DecoderOptions::default()
        .set_strict_mode(false)
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&data), options);
    decoder
        .decode_headers()
        .map_err(|error| image_error("decode", path, error))?;
    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| image_error("decode", path, "the jpeg states no dimensions"))?;
    let output = match photometric {
        // The ycbcr path asks for the samples the file holds, not rgb.
        6 => ColorSpace::YCbCr,
        0 | 1 => ColorSpace::Luma,
        _ => ColorSpace::RGB,
    };
    decoder.set_options(decoder.options().jpeg_set_out_colorspace(output));
    let size = decoder
        .output_buffer_size()
        .ok_or_else(|| image_error("decode", path, "the jpeg is too large for this platform"))?;
    let mut pixels = vec![0u8; size];
    decoder
        .decode_into(&mut pixels)
        .map_err(|error| image_error("decode", path, error))?;
    Ok(Raster {
        width: width as u32,
        height: height as u32,
        channels: if output == ColorSpace::Luma { 1 } else { 3 },
        sample_bytes: 1,
        bytes: pixels,
    })
}

/// Decodes one JPEG 2000 codestream or JP2 strip.
fn jpeg2000_raster(
    strip: &[u8],
    channels: usize,
    bits: u32,
    float: bool,
    path: &Path,
) -> Result<Raster> {
    use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};

    let settings = DecodeSettings {
        resolve_palette_indices: false,
        ..Default::default()
    };
    let image = Image::new(strip, &settings).map_err(|error| image_error("decode", path, error))?;
    let mut context = DecoderContext::default();
    let decoded = image
        .decode(&mut context)
        .map_err(|error| image_error("decode", path, error))?;
    let components = decoded.components();
    if components.len() != channels {
        return Err(image_error(
            "decode",
            path,
            "a jpeg 2000 strip holds a different channel count than the page states",
        ));
    }
    let depth = components[0].bit_depth();
    if components
        .iter()
        .any(|component| component.bit_depth() != depth)
    {
        return Err(image_error(
            "decode",
            path,
            "a jpeg 2000 strip mixes sample widths",
        ));
    }
    let (width, height) = (image.width(), image.height());
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| image_error("decode", path, "a jpeg 2000 strip is too large"))?;
    let (sample_bytes, expected) = if float && depth == 32 {
        (4, 32)
    } else if depth == 16 {
        (2, 16)
    } else if depth == 8 {
        (1, 8)
    } else {
        return Err(image_error(
            "decode",
            path,
            format!("a jpeg 2000 strip of {depth} bits is not one this reader decodes"),
        ));
    };
    if expected != bits {
        return Err(image_error(
            "decode",
            path,
            "a jpeg 2000 strip does not match the sample width the page states",
        ));
    }
    if components[0].samples().len() < pixels {
        return Err(image_error(
            "decode",
            path,
            "a jpeg 2000 strip holds fewer samples than its header states",
        ));
    }
    let mut bytes = Vec::with_capacity(pixels * channels * sample_bytes);
    for pixel in 0..pixels {
        for component in components {
            let value = component.samples()[pixel];
            if float && depth == 32 {
                bytes.extend_from_slice(&value.to_ne_bytes());
            } else if depth == 16 {
                let value = value.round().clamp(0.0, 65535.0) as u16;
                bytes.extend_from_slice(&value.to_ne_bytes());
            } else {
                let value = value.round().clamp(0.0, 255.0) as u8;
                bytes.push(value);
            }
        }
    }
    Ok(Raster {
        width,
        height,
        channels,
        sample_bytes,
        bytes,
    })
}

/// The three planes of a ycbcr page, at the sampling the file states.
fn ycbcr_planes(
    ifd: &Ifd,
    data: &[u8],
    path: &Path,
    width: u32,
    height: u32,
    horiz: u8,
    vert: u8,
) -> Result<Vec<Vec<u8>>> {
    let compression = number_u16(ifd, COMPRESSION, 1);
    let chunks = Chunks::new(ifd, width, height, 3, false, data)?;
    let (across, down) = (usize::from(horiz), usize::from(vert));
    let chroma_width = (width as usize).div_ceil(across);
    let chroma_height = (height as usize).div_ceil(down);
    let luma_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| image_error("decode", path, "a ycbcr page is too large"))?;
    let chroma_len = chroma_width
        .checked_mul(chroma_height)
        .ok_or_else(|| image_error("decode", path, "a ycbcr page is too large"))?;
    let mut luma = vec![0u8; luma_len];
    let mut blue = vec![0u8; chroma_len];
    let mut red = vec![0u8; chroma_len];

    if matches!(compression, OLD_JPEG | MODERN_JPEG) {
        let is_old = compression == OLD_JPEG;
        let old_tables = if is_old && ifd.get(JPEG_TABLES).is_none() {
            assemble_old_jpeg_tables(ifd, data, path)?
        } else {
            None
        };
        let tables = ifd
            .get(JPEG_TABLES)
            .and_then(|entry| entry.as_bytes())
            .or(old_tables.as_deref());
        let mut scratch = Vec::new();
        let mut strip_rgb = Vec::new();
        for index in 0..chunks.len() {
            if chunks.is_sparse(index) {
                continue;
            }
            let (_, x0, y0, stored_rows, used_rows, chunk_width) = chunks.chunk(index);
            let used_columns = chunk_width.min(width - x0);
            let strip = chunk_bytes(data, &chunks, index, path)?;
            let expected = (chunk_width as usize)
                .checked_mul(stored_rows as usize)
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| image_error("decode", path, "a jpeg strip is too large"))?;
            strip_rgb.resize(expected, 0);
            if jpeg_raster_into(
                tables,
                is_old,
                (horiz, vert),
                strip,
                6,
                chunk_width,
                stored_rows,
                3,
                &mut strip_rgb,
                &mut scratch,
                path,
            )? {
                let source_row = chunk_width as usize * 3;
                let target_row = width as usize;
                for row in 0..used_rows as usize {
                    let y = y0 as usize + row;
                    let from = &strip_rgb[row * source_row..];
                    for column in 0..used_columns as usize {
                        let x = x0 as usize + column;
                        luma[y * target_row + x] = from[column * 3];
                        blue[y * target_row + x] = from[column * 3 + 1];
                        red[y * target_row + x] = from[column * 3 + 2];
                    }
                }
            } else {
                let raster = jpeg_raster(ifd, data, strip, 6, chunk_width, stored_rows, 3, path)?;
                if raster.channels != 3 || raster.width < used_columns || raster.height < used_rows
                {
                    return Err(image_error(
                        "decode",
                        path,
                        "a jpeg strip decoded to fewer samples than the page states",
                    ));
                }
                let source_row = raster.width as usize * 3;
                let target_row = width as usize;
                for row in 0..used_rows as usize {
                    let y = y0 as usize + row;
                    let from = &raster.bytes[row * source_row..];
                    for column in 0..used_columns as usize {
                        let x = x0 as usize + column;
                        luma[y * target_row + x] = from[column * 3];
                        blue[y * target_row + x] = from[column * 3 + 1];
                        red[y * target_row + x] = from[column * 3 + 2];
                    }
                }
            }
        }
        return Ok(vec![luma, blue, red]);
    }

    let fill_order = number_u16(ifd, FILL_ORDER, 1);
    let bits = number(ifd, BITS_PER_SAMPLE, 8) as u32;
    if bits != 8 {
        return Err(image_error(
            "decode",
            path,
            "a ycbcr page that is not eight bits a sample is not one this reader decodes",
        ));
    }
    let unit = across * down + 2;
    let mut state = codecs::DecompressState::default();
    let decoder = ChunkDecoder {
        data,
        chunks: &chunks,
        path,
        compression,
        fill_order,
        options: number(ifd, T4_OPTIONS, 0) as u32,
    };
    for index in 0..chunks.len() {
        let (_, x0, y0, stored_rows, _, chunk_width) = chunks.chunk(index);
        if chunks.is_sparse(index) {
            continue;
        }
        let unit_columns = (chunk_width as usize).div_ceil(across);
        let unit_rows = (stored_rows as usize).div_ceil(down);
        let row_bytes = unit_columns
            .checked_mul(unit)
            .ok_or_else(|| image_error("decode", path, "a ycbcr chunk is too large"))?;
        let limit = row_bytes
            .checked_mul(unit_rows)
            .ok_or_else(|| image_error("decode", path, "a ycbcr chunk is too large"))?;
        let raw = decoder.decode(&mut state, index, limit, chunk_width, stored_rows)?;
        // A strip that covers the screen's full width and a whole number of
        // unit rows needs no per-sample bounds checks, which is the common
        // TIFF-FX case. The three legal samplings are unrolled so the inner
        // loop writes bytes rather than copying one- or two-byte slices.
        let full_width = x0 == 0
            && chunk_width == width
            && (chunk_width as usize).is_multiple_of(across)
            && matches!((across, down), (1, 1) | (2, 1) | (2, 2));
        let full_height = y0 as usize + unit_rows * down <= height as usize;
        if full_width && full_height {
            let width = width as usize;
            let chroma_base = y0 as usize / down * chroma_width;
            for unit_row in 0..unit_rows {
                let row = &raw[unit_row * row_bytes..][..row_bytes];
                let y = y0 as usize + unit_row * down;
                let chroma = chroma_base + unit_row * chroma_width;
                match (across, down) {
                    (1, 1) => {
                        for (unit_column, unit) in row.as_chunks::<3>().0.iter().enumerate() {
                            let target = y * width + unit_column;
                            luma[target] = unit[0];
                            blue[chroma + unit_column] = unit[1];
                            red[chroma + unit_column] = unit[2];
                        }
                    }
                    (2, 1) => {
                        for (unit_column, unit) in row.as_chunks::<4>().0.iter().enumerate() {
                            let target = y * width + unit_column * 2;
                            luma[target] = unit[0];
                            luma[target + 1] = unit[1];
                            blue[chroma + unit_column] = unit[2];
                            red[chroma + unit_column] = unit[3];
                        }
                    }
                    (2, 2) => {
                        for (unit_column, unit) in row.as_chunks::<6>().0.iter().enumerate() {
                            let target = y * width + unit_column * 2;
                            luma[target] = unit[0];
                            luma[target + 1] = unit[1];
                            luma[target + width] = unit[2];
                            luma[target + width + 1] = unit[3];
                            blue[chroma + unit_column] = unit[4];
                            red[chroma + unit_column] = unit[5];
                        }
                    }
                    _ => unreachable!("the layout check admits three samplings"),
                }
            }
            continue;
        }
        for unit_row in 0..unit_rows {
            let row = &raw[unit_row * row_bytes..][..row_bytes];
            for unit_column in 0..unit_columns {
                let unit = &row[unit_column * unit..][..unit];
                let base_x = x0 as usize + unit_column * across;
                let base_y = y0 as usize + unit_row * down;
                for dy in 0..down {
                    for dx in 0..across {
                        let x = base_x + dx;
                        let y = base_y + dy;
                        if x < width as usize && y < height as usize {
                            luma[y * width as usize + x] = unit[dy * across + dx];
                        }
                    }
                }
                let chroma_x = x0 as usize / across + unit_column;
                let chroma_y = y0 as usize / down + unit_row;
                if chroma_x < chroma_width && chroma_y < chroma_height {
                    blue[chroma_y * chroma_width + chroma_x] = unit[across * down];
                    red[chroma_y * chroma_width + chroma_x] = unit[across * down + 1];
                }
            }
        }
    }
    Ok(vec![luma, blue, red])
}

/// One index a pixel, in row order, from the strips of a palette page.
fn palette_indices(
    ifd: &Ifd,
    data: &[u8],
    order: ByteOrder,
    path: &Path,
    width: u32,
    height: u32,
    bits: u8,
) -> Result<Vec<u16>> {
    let compression = number_u16(ifd, COMPRESSION, 1);
    if matches!(compression, OLD_JPEG | MODERN_JPEG | JPEG2000 | WEBP | LERC) {
        return Err(image_error(
            "decode",
            path,
            "a palette page compressed this way is not one this reader decodes",
        ));
    }
    let fill_order = number_u16(ifd, FILL_ORDER, 1);
    let predictor = predictor(ifd);
    let _ = order;
    let chunks = Chunks::new(ifd, width, height, 1, false, data)?;
    let index_len = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| image_error("decode", path, "a palette page is too large"))?;
    let mut indices = vec![0u16; index_len];
    let decoder = ChunkDecoder {
        data,
        chunks: &chunks,
        path,
        compression,
        fill_order,
        options: number(ifd, T4_OPTIONS, 0) as u32,
    };
    let mut scratch = Vec::new();
    let mut row_values = Vec::new();
    let mut state = codecs::DecompressState::default();
    for index in 0..chunks.len() {
        if chunks.is_sparse(index) {
            continue;
        }
        let (_, x0, y0, stored_rows, used_rows, chunk_width) = chunks.chunk(index);
        let used_columns = chunk_width.min(width - x0);
        let chunk_row = (u64::from(chunk_width) * u64::from(bits)).div_ceil(8);
        let chunk_row = usize::try_from(chunk_row)
            .map_err(|_| ImgSeqError::new("a row of indices is too wide for this platform"))?;
        let limit = chunk_row.checked_mul(stored_rows as usize).ok_or_else(|| {
            image_error(
                "decode",
                path,
                "a chunk is larger than this platform can hold",
            )
        })?;
        let mut raw = decoder.decode(&mut state, index, limit, chunk_width, stored_rows)?;
        if predictor != 1 && bits == 8 {
            for row in raw.to_mut().chunks_exact_mut(chunk_row) {
                if !codecs::unpredict_native(row, predictor, 1, 1, &mut scratch) {
                    return Err(image_error(
                        "decode",
                        path,
                        "the predictor is not one this reader undoes",
                    ));
                }
            }
        } else if predictor != 1 && predictor != 2 {
            return Err(image_error(
                "decode",
                path,
                "the predictor is not one this reader undoes",
            ));
        }
        row_values.reserve(chunk_width as usize);
        for row in 0..used_rows as usize {
            row_values.clear();
            unpack_row(
                &raw[row * chunk_row..][..chunk_row],
                chunk_width as usize,
                bits,
                &mut row_values,
            );
            if predictor == 2 && bits < 8 {
                let max = (1u16 << bits) - 1;
                let mut acc = 0u16;
                for v in &mut row_values {
                    acc = acc.wrapping_add(*v) & max;
                    *v = acc;
                }
            }
            let target = (y0 as usize + row) * width as usize + x0 as usize;
            indices[target..target + used_columns as usize]
                .copy_from_slice(&row_values[..used_columns as usize]);
        }
    }
    Ok(indices)
}

/// Expands a palette page's indices into the channels a frame holds.
fn palette_indexed(
    ifd: &Ifd,
    data: &[u8],
    order: ByteOrder,
    path: &Path,
    width: u32,
    height: u32,
    bits: u8,
) -> Result<Pixels> {
    let indices = palette_indices(ifd, data, order, path, width, height, bits)?;
    let indices: Vec<u8> = indices
        .into_iter()
        .map(|index| u8::try_from(index).expect("<= 8-bit palette index fits in u8"))
        .collect();
    let colour_map = numbers(ifd, COLOR_MAP);
    let entries = 1usize << bits;
    if colour_map.len() != 3 * entries {
        return Err(image_error(
            "decode",
            path,
            "the colour table is not three times the entries the palette states",
        ));
    }
    let depth = palette_depth(bits);
    let sample_bytes = if depth == 8 { 1 } else { 2 };
    let in_low_byte = sample_bytes == 1 && colour_map.iter().all(|&v| v < 256);
    let shift = if in_low_byte { 0 } else { 16 - depth };
    let format = if sample_bytes == 1 {
        PaletteFormat::Rgb8
    } else {
        PaletteFormat::Rgb16
    };
    let mut table = Vec::with_capacity(entries * 3 * sample_bytes);
    for index in 0..entries {
        for channel in 0..3 {
            let value = (colour_map[channel * entries + index] >> shift) as u16;
            if sample_bytes == 1 {
                table.push(u8::try_from(value).expect("eight bits of a sixteen bit entry"));
            } else {
                table.extend_from_slice(&value.to_ne_bytes());
            }
        }
    }
    let palette = Palette::new(format, table)?;
    Ok(Pixels::Indexed { palette, indices })
}

fn palette_buffer(
    ifd: &Ifd,
    data: &[u8],
    order: ByteOrder,
    path: &Path,
    width: u32,
    height: u32,
    bits: u8,
) -> Result<Vec<u8>> {
    let indices = palette_indices(ifd, data, order, path, width, height, bits)?;
    let colour_map = numbers(ifd, COLOR_MAP);
    let entries = 1usize << bits;
    if colour_map.len() != 3 * entries {
        return Err(image_error(
            "decode",
            path,
            "the colour table is not three times the entries the palette states",
        ));
    }
    let depth = palette_depth(bits);
    let sample_bytes = if depth == 8 { 1 } else { 2 };
    let in_low_byte = sample_bytes == 1 && colour_map.iter().all(|&v| v < 256);
    let shift = if in_low_byte { 0 } else { 16 - depth };
    let out_len = indices
        .len()
        .checked_mul(3)
        .and_then(|n| n.checked_mul(sample_bytes))
        .ok_or_else(|| image_error("decode", path, "a palette page is too large"))?;
    let mut out = Vec::with_capacity(out_len);
    for index in &indices {
        let index = usize::from(*index);
        for channel in 0..3 {
            let value = (colour_map[channel * entries + index] >> shift) as u16;
            if sample_bytes == 1 {
                out.push(u8::try_from(value).expect("eight bits of a sixteen bit entry"));
            } else {
                out.extend_from_slice(&value.to_ne_bytes());
            }
        }
    }
    Ok(out)
}

/// Writes one decoded row into the frame buffer, keeping the `base_channels`
/// colour samples and, when set, the single alpha sample at `alpha_sample`.
#[allow(clippy::too_many_arguments)]
fn store_row(
    buffer: &mut [u8],
    from: &[u8],
    columns: usize,
    from_samples: usize,
    base_channels: usize,
    alpha_sample: Option<usize>,
    sample_bytes: usize,
    to: usize,
) {
    let to_samples = base_channels + usize::from(alpha_sample.is_some());
    if from_samples == to_samples && alpha_sample.is_none_or(|a| a == to_samples - 1) {
        let len = columns * to_samples * sample_bytes;
        buffer[to..to + len].copy_from_slice(&from[..len]);
        return;
    }
    let keep = base_channels * sample_bytes;
    let out_stride = to_samples * sample_bytes;
    match alpha_sample {
        None => {
            for column in 0..columns {
                let src = column * from_samples * sample_bytes;
                let dst = to + column * out_stride;
                buffer[dst..dst + keep].copy_from_slice(&from[src..src + keep]);
            }
        }
        Some(alpha) => {
            let alpha_off = alpha * sample_bytes;
            for column in 0..columns {
                let src = column * from_samples * sample_bytes;
                let dst = to + column * out_stride;
                buffer[dst..dst + keep].copy_from_slice(&from[src..src + keep]);
                buffer[dst + keep..dst + out_stride]
                    .copy_from_slice(&from[src + alpha_off..src + alpha_off + sample_bytes]);
            }
        }
    }
}

/// Reorders plane-major samples into the interleaved order a frame is written
/// from.
fn interleave(buffer: &[u8], layout: &Layout, stride: usize) -> Result<Vec<u8>> {
    let channels = layout.channels;
    let width = layout.sample_bytes;
    let samples = buffer.len() / (channels * width);
    if stride < samples * width || stride * channels > buffer.len() {
        return Err(ImgSeqError::new(
            "a plane does not hold a whole picture, so the stride and the header disagree",
        ));
    }
    let mut out = vec![0u8; buffer.len()];
    for channel in 0..channels {
        let plane = &buffer[channel * stride..channel * stride + samples * width];
        for sample in 0..samples {
            let from = sample * width;
            let to = (sample * channels + channel) * width;
            out[to..to + width].copy_from_slice(&plane[from..from + width]);
        }
    }
    Ok(out)
}

/// The two strides one plane-major buffer is read with.
struct PlaneStrides {
    row_stride: usize,
    plane_stride: usize,
}

fn planes_in_place(
    buffer: &[u8],
    layout: &Layout,
    stride: usize,
    height: u32,
) -> Result<PlaneStrides> {
    let sample_bytes = layout.sample_bytes;
    let samples = buffer.len() / (layout.channels * sample_bytes);
    let plane_bytes = samples * sample_bytes;
    if stride < plane_bytes || stride * layout.channels > buffer.len() {
        return Err(ImgSeqError::new(
            "a plane does not hold a whole picture, so the stride and the header disagree",
        ));
    }
    let height = usize::try_from(height)
        .map_err(|_| ImgSeqError::new("image height does not fit in memory"))?;
    if height == 0 {
        return Err(ImgSeqError::new(
            "a plane of no rows holds no picture, so the stride and the header disagree",
        ));
    }
    Ok(PlaneStrides {
        row_stride: stride / height,
        plane_stride: stride,
    })
}

/// Divides the colour of every pixel by its alpha, the last channel. Where there
/// is no alpha there is no colour either.
fn unassociate(buffer: &mut [u8], layout: &Layout) {
    let size = layout.sample_bytes;
    for pixel in buffer.chunks_exact_mut(layout.channels * size) {
        let (colour, alpha) = pixel.split_at_mut((layout.channels - 1) * size);
        match (size, &*alpha) {
            (1, &[a]) => {
                for value in colour {
                    let a = u32::from(a);
                    *value = (u32::from(*value) * 255 + a / 2)
                        .checked_div(a)
                        .map_or(0, |v| v.min(255) as u8);
                }
            }
            (2, &[a, b]) => {
                let a = u64::from(u16::from_ne_bytes([a, b]));
                for value in colour.as_chunks_mut::<2>().0 {
                    let v = u64::from(u16::from_ne_bytes(*value));
                    let v = (v * 65535 + a / 2)
                        .checked_div(a)
                        .map_or(0, |v| v.min(65535) as u16);
                    value.copy_from_slice(&v.to_ne_bytes());
                }
            }
            (4, &[a, b, c, d]) => {
                let a = f32::from_ne_bytes([a, b, c, d]);
                for value in colour.as_chunks_mut::<4>().0 {
                    let v = f32::from_ne_bytes(*value);
                    let v = if a > 0.0 { v / a } else { 0.0 };
                    value.copy_from_slice(&v.to_ne_bytes());
                }
            }
            _ => {}
        }
    }
}

fn unpack_row(row: &[u8], width: usize, bits: u8, out: &mut Vec<u16>) {
    let bits = u32::from(bits);
    let mut at = 0usize;
    for _ in 0..width {
        let mut value = 0u16;
        for _ in 0..bits {
            let byte = row.get(at / 8).copied().unwrap_or(0);
            let shift = 7 - (at % 8);
            value = (value << 1) | u16::from((byte >> shift) & 1);
            at += 1;
        }
        out.push(value);
    }
}

/// One rgb frame from a ycbcr page whose matrix no VapourSynth code names.
fn ycbcr_to_rgb(
    planes: &[Vec<u8>],
    width: usize,
    height: usize,
    horiz: usize,
    vert: usize,
    coefficients: &[(u32, u32)],
) -> Vec<u8> {
    let (red_k, green_k, blue_k) = match coefficients {
        [(red, red_den), (green, green_den), (blue, blue_den)] => (
            fraction(*red, *red_den),
            fraction(*green, *green_den),
            fraction(*blue, *blue_den),
        ),
        _ => (0.299, 0.587, 0.114),
    };
    let chroma_width = width.div_ceil(horiz);
    let chroma_height = height.div_ceil(vert);
    let (luma, blue, red) = (&planes[0], &planes[1], &planes[2]);
    let mut out = Vec::with_capacity(
        width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .expect("ycbcr rgb output fits in memory"),
    );
    for y in 0..height {
        for x in 0..width {
            let at = (y / vert).min(chroma_height - 1) * chroma_width
                + (x / horiz).min(chroma_width - 1);
            let level = f64::from(luma[y * width + x]);
            let cb = f64::from(blue[at]) - 128.0;
            let cr = f64::from(red[at]) - 128.0;
            let r = level + (2.0 - 2.0 * red_k) * cr;
            let b = level + (2.0 - 2.0 * blue_k) * cb;
            let g = level
                - (2.0 - 2.0 * blue_k) * blue_k / green_k * cb
                - (2.0 - 2.0 * red_k) * red_k / green_k * cr;
            for channel in [r, g, b] {
                out.push(nearest_byte(channel));
            }
        }
    }
    out
}

fn nearest_byte(value: f64) -> u8 {
    let rounded = value.round();
    if rounded <= 0.0 {
        0
    } else if rounded >= 255.0 {
        255
    } else {
        rounded as u8
    }
}

/// Writes separated ink samples as the channels a frame holds.
fn inks_to_channels(buffer: &[u8], layout: &Layout) -> Result<Vec<u8>> {
    let cmyk_type = match (layout.sample_bytes, layout.channels) {
        (1, 5) => ColorType::Cmyka8,
        (1, 4) => ColorType::Cmyk8,
        (2, 5) => ColorType::Cmyka16,
        (2, 4) => ColorType::Cmyk16,
        _ => {
            return Err(ImgSeqError::new(
                "unsupported separated ink layout for CMYK conversion",
            ));
        }
    };
    Ok(cmyk_to_rgb_interleaved(cmyk_type, buffer)?.1)
}
#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> std::path::PathBuf {
        crate::fixture(name)
    }

    /// A ycbcr page whose strip is a jpeg is decoded by the crate, which hands back
    /// ycbcr at full resolution, so the page is handed out as three planes of one
    /// sample a pixel each -- the sampling the page states is its encoder's.
    #[test]
    fn a_jpeg_ycbcr_page_is_handed_out_as_full_resolution_planes() {
        let (info, planes) = planes("tiff-jpeg-ycbcr.tiff");
        assert_eq!((info.width, info.height), (3, 2));
        assert_eq!(info.format, PixelFormat::Yuv444P8);
        assert!(planes.iter().all(|plane| plane.len() == 6));
        // The luma rises across the row and the two chroma planes are the flat
        // pair the encoder wrote, which is what the jpeg decodes to.
        assert_eq!(planes[0], [16, 49, 77, 108, 141, 169]);
        assert_eq!(planes[1], [135; 6]);
        assert_eq!(planes[2], [122; 6]);
    }

    /// The planes one fixture decodes to, however the decode handed them over.
    ///
    /// A planar page is either split into one buffer a plane or handed over in
    /// the decoder's own plane-major buffer, and the tests here compare pictures
    /// rather than which of those two shapes a decode chose.
    fn planes(name: &str) -> (ImageInfo, Vec<Vec<u8>>) {
        let info = image_info_at(&fixture(name), true, None)
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .unwrap_or_else(|| panic!("{name} is taken over"));
        let decoded = decode(&info, Demand::ALL).unwrap_or_else(|error| panic!("{name}: {error}"));
        match decoded.pixels {
            Pixels::Interleaved { .. } => panic!("{name} hands out one interleaved buffer"),
            Pixels::Planar { planes, alpha } => {
                assert!(alpha.is_none(), "{name} states no alpha of its own");
                (info, planes)
            }
            Pixels::Strided {
                alpha: says_alpha,
                planes,
                buffer,
                row_stride,
                plane_stride,
            } => {
                assert!(!says_alpha, "{name} states no alpha of its own");
                let height = usize::try_from(decoded.height).expect("height");
                let mut out = Vec::with_capacity(planes);
                for plane in 0..planes {
                    let start = plane * plane_stride;
                    out.push(
                        buffer[start..start + row_stride * height]
                            .chunks(row_stride)
                            .flat_map(<[u8]>::to_vec)
                            .collect(),
                    );
                }
                (info, out)
            }
            Pixels::Stream(_) => panic!("{name} streams its rows"),
            Pixels::Indexed { .. } => panic!("{name} hands out indexed pixels"),
        }
    }

    /// A page of one, two or four bits a sample keeps its own width: the
    /// samples are one byte each in the frame, but their values stay inside the
    /// range the file states rather than being scaled to eight bits.
    ///
    /// The fixture is a 16x8 page over every value its width can hold, so a
    /// packed read or a row that starts at the wrong stride shows up as
    /// different numbers rather than as a plausible picture.
    #[test]
    fn a_narrow_gray_page_keeps_its_own_width() {
        for (name, format, first, at_eight, last, second_row) in [
            ("tiff-gray1.tiff", "Gray1", 1u8, 0, 0, 1),
            ("tiff-gray1-lzw.tiff", "Gray1", 1, 0, 0, 1),
            ("tiff-gray2.tiff", "Gray2", 0, 0, 3, 1),
            ("tiff-gray4.tiff", "Gray4", 0, 8, 15, 1),
        ] {
            let info = image_info_at(&fixture(name), true, None)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .unwrap_or_else(|| panic!("{name} is taken over"));
            assert_eq!((info.width, info.height), (16, 8), "{name}");
            assert_eq!(info.format.name(), format, "{name} keeps its width");
            let picture = read(name);
            assert_eq!(picture.len(), 16 * 8, "{name}: one sample a pixel");
            assert_eq!(picture[0], first, "{name}: the first sample");
            assert_eq!(
                picture[8], at_eight,
                "{name}: the first sample of the fifth byte"
            );
            assert_eq!(
                picture[15], last,
                "{name}: the last sample of the first row"
            );
            // The row stride is the one thing this walk can get wrong without
            // disturbing the first row, because every row is read from
            // `row * row_stride`. A walk that read row 0 for every row would
            // pass all three assertions above, which is what this one is for.
            assert_eq!(
                picture[16], second_row,
                "{name}: the first sample of the second row"
            );
        }
    }

    /// A page that says zero is white is inverted, and the pinned decoder does
    /// that itself rather than leaving it to this reader.
    ///
    /// This fixture differs from `tiff-gray1.tiff` in one tag and nothing else,
    /// which is what makes it worth a file: a reader that expands the samples and
    /// then forgets the tag produces the *same picture as its twin*, and no
    /// comparison against this tree would notice. An earlier version of
    /// `expand_narrow` inverted a second time on the belief that the pinned
    /// decoder did not, and this is the fixture that said otherwise.
    #[test]
    fn a_narrow_gray_page_that_says_zero_is_white_comes_back_inverted() {
        let black = read("tiff-gray1.tiff");
        let white = read("tiff-gray1-white.tiff");
        assert_ne!(black, white, "the tag changes the picture");
        assert_eq!(white[0], 0, "a one where the black-is-zero twin is white");
        assert_eq!(white[15], 1, "a zero where the black-is-zero twin is black");
        for (index, (a, b)) in black.iter().zip(white.iter()).enumerate() {
            assert_eq!(
                (a, b),
                (&(1 - b), &(1 - a)),
                "sample {index} is the inverse"
            );
        }
    }

    /// A predictor on an uncompressed page is ignored: the strips hold their
    /// samples as they are. `tiff-gray1-pred.tiff` differs from
    /// `tiff-gray1.tiff` in that tag alone and stores the same payload.
    #[test]
    fn an_uncompressed_predictor_is_ignored() {
        assert_eq!(
            read("tiff-gray1-pred.tiff"),
            read("tiff-gray1.tiff"),
            "the tag does not change a page stored without a compression"
        );
        let info = image_info_at(&fixture("tiff-gray1-pred.tiff"), true, None)
            .expect("the page is read")
            .expect("the page is taken over");
        assert_eq!(info.format.name(), "Gray1");
    }

    /// A compressed sub-byte page still takes its horizontal predictor off,
    /// modulo the range its samples hold.
    #[test]
    fn a_compressed_sub_byte_predictor_is_undone() {
        // Two rows of eight one-bit samples, stored as differences modulo two:
        // `0,1,0,1,1,0,1,0` becomes `0,1,1,1,0,1,1,1` (0x77).
        let strip = zune_inflate::DeflateEncoder::new(&[0x77u8, 0x77]).encode_zlib();
        let entry_count = 10usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &8u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &2u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 1, &1u16.to_le_bytes()[..]),
            (COMPRESSION, 3, 1, &8u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &1u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &1u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &2u32.to_le_bytes()[..]),
            (PREDICTOR, 3, 1, &2u16.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format.name(), "Gray1");
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(buffer, [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0]);
    }

    /// PackBits does not use TIFF predictors, so `PREDICTOR = 2` is ignored.
    #[test]
    fn packbits_predictor_is_ignored() {
        let strip = [0x01u8, 0xaa, 0x55];
        let entry_count = 10usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 1, &8u16.to_le_bytes()[..]),
            (COMPRESSION, 3, 1, &32773u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &1u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &1u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (PREDICTOR, 3, 1, &2u16.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let (_, decoded) = decode_bytes_tiff(tiff);
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(buffer, [0xaa, 0x55]);
    }

    /// The picture one fixture decodes to, in one buffer. A decode hands over
    /// either that buffer or the planes it already was, and the tests here
    /// compare pictures rather than the shape a format chose.
    fn read(name: &str) -> Vec<u8> {
        let info = image_info_at(&fixture(name), true, None)
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .unwrap_or_else(|| panic!("{name} is taken over"));
        let sample_bytes = info.format.bytes_per_sample();
        let decoded = decode(&info, Demand::ALL).unwrap_or_else(|error| panic!("{name}: {error}"));
        match decoded.pixels {
            Pixels::Interleaved { buffer, .. } => buffer.to_vec(),
            _ => {
                let (info, planes) = planes(name);
                let channels = planes.len();
                let samples = planes.first().map_or(0, Vec::len) / sample_bytes;
                let mut joined = vec![0u8; samples * channels * sample_bytes];
                for (channel, plane) in planes.iter().enumerate() {
                    for sample in 0..samples {
                        let from = sample * sample_bytes;
                        let to = (sample * channels + channel) * sample_bytes;
                        joined[to..to + sample_bytes]
                            .copy_from_slice(&plane[from..from + sample_bytes]);
                    }
                }
                assert_eq!(info.format, decoded.format, "{name}");
                joined
            }
        }
    }

    /// Every fixture, and the layout its header asks for. A four channel file
    /// reports four channels and a three channel frame, which is the rule.
    #[test]
    fn the_fixtures_state_the_layouts_the_baseline_recorded() {
        for (name, width, height, color_type, source) in [
            (
                "tiff-gray8.tiff",
                37,
                23,
                ColorType::L8,
                SourceColorType::L8,
            ),
            (
                "tiff-gray16.tiff",
                37,
                23,
                ColorType::L16,
                SourceColorType::L16,
            ),
            (
                "tiff-rgb8.tiff",
                37,
                23,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            (
                "tiff-rgb16.tiff",
                37,
                23,
                ColorType::Rgb16,
                SourceColorType::Rgb16,
            ),
            // Four channels in the buffer, and the writer splits off the alpha.
            (
                "tiff-rgba8.tiff",
                37,
                23,
                ColorType::Rgba8,
                SourceColorType::Rgba8,
            ),
            (
                "alpha-rgba32f.tiff",
                3,
                2,
                ColorType::Rgba32F,
                SourceColorType::Rgba32F,
            ),
            // A gray page whose second sample is alpha. The buffer holds two
            // samples a pixel and the frame is one gray plane.
            (
                "tiff-graya8.tiff",
                16,
                8,
                ColorType::La8,
                SourceColorType::La8,
            ),
            (
                "tiff-graya16.tiff",
                16,
                8,
                ColorType::La16,
                SourceColorType::La16,
            ),
            (
                "tiff-graya32f.tiff",
                16,
                8,
                ColorType::La32F,
                SourceColorType::La32F,
            ),
            (
                "tiff-graya32f-associated.tiff",
                16,
                8,
                ColorType::La32F,
                SourceColorType::La32F,
            ),
            // An extra sample marked unspecified is dropped, leaving a plain
            // gray page.
            (
                "tiff-graya-noalpha.tiff",
                16,
                8,
                ColorType::L8,
                SourceColorType::L8,
            ),
            // A predictor over an uncompressed page is ignored.
            (
                "tiff-gray1-pred.tiff",
                16,
                8,
                ColorType::L8,
                SourceColorType::L1,
            ),
            // Every compression the fixtures carry, which must not change the
            // header's meaning. These are the three that `default-features =
            // false` silently drops.
            (
                "tiff-none.tiff",
                37,
                23,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            (
                "tiff-lzw.tiff",
                37,
                23,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            (
                "tiff-deflate.tiff",
                37,
                23,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            (
                "tiff-packbits.tiff",
                37,
                23,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            // Tiled and planar storage are the container's business, not the
            // frame's, so they are the same layout as the interleaved one.
            (
                "tiff-tiled.tiff",
                37,
                23,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            (
                "tiff-planar.tiff",
                37,
                23,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            // The separated inks, which a frame holds as rgb whatever the
            // file's own sample count is. A five sample file keeps its alpha
            // plane, so its frame layout carries one.
            (
                "tiff-cmyk8.tiff",
                4,
                2,
                ColorType::Rgb8,
                SourceColorType::Cmyk8,
            ),
            (
                "tiff-cmyk16.tiff",
                4,
                2,
                ColorType::Rgb16,
                SourceColorType::Cmyk16,
            ),
            (
                "tiff-cmyka8.tiff",
                4,
                2,
                ColorType::Rgba8,
                SourceColorType::Cmyk8,
            ),
            (
                "tiff-cmyk8-planar.tiff",
                4,
                2,
                ColorType::Rgb8,
                SourceColorType::Cmyk8,
            ),
        ] {
            let info = image_info_at(&fixture(name), true, None)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .unwrap_or_else(|| panic!("{name} is taken over"));
            assert_eq!((info.width, info.height), (width, height), "{name}");
            assert_eq!(info.color_type, color_type, "{name}");
            assert_eq!(info.original_color_type, source, "{name}");
            assert_eq!(info.transform, Transform::IDENTITY, "{name}");
            let buffer = read(name);
            // The buffer holds the channels the *source* states at the width its
            // samples are, whatever the frame is built from.
            let expected = match color_type {
                ColorType::L8 => (width * height) as usize,
                ColorType::L16 => (width * height) as usize * 2,
                ColorType::Rgb8 => (width * height) as usize * 3,
                ColorType::Rgb16 => (width * height) as usize * 6,
                ColorType::Rgba8 => (width * height) as usize * 4,
                ColorType::La8 => (width * height) as usize * 2,
                ColorType::La16 => (width * height) as usize * 4,
                ColorType::La32F => (width * height) as usize * 8,
                _ => (width * height) as usize * 16,
            };
            assert_eq!(buffer.len(), expected, "{name}");
        }
    }

    /// The two planes of a gray+alpha page, split out of the one buffer the
    /// decode hands over.
    fn gray_alpha_planes(name: &str) -> (ImageInfo, Vec<Vec<u8>>) {
        let info = image_info_at(&fixture(name), true, None)
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .unwrap_or_else(|| panic!("{name} is taken over"));
        let decoded = decode(&info, Demand::ALL).unwrap_or_else(|error| panic!("{name}: {error}"));
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("{name} hands out one interleaved buffer");
        };
        let sample_bytes = info.format.bytes_per_sample();
        let mut planes = vec![Vec::new(), Vec::new()];
        for pixel in buffer.chunks_exact(sample_bytes * 2) {
            planes[0].extend_from_slice(&pixel[..sample_bytes]);
            planes[1].extend_from_slice(&pixel[sample_bytes..]);
        }
        (info, planes)
    }

    /// A gray page whose second sample is alpha hands the two samples over as
    /// they are: the first is the colour plane and the second is the alpha clip.
    ///
    /// The pinned decoder names such a page `Multiband` whatever its depth, so
    /// this is the case that reads the shape from the directory instead. Every
    /// page has a one sample twin written by the same writer, so the two planes
    /// are the twins' pictures sample for sample -- and Pillow reads the twins at
    /// every width, which is what `tests/readalpha.vpy` repeats against Pillow
    /// itself.
    #[test]
    fn a_gray_page_whose_second_sample_is_alpha_hands_over_both_samples() {
        for (name, format, source, gray, alpha) in [
            (
                "tiff-graya8.tiff",
                PixelFormat::Gray8,
                SourceColorType::La8,
                "tiff-graya8-gray.tiff",
                "tiff-graya8-alpha.tiff",
            ),
            (
                "tiff-graya16.tiff",
                PixelFormat::Gray16,
                SourceColorType::La16,
                "tiff-graya16-gray.tiff",
                "tiff-graya16-alpha.tiff",
            ),
            (
                "tiff-graya32f.tiff",
                PixelFormat::Gray32F,
                SourceColorType::La32F,
                "tiff-graya32f-gray.tiff",
                "tiff-graya32f-alpha.tiff",
            ),
            (
                "tiff-graya32f-associated.tiff",
                PixelFormat::Gray32F,
                SourceColorType::La32F,
                "tiff-graya32f-gray.tiff",
                "tiff-graya32f-alpha.tiff",
            ),
        ] {
            let (info, planes) = gray_alpha_planes(name);
            assert_eq!((info.width, info.height), (16, 8), "{name}");
            assert_eq!(info.format, format, "{name}: the colour clip's format");
            assert_eq!(info.format.plane_count(), 1, "{name}: one colour plane");
            assert_eq!(info.original_color_type, source, "{name}");
            assert_eq!(planes.len(), 2, "{name}");
            // Associated alpha is divided out of the colour.
            let mut colour = read(gray);
            if name.contains("associated") {
                let floats = |bytes: &[u8]| -> Vec<f32> {
                    let (samples, _) = bytes.as_chunks::<4>();
                    samples.iter().map(|b| f32::from_ne_bytes(*b)).collect()
                };
                colour = floats(&colour)
                    .iter()
                    .zip(floats(&read(alpha)))
                    .map(|(&v, a)| if a > 0.0 { v / a } else { 0.0 })
                    .flat_map(f32::to_ne_bytes)
                    .collect();
            }
            assert_eq!(planes[0], colour, "{name}: the first sample is the colour");
            assert_eq!(
                planes[1],
                read(alpha),
                "{name}: the second sample is the alpha"
            );
        }

        // A page of two samples whose extra sample is unspecified drops it, as
        // Pillow does, leaving the gray picture of its one sample twin.
        let info = image_info_at(&fixture("tiff-graya-noalpha.tiff"), true, None)
            .unwrap_or_else(|error| panic!("{error}"))
            .unwrap_or_else(|| panic!("tiff-graya-noalpha.tiff is taken over"));
        assert_eq!(info.format, PixelFormat::Gray8);
        assert_eq!(info.color_type, ColorType::L8);
        assert_eq!(info.original_color_type, SourceColorType::L8);
        assert_eq!(
            read("tiff-graya-noalpha.tiff"),
            read("tiff-graya8-gray.tiff")
        );
    }

    /// A compressed file reads to the same picture as an uncompressed one,
    /// which is what says the decompressor ran rather than that the header was
    /// parsed.
    #[test]
    fn every_compression_reads_to_the_same_picture() {
        let plain = read("tiff-none.tiff");
        for name in [
            "tiff-lzw.tiff",
            "tiff-deflate.tiff",
            "tiff-packbits.tiff",
            "tiff-tiled.tiff",
        ] {
            assert_eq!(read(name), plain, "{name}");
        }
    }

    /// The planar file reads to the same picture as the interleaved one. This is
    /// the assertion that fails when the planes are not reordered: the samples
    /// are all there, so only the *order* distinguishes the two, and a picture
    /// of the right size with the wrong colours passes every other check here.
    #[test]
    fn a_planar_file_is_reordered_into_a_frame() {
        assert_eq!(
            read("tiff-planar.tiff"),
            read("tiff-rgb8.tiff"),
            "the planar and interleaved spellings of one picture are one picture"
        );
    }

    /// The planar page is handed over in the layout the decoder produced rather
    /// than copied into one buffer a channel, which is the whole point of the
    /// stride a decode carries.
    ///
    /// This asserts the shape as well as the picture: the copy is not wrong, it is
    /// a whole picture of allocation and traffic spent on the same picture, so a
    /// decode that quietly went back to splitting passes
    /// [`a_planar_file_is_reordered_into_a_frame`] and fails here.
    #[test]
    fn a_planar_page_keeps_the_decoder_buffer_and_its_strides() {
        let info = image_info_at(&fixture("tiff-planar.tiff"), true, None)
            .unwrap_or_else(|error| panic!("tiff-planar.tiff: {error}"))
            .unwrap_or_else(|| panic!("tiff-planar.tiff is taken over"));
        let decoded = decode(&info, Demand::ALL).expect("the page is decoded");
        let Pixels::Strided {
            alpha,
            planes,
            buffer,
            row_stride,
            plane_stride,
        } = decoded.pixels
        else {
            panic!("a separate-planar page keeps the decoder's buffer");
        };
        assert_eq!(planes, 3, "one plane per channel, in one buffer");
        assert!(!alpha, "a three channel page has no alpha plane of its own");
        assert_eq!(
            buffer.len(),
            plane_stride * planes,
            "the buffer is exactly its planes and nothing else"
        );
        assert_eq!(
            row_stride,
            usize::try_from(decoded.width).expect("width"),
            "a row of the buffer is one row of the picture"
        );
        assert_eq!(
            plane_stride,
            row_stride * usize::try_from(decoded.height).expect("height"),
            "a plane of the buffer is one plane of the picture"
        );
    }

    /// The planes a strided page holds are the interleaved page's own samples,
    /// which is what the write out of one buffer has to reproduce. This reads the
    /// buffer by stride rather than by copy, so a wrong plane stride or a wrong
    /// row stride changes the picture here rather than only in the frame.
    #[test]
    fn the_strides_of_a_planar_page_address_its_own_picture() {
        let (_, from_planar) = planes("tiff-planar.tiff");
        let mut rejoined = Vec::with_capacity(from_planar[0].len() * 3);
        for sample in 0..from_planar[0].len() {
            for channel in from_planar.iter().take(3) {
                rejoined.push(channel[sample]);
            }
        }
        assert_eq!(
            rejoined,
            read("tiff-rgb8.tiff"),
            "the three planes, read by stride, are the interleaved picture"
        );
    }

    /// The separated inks become the colour the file states, by the arithmetic
    /// the reader this tree replaced used, which is `f32` and truncates.
    ///
    /// The inks are the ones `tests/make-tiff-cmyk-fixtures.py` writes, and the
    /// expected bytes are that arithmetic worked out by hand. One pixel is worth
    /// reading twice: its `k` is 128 and every other ink is zero, so the colour
    /// is `255 * (1 - 128 / 255)`, which is exactly 127, and in `f32` the factor
    /// lands a hair below it and truncates to 126. An implementation using exact
    /// rational arithmetic would answer 127 there and pass everything else here.
    #[test]
    fn the_separated_inks_become_the_colour_they_state() {
        assert_eq!(
            read("tiff-cmyk8.tiff"),
            [
                255, 255, 255, // no ink at all is paper
                0, 0, 0, // all of it, and black alone, are both black
                0, 0, 0, //
                127, 255, 255, // cyan alone
                126, 126, 126, // black alone, and the truncation above
                119, 179, 209, // four different inks
                0, 255, 255, // cyan and magenta
                206, 198, 189, // and a little of everything
            ]
        );
    }

    /// The same inks at sixteen bits, so the conversion scales with the sample
    /// rather than reusing the byte one.
    #[test]
    fn the_sixteen_bit_inks_scale_with_the_sample() {
        let bytes = read("tiff-cmyk16.tiff");
        let (samples, rest) = bytes.as_chunks::<2>();
        assert!(rest.is_empty(), "a sixteen bit sample is two bytes");
        let words: Vec<u16> = samples
            .iter()
            .map(|word| u16::from_ne_bytes(*word))
            .collect();
        assert_eq!(
            words,
            [
                65535, 65535, 65535, //
                0, 0, 0, //
                0, 0, 0, //
                32639, 65535, 65535, //
                32638, 32638, 32638, // the same truncation, one word up
                30591, 46007, 53715, //
                0, 65535, 65535, //
                53088, 50921, 48754,
            ]
        );
    }

    /// A planar separated file is the same picture as the chunky one. This is
    /// the assertion that fails when four links are not reordered: every sample
    /// is there either way, so only the order tells the two apart, and a picture
    /// of the right size with the wrong colours passes every other check.
    #[test]
    fn a_planar_separated_file_reorders_to_the_same_picture() {
        assert_eq!(read("tiff-cmyk8-planar.tiff"), read("tiff-cmyk8.tiff"));
    }

    /// A fifth sample is alpha rather than a fifth ink: the colour of every
    /// pixel is the four ink file's, so the sample never reached the conversion.
    #[test]
    fn a_fifth_sample_is_alpha_and_not_an_ink() {
        let four = read("tiff-cmyk8.tiff");
        let five = read("tiff-cmyka8.tiff");
        let (rgb, half) = four.as_chunks::<3>();
        let (rgba, quarter) = five.as_chunks::<4>();
        assert!(
            half.is_empty() && quarter.is_empty(),
            "both files hold whole pixels"
        );
        assert_eq!(
            rgb.len(),
            rgba.len(),
            "one channel more, not one pixel more"
        );
        for (pixel, (three, four)) in rgb.iter().zip(rgba).enumerate() {
            assert_eq!(&four[..3], three, "pixel {pixel}");
        }
    }

    /// A buffer that is not whole pixels is refused rather than read past its
    /// end, which is what a header disagreeing with its strips would ask for.
    #[test]
    fn separated_samples_that_are_not_whole_pixels_are_refused() {
        let layout = Layout {
            signed: false,
            channels: 4,
            sample_bytes: 1,
            color_type: ColorType::Rgb8,
            source: SourceColorType::Cmyk8,
            float: false,
            separated: true,
            palette: None,
            narrow: None,
            ycbcr: None,
            cicp: None,
            lab: None,
            bits_per_sample: vec![8; 4],
            wide_bits: None,
            alpha_sample: None,
            associated_alpha: false,
        };
        assert!(inks_to_channels(&[0; 7], &layout).is_err());
        assert!(
            inks_to_channels(&[], &layout).is_ok(),
            "no pixels is not half a pixel"
        );
    }

    /// The reorder is a transpose of the sample grid, checked on a buffer whose
    /// answer can be written out by hand.
    #[test]
    fn the_reorder_is_a_transpose_and_not_a_copy() {
        let layout = Layout {
            signed: false,
            channels: 3,
            sample_bytes: 1,
            color_type: ColorType::Rgb8,
            source: SourceColorType::Rgb8,
            float: false,
            separated: false,
            palette: None,
            narrow: None,
            ycbcr: None,
            cicp: None,
            lab: None,
            bits_per_sample: vec![8; 3],
            wide_bits: None,
            alpha_sample: None,
            associated_alpha: false,
        };
        // Two pixels, three channels, held as three planes of two samples.
        let planes = [10u8, 11, 20, 21, 30, 31];
        let interleaved = interleave(&planes, &layout, 2).expect("a whole picture");
        assert_eq!(interleaved, [10, 20, 30, 11, 21, 31]);
        // A stride that cannot hold a picture is refused rather than read.
        assert!(interleave(&planes, &layout, 1).is_err());
        assert!(interleave(&planes, &layout, 4).is_err());
    }

    /// A palette page is expanded through its colour table, and the four widths a
    /// byte divides into read the same way.
    ///
    /// The indices come from the strips here because the crate refuses this
    /// photometric before it can describe a chunk, so the expansion is this
    /// reader's own: a row of indices is padded to a byte boundary and an index
    /// narrower than a byte is packed into the bits above the one before it. The
    /// expected colours are what libtiff hands Pillow for the same files at the
    /// same positions, which is what says the bit order and the padding are the
    /// ones the format means rather than ones that happen to look plausible.
    #[test]
    fn a_palette_page_is_expanded_through_its_colour_table() {
        // (x, y, r, g, b), for each width, read out of the same file by Pillow.
        for (name, samples) in [
            (
                "tiff-palette-1bit.tiff",
                [(0, 0, 197, 0, 58), (1, 5, 197, 0, 58), (18, 11, 64, 0, 191)],
            ),
            (
                "tiff-palette-2bit.tiff",
                [
                    (0, 0, 197, 0, 58),
                    (1, 5, 197, 0, 58),
                    (18, 11, 128, 0, 128),
                ],
            ),
            (
                "tiff-palette.tiff",
                [
                    (0, 0, 244, 0, 11),
                    (1, 5, 209, 0, 46),
                    (18, 11, 110, 0, 145),
                ],
            ),
            (
                "tiff-palette-8bit.tiff",
                [(0, 0, 255, 0, 0), (1, 5, 197, 0, 58), (18, 11, 128, 0, 128)],
            ),
        ] {
            let info = image_info_at(&fixture(name), true, None)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .unwrap_or_else(|| panic!("{name} is taken over"));
            assert_eq!((info.width, info.height), (37, 23), "{name}");
            assert_eq!(info.color_type, ColorType::Rgb8, "{name}");
            // The label says the indices can be had as they are.
            assert_eq!(info.original_color_type, SourceColorType::Palette, "{name}");
            assert_eq!(info.format, PixelFormat::Rgb8, "{name}");
            // Every one of these is 37 samples wide and 23 rows tall.
            let width = 37usize;
            let buffer = read(name);
            for (x, y, r, g, b) in samples {
                let at = (y * width + x) * 3;
                assert_eq!(&buffer[at..at + 3], [r, g, b], "{name} at ({x}, {y})");
            }
        }
    }

    /// Three bits an index is a legal width even though a byte does not divide
    /// into it; the fixture is hand-written because libtiff will not read it.
    #[test]
    fn a_three_bit_palette_page_is_read() {
        let info = image_info_at(&fixture("tiff-palette-3bit.tiff"), true, None)
            .expect("the fixture is ours")
            .expect("the fixture is taken over");
        assert_eq!((info.width, info.height), (4, 2));
        assert_eq!(
            (info.color_type, info.format),
            (ColorType::Rgb8, PixelFormat::Rgb8)
        );
        assert_eq!(info.original_color_type, SourceColorType::Palette);
        let picture = read("tiff-palette-3bit.tiff");
        assert_eq!(picture.len(), 4 * 2 * 3);
        assert_eq!(&picture[..3], [0, 62, 125]);
    }

    /// A file that is not a tiff is declined rather than refused, and a path with
    /// no file behind it falls back on the extension, which is the hint a format
    /// with a signature can do without.
    #[test]
    fn a_file_that_is_not_a_tiff_is_declined() {
        assert!(!owns(Path::new("a.png")));
        assert!(owns(Path::new("a.tif")));
        assert!(owns(Path::new("a.TIFF")));
        assert!(
            image_info_at(&fixture("cicp-rgb8.png"), true, None)
                .expect("a png is not ours")
                .is_none()
        );
    }

    /// A file that states orientation 6 and carries a profile keeps both.
    ///
    /// Plan 34 records the probe reporting "orientation 1, no ICC" for such a
    /// file: the adapter built its `ImageInfo` with both hardcoded away, so a
    /// picture that should be turned was handed out stored. The directory the
    /// crate reads for the dimensions holds both tags, so neither costs a pass.
    #[test]
    fn the_orientation_and_the_profile_are_read_from_the_directory() {
        let info = image_info_at(&fixture("tiff-orient6-icc.tiff"), true, None)
            .expect("a tiff is ours")
            .expect("the fixture is taken over");
        assert_eq!(info.orientation, Orientation::Rotate90, "orientation 6");
        assert!(info.has_icc_profile, "the file carries a profile");
        let profile = info.icc_profile.expect("the bytes are kept");
        assert_eq!(profile.len(), 588, "the same profile the fixture embeds");
        // The probe reports the size the file stores and the transform carries the
        // turn; the writer is what hands the stored 2x3 out as 3x2.
        assert_eq!((info.width, info.height), (2, 3));
        assert_ne!(
            info.transform,
            Transform::IDENTITY,
            "a quarter turn is applied when rotation is asked for"
        );
    }

    /// A ycbcr page is handed out as its own planes at the sampling it states.
    ///
    /// The three fixtures hold the same luma, stepping by eight across and
    /// thirty-two down, and a flat chroma of 128. A unit read in the wrong order,
    /// a unit row read at the wrong stride or a chroma plane of the wrong size
    /// therefore shows up here as a sample where the file states another one.
    /// libtiff reads the same three to neutral greys at exactly these levels,
    /// which is what says the packing is the format's and not this reader's.
    #[test]
    fn a_ycbcr_page_is_handed_out_at_the_sampling_it_states() {
        for (name, format, size, chroma) in [
            (
                "tiff-ycbcr-444.tiff",
                PixelFormat::Yuv444P8,
                (37, 23),
                (37, 23),
            ),
            (
                "tiff-ycbcr-422.tiff",
                PixelFormat::Yuv422P8,
                (36, 22),
                (18, 22),
            ),
            (
                "tiff-ycbcr-420.tiff",
                PixelFormat::Yuv420P8,
                (36, 22),
                (18, 11),
            ),
        ] {
            let (info, planes) = planes(name);
            assert_eq!(info.format, format, "{name}");
            assert_eq!((info.width, info.height), size, "{name}");
            assert_eq!(planes.len(), 3, "{name} hands out three planes");
            for (plane, samples) in planes.iter().enumerate() {
                if plane == 0 {
                    assert_eq!(
                        samples.len(),
                        size.0 as usize * size.1 as usize,
                        "{name} luma plane"
                    );
                } else {
                    assert_eq!(
                        samples.len(),
                        chroma.0 as usize * chroma.1 as usize,
                        "{name} chroma plane {plane}"
                    );
                    assert!(
                        samples.iter().all(|sample| *sample == 128),
                        "{name} chroma plane {plane} is flat"
                    );
                }
            }
            // The first row of the luma, and the first sample of the second row,
            // which is where a wrong unit order or a wrong stride moves one to.
            assert_eq!(&planes[0][..8], [16, 24, 32, 40, 48, 56, 64, 72], "{name}");
            assert_eq!(planes[0][info.width as usize], 48, "{name}");
        }
    }

    /// The coefficients and the reference levels decide `_Matrix` and `_Range`.
    ///
    /// A page that states neither is bt.601 at full range, which is what the
    /// specification gives it, so an absent tag is a value rather than an
    /// unknown.
    #[test]
    fn a_ycbcr_page_states_its_matrix_and_range() {
        for (name, matrix, full_range) in [
            ("tiff-ycbcr-444.tiff", 5, true),
            ("tiff-ycbcr-stated.tiff", 5, true),
            ("tiff-ycbcr-709.tiff", 1, true),
            ("tiff-ycbcr-limited.tiff", 5, false),
        ] {
            let (info, _) = planes(name);
            let cicp = info
                .cicp
                .unwrap_or_else(|| panic!("{name} states a colour"));
            assert_eq!(cicp.matrix, matrix, "{name}");
            assert_eq!(cicp.full_range, full_range, "{name}");
        }
    }

    /// A page this reader cannot take is refused by the *probe*, so the probe
    /// cannot promise a frame the decode would refuse to produce.
    #[test]
    fn a_ycbcr_page_this_reader_cannot_take_is_refused_at_identify() {
        let error = image_info_at(&fixture("tiff-ycbcr-16bit.tiff"), true, None)
            .expect_err("the page is refused");
        assert!(error.to_string().contains("16"), "{error}");
    }

    /// A page whose coefficients name no matrix VapourSynth can name is converted
    /// to rgb rather than handed out as planes no graph can label.
    ///
    /// The conversion is the coefficients the page states applied to a full range
    /// byte, with each chroma sample widened over the unit it covers. The expected
    /// channels are libtiff's own output for the same file, sample for sample, so
    /// this says the arithmetic is the format's rather than one that merely looks
    /// reasonable.
    #[test]
    fn a_page_whose_coefficients_cannot_be_named_is_converted() {
        let info = image_info_at(&fixture("tiff-ycbcr-rgb.tiff"), true, None)
            .unwrap_or_else(|error| panic!("{error}"))
            .unwrap_or_else(|| panic!("the page is taken over"));
        assert_eq!(info.format, PixelFormat::Rgb8);
        assert_eq!(info.color_type, ColorType::Rgb8);
        // An rgb frame states no matrix of its own, whatever the page said.
        assert!(info.cicp.is_none());
        let buffer = read("tiff-ycbcr-rgb.tiff");
        for (index, colour) in [
            (0, [0, 184, 0]),
            (1, [0, 150, 0]),
            (2, [0, 116, 32]),
            (3, [0, 82, 96]),
        ] {
            let at = index * 3;
            assert_eq!(&buffer[at..at + 3], colour, "pixel {index}");
        }
        // The last pixel of the page, which is where a wrong chroma step or a
        // wrong row stride lands.
        let last = (37 * 23 - 1) * 3;
        assert_eq!(&buffer[last..last + 3], [112, 196, 0], "the last pixel");
    }

    /// A BigTIFF is the same picture as its classic twin. Every offset and
    /// count in its directory is 64 bit, which is the path a classic file never
    /// takes.
    #[test]
    fn a_bigtiff_reads_the_same_picture_as_its_classic_twin() {
        assert_eq!(
            read("tiff-bigtiff.tiff"),
            read("tiff-rgb8.tiff"),
            "the two containers hold one picture"
        );
        let info = image_info_at(&fixture("tiff-bigtiff.tiff"), true, None)
            .expect("a bigtiff is ours")
            .expect("the fixture is taken over");
        assert_eq!((info.width, info.height), (37, 23));
        assert_eq!(info.format, PixelFormat::Rgb8);
    }

    /// A jpeg 2000 strip is a raw codestream, not a JP2 file: `hayro-jpeg2000`
    /// reads both, and the samples come back in the file's own 8 bit layout.
    #[test]
    fn a_jpeg2000_strip_is_decoded() {
        let info = image_info_at(&fixture("tiff-j2k-rgb8.tiff"), true, None)
            .expect("a jpeg 2000 tiff is ours")
            .expect("the fixture is taken over");
        assert_eq!((info.width, info.height), (16, 8));
        assert_eq!(info.format, PixelFormat::Rgb8);
        let picture = read("tiff-j2k-rgb8.tiff");
        assert_eq!(&picture[..3], [0, 0, 0], "the first pixel");
        assert_eq!(&picture[3..6], [16, 0, 8], "the second pixel");
        let last = (16 * 7 + 15) * 3;
        assert_eq!(&picture[last..last + 3], [240, 224, 176], "the last pixel");
    }

    /// The sixteen bit branch: the codestream's components arrive as floats and
    /// are written back at the width the directory states.
    #[test]
    fn a_sixteen_bit_jpeg2000_strip_is_decoded() {
        let info = image_info_at(&fixture("tiff-j2k-gray16.tiff"), true, None)
            .expect("a jpeg 2000 tiff is ours")
            .expect("the fixture is taken over");
        assert_eq!((info.width, info.height), (16, 8));
        assert_eq!(info.format, PixelFormat::Gray16);
        let picture = read("tiff-j2k-gray16.tiff");
        let samples: Vec<u16> = picture
            .as_chunks::<2>()
            .0
            .iter()
            .map(|sample| u16::from_ne_bytes(*sample))
            .collect();
        assert_eq!(&samples[..3], [0, 257, 514]);
        assert_eq!(samples[16], 4112);
        assert_eq!(samples[16 * 8 - 1], 32639);
    }

    #[test]
    fn lerc_integer_samples_stay_signed() {
        let sixteen = lerc_native(
            &lerc_core::PixelData::I16(vec![-1000, 2000]),
            16,
            false,
            true,
            1,
            2,
            2,
        )
        .expect("a signed sixteen bit blob is read");
        assert_eq!(
            sixteen,
            [-1000i16, 2000]
                .into_iter()
                .flat_map(i16::to_ne_bytes)
                .collect::<Vec<_>>()
        );
        let thirty_two = lerc_native(
            &lerc_core::PixelData::I32(vec![-1_000_000_000, 2_000_000_000]),
            32,
            false,
            true,
            1,
            2,
            4,
        )
        .expect("a signed thirty-two bit blob is read");
        assert_eq!(
            thirty_two,
            [-1_000_000_000i32, 2_000_000_000]
                .into_iter()
                .flat_map(i32::to_ne_bytes)
                .collect::<Vec<_>>()
        );
    }

    fn build_tiff_le(entries: &[(u16, u16, u32, &[u8])], payload: &[u8]) -> Vec<u8> {
        let mut sorted: Vec<_> = entries.to_vec();
        sorted.sort_by_key(|&(tag, _, _, _)| tag);
        let ifd_offset = 8u32;
        let ifd_size = 2 + sorted.len() * 12 + 4;
        let mut extra = Vec::new();
        let data_base = ifd_offset as usize + ifd_size;
        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&ifd_offset.to_le_bytes());
        out.extend_from_slice(&(sorted.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in sorted {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            if value.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..value.len()].copy_from_slice(value);
                out.extend_from_slice(&inline);
            } else {
                let off = (data_base + extra.len()) as u32;
                out.extend_from_slice(&off.to_le_bytes());
                extra.extend_from_slice(value);
            }
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&extra);
        // Align payload offsets passed in by caller using a fixed helper below.
        let _ = payload;
        out
    }

    fn decode_bytes_tiff(bytes: Vec<u8>) -> (ImageInfo, DecodedImage) {
        let arc: Arc<[u8]> = Arc::from(bytes);
        let info = crate::decoder::probe_source(Source::from_bytes(arc), false, false)
            .expect("tiff probes");
        let decoded = crate::decoder::decode(&info, Demand::ALL).expect("tiff decodes");
        (info, decoded)
    }

    #[test]
    fn wide_12bit_gray_round_trips_through_raster() {
        // Two pixels packed MSB-first into 3 bytes: 0x123 (291), 0xFED (4077).
        let strip = [0x12u8, 0x3f, 0xed];
        let mut entries: Vec<(u16, u16, u32, [u8; 4])> = vec![
            (IMAGE_WIDTH, 4, 1, 2u32.to_le_bytes()),
            (IMAGE_LENGTH, 4, 1, 1u32.to_le_bytes()),
            (BITS_PER_SAMPLE, 3, 1, [12, 0, 0, 0]),
            (COMPRESSION, 3, 1, [1, 0, 0, 0]),
            (PHOTOMETRIC, 3, 1, [1, 0, 0, 0]),
            (SAMPLES_PER_PIXEL, 3, 1, [1, 0, 0, 0]),
            (ROWS_PER_STRIP, 4, 1, 1u32.to_le_bytes()),
            (STRIP_BYTE_COUNTS, 4, 1, (strip.len() as u32).to_le_bytes()),
        ];
        let offset = (8 + 2 + (entries.len() + 1) * 12 + 4) as u32;
        entries.push((STRIP_OFFSETS, 4, 1, offset.to_le_bytes()));
        let refs: Vec<_> = entries
            .iter()
            .map(|(t, ty, c, v)| (*t, *ty, *c, &v[..]))
            .collect();
        let mut bytes = build_tiff_le(&refs, &[]);
        bytes.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(bytes);
        assert_eq!(info.format, PixelFormat::Gray12);
        let raster =
            gambaran_dasar::raster::Raster::from_decoded(decoded, None, None).expect("raster");
        assert_eq!(raster.bit_depth, 12);
        let vals: Vec<u16> = raster
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        assert_eq!(vals, [0x123, 0xfed]);
    }

    #[test]
    fn rgb565_heterogeneous_bits_scale_to_rgb8() {
        // One pixel: R=31 (5b), G=0 (6b), B=31 (5b) -> 0b11111_000000_11111 = 0xF81F.
        let strip = [0xf8u8, 0x1f];
        let bps: Vec<u8> = [5u16, 6, 5]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let mut tiff = Vec::new();
        let w = 2u32;
        let offset = (8 + 2 + 9 * 12 + 4 + bps.len()) as u32;
        let strip_off = offset.to_le_bytes();
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &1u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 3, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &w.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &3u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &strip_off[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        tiff.extend_from_slice(&build_tiff_le(&entries, &[]));
        tiff.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Interleaved { color_type, buffer } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(color_type, ColorType::Rgb8);
        assert_eq!(buffer, [255, 0, 255]);
    }

    #[test]
    fn rgb_extra_samples_tag_zero_drops_the_fourth_sample() {
        let strip = [10u8, 20, 30, 99, 40, 50, 60, 88];
        let bps: Vec<u8> = [8u16, 8, 8, 8]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let entry_count = 10usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len()) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 4, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &2u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &4u16.to_le_bytes()[..]),
            (EXTRA_SAMPLES, 3, 1, &0u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Interleaved { color_type, buffer } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(color_type, ColorType::Rgb8);
        assert_eq!(buffer, [10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn rgb_extra_samples_tag_zero_drops_the_fourth_sample_planar() {
        let bps: Vec<u8> = [8u16, 8, 8, 8]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let entry_count = 11usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len() + 32) as u32;
        let offsets: Vec<u8> = [0, 2, 4, 6]
            .into_iter()
            .flat_map(|delta| (payload_start + delta).to_le_bytes())
            .collect();
        let counts: Vec<u8> = [2u32; 4].into_iter().flat_map(u32::to_le_bytes).collect();
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 4, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &2u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &4u16.to_le_bytes()[..]),
            (PLANAR_CONFIGURATION, 3, 1, &2u16.to_le_bytes()[..]),
            (EXTRA_SAMPLES, 3, 1, &0u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 4, &offsets[..]),
            (STRIP_BYTE_COUNTS, 4, 4, &counts[..]),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&[10, 40, 20, 50, 30, 60, 99, 88]);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Strided {
            planes,
            buffer,
            plane_stride,
            ..
        } = decoded.pixels
        else {
            panic!("expected strided");
        };
        assert_eq!(planes, 3);
        assert_eq!(plane_stride, 2);
        assert_eq!(buffer, [10, 40, 20, 50, 30, 60]);
    }

    #[test]
    fn float64_and_f24_gray_decode_to_f32() {
        let mut strip = Vec::new();
        strip.extend_from_slice(&0.25f64.to_le_bytes());
        strip.extend_from_slice(&0.75f64.to_le_bytes());
        let offset = (8 + 2 + 9 * 12 + 4) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 1, &64u16.to_le_bytes()[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &1u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &1u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &offset.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
            (SAMPLE_FORMAT, 3, 1, &3u16.to_le_bytes()[..]),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        // Recompute strip offset since we have 10 entries.
        let fixed_off = tiff.len() as u32;
        let off_pos = 8 + 2 + 5 * 12 + 8; // STRIP_OFFSETS (273) sorted index 5
        tiff[off_pos..off_pos + 4].copy_from_slice(&fixed_off.to_le_bytes());
        tiff.extend_from_slice(&strip);
        let (_, decoded) = decode_bytes_tiff(tiff);
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("expected interleaved");
        };
        let vals: Vec<f32> = buffer
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect();
        assert_eq!(vals, [0.25, 0.75]);

        // f24 bit conversion check for 0.0, 1.0, -0.5.
        assert_eq!(f24_to_f32(0), 0.0);
        assert_eq!(f24_to_f32(0x3f_0000), 1.0);
        assert_eq!(f24_to_f32(0xbe_0000), -0.5);
    }

    #[test]
    fn sparse_strip_and_missing_byte_counts_decode() {
        let strip0 = [10u8, 20, 30, 40];
        let strip2 = [50u8, 60, 70, 80];
        let mut tiff = Vec::new();
        let entry_count = 8usize;
        let offsets_pos = 8 + 2 + entry_count * 12 + 4;
        let payload_start = (offsets_pos + 12) as u32;
        let off_bytes: Vec<u8> = [payload_start, 0u32, payload_start + strip0.len() as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        // Deliberately omit STRIP_BYTE_COUNTS to exercise missing-counts inference.
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &4u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &3u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 1, &8u16.to_le_bytes()[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &1u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &1u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 3, &off_bytes[..]),
        ];
        tiff.extend_from_slice(&build_tiff_le(&entries, &[]));
        tiff.extend_from_slice(&strip0);
        tiff.extend_from_slice(&strip2);
        let (_, decoded) = decode_bytes_tiff(tiff);
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(buffer, [10, 20, 30, 40, 0, 0, 0, 0, 50, 60, 70, 80]);
    }

    #[test]
    fn cie_lab_8bit_converts_to_srgb() {
        // White (L=255, a=0, b=0) and Black (L=0, a=0, b=0).
        let strip = [255u8, 0, 0, 0, 0, 0];
        let bps: Vec<u8> = [8u16, 8, 8]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let entry_count = 9usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len()) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 3, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &8u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &3u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(buffer, [255, 255, 255, 0, 0, 0]);
    }

    #[test]
    fn odd_ycbcr_2x2_converts_to_rgb8() {
        // 3x3 image with 2x2 subsampling = 2x2 units of 6 bytes each.
        let mut strip = Vec::new();
        for _ in 0..4 {
            strip.extend_from_slice(&[128, 128, 128, 128, 128, 128]);
        }
        let bps: Vec<u8> = [8u16, 8, 8]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let entry_count = 9usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len()) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &3u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &3u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 3, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &6u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &3u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &3u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(buffer.len(), 3 * 3 * 3);
        assert!(buffer.iter().all(|&v| v == 128));
    }

    #[test]
    fn multithreaded_and_single_threaded_match_exactly() {
        let info = image_info_at(&fixture("tiff-deflate.tiff"), false, None)
            .expect("probes")
            .expect("tiff");
        let one = gambaran_dasar::threads::with(std::num::NonZeroUsize::new(1), || {
            decode(&info, Demand::ALL).expect("1T")
        });
        let four = gambaran_dasar::threads::with(std::num::NonZeroUsize::new(4), || {
            decode(&info, Demand::ALL).expect("4T")
        });
        let (Pixels::Interleaved { buffer: b1, .. }, Pixels::Interleaved { buffer: b4, .. }) =
            (one.pixels, four.pixels)
        else {
            panic!("expected interleaved");
        };
        assert_eq!(b1, b4);
    }

    fn probe_bytes_tiff(bytes: Vec<u8>) -> Result<ImageInfo> {
        let arc: Arc<[u8]> = Arc::from(bytes);
        crate::decoder::probe_source(Source::from_bytes(arc), false, false)
    }

    #[test]
    fn invalid_and_float_predictors_are_refused_at_probe() {
        for pred in [99u16, 3u16] {
            let entry_count = 10usize;
            let payload_start = (8 + 2 + entry_count * 12 + 4) as u32;
            let entries = [
                (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
                (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
                (BITS_PER_SAMPLE, 3, 1, &8u16.to_le_bytes()[..]),
                (COMPRESSION, 3, 1, &8u16.to_le_bytes()[..]),
                (PHOTOMETRIC, 3, 1, &1u16.to_le_bytes()[..]),
                (SAMPLES_PER_PIXEL, 3, 1, &1u16.to_le_bytes()[..]),
                (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
                (PREDICTOR, 3, 1, &pred.to_le_bytes()[..]),
                (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
                (STRIP_BYTE_COUNTS, 4, 1, &2u32.to_le_bytes()[..]),
            ];
            let mut tiff = build_tiff_le(&entries, &[]);
            tiff.extend_from_slice(&[0, 0]);
            assert!(
                probe_bytes_tiff(tiff).is_err(),
                "predictor {pred} on u8 deflate should be refused at probe"
            );
        }
    }

    #[test]
    fn sub_byte_palette_predictor_is_undone() {
        // 4-bit indices: want [1, 3, 2, 0]. Mod-16 diffs: [1, 2, 15, 14] -> [0x12, 0xfe].
        let strip = zune_inflate::DeflateEncoder::new(&[0x12u8, 0xfe]).encode_zlib();
        let mut cmap = vec![0u16; 3 * 16];
        for i in 0..16u16 {
            cmap[i as usize] = i * 4096;
            cmap[16 + i as usize] = (15 - i) * 4096;
            cmap[32 + i as usize] = 0;
        }
        let cmap_bytes: Vec<u8> = cmap.into_iter().flat_map(u16::to_le_bytes).collect();
        let entry_count = 11usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + cmap_bytes.len()) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &4u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 1, &4u16.to_le_bytes()[..]),
            (COMPRESSION, 3, 1, &8u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &3u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &1u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (PREDICTOR, 3, 1, &2u16.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
            (COLOR_MAP, 3, 48, &cmap_bytes[..]),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("expected interleaved");
        };
        let expected: Vec<u8> = [1u8, 3, 2, 0]
            .into_iter()
            .flat_map(|i| [(i * 16), ((15 - i) * 16), 0])
            .collect();
        assert_eq!(buffer, expected);
    }

    #[test]
    fn four_bit_rgb_scales_to_full_byte() {
        // Two 4-bit RGB pixels: (0, 8, 15) and (15, 0, 8) -> 0x08, 0xff, 0x08.
        let strip = [0x08u8, 0xff, 0x08];
        let bps: Vec<u8> = [4u16, 4, 4]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let entry_count = 9usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len()) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 3, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &2u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &3u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(buffer, [0, 136, 255, 255, 0, 136]);
    }

    #[test]
    fn cmyk_extra_sample_zero_drops_to_cmyk() {
        let strip = [0u8, 0, 0, 0, 77];
        let bps: Vec<u8> = [8u16; 5].into_iter().flat_map(u16::to_le_bytes).collect();
        let entry_count = 10usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len()) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &1u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 5, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &5u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &5u16.to_le_bytes()[..]),
            (EXTRA_SAMPLES, 3, 1, &0u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let arc: Arc<[u8]> = Arc::from(tiff);
        let info = crate::decoder::probe_source(Source::from_bytes(arc), false, false)
            .expect("cmyk probes");
        assert_eq!(info.format, PixelFormat::Rgb8);
        let decoded = crate::decoder::decode(
            &info,
            Demand {
                preserve_cmyk: true,
                ..Demand::ALL
            },
        )
        .expect("cmyk decodes");
        let Pixels::Interleaved { color_type, buffer } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(color_type, ColorType::Cmyk8);
        assert_eq!(buffer, [0, 0, 0, 0]);
    }

    #[test]
    fn lab_extra_sample_zero_drops_to_rgb8() {
        let strip = [255u8, 0, 0, 99];
        let bps: Vec<u8> = [8u16; 4].into_iter().flat_map(u16::to_le_bytes).collect();
        let entry_count = 10usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len()) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &1u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 4, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &8u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &4u16.to_le_bytes()[..]),
            (EXTRA_SAMPLES, 3, 1, &0u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (
                STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes()[..],
            ),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&strip);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Interleaved { color_type, buffer } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(color_type, ColorType::Rgb8);
        assert_eq!(buffer, [255, 255, 255]);
    }

    #[test]
    fn rgb_multiple_extra_samples_chunky_and_planar() {
        let bps: Vec<u8> = [8u16; 5].into_iter().flat_map(u16::to_le_bytes).collect();
        // Chunky: [0, 2] keeps RGB + sample 4 as unassociated alpha.
        // [0, 1] keeps RGB + sample 4 as associated alpha (unassociated on decode).
        // [0, 0] drops both extra samples to Rgb8.
        for (extra, expected_color, expected_buf) in [
            (
                [0u16, 2],
                ColorType::Rgba8,
                vec![50u8, 0, 0, 128, 10, 20, 30, 200],
            ),
            (
                [0u16, 1],
                ColorType::Rgba8,
                vec![100u8, 0, 0, 128, 13, 26, 38, 200],
            ),
            ([0u16, 0], ColorType::Rgb8, vec![50u8, 0, 0, 10, 20, 30]),
        ] {
            let strip = [50u8, 0, 0, 99, 128, 10, 20, 30, 88, 200];
            let extra_bytes: Vec<u8> = extra.into_iter().flat_map(u16::to_le_bytes).collect();
            let entry_count = 10usize;
            let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len()) as u32;
            let entries = [
                (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
                (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
                (BITS_PER_SAMPLE, 3, 5, &bps[..]),
                (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
                (PHOTOMETRIC, 3, 1, &2u16.to_le_bytes()[..]),
                (SAMPLES_PER_PIXEL, 3, 1, &5u16.to_le_bytes()[..]),
                (EXTRA_SAMPLES, 3, 2, &extra_bytes[..]),
                (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
                (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
                (
                    STRIP_BYTE_COUNTS,
                    4,
                    1,
                    &(strip.len() as u32).to_le_bytes()[..],
                ),
            ];
            let mut tiff = build_tiff_le(&entries, &[]);
            tiff.extend_from_slice(&strip);
            let (info, decoded) = decode_bytes_tiff(tiff);
            assert_eq!(info.format, PixelFormat::Rgb8, "extra={extra:?}");
            let Pixels::Interleaved { color_type, buffer } = decoded.pixels else {
                panic!("expected interleaved");
            };
            assert_eq!(color_type, expected_color, "extra={extra:?}");
            assert_eq!(buffer, expected_buf, "extra={extra:?}");
        }

        // Planar: [0, 2] skips plane 3 and maps plane 4 to output plane 3.
        let extra_bytes: Vec<u8> = [0u16, 2].into_iter().flat_map(u16::to_le_bytes).collect();
        let entry_count = 11usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len() + 40) as u32;
        let offsets: Vec<u8> = [0u32, 2, 4, 6, 8]
            .into_iter()
            .flat_map(|d| (payload_start + d).to_le_bytes())
            .collect();
        let counts: Vec<u8> = [2u32; 5].into_iter().flat_map(u32::to_le_bytes).collect();
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &2u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 5, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &2u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &5u16.to_le_bytes()[..]),
            (PLANAR_CONFIGURATION, 3, 1, &2u16.to_le_bytes()[..]),
            (EXTRA_SAMPLES, 3, 2, &extra_bytes[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 5, &offsets[..]),
            (STRIP_BYTE_COUNTS, 4, 5, &counts[..]),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&[10, 40, 20, 50, 30, 60, 99, 88, 128, 200]);
        let (info, decoded) = decode_bytes_tiff(tiff);
        assert_eq!(info.format, PixelFormat::Rgb8);
        let Pixels::Interleaved { color_type, buffer } = decoded.pixels else {
            panic!("expected interleaved");
        };
        assert_eq!(color_type, ColorType::Rgba8);
        assert_eq!(buffer, [10, 20, 30, 128, 40, 50, 60, 200]);
    }

    #[test]
    fn unknown_extra_sample_is_refused_at_probe() {
        let bps: Vec<u8> = [8u16; 4].into_iter().flat_map(u16::to_le_bytes).collect();
        let entry_count = 10usize;
        let payload_start = (8 + 2 + entry_count * 12 + 4 + bps.len()) as u32;
        let entries = [
            (IMAGE_WIDTH, 4u16, 1u32, &1u32.to_le_bytes()[..]),
            (IMAGE_LENGTH, 4, 1, &1u32.to_le_bytes()[..]),
            (BITS_PER_SAMPLE, 3, 4, &bps[..]),
            (COMPRESSION, 3, 1, &1u16.to_le_bytes()[..]),
            (PHOTOMETRIC, 3, 1, &2u16.to_le_bytes()[..]),
            (SAMPLES_PER_PIXEL, 3, 1, &4u16.to_le_bytes()[..]),
            (EXTRA_SAMPLES, 3, 1, &3u16.to_le_bytes()[..]),
            (ROWS_PER_STRIP, 4, 1, &1u32.to_le_bytes()[..]),
            (STRIP_OFFSETS, 4, 1, &payload_start.to_le_bytes()[..]),
            (STRIP_BYTE_COUNTS, 4, 1, &4u32.to_le_bytes()[..]),
        ];
        let mut tiff = build_tiff_le(&entries, &[]);
        tiff.extend_from_slice(&[1, 2, 3, 4]);
        assert!(probe_bytes_tiff(tiff).is_err());
    }
}
