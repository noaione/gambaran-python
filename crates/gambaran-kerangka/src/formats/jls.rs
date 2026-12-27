//! JPEG-LS stills, decoded through `pure_jpegls`.
//!
//! JPEG-LS is the lossless/near-lossless JPEG standard (ITU-T T.87). Its
//! container is the JPEG marker stream with SOF55 instead of a DCT frame, so
//! this module reads the frame header itself and leaves the entropy decoder to
//! the crate. The crate returns component-planar `u16` samples; a frame wants
//! interleaved samples at the header's precision, which is the whole of the
//! conversion here.

use std::{
    io::{Read, Seek},
    path::Path,
};

use crate::{
    decoder::{DecodeTimings, DecodedImage, ImageInfo, InputReader, Pixels, Source, image_error},
    error::{ImgSeqError, Result},
    formats::identify,
    layout::{ColorType, Orientation, SourceColorType},
    pixel::{PixelFormat, Transform},
};

/// Whether this module reads `path`.
#[must_use]
pub fn owns(path: &Path) -> bool {
    crate::formats::identify::owns(crate::formats::identify::Format::Jls, path)
}

/// The frame facts a JPEG-LS SOF55 states.
struct Header {
    width: u32,
    height: u32,
    bits: u8,
    components: u8,
}

impl Header {
    fn read<R: Read>(reader: &mut R, path: &Path, action: &str) -> Result<Self> {
        let soi = read_u16(reader, path, action)?;
        if soi != 0xffd8 {
            return Err(image_error(action, path, "the file is not a jpeg-ls"));
        }
        loop {
            let marker = next_marker(reader, path, action)?;
            match marker {
                // Standalone markers carry no length.
                0x01 | 0xd0..=0xd7 | 0xd8 => continue,
                0xd9 | 0xda => {
                    return Err(image_error(
                        action,
                        path,
                        "the jpeg-ls has no frame header before the scan",
                    ));
                }
                0xf7 => {
                    let length = read_u16(reader, path, action)?;
                    let precision = read_byte(reader, path, action)?;
                    let height = u32::from(read_u16(reader, path, action)?);
                    let width = u32::from(read_u16(reader, path, action)?);
                    let components = read_byte(reader, path, action)?;
                    if width == 0 || height == 0 || components == 0 {
                        return Err(image_error(action, path, "the jpeg-ls states no pixels"));
                    }
                    let expected = 8u16 + 3 * u16::from(components);
                    if length != expected {
                        return Err(image_error(
                            action,
                            path,
                            "the jpeg-ls frame header has the wrong length",
                        ));
                    }
                    if !(2..=16).contains(&precision) {
                        return Err(image_error(
                            action,
                            path,
                            "the jpeg-ls precision is outside two to sixteen bits",
                        ));
                    }
                    skip(reader, 3 * components as usize, path, action)?;
                    return Ok(Self {
                        width,
                        height,
                        bits: precision,
                        components,
                    });
                }
                _ => {
                    let length = read_u16(reader, path, action)?;
                    if length < 2 {
                        return Err(image_error(action, path, "a jpeg-ls segment is too short"));
                    }
                    skip(reader, usize::from(length - 2), path, action)?;
                }
            }
        }
    }

    fn color_type(&self) -> Result<ColorType> {
        match (self.components, self.bits <= 8) {
            (1, true) => Ok(ColorType::L8),
            (1, false) => Ok(ColorType::L16),
            (3, true) => Ok(ColorType::Rgb8),
            (3, false) => Ok(ColorType::Rgb16),
            _ => Err(ImgSeqError::new(
                "a jpeg-ls frame is not one or three components",
            )),
        }
    }

    fn source_color_type(&self) -> Result<SourceColorType> {
        match (self.components, self.bits <= 8) {
            (1, true) => Ok(SourceColorType::L8),
            (1, false) => Ok(SourceColorType::L16),
            (3, true) => Ok(SourceColorType::Rgb8),
            (3, false) => Ok(SourceColorType::Rgb16),
            _ => Err(ImgSeqError::new(
                "a jpeg-ls frame is not one or three components",
            )),
        }
    }
}

fn read_byte<R: Read>(reader: &mut R, path: &Path, action: &str) -> Result<u8> {
    let mut byte = [0u8; 1];
    reader
        .read_exact(&mut byte)
        .map_err(|error| image_error(action, path, error))?;
    Ok(byte[0])
}

fn read_u16<R: Read>(reader: &mut R, path: &Path, action: &str) -> Result<u16> {
    let mut bytes = [0u8; 2];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| image_error(action, path, error))?;
    Ok(u16::from_be_bytes(bytes))
}

fn next_marker<R: Read>(reader: &mut R, path: &Path, action: &str) -> Result<u8> {
    loop {
        if read_byte(reader, path, action)? == 0xff {
            let marker = read_byte(reader, path, action)?;
            if marker != 0xff {
                return Ok(marker);
            }
        }
    }
}

fn skip<R: Read>(reader: &mut R, mut length: usize, path: &Path, action: &str) -> Result<()> {
    let mut scratch = [0u8; 512];
    while length > 0 {
        let take = length.min(scratch.len());
        reader
            .read_exact(&mut scratch[..take])
            .map_err(|error| image_error(action, path, error))?;
        length -= take;
    }
    Ok(())
}

/// What a JPEG-LS states, when this module reads the file.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file is one of ours and cannot be read.
pub fn image_info(
    source: &Source,
    _apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
    file: &mut InputReader,
) -> Result<Option<ImageInfo>> {
    let label = source.label_path();
    if !identify::route_agrees_source(route, crate::formats::identify::Format::Jls, source) {
        return Ok(None);
    }
    file.rewind()
        .map_err(|error| image_error("identify", label, error))?;
    let header = Header::read(file, label, "identify")?;
    let color_type = header
        .color_type()
        .map_err(|error| image_error("identify", label, format!("{error}")))?;
    let source_color = header
        .source_color_type()
        .map_err(|error| image_error("identify", label, format!("{error}")))?;
    let format = PixelFormat::from_color_type(color_type).ok_or_else(|| {
        ImgSeqError::new(format!(
            "image '{}' is described as a colour type with no frame format",
            label.display()
        ))
    })?;
    Ok(Some(ImageInfo {
        extra: Default::default(),
        route: None,
        subimage: None,
        source: source.clone(),
        width: header.width,
        height: header.height,
        color_type,
        original_color_type: source_color,
        has_icc_profile: false,
        icc_profile: None,
        dpi: None,
        has_exif: false,
        exif: None,
        cicp: None,
        chroma_location: None,
        orientation: Orientation::NoTransforms,
        transform: Transform::IDENTITY,
        format,
    }))
}

/// Decodes a JPEG-LS into interleaved samples at the frame's precision.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file cannot be read or is malformed.
#[inline(never)]
pub fn decode(info: &ImageInfo) -> Result<DecodedImage> {
    let label = info.label_path();
    let data = info.source.read_all()?;
    let decoded =
        jpegls::decode_image(&data).map_err(|error| image_error("decode", label, error))?;
    if (decoded.width, decoded.height) != (info.width, info.height) {
        return Err(image_error(
            "decode",
            label,
            "the jpeg-ls changed after probing",
        ));
    }
    if decoded.components != 1 && decoded.components != 3 {
        return Err(image_error(
            "decode",
            label,
            "a jpeg-ls frame is not one or three components",
        ));
    }
    let color_type = match (decoded.components, decoded.bits_per_sample <= 8) {
        (1, true) => ColorType::L8,
        (1, false) => ColorType::L16,
        (3, true) => ColorType::Rgb8,
        (3, false) => ColorType::Rgb16,
        _ => unreachable!("components checked above"),
    };
    if color_type != info.color_type {
        return Err(image_error(
            "decode",
            label,
            "the jpeg-ls changed after probing",
        ));
    }
    if decoded.bits_per_sample == 0 {
        return Err(image_error(
            "decode",
            label,
            "the jpeg-ls reports zero bits per sample",
        ));
    }
    let pixels = (decoded.width as usize)
        .checked_mul(decoded.height as usize)
        .ok_or_else(|| image_error("decode", label, "the jpeg-ls is too large"))?;
    let needed = pixels
        .checked_mul(decoded.components as usize)
        .ok_or_else(|| image_error("decode", label, "the jpeg-ls is too large"))?;
    if decoded.samples.len() < needed {
        return Err(image_error(
            "decode",
            label,
            "the jpeg-ls decoded fewer samples than it stated",
        ));
    }
    let byte_len = needed
        .checked_mul(if decoded.bits_per_sample <= 8 { 1 } else { 2 })
        .ok_or_else(|| image_error("decode", label, "the jpeg-ls is too large"))?;
    let mut buffer = Vec::with_capacity(byte_len);
    if decoded.bits_per_sample <= 8 {
        let max = (1u16 << decoded.bits_per_sample) - 1;
        for index in 0..pixels {
            for component in 0..decoded.components as usize {
                let value = decoded.samples[component * pixels + index];
                let value = if decoded.bits_per_sample == 8 {
                    value as u8
                } else {
                    ((u32::from(value) * 255 + u32::from(max) / 2) / u32::from(max)) as u8
                };
                buffer.push(value);
            }
        }
    } else {
        for index in 0..pixels {
            for component in 0..decoded.components as usize {
                buffer
                    .extend_from_slice(&decoded.samples[component * pixels + index].to_ne_bytes());
            }
        }
    }
    Ok(DecodedImage {
        width: decoded.width,
        height: decoded.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Interleaved { color_type, buffer },
        timings: DecodeTimings::default(),
        cicp: None,
    })
}
