//! JPEG XR stills, decoded through `openreadout-jpegxr`.
//!
//! JPEG XR is an HD Photo codestream, either in its `II BC` container or bare
//! (`WMPHOTO`). The crate reports samples as 8/16-bit integers, 16-bit halves or
//! 32-bit floats, always little-endian and interleaved; a frame wants native
//! samples, and this module widens halves to `f32`, byte-swaps on a big-endian
//! host and puts a BGR pixel format back into RGB order.

use std::path::Path;

use openreadout_jpegxr::SampleType;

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
    crate::formats::identify::owns(crate::formats::identify::Format::Jxr, path)
}

/// The frame layout a JPEG XR header states.
fn layout(sample: SampleType, channels: u32) -> Result<(ColorType, SourceColorType)> {
    let pair = match (sample, channels) {
        (SampleType::U8, 1) => (ColorType::L8, SourceColorType::L8),
        (SampleType::U8, 2) => (ColorType::La8, SourceColorType::La8),
        (SampleType::U8, 3) => (ColorType::Rgb8, SourceColorType::Rgb8),
        (SampleType::U8, 4) => (ColorType::Rgba8, SourceColorType::Rgba8),
        (SampleType::U16, 1) => (ColorType::L16, SourceColorType::L16),
        (SampleType::U16, 2) => (ColorType::La16, SourceColorType::La16),
        (SampleType::U16, 3) => (ColorType::Rgb16, SourceColorType::Rgb16),
        (SampleType::U16, 4) => (ColorType::Rgba16, SourceColorType::Rgba16),
        (SampleType::F16 | SampleType::F32, 1) => (ColorType::L32F, SourceColorType::L32F),
        (SampleType::F16 | SampleType::F32, 2) => (ColorType::La32F, SourceColorType::La32F),
        (SampleType::F16 | SampleType::F32, 3) => (ColorType::Rgb32F, SourceColorType::Rgb32F),
        (SampleType::F16 | SampleType::F32, 4) => (ColorType::Rgba32F, SourceColorType::Rgba32F),
        (SampleType::I16, 1) => (ColorType::L16S, SourceColorType::L16S),
        (SampleType::I32, 1) => (ColorType::L32S, SourceColorType::L32S),
        (SampleType::I16 | SampleType::I32, _) => {
            return Err(ImgSeqError::new(
                "a jpeg xr fixed-point image with more than one channel is not one this reader decodes",
            ));
        }
        _ => {
            return Err(ImgSeqError::new(
                "a jpeg xr image has a channel count this reader does not decode",
            ));
        }
    };
    Ok(pair)
}

/// What a JPEG XR states, when this module reads the file.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file is one of ours and cannot be read.
pub fn image_info(
    source: &Source,
    _apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
    _file: &mut InputReader,
) -> Result<Option<ImageInfo>> {
    let label = source.label_path();
    if !identify::route_agrees_source(route, crate::formats::identify::Format::Jxr, source) {
        return Ok(None);
    }
    let data = source.read_all()?;
    let info =
        openreadout_jpegxr::probe(&data).map_err(|error| image_error("identify", label, error))?;
    let (color_type, source_color) = layout(info.sample, info.channels)
        .map_err(|error| image_error("identify", label, error))?;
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
        width: info.width,
        height: info.height,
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

/// Decodes a JPEG XR into native interleaved samples.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file cannot be read or is malformed.
#[inline(never)]
pub fn decode(info: &ImageInfo) -> Result<DecodedImage> {
    let label = info.label_path();
    let data = info.source.read_all()?;
    let header =
        openreadout_jpegxr::probe(&data).map_err(|error| image_error("decode", label, error))?;
    let bytes = header.sample.bytes();
    let expected = (header.width as usize)
        .checked_mul(header.height as usize)
        .and_then(|pixels| pixels.checked_mul(header.channels as usize))
        .and_then(|samples| samples.checked_mul(bytes))
        .ok_or_else(|| ImgSeqError::new("the jpeg xr is larger than this platform can count"))?;
    let limit = expected.saturating_mul(2).max(64 * 1024 * 1024);
    let image = openreadout_jpegxr::decode(&data, limit)
        .map_err(|error| image_error("decode", label, error))?;
    if (image.width, image.height) != (info.width, info.height)
        || image.channels != header.channels
        || image.sample != header.sample
    {
        return Err(image_error(
            "decode",
            label,
            "the jpeg xr changed after probing",
        ));
    }
    if image.data.len() != expected {
        return Err(image_error(
            "decode",
            label,
            "the jpeg xr sample buffer has the wrong length",
        ));
    }
    let channels = image.channels as usize;
    let bgr = image.bgr && channels >= 3;
    let buffer = if cfg!(target_endian = "little") {
        let mut buffer = image.data;
        match image.sample {
            SampleType::U8 => {
                if bgr {
                    for pixel in buffer.chunks_exact_mut(channels) {
                        pixel.swap(0, 2);
                    }
                }
                buffer
            }
            SampleType::U16 => {
                if bgr {
                    swap_wide(&mut buffer, channels, 2);
                }
                buffer
            }
            SampleType::F32 => {
                if bgr {
                    swap_wide(&mut buffer, channels, 4);
                }
                buffer
            }
            SampleType::I16 | SampleType::I32 => {
                if bgr {
                    return Err(image_error(
                        "decode",
                        label,
                        "a jpeg xr fixed-point colour image has no mode",
                    ));
                }
                buffer
            }
            SampleType::F16 => {
                let mut out = Vec::with_capacity(expected);
                for pixel in buffer.as_chunks::<2>().0.chunks_exact(channels) {
                    for &sample in pixel.iter() {
                        let value = half::f16::from_bits(u16::from_le_bytes(sample)).to_f32();
                        out.extend_from_slice(&value.to_ne_bytes());
                    }
                }
                if bgr {
                    swap_wide(&mut out, channels, 4);
                }
                out
            }
            _ => {
                return Err(image_error(
                    "decode",
                    label,
                    "a jpeg xr sample type is not one this reader decodes",
                ));
            }
        }
    } else {
        let mut buffer = Vec::with_capacity(expected);
        match image.sample {
            SampleType::U8 => {
                for pixel in image.data.chunks_exact(channels) {
                    if bgr {
                        buffer.push(pixel[2]);
                        buffer.push(pixel[1]);
                        buffer.push(pixel[0]);
                        buffer.extend_from_slice(&pixel[3..]);
                    } else {
                        buffer.extend_from_slice(pixel);
                    }
                }
            }
            SampleType::U16 => {
                for pixel in image.data.as_chunks::<2>().0.chunks_exact(channels) {
                    for &sample in pixel.iter() {
                        let value = u16::from_le_bytes(sample);
                        buffer.extend_from_slice(&value.to_ne_bytes());
                    }
                }
                if bgr {
                    swap_wide(&mut buffer, channels, 2);
                }
            }
            SampleType::F16 => {
                for pixel in image.data.as_chunks::<2>().0.chunks_exact(channels) {
                    for &sample in pixel.iter() {
                        let value = half::f16::from_bits(u16::from_le_bytes(sample)).to_f32();
                        buffer.extend_from_slice(&value.to_ne_bytes());
                    }
                }
                if bgr {
                    swap_wide(&mut buffer, channels, 4);
                }
            }
            SampleType::F32 => {
                for pixel in image.data.as_chunks::<4>().0.chunks_exact(channels) {
                    for &sample in pixel.iter() {
                        let value = f32::from_bits(u32::from_le_bytes(sample));
                        buffer.extend_from_slice(&value.to_ne_bytes());
                    }
                }
                if bgr {
                    swap_wide(&mut buffer, channels, 4);
                }
            }
            SampleType::I16 => {
                if bgr {
                    return Err(image_error(
                        "decode",
                        label,
                        "a jpeg xr fixed-point colour image has no mode",
                    ));
                }
                for &sample in image.data.as_chunks::<2>().0.iter() {
                    buffer.extend_from_slice(&(i16::from_le_bytes(sample)).to_ne_bytes());
                }
            }
            SampleType::I32 => {
                if bgr {
                    return Err(image_error(
                        "decode",
                        label,
                        "a jpeg xr fixed-point colour image has no mode",
                    ));
                }
                for &sample in image.data.as_chunks::<4>().0.iter() {
                    buffer.extend_from_slice(&(i32::from_le_bytes(sample)).to_ne_bytes());
                }
            }
            _ => {
                return Err(image_error(
                    "decode",
                    label,
                    "a jpeg xr sample type is not one this reader decodes",
                ));
            }
        }
        buffer
    };
    Ok(DecodedImage {
        width: image.width,
        height: image.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Interleaved {
            color_type: info.color_type,
            buffer,
        },
        timings: DecodeTimings::default(),
        cicp: None,
    })
}

/// Swaps the first and third samples of every pixel in a wide buffer.
fn swap_wide(buffer: &mut [u8], channels: usize, width: usize) {
    let stride = channels * width;
    for pixel in buffer.chunks_exact_mut(stride) {
        for byte in 0..width {
            pixel.swap(byte, 2 * width + byte);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_point_gray_keeps_its_width_and_sign() {
        assert_eq!(
            layout(SampleType::I16, 1).expect("one channel").0,
            ColorType::L16S
        );
        assert_eq!(
            layout(SampleType::I32, 1).expect("one channel").0,
            ColorType::L32S
        );
        assert!(layout(SampleType::I16, 3).is_err());
    }
}
