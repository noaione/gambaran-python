//! One decoded picture as an upright, interleaved gray or RGB buffer.
//!
//! Decoders hand pictures out in whichever layout their format holds. This is
//! the one place that turns any of them into what an ordinary image consumer
//! wants: YUV and CMYK become RGB, palettes are expanded, alpha is the last
//! channel and the file's orientation is applied.

use crate::{
    color::Cicp,
    convert::yuv_to_rgb,
    decoder::{DecodedImage, Pixels, PlaneRows, RowSink},
    error::{ImgSeqError, Result},
    layout::ColorType,
    pixel::{
        ColorFamily, PixelFormat, PlaneSource, SampleType, Transform, alpha_channel, write_alpha,
        write_decoded_planes, write_planar,
    },
};

/// An interleaved picture.
///
/// Samples are bytes at 8 bits, native endian words from 9 to 16 bits with the
/// value in the low bits, and native endian `f32` when `float` is set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Raster {
    pub width: u32,
    pub height: u32,
    /// 1 gray, 2 gray and alpha, 3 RGB, 4 RGBA.
    pub channels: usize,
    pub bit_depth: u8,
    pub float: bool,
    pub data: Vec<u8>,
}

fn rows(plane: &mut [u8], row_bytes: usize) -> PlaneRows<'_> {
    PlaneRows {
        bytes: plane,
        stride: row_bytes,
        row_bytes,
    }
}

fn buffer(size: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .map_err(|_| ImgSeqError::new("image does not fit in memory"))?;
    out.resize(size, 0);
    Ok(out)
}

type Planes = (Vec<Vec<u8>>, Option<Vec<u8>>);

impl Raster {
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when a streaming decode fails, or the pixels do
    /// not match the format and size the picture states.
    pub fn from_decoded(decoded: DecodedImage, cicp: Option<Cicp>) -> Result<Self> {
        let DecodedImage {
            width,
            height,
            format,
            transform,
            pixels,
            ..
        } = decoded;
        let bytes = format.bytes_per_sample();
        let packed = match &pixels {
            // Already what is wanted: no plane round trip.
            Pixels::Interleaved { color_type, .. }
                if !color_type.is_cmyk()
                    && color_type.bytes_per_sample() == bytes
                    && format.bits_per_sample() as usize == bytes * 8
                    && color_type.channels()
                        == format.plane_count()
                            + usize::from(alpha_channel(*color_type).is_some()) =>
            {
                Some(color_type.channels())
            }
            _ => None,
        };
        let (channels, data) = match (packed, pixels) {
            (Some(channels), Pixels::Interleaved { buffer, .. }) => (channels, buffer.to_vec()),
            (_, pixels) => interleave(pixels, format, width, height, cicp)?,
        };
        if data.len() != width as usize * height as usize * channels * bytes {
            return Err(ImgSeqError::new("the decoded picture has the wrong size"));
        }
        let raster = Self {
            width,
            height,
            channels,
            bit_depth: format.bits_per_sample() as u8,
            float: format.sample_type() == SampleType::Float,
            data,
        };
        raster.transformed(transform)
    }

    fn transformed(self, transform: Transform) -> Result<Self> {
        if transform == Transform::IDENTITY {
            return Ok(self);
        }
        let pixel = self.data.len() / (self.width as usize * self.height as usize).max(1);
        let stored = self.width as usize;
        let (width, height) = transform.output_size(stored, self.height as usize);
        let mut data = buffer(self.data.len())?;
        for (index, target) in data.chunks_exact_mut(pixel).enumerate() {
            let (x, y) = transform.source_of(index % width, index / width, width, height);
            let at = (y * stored + x) * pixel;
            target.copy_from_slice(&self.data[at..at + pixel]);
        }
        Ok(Self {
            width: width as u32,
            height: height as u32,
            data,
            ..self
        })
    }
}

/// Fills one tightly packed plane per colour channel, and one for alpha.
fn planes(pixels: Pixels, format: PixelFormat, width: u32, height: u32) -> Result<Planes> {
    let (w, h) = (width as usize, height as usize);
    let bytes = format.bytes_per_sample();
    let row = |index| format.plane_dimensions(index, w, h).0 * bytes;
    let colour = || {
        (0..format.plane_count())
            .map(|index| buffer(format.plane_bytes(index, w, h)))
            .collect::<Result<Vec<_>>>()
    };
    let identity = Transform::IDENTITY;
    match pixels {
        Pixels::Planar { planes, alpha } => Ok((planes, alpha)),
        Pixels::Strided {
            planes: count,
            alpha,
            buffer: source,
            row_stride,
            plane_stride,
        } => {
            let strided = |planes, first| PlaneSource::Strided {
                buffer: &source,
                planes,
                first,
                row_stride,
                plane_stride,
            };
            let colour_count = count - usize::from(alpha);
            let mut out = colour()?;
            let mut targets: Vec<_> = out
                .iter_mut()
                .enumerate()
                .map(|(index, plane)| rows(plane, row(index)))
                .collect();
            write_decoded_planes(
                &mut targets,
                format,
                width,
                height,
                strided(colour_count, 0),
                identity,
            )?;
            let alpha = if alpha {
                let mut plane = buffer(w * h * bytes)?;
                write_decoded_planes(
                    &mut [rows(&mut plane, w * bytes)],
                    format.alpha_format(),
                    width,
                    height,
                    strided(1, colour_count),
                    identity,
                )?;
                Some(plane)
            } else {
                None
            };
            Ok((out, alpha))
        }
        Pixels::Interleaved {
            color_type,
            buffer: source,
        } => from_interleaved(color_type, &source, format, width, height, colour()?),
        Pixels::Indexed { palette, indices } => {
            let (color_type, source) = palette.expand_interleaved(&indices)?;
            from_interleaved(color_type, &source, format, width, height, colour()?)
        }
        Pixels::Stream(mut stream) => {
            let mut out = colour()?;
            let mut alpha = if stream.has_alpha() {
                Some(buffer(w * h * bytes)?)
            } else {
                None
            };
            stream.fill(RowSink {
                colour: out
                    .iter_mut()
                    .enumerate()
                    .map(|(index, plane)| rows(plane, row(index)))
                    .collect(),
                alpha: alpha.as_mut().map(|plane| vec![rows(plane, w * bytes)]),
            })?;
            Ok((out, alpha))
        }
    }
}

fn from_interleaved(
    color_type: ColorType,
    source: &[u8],
    format: PixelFormat,
    width: u32,
    height: u32,
    mut out: Vec<Vec<u8>>,
) -> Result<Planes> {
    let w = width as usize;
    let bytes = format.bytes_per_sample();
    let mut targets: Vec<_> = out.iter_mut().map(|plane| rows(plane, w * bytes)).collect();
    write_planar(
        &mut targets,
        format,
        color_type,
        width,
        height,
        source,
        Transform::IDENTITY,
    )?;
    // CMYK loses its black channel to RGB but keeps alpha, so ask the type.
    let alpha = if alpha_channel(color_type).is_some() {
        let mut plane = buffer(w * height as usize * bytes)?;
        write_alpha(
            &mut [rows(&mut plane, w * bytes)],
            format.alpha_format(),
            color_type,
            width,
            height,
            source,
            Transform::IDENTITY,
        )?;
        Some(plane)
    } else {
        None
    };
    Ok((out, alpha))
}

/// Turns any pixel layout into interleaved gray or RGB, with alpha last.
fn interleave(
    pixels: Pixels,
    format: PixelFormat,
    width: u32,
    height: u32,
    cicp: Option<Cicp>,
) -> Result<(usize, Vec<u8>)> {
    let (mut colour, alpha) = planes(pixels, format, width, height)?;
    let bytes = format.bytes_per_sample();
    // `colour_step` is how many samples of the first source go to each pixel.
    let mut colour_step = 1;
    if format.color_family() == ColorFamily::Yuv {
        colour = vec![yuv_to_rgb(&colour, format, width, height, cicp)?];
        colour_step = 3;
        if alpha.is_none() {
            return Ok((3, colour.remove(0)));
        }
    }
    let mut sources: Vec<(&[u8], usize)> = colour
        .iter()
        .map(|plane| (plane.as_slice(), colour_step * bytes))
        .collect();
    if let Some(alpha) = &alpha {
        sources.push((alpha, bytes));
    }
    let channels = sources.iter().map(|(_, step)| step / bytes).sum::<usize>();
    let pixels = width as usize * height as usize;
    if sources
        .iter()
        .any(|(plane, step)| plane.len() != pixels * step)
    {
        return Err(ImgSeqError::new("a decoded plane has the wrong size"));
    }
    let mut data = buffer(pixels * channels * bytes)?;
    let mut offset = 0;
    for (plane, step) in sources {
        for (target, source) in data
            .chunks_exact_mut(channels * bytes)
            .zip(plane.chunks_exact(step))
        {
            target[offset..offset + step].copy_from_slice(source);
        }
        offset += step;
    }
    Ok((channels, data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decoder::DecodeTimings, layout::Orientation};

    #[test]
    fn planes_become_upright_interleaved_pixels_with_alpha_last() {
        let decoded = DecodedImage {
            width: 2,
            height: 1,
            format: PixelFormat::Rgb8,
            transform: Transform::from_orientation(Orientation::Rotate90),
            pixels: Pixels::Planar {
                planes: vec![vec![1, 2], vec![3, 4], vec![5, 6]],
                alpha: Some(vec![7, 8]),
            },
            timings: DecodeTimings::default(),
        };
        let raster = Raster::from_decoded(decoded, None).unwrap();
        assert_eq!((raster.width, raster.height, raster.channels), (1, 2, 4));
        assert_eq!(raster.data, [1, 3, 5, 7, 2, 4, 6, 8]);
    }
}
