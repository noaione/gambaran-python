//! One decoded picture as upright buffers.
//!
//! Decoders hand pictures out in whichever layout their format holds.
//! [`Picture::native`] keeps it: YUV stays planar, CMYK stays CMYK and a palette
//! stays indices. [`Raster::from_decoded`] is the conversion a caller asks for,
//! into interleaved gray or RGB with alpha last. Both apply the orientation.

use crate::{
    color::{ChromaLocation, Cicp},
    convert::yuv_to_rgb,
    decoder::{DecodedImage, Pixels, PlaneRows, RowSink},
    error::{ImgSeqError, Result},
    layout::ColorType,
    pixel::{
        ColorFamily, PixelFormat, PlaneSource, SampleType, Transform, alpha_channel, write_alpha,
        write_decoded_planes, write_planar,
    },
    upsample::upsample_plane,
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

/// A picture in the layout its file holds.
#[derive(Clone, Debug)]
pub struct Picture {
    /// One interleaved raster, or Y, U, V and any alpha as one raster each.
    pub planes: Vec<Raster>,
    /// `height` entries of `width` (3 or 4) channels, when `planes` holds indices.
    pub palette: Option<Raster>,
    /// The colour description of YUV samples.
    pub cicp: Option<Cicp>,
}

impl Picture {
    /// # Errors
    ///
    /// The same as [`Raster::from_decoded`].
    pub fn native(
        decoded: DecodedImage,
        cicp: Option<Cicp>,
        location: Option<ChromaLocation>,
    ) -> Result<Self> {
        let cicp = decoded.cicp.or(cicp);
        let (width, height, format, transform) = (
            decoded.width,
            decoded.height,
            decoded.format,
            decoded.transform,
        );
        let raster = |width: u32, height: u32, channels: usize, depth: u8, data: Vec<u8>| {
            let samples = width as usize * height as usize * channels;
            if data.len() != samples * usize::from(depth).div_ceil(8) {
                return Err(ImgSeqError::new("the decoded picture has the wrong size"));
            }
            Ok(Raster {
                width,
                height,
                channels,
                bit_depth: depth,
                float: false,
                data,
            })
        };
        let mut palette = None;
        let planes = match decoded.pixels {
            Pixels::Indexed {
                palette: table,
                indices,
            } => {
                let color_type = table.format.color_type();
                let channels = color_type.channels();
                let depth = (color_type.bytes_per_sample() * 8) as u8;
                // A malformed file can name an entry its table does not have;
                // pad so that looking an index up is always in range.
                let named = indices.iter().max().map_or(0, |&i| usize::from(i) + 1);
                let entry = table.format.bytes_per_entry();
                let mut table_entries = table.entries;
                table_entries.resize(table_entries.len().max(named * entry), 0);
                let entries = table_entries.len() / entry;
                palette = Some(raster(
                    channels as u32,
                    entries as u32,
                    1,
                    depth,
                    table_entries,
                )?);
                vec![raster(width, height, 1, 8, indices.to_vec())?.transformed(transform)?]
            }
            Pixels::Interleaved { color_type, buffer } if color_type.is_cmyk() => {
                let depth = (color_type.bytes_per_sample() * 8) as u8;
                let channels = color_type.channels();
                vec![
                    raster(width, height, channels, depth, buffer.to_vec())?
                        .transformed(transform)?,
                ]
            }
            pixels if format.color_family() == ColorFamily::Yuv => {
                let (mut colour, alpha) = planes(pixels, format, width, height)?;
                colour.extend(alpha);
                let depth = format.bits_per_sample() as u8;
                let (w, h) = (width as usize, height as usize);
                let upsample = native_subsampling(format, width, height) != format.sub_sampling();
                let siting = location.unwrap_or(ChromaLocation::Left);
                colour
                    .into_iter()
                    .enumerate()
                    .map(|(index, mut data)| {
                        // The fourth plane is alpha, which is full size.
                        let mut size = (w, h);
                        if index == 1 || index == 2 {
                            size = format.plane_dimensions(index, w, h);
                            if upsample {
                                data = upsample_plane(&data, size, (w, h), depth.into(), siting);
                                size = (w, h);
                            }
                        }
                        // shortcut: mirroring moves chroma siting by half a
                        // sample; honour the siting if that ever shows.
                        raster(size.0 as u32, size.1 as u32, 1, depth, data)?.transformed(transform)
                    })
                    .collect::<Result<_>>()?
            }
            pixels => vec![Raster::from_decoded(
                DecodedImage { pixels, ..decoded },
                cicp,
                location,
            )?],
        };
        Ok(Self {
            planes,
            palette,
            cicp,
        })
    }
}

/// The chroma subsampling [`Picture::native`] hands a `width` x `height` picture
/// out with, as log2 steps across and down. A size the subsampling does not
/// divide is upsampled to 4:4:4, which no consumer has to guess the shape of.
#[must_use]
pub fn native_subsampling(format: PixelFormat, width: u32, height: u32) -> (i32, i32) {
    let (across, down) = format.sub_sampling();
    if width.is_multiple_of(1 << across) && height.is_multiple_of(1 << down) {
        (across, down)
    } else {
        (0, 0)
    }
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
    pub fn from_decoded(
        decoded: DecodedImage,
        cicp: Option<Cicp>,
        location: Option<ChromaLocation>,
    ) -> Result<Self> {
        let DecodedImage {
            width,
            height,
            format,
            transform,
            pixels,
            ..
        } = decoded;
        let cicp = decoded.cicp.or(cicp);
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
            (_, pixels) => interleave(pixels, format, width, height, cicp, location)?,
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

    /// The same picture as `f32`, integer white becoming 1.0. A float picture is
    /// returned as it is, values outside 0 to 1 included.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the wider samples do not fit in memory.
    pub fn into_float(self) -> Result<Self> {
        if self.float {
            return Ok(self);
        }
        // shortcut: scales the converted integers, so YUV and CMYK carry that
        // conversion's rounding; convert in float if resizing needs better.
        let white = ((1u32 << self.bit_depth) - 1) as f32;
        let wide = self.bit_depth > 8;
        let samples = self.data.len() / if wide { 2 } else { 1 };
        let mut data = buffer(samples.saturating_mul(4))?;
        for (index, out) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let value = if wide {
                u16::from_ne_bytes([self.data[index * 2], self.data[index * 2 + 1]])
            } else {
                u16::from(self.data[index])
            };
            *out = (f32::from(value) / white).to_ne_bytes();
        }
        Ok(Self {
            bit_depth: 32,
            float: true,
            data,
            ..self
        })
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
    location: Option<ChromaLocation>,
) -> Result<(usize, Vec<u8>)> {
    let (mut colour, alpha) = planes(pixels, format, width, height)?;
    let bytes = format.bytes_per_sample();
    // `colour_step` is how many samples of the first source go to each pixel.
    let mut colour_step = 1;
    if format.color_family() == ColorFamily::Yuv {
        // A file that states no siting is read the way video is.
        let location = location.unwrap_or(ChromaLocation::Left);
        colour = vec![yuv_to_rgb(&colour, format, width, height, cicp, location)?];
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
    fn native_yuv_keeps_even_chroma_upsamples_odd_and_turns_every_plane() {
        let shapes = |width: u32, planes: Vec<Vec<u8>>| {
            let decoded = DecodedImage {
                width,
                height: 2,
                format: PixelFormat::Yuv420P8,
                transform: Transform::from_orientation(Orientation::Rotate90),
                pixels: Pixels::Planar {
                    planes,
                    alpha: None,
                },
                timings: DecodeTimings::default(),
                cicp: None,
            };
            let picture = Picture::native(decoded, None, None).unwrap();
            picture
                .planes
                .iter()
                .map(|p| (p.width, p.height))
                .collect::<Vec<_>>()
        };
        let even = shapes(4, vec![vec![0; 8], vec![0; 2], vec![0; 2]]);
        assert_eq!(even, [(2, 4), (1, 2), (1, 2)]);
        let odd = shapes(3, vec![vec![0; 6], vec![0; 2], vec![0; 2]]);
        assert_eq!(odd, [(2, 3), (2, 3), (2, 3)]);
    }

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
            cicp: None,
        };
        let raster = Raster::from_decoded(decoded, None, None).unwrap();
        assert_eq!((raster.width, raster.height, raster.channels), (1, 2, 4));
        assert_eq!(raster.data, [1, 3, 5, 7, 2, 4, 6, 8]);
    }
}
