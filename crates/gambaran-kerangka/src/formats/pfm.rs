//! Portable float maps: the float sibling of the netpbm family.
//!
//! A pfm is `PF` (three channels) or `Pf` (one), then width, height and a scale
//! in ASCII, one whitespace, and the rasters as `f32`. The sign of the scale is
//! the byte order: negative is little-endian, positive is big-endian. The raster
//! is bottom row first, so this reader reverses the rows while widening each
//! sample to the native `f32` a frame is written from.
//!
//! The scale's magnitude is ignored, as netpbm readers commonly do; its sign is
//! not a scale at all but the endianness flag. Samples are kept as they are,
//! including infinities and NaNs.

use std::{
    io::{Cursor, Read, Seek},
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
    crate::formats::identify::owns(crate::formats::identify::Format::Pfm, path)
}

/// The four tokens a pfm header holds.
struct Header {
    rgb: bool,
    width: u32,
    height: u32,
    little: bool,
}

impl Header {
    fn read<R: Read>(scanner: &mut Scanner<R>, path: &Path, action: &str) -> Result<Self> {
        let magic = scanner
            .token()
            .map_err(|error| image_error(action, path, error))?;
        let rgb = match magic.as_slice() {
            b"PF" => true,
            b"Pf" => false,
            _ => return Err(image_error(action, path, "the file is not a pfm")),
        };
        let width = parse_u32(scanner, path, action, "width")?;
        let height = parse_u32(scanner, path, action, "height")?;
        let scale = parse_f32(scanner, path, action)?;
        if !scale.is_finite() || scale == 0.0 {
            return Err(image_error(action, path, "the pfm scale is not finite"));
        }
        // The raster follows one whitespace. A `\r` may be followed by the `\n`
        // of a CRLF writer, but a `\n` alone is the whole delimiter: a leading
        // 0x0a in the raster is a sample, not more header whitespace.
        let delimiter = scanner
            .next()
            .map_err(|error| image_error(action, path, error))?
            .ok_or_else(|| image_error(action, path, "the pfm header is cut short"))?;
        if !delimiter.is_ascii_whitespace() {
            return Err(image_error(
                action,
                path,
                "the pfm header is not terminated",
            ));
        }
        if delimiter == b'\r'
            && scanner
                .peek()
                .map_err(|error| image_error(action, path, error))?
                == Some(b'\n')
        {
            let _ = scanner.next();
        }
        Ok(Self {
            rgb,
            width,
            height,
            little: scale < 0.0,
        })
    }

    const fn color_type(&self) -> ColorType {
        if self.rgb {
            ColorType::Rgb32F
        } else {
            ColorType::L32F
        }
    }

    const fn source_color_type(&self) -> SourceColorType {
        if self.rgb {
            SourceColorType::Rgb32F
        } else {
            SourceColorType::L32F
        }
    }

    const fn channels(&self) -> usize {
        if self.rgb { 3 } else { 1 }
    }
}

fn parse_u32<R: Read>(
    scanner: &mut Scanner<R>,
    path: &Path,
    action: &str,
    field: &str,
) -> Result<u32> {
    let token = scanner
        .token()
        .map_err(|error| image_error(action, path, error))?;
    std::str::from_utf8(&token)
        .ok()
        .and_then(|text| text.parse().ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| image_error(action, path, format!("the pfm {field} is not a size")))
}

fn parse_f32<R: Read>(scanner: &mut Scanner<R>, path: &Path, action: &str) -> Result<f32> {
    let token = scanner
        .token()
        .map_err(|error| image_error(action, path, error))?;
    std::str::from_utf8(&token)
        .ok()
        .and_then(|text| text.parse().ok())
        .ok_or_else(|| image_error(action, path, "the pfm scale is not a number"))
}

/// What a pfm states, when this module reads the file.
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
    if !identify::route_agrees_source(route, crate::formats::identify::Format::Pfm, source) {
        return Ok(None);
    }
    file.rewind()
        .map_err(|error| image_error("identify", label, error))?;
    let mut scanner = Scanner::new(file);
    let header = Header::read(&mut scanner, label, "identify")?;
    let color_type = header.color_type();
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
        original_color_type: header.source_color_type(),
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

/// Decodes a pfm into native `f32` samples, top row first.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file cannot be read or is malformed.
#[inline(never)]
pub fn decode(info: &ImageInfo) -> Result<DecodedImage> {
    let label = info.label_path();
    let data = info.source.read_all()?;
    let mut cursor = Cursor::new(&data[..]);
    let header = {
        let mut scanner = Scanner::new(&mut cursor);
        Header::read(&mut scanner, label, "decode")?
    };
    if (header.width, header.height) != (info.width, info.height) {
        return Err(ImgSeqError::new(format!(
            "image '{}' changed after probing (was {}x{}, now {}x{})",
            label.display(),
            info.width,
            info.height,
            header.width,
            header.height,
        )));
    }
    if header.color_type() != info.color_type {
        return Err(ImgSeqError::new(format!(
            "image '{}' changed after probing (was {:?}, now {:?})",
            label.display(),
            info.color_type,
            header.color_type(),
        )));
    }
    let channels = header.channels();
    let row_bytes = (header.width as usize)
        .checked_mul(channels)
        .and_then(|samples| samples.checked_mul(4))
        .ok_or_else(|| ImgSeqError::new("the pfm row is larger than this platform can count"))?;
    let total = row_bytes
        .checked_mul(header.height as usize)
        .ok_or_else(|| ImgSeqError::new("the pfm is larger than this platform can hold"))?;
    let offset = cursor.position() as usize;
    let end = offset
        .checked_add(total)
        .ok_or_else(|| ImgSeqError::new("the pfm is larger than this platform can hold"))?;
    let raster = data
        .get(offset..end)
        .ok_or_else(|| image_error("decode", label, "the pfm raster is cut short"))?;

    let mut buffer = Vec::with_capacity(total);
    let native_order = header.little == cfg!(target_endian = "little");
    for row in 0..header.height as usize {
        let source = &raster[(header.height as usize - 1 - row) * row_bytes..][..row_bytes];
        if native_order {
            buffer.extend_from_slice(source);
            continue;
        }
        for sample in source.as_chunks::<4>().0 {
            let bits = if header.little {
                u32::from_le_bytes(*sample)
            } else {
                u32::from_be_bytes(*sample)
            };
            buffer.extend_from_slice(&f32::from_bits(bits).to_ne_bytes());
        }
    }

    Ok(DecodedImage {
        width: header.width,
        height: header.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Interleaved {
            color_type: header.color_type(),
            buffer,
        },
        timings: DecodeTimings::default(),
        cicp: None,
    })
}

/// A byte reader with one byte of pushback and netpbm-style comments.
struct Scanner<R> {
    reader: R,
    peeked: Option<u8>,
}

impl<R: Read> Scanner<R> {
    const fn new(reader: R) -> Self {
        Self {
            reader,
            peeked: None,
        }
    }

    fn next(&mut self) -> std::io::Result<Option<u8>> {
        if let Some(byte) = self.peeked.take() {
            return Ok(Some(byte));
        }
        let mut byte = [0u8; 1];
        match self.reader.read(&mut byte)? {
            0 => Ok(None),
            _ => Ok(Some(byte[0])),
        }
    }

    fn peek(&mut self) -> std::io::Result<Option<u8>> {
        if self.peeked.is_none() {
            self.peeked = self.next()?;
        }
        Ok(self.peeked)
    }

    fn skip_preamble(&mut self) -> std::io::Result<()> {
        loop {
            match self.peek()? {
                Some(byte) if byte.is_ascii_whitespace() => {
                    let _ = self.next();
                }
                Some(b'#') => {
                    while let Some(byte) = self.next()? {
                        if byte == b'\n' {
                            break;
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn token(&mut self) -> std::io::Result<Vec<u8>> {
        self.skip_preamble()?;
        let mut token = Vec::new();
        while let Some(byte) = self.peek()? {
            if byte.is_ascii_whitespace() || byte == b'#' {
                break;
            }
            token.push(byte);
            let _ = self.next();
        }
        Ok(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(rgb: bool, little: bool, rows: &[&[f32]]) -> Vec<u8> {
        let width = rows[0].len() / if rgb { 3 } else { 1 };
        let height = rows.len();
        let mut out = format!(
            "{}\n{width} {height}\n{}\n",
            if rgb { "PF" } else { "Pf" },
            if little { "-1.0" } else { "1.0" }
        )
        .into_bytes();
        for row in rows.iter().rev() {
            for value in row.iter() {
                out.extend_from_slice(&if little {
                    value.to_le_bytes()
                } else {
                    value.to_be_bytes()
                });
            }
        }
        out
    }

    fn read(name: &str, data: Vec<u8>) -> (ImageInfo, DecodedImage) {
        let source = Source::from_bytes_named(name, data);
        let mut file = source.open_reader().expect("a byte source opens");
        let info = image_info(&source, true, None, &mut file)
            .expect("the pfm is described")
            .expect("the pfm is taken over");
        let decoded = decode(&info).expect("the pfm decodes");
        (info, decoded)
    }

    #[test]
    fn a_little_endian_rgb_map_is_reversed_into_rows() {
        let rows: [&[f32]; 2] = [
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        ];
        let (info, decoded) = read("map.pfm", bytes(true, true, &rows));
        assert_eq!((info.width, info.height), (2, 2));
        assert_eq!(info.format, PixelFormat::Rgb32F);
        let Pixels::Interleaved { color_type, buffer } = decoded.pixels else {
            panic!("a pfm is interleaved");
        };
        assert_eq!(color_type, ColorType::Rgb32F);
        let values: Vec<f32> = buffer
            .as_chunks::<4>()
            .0
            .iter()
            .map(|sample| f32::from_ne_bytes(*sample))
            .collect();
        assert_eq!(
            values,
            [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0
            ]
        );
    }

    #[test]
    fn a_big_endian_gray_map_is_read() {
        let rows: [&[f32]; 2] = [&[1.5, -2.0], &[3.25, 4.0]];
        let (info, decoded) = read("map.pfm", bytes(false, false, &rows));
        assert_eq!((info.width, info.height), (2, 2));
        assert_eq!(info.format, PixelFormat::Gray32F);
        let Pixels::Interleaved { color_type, buffer } = decoded.pixels else {
            panic!("a pfm is interleaved");
        };
        assert_eq!(color_type, ColorType::L32F);
        let values: Vec<f32> = buffer
            .as_chunks::<4>()
            .0
            .iter()
            .map(|sample| f32::from_ne_bytes(*sample))
            .collect();
        assert_eq!(values, [1.5, -2.0, 3.25, 4.0]);
    }
}
