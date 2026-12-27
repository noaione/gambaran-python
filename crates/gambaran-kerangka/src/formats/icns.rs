//! Apple icon images: a directory of PNG or raw ARGB payloads.
//!
//! An ICNS is a header (`icns` and a big-endian length) followed by elements:
//! a four byte type, a big-endian length that includes the eight byte element
//! header, and a payload. This reader takes the largest PNG element it can
//! decode, and the two legacy 32-bit ARGB elements (`ic04` and `ic05`) when a
//! file has no PNG at all. RLE and JPEG 2000 elements are left to the payloads
//! this tree already has decoders for; a file with only those is refused rather
//! than handed out half-decoded.

use std::{
    io::{Read, Seek},
    path::Path,
};

use crate::{
    decoder::{
        DecodeTimings, DecodedImage, Demand, ImageInfo, InputReader, Pixels, Source, image_error,
    },
    error::{ImgSeqError, Result},
    formats::{identify, jp2, png},
    layout::{ColorType, Orientation, SourceColorType},
    pixel::{PixelFormat, Transform},
};

/// The eight bytes that start a PNG.
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// The twelve bytes that start a JPEG 2000 file.
const JP2_SIGNATURE: &[u8; 12] = b"\0\0\0\x0cjP  \r\n\x87\n";

/// The four bytes that start a bare JPEG 2000 codestream.
const J2K_SIGNATURE: &[u8; 4] = b"\xff\x4f\xff\x51";

/// The eight byte container header.
const HEADER: usize = 8;

/// The eight byte element header.
const ELEMENT: usize = 8;

/// Whether this module reads `path`.
#[must_use]
pub fn owns(path: &Path) -> bool {
    crate::formats::identify::owns(crate::formats::identify::Format::Icns, path)
}

/// One element of the directory.
struct Entry<'a> {
    kind: [u8; 4],
    payload: &'a [u8],
}

impl Entry<'_> {
    /// The size this element decodes to, without decoding its pixels.
    fn size(&self) -> Option<(u32, u32)> {
        match &self.kind {
            b"ic04" => Some((16, 16)),
            b"ic05" => Some((32, 32)),
            _ if is_png(self.payload) && self.payload.len() >= 24 => {
                // Read width and height straight from PNG IHDR without copying the payload.
                if &self.payload[12..16] != b"IHDR" {
                    return None;
                }
                let width = u32::from_be_bytes(self.payload[16..20].try_into().ok()?);
                let height = u32::from_be_bytes(self.payload[20..24].try_into().ok()?);
                (width > 0 && height > 0).then_some((width, height))
            }
            _ => payload_info(self.payload, Path::new("icns"))
                .ok()
                .flatten()
                .map(|info| (info.width, info.height)),
        }
    }

    fn decodable(&self) -> bool {
        matches!(&self.kind, b"ic04" | b"ic05") || is_payload(self.payload)
    }
}

fn is_png(payload: &[u8]) -> bool {
    payload.starts_with(PNG_SIGNATURE)
}

fn is_jp2(payload: &[u8]) -> bool {
    payload.starts_with(JP2_SIGNATURE) || payload.starts_with(J2K_SIGNATURE)
}

fn is_payload(payload: &[u8]) -> bool {
    is_png(payload) || is_jp2(payload)
}

/// What a PNG or JPEG 2000 element states, in the mode that element holds.
fn payload_info(payload: &[u8], _path: &Path) -> Result<Option<ImageInfo>> {
    let source = Source::from_bytes(payload.to_vec());
    let mut reader = source.open_reader()?;
    if is_png(payload) {
        png::image_info(
            &source,
            false,
            Some(crate::formats::identify::Format::Png),
            &mut reader,
        )
    } else if is_jp2(payload) {
        Ok(Some(jp2::image_info(&source, false, &mut reader)?))
    } else {
        Ok(None)
    }
}

/// Walks the elements, stopping at the container's stated end.
fn entries(data: &[u8]) -> Result<Vec<Entry<'_>>> {
    if data.len() < HEADER || &data[..4] != b"icns" {
        return Err(ImgSeqError::new("the file is not an icns"));
    }
    let stated = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let end = if stated >= HEADER && stated <= data.len() {
        stated
    } else {
        data.len()
    };
    let mut found = Vec::new();
    let mut at = HEADER;
    while at + ELEMENT <= end {
        let kind = [data[at], data[at + 1], data[at + 2], data[at + 3]];
        let length =
            u32::from_be_bytes([data[at + 4], data[at + 5], data[at + 6], data[at + 7]]) as usize;
        let Some(element_end) = at.checked_add(length) else {
            break;
        };
        if length < ELEMENT || element_end > end {
            break;
        }
        found.push(Entry {
            kind,
            payload: &data[at + ELEMENT..element_end],
        });
        at = element_end;
    }
    Ok(found)
}

/// The largest decodable element, preferring a later one on a tie.
fn best(entries: &[Entry<'_>]) -> Option<(usize, u32, u32)> {
    let mut chosen = None;
    for (index, entry) in entries.iter().enumerate() {
        if !entry.decodable() {
            continue;
        }
        let Some((width, height)) = entry.size() else {
            continue;
        };
        let area = u64::from(width) * u64::from(height);
        if chosen.is_none_or(|(_, _, _, best)| area >= best) {
            chosen = Some((index, width, height, area));
        }
    }
    chosen.map(|(index, width, height, _)| (index, width, height))
}

fn decode_argb(entry: &Entry<'_>, path: &Path) -> Result<Vec<u8>> {
    let (width, height) = match &entry.kind {
        b"ic04" => (16usize, 16usize),
        b"ic05" => (32usize, 32usize),
        _ => {
            return Err(image_error(
                "decode",
                path,
                "the icon's largest element is not one this reader decodes",
            ));
        }
    };
    if entry.payload.len() != width * height * 4 {
        return Err(image_error(
            "decode",
            path,
            "an argb icon has the wrong length",
        ));
    }
    let mut buffer = Vec::with_capacity(entry.payload.len());
    for pixel in entry.payload.as_chunks::<4>().0 {
        // The legacy elements store alpha first; a frame stores it last.
        buffer.extend_from_slice(&[pixel[1], pixel[2], pixel[3], pixel[0]]);
    }
    Ok(buffer)
}

/// What an icns states, when this module reads the file.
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
    if !identify::route_agrees_source(route, crate::formats::identify::Format::Icns, source) {
        return Ok(None);
    }
    file.rewind()
        .map_err(|error| image_error("identify", label, error))?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)
        .map_err(|error| image_error("identify", label, error))?;
    let entries = entries(&data).map_err(|error| image_error("identify", label, error))?;
    let (index, width, height) = best(&entries).ok_or_else(|| {
        image_error(
            "identify",
            label,
            "the icns holds no icon this reader decodes",
        )
    })?;
    let payload = payload_info(entries[index].payload, label)?;
    let (color_type, original_color_type, format, has_icc_profile, icc_profile, cicp) = payload
        .map_or(
            (
                ColorType::Rgba8,
                SourceColorType::Rgba8,
                PixelFormat::Rgb8,
                false,
                None,
                None,
            ),
            |info| {
                (
                    info.color_type,
                    info.original_color_type,
                    info.format,
                    info.has_icc_profile,
                    info.icc_profile,
                    info.cicp,
                )
            },
        );
    Ok(Some(ImageInfo {
        extra: Default::default(),
        route: None,
        subimage: Some(index),
        source: source.clone(),
        width,
        height,
        color_type,
        original_color_type,
        has_icc_profile,
        icc_profile,
        dpi: None,
        has_exif: false,
        exif: None,
        cicp,
        chroma_location: None,
        orientation: Orientation::NoTransforms,
        transform: Transform::IDENTITY,
        format,
    }))
}

/// Decodes the element the probe selected.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file cannot be read or is malformed.
#[inline(never)]
pub fn decode(info: &ImageInfo) -> Result<DecodedImage> {
    let label = info.label_path();
    let open_started = std::time::Instant::now();
    let data = info.source.read_all()?;
    let open = open_started.elapsed();
    let entries = entries(&data)?;
    let (index, width, height) = match info.subimage {
        Some(index) => {
            let (width, height) = entries
                .get(index)
                .and_then(Entry::size)
                .ok_or_else(|| image_error("decode", label, "the selected element is gone"))?;
            (index, width, height)
        }
        None => best(&entries).ok_or_else(|| {
            image_error(
                "decode",
                label,
                "the icns holds no icon this reader decodes",
            )
        })?,
    };
    if (width, height) != (info.width, info.height) {
        return Err(image_error(
            "decode",
            label,
            "the icon changed after probing",
        ));
    }
    let entry = &entries[index];
    if is_payload(entry.payload) {
        let payload = payload_info(entry.payload, label)?
            .ok_or_else(|| image_error("decode", label, "the selected element is not a payload"))?;
        let mut decoded = if is_png(entry.payload) {
            png::decode(
                &payload,
                Demand {
                    packed: true,
                    ..Demand::RAW
                },
            )
            .map_err(|error| image_error("decode", label, error))?
            .ok_or_else(|| image_error("decode", label, "the png payload is not a png"))?
        } else {
            jp2::decode(
                &payload,
                Demand {
                    packed: true,
                    ..Demand::RAW
                },
            )
            .map_err(|error| image_error("decode", label, error))?
        };
        decoded.timings.open = open;
        return Ok(decoded);
    }
    let read_started = std::time::Instant::now();
    let buffer = decode_argb(entry, label)?;
    let read = read_started.elapsed();
    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Interleaved {
            color_type: ColorType::Rgba8,
            buffer,
        },
        timings: DecodeTimings {
            open,
            metadata: std::time::Duration::ZERO,
            buffer: std::time::Duration::ZERO,
            read,
        },
        cicp: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jp2_payload_is_probed() {
        let data = std::fs::read("../../tests/fixtures/alpha-jp2-rgb8.jp2").expect("fixture");
        let info = payload_info(&data, Path::new("icon.icns"))
            .expect("the payload is probed")
            .expect("the payload is a jpeg 2000");
        assert_eq!((info.width, info.height), (3, 2));
    }

    #[test]
    fn legacy_argb_is_reordered_into_rgba() {
        let payload: Vec<u8> = (0..16 * 16 * 4).map(|value| value as u8).collect();
        let entry = Entry {
            kind: *b"ic04",
            payload: &payload,
        };
        let decoded = decode_argb(&entry, Path::new("icon.icns")).expect("the argb decodes");
        assert_eq!(
            &decoded[..4],
            [payload[1], payload[2], payload[3], payload[0]]
        );
    }
}
