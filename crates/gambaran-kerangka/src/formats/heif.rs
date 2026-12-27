//! HEIC (HEVC in HEIF) still images through `hpvcd`.
//!
//! The planes are handed out as coded: YUV for a colour picture whose container
//! states a matrix, R,G,B planes for the identity matrix and one gray plane for
//! monochrome. The container's rotation and mirror are applied by the caller
//! through [`ImageInfo::transform`].
//!
//! A container that states no matrix in `colr` (an iPhone file with only an ICC
//! profile, say) keeps it in the HEVC VUI, which `hpvcd` reports only once it
//! has decoded. Those are converted to R,G,B here so the matrix is not guessed.
//!
//! AV1/AV2 items stored in a HEIC container are handed to the AVIF reader by
//! the decoder; this module reads HEVC items. Depths above 12 bits are not read.
//!
//! `hpvcd` is young, and a panic in it unwinds to the caller.

use std::{sync::Arc, time::Instant};

use hpvcd::{
    ChromaFormat, CleanAperture, DecodedYuv, Decoder, PlaneBuffer, SamplePlane, YuvBuffer,
};

use crate::{
    color::Cicp,
    decoder::{
        DecodeTimings, DecodedImage, Demand, ImageInfo, InputReader, Pixels, Source, image_error,
    },
    error::Result,
    formats::{
        Crop,
        coded::{Coded, PlanarLayout, alpha_plane, arrange, cut},
    },
    layout::{ColorType, Orientation},
    pixel::{PixelFormat, Transform},
};

/// What the container states about the primary image.
///
/// `None` means this module cannot describe the file.
pub fn image_info(
    source: &Source,
    apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
    file: &mut InputReader,
) -> Option<ImageInfo> {
    let meta = crate::formats::isobmff::Meta::read_file(file);
    image_info_meta(source, apply_rotation, route, meta.as_ref())
}

/// [`image_info`] from a container walk the caller already made, when it has one.
pub(crate) fn image_info_meta(
    source: &Source,
    apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
    meta: Option<&crate::formats::isobmff::Meta>,
) -> Option<ImageInfo> {
    if !crate::formats::identify::route_agrees_source(
        route,
        crate::formats::identify::Format::Heif,
        source,
    ) {
        return None;
    }
    let data = source.read_all().ok()?;
    let header = hpvcd::read_heic_info(&data).ok()?;
    let (_, _, width, height) = aperture(
        header.clean_aperture,
        header.coded_width,
        header.coded_height,
    )?;
    if width == 0 || height == 0 {
        return None;
    }
    let depth = header.bit_depth.bits();
    let cicp = header.color.cicp.map(|cicp| Cicp {
        primaries: cicp.primaries as u8,
        transfer: cicp.transfer as u8,
        matrix: cicp.matrix as u8,
        full_range: cicp.full_range,
    });
    let color_type = color_type(header.chroma, depth, header.has_alpha);
    let format = output_format(header.chroma, depth, cicp)?;
    let orientation = meta
        .and_then(crate::formats::isobmff::Meta::orientation)
        .unwrap_or(Orientation::NoTransforms);
    let icc_profile: Option<Arc<[u8]>> = header.color.icc.map(Arc::from);
    Some(ImageInfo {
        extra: gambaran_dasar::decoder::Extra {
            content_peak: header
                .content_light_level
                .map(|light| f32::from(light.max_content_light_level))
                .filter(|&peak| peak > 0.0),
            ..Default::default()
        },
        route: None,
        subimage: None,
        source: source.clone(),
        width,
        height,
        color_type,
        original_color_type: color_type.into(),
        has_icc_profile: icc_profile.is_some(),
        icc_profile,
        dpi: None,
        has_exif: false,
        exif: None,
        cicp,
        chroma_location: None,
        orientation,
        transform: if apply_rotation {
            Transform::from_orientation(orientation)
        } else {
            Transform::IDENTITY
        },
        format,
    })
}

/// The `x, y, width, height` of the picture a clean aperture shows, or the whole
/// coded picture when there is none.
///
/// `None` for an aperture that is not a whole number of samples inside it. The
/// offsets are from the centre of the coded picture to that of the aperture.
fn aperture(clap: Option<CleanAperture>, width: u32, height: u32) -> Option<(u32, u32, u32, u32)> {
    let Some(clap) = clap else {
        return Some((0, 0, width, height));
    };
    let origin = |coded: u32, shown: u32, numerator: i32, denominator: u32| {
        let denominator = i128::from(denominator);
        let divisor = 2 * denominator;
        let twice =
            i128::from(numerator) * 2 + (i128::from(coded) - i128::from(shown)) * denominator;
        if denominator == 0 || twice % divisor != 0 {
            return None;
        }
        let at = u32::try_from(twice / divisor).ok()?;
        (at.checked_add(shown)? <= coded).then_some(at)
    };
    let (shown_width, shown_height) = (clap.width_pixels()?, clap.height_pixels()?);
    Some((
        origin(width, shown_width, clap.horiz_off_n, clap.horiz_off_d)?,
        origin(height, shown_height, clap.vert_off_n, clap.vert_off_d)?,
        shown_width,
        shown_height,
    ))
}

/// The planar layout of a decoded HEVC picture.
pub(crate) const fn planar_layout(chroma: ChromaFormat) -> PlanarLayout {
    match chroma {
        ChromaFormat::Yuv420 => PlanarLayout::I420,
        ChromaFormat::Yuv422 => PlanarLayout::I422,
        ChromaFormat::Yuv444 => PlanarLayout::I444,
        _ => PlanarLayout::I400,
    }
}

fn color_type(chroma: ChromaFormat, depth: u8, alpha: bool) -> ColorType {
    match (chroma.is_monochrome(), depth > 8, alpha) {
        (true, false, false) => ColorType::L8,
        (true, false, true) => ColorType::La8,
        (true, true, false) => ColorType::L16,
        (true, true, true) => ColorType::La16,
        (false, false, false) => ColorType::Rgb8,
        (false, false, true) => ColorType::Rgba8,
        (false, true, false) => ColorType::Rgb16,
        (false, true, true) => ColorType::Rgba16,
    }
}

/// The format the planes are handed out as.
fn output_format(chroma: ChromaFormat, depth: u8, cicp: Option<Cicp>) -> Option<PixelFormat> {
    let plain = || {
        Some(PixelFormat::from_color_type(color_type(chroma, depth, false))?.at_depth(depth.into()))
    };
    // Only a stated identity matrix means the planes are not luma and chroma.
    if chroma.is_monochrome() || cicp.is_some_and(|cicp| cicp.matrix == 0) {
        return plain();
    }
    crate::formats::coded::yuv_format(layout_code(chroma), depth)
}

/// `av1C`'s spelling of a subsampled layout, which [`yuv_format`] takes.
///
/// [`yuv_format`]: crate::formats::coded::yuv_format
const fn layout_code(chroma: ChromaFormat) -> u8 {
    match chroma {
        ChromaFormat::Yuv420 => 2,
        ChromaFormat::Yuv422 => 1,
        _ => 0,
    }
}

/// Decodes one HEIC into the planes of its probed format.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when `hpvcd` cannot decode the file, or when it no
/// longer matches what the probe recorded.
#[inline(never)]
pub fn decode(info: &ImageInfo, demand: Demand) -> Result<DecodedImage> {
    let label = info.label_path();
    let open_started = Instant::now();
    let data = info.source.read_all()?;
    let open = open_started.elapsed();

    let read_started = Instant::now();
    let expects_alpha = crate::pixel::alpha_channel(info.color_type).is_some() && demand.alpha;
    let mut decoder = Decoder::default();
    if let Some(threads) = gambaran_dasar::threads::requested() {
        decoder = decoder.with_threads(threads);
    }
    let picture = decoder
        .with_decode_alpha(expects_alpha)
        .with_decode_gain_map(false)
        .decode_yuv(&data)
        .map_err(|error| image_error("decode", label, error))?;
    // A file with no `colr` matrix states it only in the stream.
    let cicp = picture.color.cicp.map(|cicp| Cicp {
        primaries: cicp.primaries as u8,
        transfer: cicp.transfer as u8,
        matrix: cicp.matrix as u8,
        full_range: cicp.full_range,
    });
    let (planes, alpha) = lay_out(info, picture, expects_alpha)?;

    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Planar { planes, alpha },
        cicp,
        timings: DecodeTimings {
            open,
            read: read_started.elapsed(),
            ..DecodeTimings::default()
        },
    })
}

type Planes = (Vec<Vec<u8>>, Option<Vec<u8>>);

/// Lays the decoder's planes out as the format names them.
fn lay_out(info: &ImageInfo, picture: DecodedYuv, expects_alpha: bool) -> Result<Planes> {
    let label = info.label_path();
    let (coded_width, coded_height) = (picture.width(), picture.height());
    let bytes = info.format.bytes_per_sample();
    let depth = usize::from(picture.bit_depth.bits());
    let Some((x, y, width, height)) = aperture(
        picture.clean_aperture,
        coded_width as u32,
        coded_height as u32,
    ) else {
        return Err(image_error(
            "decode",
            label,
            "the clean aperture is not a whole number of samples",
        ));
    };
    if (width, height) != (info.width, info.height) || (depth > 8) != (bytes == 2) {
        return Err(image_error(
            "decode",
            label,
            "the picture is not the size or depth the container states",
        ));
    }
    let layout = planar_layout(picture.chroma);
    let planes = match &picture.planes {
        YuvBuffer::U8(p) => [Some(&p.y), p.cb.as_ref(), p.cr.as_ref()]
            .into_iter()
            .flatten()
            .map(tight8)
            .collect::<Vec<_>>(),
        YuvBuffer::U16(p) => [Some(&p.y), p.cb.as_ref(), p.cr.as_ref()]
            .into_iter()
            .flatten()
            .map(tight16)
            .collect(),
    };
    if planes.len() != if layout == PlanarLayout::I400 { 1 } else { 3 } {
        return Err(image_error("decode", label, "a chroma plane is missing"));
    }
    let crop = Crop {
        width,
        height,
        x,
        y,
    };
    let colour = Coded {
        width: coded_width,
        height: coded_height,
        layout,
        depth,
        planes,
    };
    let planes = arrange(cut(colour, crop, label)?, info)?;
    let alpha = match picture.alpha.as_ref().filter(|_| expects_alpha) {
        Some(SamplePlane::U8(plane)) => Some(tight8(plane)),
        Some(SamplePlane::U16(plane)) => Some(tight16(plane)),
        None if expects_alpha => {
            return Err(image_error("decode", label, "the alpha plane is missing"));
        }
        None => None,
    };
    let alpha = match alpha {
        Some(plane) => {
            let alpha = Coded {
                width: coded_width,
                height: coded_height,
                layout: PlanarLayout::I400,
                depth,
                planes: vec![plane],
            };
            Some(alpha_plane(cut(alpha, crop, label)?, info)?)
        }
        None => None,
    };
    Ok((planes, alpha))
}

fn tight8(plane: &PlaneBuffer<u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(plane.width() * plane.height());
    for row in plane.rows() {
        out.extend_from_slice(row);
    }
    out
}

fn tight16(plane: &PlaneBuffer<u16>) -> Vec<u8> {
    let mut out = Vec::with_capacity(plane.width() * plane.height() * 2);
    for row in plane.rows() {
        for &sample in row {
            out.extend_from_slice(&sample.to_ne_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe(name: &str, apply_rotation: bool) -> Option<ImageInfo> {
        let source = Source::from_path(crate::fixture(name));
        let mut reader = source.open_reader().ok()?;
        image_info(&source, apply_rotation, None, &mut reader)
    }

    fn planes_of(name: &str) -> (ImageInfo, Vec<Vec<u8>>, Option<Vec<u8>>) {
        let info = probe(name, true).unwrap_or_else(|| panic!("{name} is described"));
        let decoded = decode(&info, Demand::ALL).unwrap_or_else(|error| panic!("{name}: {error}"));
        let Pixels::Planar { planes, alpha } = decoded.pixels else {
            panic!("{name} is handed out as planes");
        };
        (info, planes, alpha)
    }

    #[test]
    fn a_heif_container_routes_to_this_module() {
        let route = crate::formats::identify::route;
        let heif = Some(crate::formats::identify::Format::Heif);
        for path in ["a.heic", "a.HEIC", "a.heif", "a.hif"] {
            assert_eq!(route(std::path::Path::new(path)), heif, "{path}");
        }
        assert_ne!(route(std::path::Path::new("a.avif")), heif);
    }

    #[test]
    fn a_twelve_bit_colour_heic_is_handed_out_as_its_own_planes() {
        let (info, planes, alpha) = planes_of("heic-yuv420p12.heic");
        assert_eq!((info.width, info.height), (8, 6));
        assert_eq!(info.format, PixelFormat::Yuv420P12);
        assert!(alpha.is_none());
        assert_eq!(
            planes.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![8 * 6 * 2, 4 * 3 * 2, 4 * 3 * 2]
        );
        assert_eq!(&planes[1][..2], 2048u16.to_ne_bytes());
    }

    #[test]
    fn an_odd_sized_picture_with_alpha_stays_as_coded() {
        let (info, planes, alpha) = planes_of("alpha-rgba8.heic");
        assert_eq!((info.width, info.height), (3, 2));
        assert_eq!(info.format, PixelFormat::Yuv420P8);
        assert_eq!(info.color_type, ColorType::Rgba8);
        // 4:2:0 of 3x2 rounds the chroma up; the odd size is the caller's to widen.
        assert_eq!(
            planes.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![6, 2, 2]
        );
        assert_eq!(alpha.map(|alpha| alpha.len()), Some(6));
    }

    #[test]
    fn a_monochrome_heic_is_gray() {
        let (info, planes, alpha) = planes_of("mono-alpha.heic");
        assert_eq!(info.format, PixelFormat::Gray8);
        assert_eq!(info.color_type, ColorType::La8);
        assert_eq!(planes.len(), 1);
        assert!(alpha.is_some());
    }

    #[test]
    fn a_rotated_heic_keeps_the_stored_picture_and_states_the_transform() {
        for (name, code, shown) in [
            (
                "orientation-heic-rot-90.heic",
                Orientation::Rotate90,
                (3, 4),
            ),
            (
                "orientation-heic-rot-180.heic",
                Orientation::Rotate180,
                (4, 3),
            ),
            (
                "orientation-heic-rot-270.heic",
                Orientation::Rotate270,
                (3, 4),
            ),
        ] {
            let info = probe(name, true).expect("a rotated heic");
            assert_eq!(info.orientation, code, "{name}");
            assert_eq!((info.output_width(), info.output_height()), shown, "{name}");
            let stored = probe(name, false).expect("a rotated heic");
            assert_eq!(stored.transform, Transform::IDENTITY, "{name}");
        }
    }

    #[test]
    fn what_hpvcd_cannot_read_is_refused() {
        for name in ["heic-yuv420p16.heic", "mono-alpha.png"] {
            let refused = probe(name, true).is_none_or(|info| decode(&info, Demand::ALL).is_err());
            assert!(refused, "{name}");
        }
    }
}
