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
//! Not read: AV1 stored in a HEIC, image sequences, and depths above 12 bits.
//!
//! `hpvcd` is young, and a panic in it unwinds to the caller.

use std::{sync::Arc, time::Instant};

use hpvcd::{
    ChromaFormat, CleanAperture, DecodedYuv, Decoder, PlaneBuffer, SamplePlane, YuvBuffer,
};

use crate::{
    color::{Cicp, UNSPECIFIED},
    convert::{upsample_plane, yuv_to_rgb},
    decoder::{
        DecodeTimings, DecodedImage, Demand, ImageInfo, InputReader, Pixels, Source, image_error,
    },
    error::{ImgSeqError, Result},
    layout::{ColorType, Orientation},
    pixel::{ColorFamily, PixelFormat, Transform},
    planar::packed_to_planar,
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
    let format = output_format(header.chroma, depth, cicp, width, height)?;
    let orientation =
        crate::formats::avif::container_orientation(file).unwrap_or(Orientation::NoTransforms);
    let icc_profile: Option<Arc<[u8]>> = header.color.icc.map(Arc::from);
    Some(ImageInfo {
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
        let denominator = i64::from(denominator);
        let twice = i64::from(numerator) * 2 + (i64::from(coded) - i64::from(shown)) * denominator;
        if denominator == 0 || twice % (2 * denominator) != 0 {
            return None;
        }
        let at = u32::try_from(twice / (2 * denominator)).ok()?;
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

/// Cuts a `width` x `height` window at `x`, `y` out of a tightly packed plane
/// whose rows hold `stride` samples.
fn window(
    plane: &[u8],
    stride: usize,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
    bytes: usize,
) -> Vec<u8> {
    plane
        .chunks_exact(stride * bytes)
        .skip(y)
        .take(height)
        .flat_map(|row| &row[x * bytes..(x + width) * bytes])
        .copied()
        .collect()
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
fn output_format(
    chroma: ChromaFormat,
    depth: u8,
    cicp: Option<Cicp>,
    width: u32,
    height: u32,
) -> Option<PixelFormat> {
    let plain = || {
        Some(PixelFormat::from_color_type(color_type(chroma, depth, false))?.at_depth(depth.into()))
    };
    let matrix = cicp.map_or(UNSPECIFIED, |cicp| cicp.matrix);
    if chroma.is_monochrome() || matrix == 0 || matrix == UNSPECIFIED {
        return plain();
    }
    let yuv = crate::formats::avif::yuv_format(layout_code(chroma), depth)?;
    if yuv.fits(width, height) {
        Some(yuv)
    } else {
        crate::formats::avif::yuv_format(0, depth)
    }
}

/// `av1C`'s spelling of a subsampled layout, which [`yuv_format`] takes.
///
/// [`yuv_format`]: crate::formats::avif::yuv_format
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
    let picture = Decoder::default()
        .with_decode_alpha(expects_alpha)
        .with_decode_gain_map(false)
        .decode_yuv(&data)
        .map_err(|error| image_error("decode", label, error))?;
    let (planes, alpha) = arrange(info, picture, expects_alpha)?;

    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Planar { planes, alpha },
        timings: DecodeTimings {
            open,
            read: read_started.elapsed(),
            ..DecodeTimings::default()
        },
    })
}

type Planes = (Vec<Vec<u8>>, Option<Vec<u8>>);

/// Lays the decoder's planes out as the format names them.
fn arrange(info: &ImageInfo, picture: DecodedYuv, expects_alpha: bool) -> Result<Planes> {
    let label = info.label_path();
    let (width, height) = (info.width as usize, info.height as usize);
    let bytes = info.format.bytes_per_sample();
    let coded = (picture.width(), picture.height());
    let shown = aperture(picture.clean_aperture, coded.0 as u32, coded.1 as u32);
    if !shown.is_some_and(|(_, _, w, h)| (w, h) == (info.width, info.height))
        || (picture.bit_depth.bits() > 8) != (bytes == 2)
    {
        return Err(image_error(
            "decode",
            label,
            "the picture is not the size or depth the container states",
        ));
    }
    let mut planes = match &picture.planes {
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
    let alpha = match picture.alpha.as_ref().filter(|_| expects_alpha) {
        Some(SamplePlane::U8(plane)) => Some(tight8(plane)),
        Some(SamplePlane::U16(plane)) => Some(tight16(plane)),
        None if expects_alpha => {
            return Err(image_error("decode", label, "the alpha plane is missing"));
        }
        None => None,
    };
    let luma = coded.0 * coded.1 * bytes;
    if alpha.as_ref().is_some_and(|alpha| alpha.len() != luma)
        || planes.first().is_none_or(|plane| plane.len() != luma)
    {
        return Err(image_error("decode", label, "a plane has the wrong size"));
    }
    let (x, y) = shown.map_or((0, 0), |(x, y, _, _)| (x as usize, y as usize));
    let alpha = alpha.map(|alpha| window(&alpha, coded.0, (x, y), (width, height), bytes));
    planes[0] = window(&planes[0], coded.0, (x, y), (width, height), bytes);

    if picture.chroma.is_monochrome() {
        planes.truncate(1);
    } else {
        let (across, down) = (picture.chroma.sub_w(), picture.chroma.sub_h());
        let stride = coded.0.div_ceil(across);
        let chroma = stride * coded.1.div_ceil(down) * bytes;
        if planes.len() != 3 || planes[1..].iter().any(|plane| plane.len() != chroma) {
            return Err(image_error("decode", label, "a chroma plane is missing"));
        }
        if !x.is_multiple_of(across) || !y.is_multiple_of(down) {
            return Err(image_error(
                "decode",
                label,
                "the clean aperture starts between two chroma samples",
            ));
        }
        let sub = (width.div_ceil(across), height.div_ceil(down));
        for plane in &mut planes[1..] {
            *plane = window(plane, stride, (x / across, y / down), sub, bytes);
        }
        let family = info.format.color_family();
        if family != ColorFamily::Yuv || info.format.sub_sampling() == (0, 0) {
            for plane in &mut planes[1..] {
                *plane = upsample_plane(plane, sub, (width, height), bytes);
            }
        }
        if family == ColorFamily::Rgb {
            let identity = info.cicp.is_some_and(|cicp| cicp.matrix == 0);
            if identity {
                // The identity matrix stores green, blue, red.
                planes.rotate_right(1);
            } else {
                let vui = picture.color.cicp.map(|cicp| Cicp {
                    primaries: cicp.primaries as u8,
                    transfer: cicp.transfer as u8,
                    matrix: cicp.matrix as u8,
                    full_range: cicp.full_range,
                });
                if vui.is_some_and(|cicp| cicp.matrix == 0) {
                    planes.rotate_right(1);
                } else {
                    planes = to_rgb_planes(info, &planes, vui)?;
                }
            }
        }
    }
    if planes.len() != info.format.plane_count()
        || planes
            .iter()
            .enumerate()
            .any(|(index, plane)| plane.len() != info.format.plane_bytes(index, width, height))
    {
        return Err(image_error(
            "decode",
            label,
            "the planes are not the ones the container describes",
        ));
    }
    Ok((planes, alpha))
}

/// Converts full resolution YUV planes into R, G and B planes.
fn to_rgb_planes(info: &ImageInfo, planes: &[Vec<u8>], cicp: Option<Cicp>) -> Result<Vec<Vec<u8>>> {
    let depth = info.format.bits_per_sample() as u8;
    let full = crate::formats::avif::yuv_format(0, depth)
        .ok_or_else(|| ImgSeqError::new("no 4:4:4 format of this depth"))?;
    let rgb = yuv_to_rgb(planes, full, info.width, info.height, cicp)?;
    let color_type = if depth > 8 {
        ColorType::Rgb16
    } else {
        ColorType::Rgb8
    };
    packed_to_planar(&rgb, color_type, info.width, info.height)
}

fn tight8(plane: &PlaneBuffer<u8>) -> Vec<u8> {
    plane.rows().flatten().copied().collect()
}

fn tight16(plane: &PlaneBuffer<u16>) -> Vec<u8> {
    plane
        .rows()
        .flatten()
        .flat_map(|sample| sample.to_ne_bytes())
        .collect()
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
    fn an_odd_sized_picture_with_alpha_is_upsampled() {
        let (info, planes, alpha) = planes_of("alpha-rgba8.heic");
        assert_eq!((info.width, info.height), (3, 2));
        assert_eq!(info.format, PixelFormat::Yuv444P8);
        assert_eq!(info.color_type, ColorType::Rgba8);
        assert!(planes.iter().all(|plane| plane.len() == 6));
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
        for name in ["heic-av1.heic", "heic-yuv420p16.heic", "mono-alpha.png"] {
            let refused = probe(name, true).is_none_or(|info| decode(&info, Demand::ALL).is_err());
            assert!(refused, "{name}");
        }
    }
}
