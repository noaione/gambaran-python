//! Tightly packed decoded planes shared by the AVIF and HEIF paths.

use crate::{
    decoder::{ImageInfo, image_error},
    error::{ImgSeqError, Result},
    pixel::{ColorFamily, PixelFormat},
};

/// The subsampled layout of a coded picture's planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlanarLayout {
    I400,
    I420,
    I422,
    I444,
}

/// Tightly packed planes as they are coded: one for a monochrome picture and
/// three otherwise.
pub(crate) struct Coded {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) layout: PlanarLayout,
    pub(crate) depth: usize,
    pub(crate) planes: Vec<Vec<u8>>,
}

/// Size of plane `index` of a `width` x `height` picture in `layout`.
pub(crate) fn coded_plane(
    layout: PlanarLayout,
    index: usize,
    width: usize,
    height: usize,
) -> (usize, usize) {
    match layout {
        PlanarLayout::I420 if index > 0 => (width.div_ceil(2), height.div_ceil(2)),
        PlanarLayout::I422 if index > 0 => (width.div_ceil(2), height),
        _ => (width, height),
    }
}

impl Coded {
    #[cfg_attr(not(feature = "avif"), allow(dead_code))]
    pub(crate) fn new(
        width: usize,
        height: usize,
        layout: PlanarLayout,
        depth: usize,
    ) -> Result<Self> {
        let count = if layout == PlanarLayout::I400 { 1 } else { 3 };
        let bytes = if depth > 8 { 2 } else { 1 };
        let planes = (0..count)
            .map(|index| {
                let (across, down) = coded_plane(layout, index, width, height);
                let size = across
                    .checked_mul(down)
                    .and_then(|samples| samples.checked_mul(bytes))
                    .ok_or_else(|| ImgSeqError::new("image is too large"))?;
                let mut plane = Vec::new();
                plane
                    .try_reserve_exact(size)
                    .map_err(|_| ImgSeqError::new("image does not fit in memory"))?;
                plane.resize(size, 0);
                Ok(plane)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            width,
            height,
            layout,
            depth,
            planes,
        })
    }
}

/// Lays coded planes out as the planes of the probed format.
pub(crate) fn arrange(coded: Coded, info: &ImageInfo) -> Result<Vec<Vec<u8>>> {
    let mismatch = || {
        ImgSeqError::new(format!(
            "image '{}' is not the {} its container describes (coded as {:?} {} bit)",
            info.label_path().display(),
            info.format.name(),
            coded.layout,
            coded.depth,
        ))
    };
    let family = info.format.color_family();
    let gray = family == ColorFamily::Gray;
    if coded.depth != info.format.bits_per_sample() as usize
        || gray != (coded.layout == PlanarLayout::I400)
        || (family == ColorFamily::Rgb && coded.layout != PlanarLayout::I444)
    {
        return Err(mismatch());
    }
    let mut planes = coded.planes;
    if family == ColorFamily::Rgb {
        // The identity matrix stores green, blue, red.
        planes.rotate_right(1);
    } else if !gray {
        let layout = match info.format.sub_sampling() {
            (1, 1) => PlanarLayout::I420,
            (1, 0) => PlanarLayout::I422,
            _ => PlanarLayout::I444,
        };
        if layout != coded.layout {
            return Err(mismatch());
        }
    }
    Ok(planes)
}

/// The alpha plane of a decoded alpha image.
pub(crate) fn alpha_plane(coded: Coded, info: &ImageInfo) -> Result<Vec<u8>> {
    if coded.layout != PlanarLayout::I400
        || coded.depth != info.format.alpha_format().bits_per_sample() as usize
    {
        return Err(image_error(
            "decode the alpha item of",
            info.label_path(),
            "it is not the depth of the image it belongs to",
        ));
    }
    coded
        .planes
        .into_iter()
        .next()
        .ok_or_else(|| ImgSeqError::new("the alpha picture holds no plane"))
}

/// The yuv format a subsampled layout of `depth` bits is handed out as.
///
/// `None` for a depth with no format of its own.
pub(crate) const fn yuv_format(chroma: u8, depth: u8) -> Option<PixelFormat> {
    match (chroma, depth) {
        (2, 8) => Some(PixelFormat::Yuv420P8),
        (1, 8) => Some(PixelFormat::Yuv422P8),
        (0, 8) => Some(PixelFormat::Yuv444P8),
        (2, 10) => Some(PixelFormat::Yuv420P10),
        (1, 10) => Some(PixelFormat::Yuv422P10),
        (0, 10) => Some(PixelFormat::Yuv444P10),
        (0, 12) => Some(PixelFormat::Yuv444P12),
        (2, 12) => Some(PixelFormat::Yuv420P12),
        (1, 12) => Some(PixelFormat::Yuv422P12),
        _ => None,
    }
}
