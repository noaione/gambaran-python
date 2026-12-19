//! Making images in memory, and cutting, combining and measuring them.
//!
//! Every operation returns a new image. Cropping, turning and measuring keep the
//! layout the pixels are in; the rest work on gray, RGB or inks, so YUV and
//! palettes become RGB first.

use std::{fmt, num::NonZeroUsize, sync::Arc};

use gambaran_dasar::{error::ImgSeqError, layout::Orientation, pixel::SampleType, raster::Raster};
use gambaran_operasi::{
    convert::{self, Layout, Space, Target, raster_of, raster_with},
    filter, icc,
    ops::{self, Extend, opaque},
};

use crate::{Image, family, image::interleaved, profile::Profile};

/// An error from an editing operation.
#[derive(Debug)]
pub enum EditError {
    /// An invalid argument.
    Invalid(String),
    /// A sample type or value that does not fit the operation.
    Type(String),
    /// A missing channel or frame.
    Index(String),
    /// A conversion or processing error.
    Decode(ImgSeqError),
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Type(message) | Self::Index(message) => {
                f.write_str(message)
            }
            Self::Decode(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EditError {}

impl From<ImgSeqError> for EditError {
    fn from(error: ImgSeqError) -> Self {
        Self::Decode(error)
    }
}

/// A result from an editing operation.
pub type EditResult<T> = std::result::Result<T, EditError>;

fn invalid(message: impl Into<String>) -> EditError {
    EditError::Invalid(message.into())
}

fn type_error(message: impl Into<String>) -> EditError {
    EditError::Type(message.into())
}

/// The numbers of a buffer, in C order.
#[derive(Clone, Debug)]
pub enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
}

impl Samples {
    /// Converts every sample to `f32`.
    #[must_use]
    pub fn floats(self) -> Vec<f32> {
        match self {
            Self::U8(v) => v.into_iter().map(f32::from).collect(),
            Self::U16(v) => v.into_iter().map(f32::from).collect(),
            Self::I16(v) => v.into_iter().map(f32::from).collect(),
            Self::U32(v) => v.into_iter().map(|v| v as f32).collect(),
            Self::I32(v) => v.into_iter().map(|v| v as f32).collect(),
            Self::F32(v) => v,
        }
    }
}

/// A colour given as one number or one value per channel.
#[derive(Clone, Debug)]
pub enum Colour {
    One(f32),
    Values(Vec<f32>),
}

/// A lookup table given as a list or an array.
#[derive(Clone, Debug)]
pub enum LutInput {
    List(Vec<f32>),
    Array(Samples, Vec<usize>),
}

/// A channel chosen by name or index.
#[derive(Clone, Debug)]
pub enum ChannelSelector {
    Name(String),
    Index(i64),
}

/// The space, alpha, sample kind and fixed depth a mode name stands for.
///
/// # Errors
///
/// Returns [`EditError::Invalid`] for an unknown mode.
pub fn space_of(mode: &str) -> EditResult<(Space, bool, Option<SampleType>, Option<u8>)> {
    Ok(match mode {
        "L" => (Space::Gray, false, Some(SampleType::Integer), None),
        "F" => (Space::Gray, false, Some(SampleType::Float), Some(32)),
        "I;16" => (Space::Gray, false, Some(SampleType::Integer), Some(16)),
        "I;16S" => (Space::Gray, false, Some(SampleType::Signed), Some(16)),
        "I;32" => (Space::Gray, false, Some(SampleType::Integer), Some(32)),
        "I;32S" | "I" => (Space::Gray, false, Some(SampleType::Signed), Some(32)),
        "LA" => (Space::Gray, true, None, None),
        "RGB" => (Space::Rgb, false, None, None),
        "RGBA" => (Space::Rgb, true, None, None),
        "CMYK" => (Space::Cmyk, false, None, None),
        "CMYKA" => (Space::Cmyk, true, None, None),
        "LAB" => (Space::Lab, false, None, None),
        "LABA" => (Space::Lab, true, None, None),
        "XYZ" => (Space::Xyz, false, None, None),
        "XYZA" => (Space::Xyz, true, None, None),
        "P" => (Space::Palette, false, Some(SampleType::Integer), Some(8)),
        other => return Err(invalid(format!("unknown mode {other:?}"))),
    })
}

/// Colour channels of an interleaved space, without alpha.
fn colours(space: Space) -> usize {
    match space {
        Space::Gray | Space::Palette => 1,
        Space::Cmyk => 4,
        Space::Rgb | Space::Yuv | Space::Lab | Space::Xyz => 3,
    }
}

fn plain(space: Space, alpha: bool, depth: u8, sample: SampleType) -> Layout {
    Layout {
        space,
        alpha,
        depth,
        sample,
        sub: (0, 0),
        cicp: None,
        site: (0.0, 0.5),
    }
}

/// One value per channel from a number or a sequence. A number fills the colour
/// channels, and alpha is opaque unless it is given.
fn pixel_of(value: &Colour, layout: Layout) -> EditResult<Vec<f32>> {
    let colour = colours(layout.space);
    let channels = colour + usize::from(layout.alpha);
    let mut pixel: Vec<f32> = match value {
        Colour::One(one) => vec![*one; colour],
        Colour::Values(values) => values.clone(),
    };
    if pixel.len() == colour && layout.alpha {
        pixel.push(opaque(layout.depth));
    }
    if pixel.len() != channels {
        return Err(invalid(format!(
            "a colour for this image is a number, or {colour} to {channels} of them"
        )));
    }
    Ok(pixel)
}

/// No colour on paper, or full light on a screen, and opaque.
fn white_of(layout: Layout) -> EditResult<Vec<f32>> {
    let full = opaque(layout.depth);
    let mut pixel = match layout.space {
        Space::Cmyk => vec![0.0; 4],
        Space::Gray | Space::Rgb => vec![full; colours(layout.space)],
        _ => return Err(invalid("give a background for this mode")),
    };
    if layout.alpha {
        pixel.push(full);
    }
    Ok(pixel)
}

fn profile_for(profile: Option<&Profile>, space: Space) -> EditResult<Option<Arc<[u8]>>> {
    let Some(profile) = profile else {
        return Ok(None);
    };
    if family(icc::space_of(&profile.inner)?) != family(space) {
        return Err(invalid(
            "the profile is for another kind of pixels than the image holds",
        ));
    }
    Ok(Some(Arc::clone(&profile.bytes)))
}

/// An image's pixels as one interleaved raster.
pub(crate) fn image_raster(image: &Image) -> EditResult<(Layout, Raster)> {
    let (layout, planes, palette) = image.pixels()?;
    let (layout, raster) = interleaved(layout, &planes, palette)?;
    Ok((layout, raster.into_owned()))
}

/// An image's pixels in the space, alpha and depth of `wanted`.
fn image_raster_as(image: &Image, wanted: Layout) -> EditResult<Raster> {
    let (layout, planes, palette) = image.pixels()?;
    if (layout.space, layout.alpha, layout.depth) == (wanted.space, wanted.alpha, wanted.depth) {
        return Ok(image_raster(image)?.1);
    }
    let target = Target {
        space: Some(wanted.space),
        alpha: Some(wanted.alpha),
        depth: Some(wanted.depth),
        ..Target::default()
    };
    let (_, mut made) = convert::convert(layout, &planes, palette, target)?;
    Ok(made.remove(0))
}

/// An image from typed samples.
///
/// # Errors
///
/// Returns an [`EditError`] for invalid arguments or a processing failure.
#[allow(clippy::too_many_arguments)]
pub fn from_samples(
    samples: Samples,
    shape: Vec<usize>,
    mode: Option<&str>,
    bit_depth: Option<u8>,
    palette: Option<(Samples, Vec<usize>)>,
    profile: Option<Profile>,
    threads: NonZeroUsize,
) -> EditResult<Image> {
    let (height, width, channels) = match shape.as_slice() {
        [height, width] => (*height, *width, 1),
        [height, width, channels] => (*height, *width, *channels),
        _ => {
            return Err(invalid(
                "the array is (height, width) or (height, width, channels)",
            ));
        }
    };
    let side = |length: usize| u32::try_from(length).unwrap_or(u32::MAX);
    let (width, height) = (side(width), side(height));
    crate::check_size((width, height)).map_err(|error| invalid(error.to_string()))?;
    let (sample, depth) = match (&samples, bit_depth) {
        (Samples::U8(_), None | Some(8)) => (SampleType::Integer, 8),
        (Samples::U16(_), None) => (SampleType::Integer, 16),
        (Samples::U16(values), Some(depth @ (10 | 12 | 16))) => {
            if values.iter().any(|&v| u32::from(v) >= 1 << depth) {
                return Err(invalid(format!("a sample does not fit in {depth} bits")));
            }
            (SampleType::Integer, depth)
        }
        (Samples::I16(_), None | Some(16)) => (SampleType::Signed, 16),
        (Samples::U32(_), None | Some(32)) => (SampleType::Integer, 32),
        (Samples::I32(_), None | Some(32)) => (SampleType::Signed, 32),
        (Samples::F32(_), None | Some(32)) => (SampleType::Float, 32),
        _ => return Err(invalid("bit_depth does not fit the array's type")),
    };
    let mode = match mode {
        Some(mode) => mode,
        None => match (channels, sample, depth) {
            (1, SampleType::Integer, 8) => "L",
            (1, SampleType::Integer, 32) => "I;32",
            (1, SampleType::Integer, _) => "I;16",
            (1, SampleType::Signed, 16) => "I;16S",
            (1, SampleType::Signed, 32) => "I;32S",
            (1, SampleType::Float, _) => "F",
            (2, SampleType::Signed | SampleType::Integer, 32) | (2, SampleType::Signed, 16) => {
                return Err(invalid("there is no integer gray and alpha mode"));
            }
            (2, _, _) => "LA",
            (3, SampleType::Signed, _) => {
                return Err(invalid("there is no signed rgb mode"));
            }
            (3, _, _) => "RGB",
            (4, SampleType::Signed, _) => {
                return Err(invalid("there is no signed rgba mode"));
            }
            (4, _, _) => "RGBA",
            _ => return Err(invalid("give the mode for this many channels")),
        },
    };
    let (space, mut alpha, mode_sample, fixed) = space_of(mode)?;
    if (space != Space::Gray || alpha)
        && (sample == SampleType::Signed
            || (sample == SampleType::Integer && depth == 32 && space != Space::Rgb))
    {
        return Err(invalid(format!("mode {mode} has no integer sample kind")));
    }
    if let Some(fixed) = fixed {
        let fits = match mode {
            "I;16" => matches!(depth, 10 | 12 | 16),
            _ => depth == fixed,
        };
        if !fits {
            return Err(invalid(format!("mode {mode} is {fixed} bits")));
        }
    }
    if let Some(wanted) = mode_sample
        && wanted != sample
    {
        return Err(invalid(format!(
            "mode {mode} does not fit the array's type"
        )));
    }
    if channels != colours(space) + usize::from(alpha) {
        return Err(invalid(format!(
            "mode {mode} does not have {channels} channels"
        )));
    }
    let table = match (space, palette) {
        (Space::Palette, Some((palette_samples, palette_shape))) => {
            let (Samples::U8(entries), &[count, wide @ (3 | 4)]) =
                (&palette_samples, palette_shape.as_slice())
            else {
                return Err(invalid("a palette is uint8 of shape (entries, 3 or 4)"));
            };
            let Samples::U8(indices) = &samples else {
                return Err(invalid("palette indices are uint8"));
            };
            if !(1..=256).contains(&count)
                || indices.iter().any(|&index| usize::from(index) >= count)
            {
                return Err(invalid(
                    "a palette has 1 to 256 entries, one for every index",
                ));
            }
            alpha = wide == 4;
            Some(raster_of(wide as u32, count as u32, 1, 8, entries.clone()))
        }
        (Space::Palette, None) => return Err(invalid("mode P needs a palette")),
        (_, Some(_)) => return Err(invalid("only mode P takes a palette")),
        (_, None) => None,
    };
    let data = match samples {
        Samples::U8(values) => values,
        Samples::U16(values) => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        Samples::I16(values) => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        Samples::U32(values) => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        Samples::I32(values) => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        Samples::F32(values) => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
    };
    let icc = profile_for(profile.as_ref(), space)?;
    let raster = raster_with(width, height, channels, depth, sample, data);
    Ok(Image::made(
        plain(space, alpha, depth, sample),
        vec![raster],
        table,
        icc,
        threads,
    )?)
}

/// A blank image of `size` filled with `color`.
///
/// # Errors
///
/// Returns an [`EditError`] for invalid arguments or a processing failure.
pub fn new_image(
    mode: &str,
    size: (u32, u32),
    color: Option<Colour>,
    bit_depth: u8,
    profile: Option<Profile>,
    threads: NonZeroUsize,
) -> EditResult<Image> {
    crate::check_size(size).map_err(|error| invalid(error.to_string()))?;
    let (space, alpha, mut sample, mut fixed) = space_of(mode)?;
    if space == Space::Palette {
        return Err(invalid("make a palette image with from_array or quantize"));
    }
    // "L" at 32 bits is the float mode, as it always was.
    if mode == "L" && bit_depth == 32 {
        sample = Some(SampleType::Float);
        fixed = Some(32);
    }
    let depth = fixed.unwrap_or(bit_depth);
    if !matches!(depth, 8 | 10 | 12 | 16 | 32) {
        return Err(invalid("bit_depth is 8, 10, 12, 16 or 32 (float)"));
    }
    let sample = sample.unwrap_or(if depth == 32 {
        SampleType::Float
    } else {
        SampleType::Integer
    });
    if sample == SampleType::Float && depth != 32 {
        return Err(invalid("a float image is 32 bits"));
    }
    if sample != SampleType::Float && depth == 32 && space != Space::Gray {
        return Err(invalid("a 32-bit integer image is gray"));
    }
    let layout = plain(space, alpha, depth, sample);
    let pixel = match &color {
        Some(color) => pixel_of(color, layout)?,
        None => {
            let mut pixel = vec![0.0; colours(space)];
            if alpha {
                pixel.push(opaque(depth));
            }
            pixel
        }
    };
    let icc = profile_for(profile.as_ref(), space)?;
    let raster = ops::filled(size.0, size.1, depth, sample, &pixel)?;
    Ok(Image::made(layout, vec![raster], None, icc, threads)?)
}

/// Single channel images of one size and depth as the channels of one image.
///
/// # Errors
///
/// Returns an [`EditError`] for invalid arguments or a processing failure.
pub fn merge(images: &[&Image], mode: &str) -> EditResult<Image> {
    let (space, alpha, sample, fixed) = space_of(mode)?;
    let channels = colours(space) + usize::from(alpha);
    if space == Space::Palette || images.len() != channels {
        return Err(invalid(format!(
            "mode {mode} is merged from {channels} images"
        )));
    }
    let mut planes = Vec::new();
    for image in images {
        let (layout, raster) = image_raster(image)?;
        if raster.channels != 1 {
            return Err(invalid("every image to merge has one channel"));
        }
        if planes.first().is_some_and(|first: &Raster| {
            (first.width, first.height, first.bit_depth, first.sample())
                != (raster.width, raster.height, layout.depth, layout.sample)
        }) {
            return Err(invalid("images to merge have one size and bit depth"));
        }
        if let Some(wanted) = fixed
            && layout.depth != wanted
        {
            return Err(invalid(format!("mode {mode} is {wanted} bits")));
        }
        if let Some(wanted) = sample
            && layout.sample != wanted
        {
            return Err(invalid(format!("mode {mode} does not fit these images")));
        }
        planes.push(raster);
    }
    let depth = planes.first().map_or(8, |first| first.bit_depth);
    let merged = ops::merge(&planes)?;
    Ok(images[0].derived(
        plain(space, alpha, depth, planes[0].sample()),
        vec![merged],
        None,
    )?)
}

/// Images side by side, or stacked with `direction="vertical"`.
///
/// # Errors
///
/// Returns an [`EditError`] for invalid arguments or a processing failure.
pub fn join(images: &[&Image], direction: &str, background: Option<Colour>) -> EditResult<Image> {
    let across = match direction {
        "horizontal" => true,
        "vertical" => false,
        other => return Err(invalid(format!("unknown direction {other:?}"))),
    };
    let Some(first) = images.first().copied() else {
        return Err(invalid("there is nothing to join"));
    };
    let layouts: Vec<Layout> = images.iter().map(|image| image.layout()).collect();
    let spaces: Vec<Space> = layouts
        .iter()
        .map(|layout| match layout.space {
            Space::Yuv | Space::Palette => Space::Rgb,
            space => space,
        })
        .collect();
    let space = if spaces.iter().all(|&space| space == spaces[0]) {
        spaces[0]
    } else if spaces.iter().all(|s| matches!(s, Space::Gray | Space::Rgb)) {
        Space::Rgb
    } else {
        return Err(invalid("these modes cannot be joined; convert them first"));
    };
    let deepest = layouts.iter().max_by_key(|layout| layout.depth);
    let wanted = plain(
        space,
        layouts.iter().any(|layout| layout.alpha),
        deepest.map_or(8, |layout| layout.depth),
        deepest.map_or(SampleType::Integer, |layout| layout.sample),
    );
    let total: u64 = images
        .iter()
        .map(|image| {
            u64::from(if across {
                image.size().0
            } else {
                image.size().1
            })
        })
        .sum();
    let longest = images
        .iter()
        .map(|image| {
            if across {
                image.size().1
            } else {
                image.size().0
            }
        })
        .max()
        .unwrap_or(1);
    let total = u32::try_from(total).unwrap_or(u32::MAX);
    let size = if across {
        (total, longest)
    } else {
        (longest, total)
    };
    crate::check_size(size).map_err(|error| invalid(error.to_string()))?;
    let pixel = match &background {
        Some(color) => pixel_of(color, wanted)?,
        None => white_of(wanted)?,
    };
    let mut canvas = ops::filled(size.0, size.1, wanted.depth, wanted.sample, &pixel)?;
    let mut at = 0i64;
    for image in images {
        let part = image_raster_as(image, wanted)?;
        let (x, y) = if across { (at, 0) } else { (0, at) };
        ops::paste(&mut canvas, &part, x, y, None);
        at += i64::from(if across { part.width } else { part.height });
    }
    // One profile can only describe pixels that all came from it.
    let shared = images.iter().all(|image| image.icc == first.icc);
    let icc = first
        .icc
        .clone()
        .filter(|_| shared && family(space) == family(first.layout().space));
    Ok(first.derived(wanted, vec![canvas], icc)?)
}

impl Image {
    /// [`Image::min_filter`] and [`Image::max_filter`].
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] when `size` or the filter fails.
    fn extreme(&self, size: usize, which: filter::Extreme) -> EditResult<Self> {
        if size.is_multiple_of(2) || size > filter::MAX_EXTREME {
            return Err(invalid(format!(
                "size is an odd number up to {}",
                filter::MAX_EXTREME
            )));
        }
        let (layout, raster) = image_raster(self)?;
        let threads = self.threads.get();
        let made = filter::extreme(&raster, size, which, threads)?;
        Ok(self.derived(layout, vec![made], self.icc.clone())?)
    }

    /// Turns or mirrors every plane.
    fn oriented(&self, orientation: Orientation) -> EditResult<Self> {
        let transform = gambaran_dasar::pixel::Transform::from_orientation(orientation);
        let (layout, planes, palette) = self.pixels()?;
        let turned = planes
            .iter()
            .map(|&plane| plane.clone().transformed(transform))
            .collect::<Result<Vec<_>, _>>()?;
        let layout = Layout {
            sub: if transform.transposes() {
                (layout.sub.1, layout.sub.0)
            } else {
                layout.sub
            },
            site: transform.site(layout.site),
            ..layout
        };
        let mut made = self.derived_with(layout, turned, palette.cloned(), self.icc.clone())?;
        // A file orientation still stated in the EXIF would be applied twice.
        if let Some(origin) = &mut made.origin {
            origin.upright = true;
        }
        Ok(made)
    }

    /// This image with other samples: one array for each of `planes`.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn with_planes(&self, planes: Vec<(Samples, Vec<usize>)>) -> EditResult<Self> {
        let (layout, old, palette) = self.pixels()?;
        if planes.len() != old.len() {
            return Err(invalid(format!(
                "this image has {} planes, not {}",
                old.len(),
                planes.len()
            )));
        }
        let made = old
            .iter()
            .zip(planes)
            .map(|(old, (samples, shape))| {
                let mut wanted = vec![old.height as usize, old.width as usize];
                if old.channels > 1 {
                    wanted.push(old.channels);
                }
                if shape != wanted {
                    return Err(invalid(format!(
                        "a plane of shape {wanted:?} cannot take one of {shape:?}"
                    )));
                }
                let data = match (samples, layout.sample, layout.depth) {
                    (Samples::U8(values), SampleType::Integer, 8) => {
                        let entries = palette.map_or(256, |table| table.height as usize);
                        if values.iter().any(|&v| usize::from(v) >= entries) {
                            return Err(invalid("an index is past the end of the palette"));
                        }
                        values
                    }
                    (Samples::U16(values), SampleType::Integer, depth @ (10 | 12 | 16)) => {
                        if values.iter().any(|&v| u32::from(v) >= 1 << depth) {
                            return Err(invalid(format!("a sample does not fit in {depth} bits")));
                        }
                        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
                    }
                    (Samples::I16(values), SampleType::Signed, 16) => {
                        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
                    }
                    (Samples::U32(values), SampleType::Integer, 32) => {
                        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
                    }
                    (Samples::I32(values), SampleType::Signed, 32) => {
                        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
                    }
                    (Samples::F32(values), SampleType::Float, 32) => {
                        values.iter().flat_map(|v| v.to_ne_bytes()).collect()
                    }
                    (_, _, depth) => {
                        return Err(type_error(format!(
                            "the type of the array does not fit a bit depth of {depth}"
                        )));
                    }
                };
                Ok(raster_with(
                    old.width,
                    old.height,
                    old.channels,
                    layout.depth,
                    layout.sample,
                    data,
                ))
            })
            .collect::<EditResult<Vec<_>>>()?;
        Ok(self.derived_with(layout, made, palette.cloned(), self.icc.clone())?)
    }

    /// This palette image with other colours.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn with_palette(&self, palette: (Samples, Vec<usize>)) -> EditResult<Self> {
        let (layout, planes, old) = self.pixels()?;
        let Some(old) = old else {
            return Err(invalid("only a palette image has a palette"));
        };
        let (samples, shape) = palette;
        let Samples::U8(entries) = samples else {
            return Err(type_error("a palette is uint8"));
        };
        let wanted = [old.height as usize, old.width as usize];
        if shape != wanted {
            return Err(invalid(format!(
                "a palette of shape {wanted:?} cannot take one of {shape:?}"
            )));
        }
        let table = raster_of(old.width, old.height, old.channels, old.bit_depth, entries);
        let planes = planes.into_iter().cloned().collect();
        Ok(self.derived_with(layout, planes, Some(table), self.icc.clone())?)
    }

    /// The pixels inside `box` `(left, top, right, bottom)`.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn crop(&self, r#box: (i64, i64, i64, i64)) -> EditResult<Self> {
        let (left, top, right, bottom) = r#box;
        let (width, height) = self.size();
        if !(0 <= left && left < right && right <= i64::from(width))
            || !(0 <= top && top < bottom && bottom <= i64::from(height))
        {
            return Err(invalid(format!(
                "the box has to be inside the {width}x{height} image and not empty"
            )));
        }
        let (x, y) = (left as u32, top as u32);
        let (wide, tall) = ((right - left) as u32, (bottom - top) as u32);
        let (mut layout, planes, palette) = self.pixels()?;
        let cropped = if layout.space != Space::Yuv {
            vec![ops::crop(planes[0], x, y, wide, tall)?]
        } else {
            let (across, down) = (1u32 << layout.sub.0, 1u32 << layout.sub.1);
            // A cut between chroma samples cannot stay subsampled.
            let aligned =
                x % across == 0 && wide % across == 0 && y % down == 0 && tall % down == 0;
            let full = (width as usize, height as usize);
            let out = planes
                .iter()
                .enumerate()
                .map(|(index, &plane)| {
                    let chroma = index == 1 || index == 2;
                    if !chroma {
                        ops::crop(plane, x, y, wide, tall)
                    } else if aligned {
                        ops::crop(plane, x / across, y / down, wide / across, tall / down)
                    } else {
                        let data = gambaran_dasar::upsample::upsample_plane(
                            &plane.data,
                            (plane.width as usize, plane.height as usize),
                            full,
                            plane.bit_depth.into(),
                            layout.site,
                        );
                        let grown = raster_of(width, height, 1, plane.bit_depth, data);
                        ops::crop(&grown, x, y, wide, tall)
                    }
                })
                .collect::<Result<Vec<_>, ImgSeqError>>()?;
            if !aligned {
                layout.sub = (0, 0);
            }
            out
        };
        Ok(self.derived_with(layout, cropped, palette.cloned(), self.icc.clone())?)
    }

    /// Turned clockwise by 90, 180 or 270 degrees.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for an invalid angle or a processing failure.
    pub fn rot(&self, angle: i64) -> EditResult<Self> {
        let orientation = match angle.rem_euclid(360) {
            0 => Orientation::NoTransforms,
            90 => Orientation::Rotate90,
            180 => Orientation::Rotate180,
            270 => Orientation::Rotate270,
            _ => return Err(invalid("angle is a multiple of 90")),
        };
        self.oriented(orientation)
    }

    /// Mirrored "horizontal" (left to right) or "vertical" (top to bottom).
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for an invalid direction or a processing failure.
    pub fn flip(&self, direction: &str) -> EditResult<Self> {
        let orientation = match direction {
            "horizontal" => Orientation::FlipHorizontal,
            "vertical" => Orientation::FlipVertical,
            other => return Err(invalid(format!("unknown direction {other:?}"))),
        };
        self.oriented(orientation)
    }

    /// Every sample looked up in `table`.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn lut(&self, table: LutInput) -> EditResult<Self> {
        let (layout, raster) = image_raster(self)?;
        if layout.sample == SampleType::Float {
            return Err(invalid("float samples cannot index a table"));
        }
        if layout.sample == SampleType::Signed {
            return Err(invalid("signed samples cannot index a table"));
        }
        if layout.depth == 32 {
            return Err(invalid("32-bit integer samples cannot index a table"));
        }
        let entries = 1usize << layout.depth;
        let colour = colours(layout.space);
        let (values, count, depth) = match table {
            LutInput::List(values) => {
                let count = values.len() / entries;
                // Channel after channel in a list; entry after entry in an array.
                let woven = (0..entries)
                    .flat_map(|entry| (0..count).map(move |channel| channel * entries + entry))
                    .filter_map(|at| values.get(at).copied())
                    .collect();
                if values.len() != entries * count {
                    return Err(invalid(format!("a table has {entries} entries")));
                }
                (woven, count, layout.depth)
            }
            LutInput::Array(samples, shape) => {
                let count = match shape.as_slice() {
                    [n] if *n == entries => 1,
                    [n, count] if *n == entries => *count,
                    _ => return Err(invalid(format!("a table has {entries} entries"))),
                };
                let depth = match &samples {
                    Samples::U8(_) => 8,
                    // 10 and 12-bit images stay so when the table fits them.
                    Samples::U16(v)
                        if layout.depth > 8
                            && v.iter().all(|&v| u32::from(v) >> layout.depth == 0) =>
                    {
                        layout.depth
                    }
                    Samples::U16(_) => 16,
                    Samples::F32(_) => 32,
                    Samples::I16(_) | Samples::U32(_) | Samples::I32(_) => {
                        return Err(invalid("a table is uint8, uint16 or float32"));
                    }
                };
                (samples.floats(), count, depth)
            }
        };
        let channels = raster.channels;
        if !(count == 1 || count == colour || count == channels) {
            return Err(invalid(format!(
                "give one table, or {colour} to {channels} of them"
            )));
        }
        let tables: Vec<Option<Vec<f32>>> = (0..channels)
            .map(|channel| {
                if count == channels || channel < colour {
                    let of = if count == 1 { 0 } else { channel };
                    Some((0..entries).map(|e| values[e * count + of]).collect())
                } else if depth == layout.depth {
                    None
                } else {
                    // Alpha means the same at the new depth.
                    let scale = opaque(depth) / opaque(layout.depth);
                    Some((0..entries).map(|e| e as f32 * scale).collect())
                }
            })
            .collect();
        let sample = if depth == 32 {
            SampleType::Float
        } else {
            SampleType::Integer
        };
        let made = ops::lut(&raster, &tables, depth, sample)?;
        Ok(self.derived(
            Layout {
                depth,
                sample,
                ..layout
            },
            vec![made],
            self.icc.clone(),
        )?)
    }

    /// How often each value occurs, channel after channel.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] when the histogram fails.
    pub fn histogram(&self) -> EditResult<Vec<u64>> {
        let (_, planes, _) = self.pixels()?;
        let mut out = Vec::new();
        for plane in planes {
            out.extend(ops::histogram(plane)?);
        }
        Ok(out)
    }

    /// `(lowest, highest)` for each channel, with the sample kind.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] when decoding or measuring fails.
    pub fn extrema(&self) -> EditResult<(SampleType, Vec<(f32, f32)>)> {
        let (_, planes, _) = self.pixels()?;
        let sample = planes
            .first()
            .map_or(SampleType::Integer, |plane| plane.sample());
        let found = planes
            .iter()
            .flat_map(|&plane| ops::extrema(plane))
            .collect();
        Ok((sample, found))
    }

    /// The median of every `size` x `size` neighbourhood.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for an invalid size or a processing failure.
    pub fn median(&self, size: usize) -> EditResult<Self> {
        if size.is_multiple_of(2) || size > filter::MAX_MEDIAN {
            return Err(invalid(format!(
                "size is an odd number up to {}",
                filter::MAX_MEDIAN
            )));
        }
        let (layout, raster) = image_raster(self)?;
        let threads = self.threads.get();
        let made = filter::median(&raster, size, threads)?;
        Ok(self.derived(layout, vec![made], self.icc.clone())?)
    }

    /// Every channel convolved with `kernel`.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn filter(
        &self,
        kernel: Vec<Vec<f32>>,
        scale: Option<f32>,
        offset: f32,
        edge: &str,
    ) -> EditResult<Self> {
        let height = kernel.len();
        let width = kernel.first().map_or(0, Vec::len);
        if width.is_multiple_of(2)
            || height.is_multiple_of(2)
            || kernel.iter().any(|row| row.len() != width)
        {
            return Err(invalid(
                "kernel is a list of rows, an odd number of them, each of the same odd length",
            ));
        }
        let weights: Vec<f32> = kernel.into_iter().flatten().collect();
        if !weights
            .iter()
            .chain(&scale)
            .chain([&offset])
            .all(|v| v.is_finite())
        {
            return Err(invalid("kernel, scale and offset are finite numbers"));
        }
        let sum: f32 = weights.iter().sum();
        let scale = scale.unwrap_or(if sum == 0.0 { 1.0 } else { sum });
        if scale == 0.0 {
            return Err(invalid("scale is not zero"));
        }
        let weights: Vec<f32> = weights.into_iter().map(|w| w / scale).collect();
        let edge = filter::edge_mode(edge).ok_or_else(|| {
            invalid("edge is one of clamp, wrap, reflect, reflect101 and constant")
        })?;
        let (layout, raster) = image_raster(self)?;
        let threads = self.threads.get();
        let made = filter::convolve(&raster, &weights, (width, height), offset, edge, threads)?;
        Ok(self.derived(layout, vec![made], self.icc.clone())?)
    }

    /// The image blurred.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn blur(&self, radius: f32, method: &str) -> EditResult<Self> {
        if !(0.0..=filter::MAX_BLUR).contains(&radius) {
            return Err(invalid(format!(
                "radius is a number from 0 to {}",
                filter::MAX_BLUR
            )));
        }
        let method = filter::blur_method(method)
            .ok_or_else(|| invalid("method is one of gaussian, box and stack"))?;
        let (layout, raster) = image_raster(self)?;
        let threads = self.threads.get();
        let made = filter::blur(&raster, radius, method, threads)?;
        Ok(self.derived(layout, vec![made], self.icc.clone())?)
    }

    /// The smallest value of every `size` x `size` neighbourhood.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for an invalid size or a processing failure.
    pub fn min_filter(&self, size: usize) -> EditResult<Self> {
        self.extreme(size, filter::Extreme::Min)
    }

    /// The largest value of every `size` x `size` neighbourhood.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for an invalid size or a processing failure.
    pub fn max_filter(&self, size: usize) -> EditResult<Self> {
        self.extreme(size, filter::Extreme::Max)
    }

    /// A palette ("P") image of an 8-bit gray or RGB(A) one.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn quantize(
        &self,
        palette: Option<(Vec<[u8; 4]>, usize)>,
        colors: Option<usize>,
        dither: Option<&str>,
    ) -> EditResult<Self> {
        let dither = match dither {
            Some("floyd-steinberg") => true,
            None => false,
            Some(other) => return Err(invalid(format!("unknown dither {other:?}"))),
        };
        if palette.is_some() && colors.is_some() {
            return Err(invalid("give a palette or a number of colors, not both"));
        }
        let count = colors.unwrap_or(256);
        if !(1..=256).contains(&count) {
            return Err(invalid("colors is 1 to 256"));
        }
        if let Some((colours, channels)) = &palette
            && (!(1..=256).contains(&colours.len()) || !matches!(channels, 3 | 4))
        {
            return Err(invalid(
                "a palette has 1 to 256 colours of 3 or 4 values, or gray levels, all 8-bit",
            ));
        }
        let (layout, raster) = image_raster(self)?;
        if layout.depth != 8 || !matches!(layout.space, Space::Gray | Space::Rgb) {
            return Err(invalid(
                "quantize() takes 8-bit gray or RGB; convert() first",
            ));
        }
        if layout.alpha && palette.as_ref().is_some_and(|(_, channels)| *channels == 3) {
            return Err(invalid("the palette has no alpha: flatten() first"));
        }
        let alpha = layout.alpha || palette.as_ref().is_some_and(|(_, channels)| *channels == 4);
        let gray = layout.space == Space::Gray;
        // Without alpha in the picture or the palette, the fourth stays 0.
        let pixels: Vec<[u8; 4]> = raster
            .data
            .chunks_exact(raster.channels)
            .map(|p| {
                let [r, g, b] = if gray { [p[0]; 3] } else { [p[0], p[1], p[2]] };
                let a = match (layout.alpha, alpha) {
                    (true, _) => p[p.len() - 1],
                    (false, true) => 255,
                    (false, false) => 0,
                };
                [r, g, b, a]
            })
            .collect();
        // Pillow matches a given palette on colours cut to 6 bits.
        let coarse = if palette.is_some() && !alpha { 2 } else { 0 };
        let table = match palette {
            Some((colours, _)) => colours,
            None => filter::palette_of(&pixels, count),
        };
        let width = raster.width as usize;
        let indices = filter::map(&pixels, width, &table, dither, coarse);
        let wide = 3 + usize::from(alpha);
        let entries: Vec<u8> = table.iter().flat_map(|c| c[..wide].to_vec()).collect();
        let table = raster_of(wide as u32, table.len() as u32, 1, 8, entries);
        let indices = raster_of(raster.width, raster.height, 1, 8, indices);
        // A gray profile says nothing true about a table of RGB colours.
        let icc = self
            .icc
            .clone()
            .filter(|_| family(layout.space) == Space::Rgb);
        let layout = plain(Space::Palette, alpha, 8, SampleType::Integer);
        Ok(self.derived_with(layout, vec![indices], Some(table), icc)?)
    }

    /// One channel as a gray image.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for a missing channel or a processing failure.
    pub fn channel(&self, selector: ChannelSelector) -> EditResult<Self> {
        let layout = self.layout();
        let space = match layout.space {
            Space::Palette => Space::Rgb,
            space => space,
        };
        let colour = colours(space);
        let count = colour + usize::from(layout.alpha);
        let letters = match space {
            Space::Gray => "L",
            Space::Rgb => "RGB",
            Space::Cmyk => "CMYK",
            Space::Yuv => "YUV",
            _ => "",
        };
        let index = match selector {
            ChannelSelector::Name(name) => {
                if name == "A" && layout.alpha {
                    Some(colour)
                } else {
                    letters.chars().position(|letter| name.chars().eq([letter]))
                }
            }
            ChannelSelector::Index(index) => {
                let index = if index < 0 {
                    index + count as i64
                } else {
                    index
                };
                usize::try_from(index).ok().filter(|&index| index < count)
            }
        };
        let Some(index) = index else {
            return Err(EditError::Index("the image has no such channel".into()));
        };
        let made = if layout.space == Space::Yuv {
            (*self.pixels()?.1[index]).clone()
        } else {
            let (_, raster) = image_raster(self)?;
            ops::extract(&raster, index)?
        };
        let icc = self
            .icc
            .clone()
            .filter(|_| space == Space::Gray && index == 0);
        let depth = made.bit_depth;
        Ok(self.derived(
            plain(Space::Gray, false, depth, made.sample()),
            vec![made],
            icc,
        )?)
    }

    /// Without alpha: laid over `background`, white unless given.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn flatten(&self, background: Option<Colour>) -> EditResult<Self> {
        let (layout, raster) = image_raster(self)?;
        let flat = Layout {
            alpha: false,
            ..layout
        };
        let made = if layout.alpha {
            let under = match &background {
                Some(color) => pixel_of(color, flat)?,
                None => white_of(flat)?,
            };
            ops::flatten(&raster, &under)?
        } else {
            raster
        };
        Ok(self.derived(flat, vec![made], self.icc.clone())?)
    }

    /// Without alpha, keeping the mode, depth and colour channels as they are.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] when the operation fails.
    pub fn drop_alpha(&self) -> EditResult<Self> {
        let (layout, planes, palette) = self.pixels()?;
        if !layout.alpha {
            let planes = planes.into_iter().cloned().collect();
            return Ok(self.derived_with(layout, planes, palette.cloned(), self.icc.clone())?);
        }
        if layout.space != Space::Palette {
            let target = Target {
                space: Some(layout.space),
                alpha: Some(false),
                depth: Some(layout.depth),
                ..Target::default()
            };
            let (layout, planes) = convert::convert(layout, &planes, palette, target)?;
            return Ok(self.derived(layout, planes, self.icc.clone())?);
        }
        let table = palette.ok_or_else(|| invalid("the palette is missing"))?;
        let wide = table.width as usize;
        let bytes = usize::from(table.bit_depth.div_ceil(8));
        let kept = (wide - 1) * bytes;
        let mut entries = Vec::with_capacity(table.height as usize * kept);
        for entry in table.data.chunks_exact(wide * bytes) {
            entries.extend_from_slice(&entry[..kept]);
        }
        let table = raster_of(table.width - 1, table.height, 1, table.bit_depth, entries);
        let planes = planes.into_iter().cloned().collect();
        let layout = Layout {
            alpha: false,
            ..layout
        };
        Ok(self.derived_with(layout, planes, Some(table), self.icc.clone())?)
    }

    /// A copy with `other` placed at `position`.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn paste(
        &self,
        other: &Image,
        position: (i64, i64),
        mask: Option<&Image>,
    ) -> EditResult<Self> {
        let (layout, mut canvas) = image_raster(self)?;
        let patch = image_raster_as(other, layout)?;
        let mask = match mask {
            Some(mask) => {
                let (of, whole) = image_raster(mask)?;
                let cover = if of.alpha {
                    ops::extract(&whole, whole.channels - 1)?
                } else if of.space == Space::Gray {
                    whole
                } else {
                    return Err(invalid("a mask is gray, or has alpha"));
                };
                if (cover.width, cover.height) != (patch.width, patch.height) {
                    return Err(invalid("a mask is the size of what is pasted"));
                }
                Some(cover)
            }
            None => None,
        };
        let limit = i64::from(u32::MAX);
        let (x, y) = (
            position.0.clamp(-limit, limit),
            position.1.clamp(-limit, limit),
        );
        ops::paste(&mut canvas, &patch, x, y, mask.as_ref());
        Ok(self.derived(layout, vec![canvas], self.icc.clone())?)
    }

    /// This image placed at `(x, y)` on a `width` x `height` canvas.
    ///
    /// # Errors
    ///
    /// Returns an [`EditError`] for invalid arguments or a processing failure.
    pub fn embed(
        &self,
        x: i64,
        y: i64,
        width: u32,
        height: u32,
        extend: Option<&str>,
        background: Option<Colour>,
    ) -> EditResult<Self> {
        crate::check_size((width, height)).map_err(|error| invalid(error.to_string()))?;
        let (layout, raster) = image_raster(self)?;
        let extend = extend.unwrap_or(if background.is_some() {
            "background"
        } else {
            "black"
        });
        if background.is_some() != (extend == "background") {
            return Err(invalid("a background goes with extend=\"background\""));
        }
        let channels = raster.channels;
        let (mode, pixel) = match extend {
            "black" => (Extend::Background, vec![0.0; channels]),
            "white" => (Extend::Background, vec![opaque(layout.depth); channels]),
            "background" => {
                let color = background.ok_or_else(|| invalid("give the background"))?;
                (Extend::Background, pixel_of(&color, layout)?)
            }
            "copy" => (Extend::Copy, vec![0.0; channels]),
            "repeat" => (Extend::Repeat, vec![0.0; channels]),
            "mirror" => (Extend::Mirror, vec![0.0; channels]),
            other => return Err(invalid(format!("unknown extend {other:?}"))),
        };
        let limit = i64::from(u32::MAX);
        let (x, y) = (x.clamp(-limit, limit), y.clamp(-limit, limit));
        let made = ops::embed(&raster, x, y, width, height, mode, &pixel)?;
        Ok(self.derived(layout, vec![made], self.icc.clone())?)
    }
}
