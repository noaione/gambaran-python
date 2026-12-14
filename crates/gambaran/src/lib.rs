//! gambaran native module: open an image, read its header, decode on demand.

mod convert;
mod edit;
mod filter;
mod fixed;
mod gain;
mod icc;
mod kernels;
mod ops;
mod profile;
mod resize;
mod tone;

use std::{
    borrow::Cow,
    ffi::{CStr, c_int, c_void},
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use gambaran_dasar::{
    animation::{Rate, Segment},
    color::{ChromaLocation, Cicp},
    decoder::{Demand, ProbeOptions, Source, orientation_size},
    error::ImgSeqError,
    exif::reset_orientation,
    layout::SourceColorType,
    pixel::{ColorFamily, SampleType, alpha_channel},
    raster::{Picture, Raster, native_subsampling},
    threads,
    upsample::site_of,
};

use crate::{
    convert::{Layout, Space, Target},
    profile::{Profile, Transform},
};
use pyo3::{
    buffer::PyBuffer,
    create_exception,
    exceptions::{PyBufferError, PyException, PyIndexError, PyOSError, PyTypeError, PyValueError},
    ffi,
    prelude::*,
    types::{PyBytes, PyDict, PyTuple},
};

create_exception!(
    gambaran,
    DecodeError,
    PyException,
    "Raised when an image cannot be read or decoded."
);

fn error(error: ImgSeqError) -> PyErr {
    match error {
        ImgSeqError::Io(error) => PyOSError::new_err(error),
        other => DecodeError::new_err(other.to_string()),
    }
}

/// One read-only array of decoded samples.
#[pyclass(frozen, module = "gambaran")]
struct Plane {
    raster: Raster,
    shape: [ffi::Py_ssize_t; 3],
    strides: [ffi::Py_ssize_t; 3],
}

impl Plane {
    fn new(py: Python<'_>, raster: Raster) -> PyResult<Py<Self>> {
        let size = |value: usize| value as ffi::Py_ssize_t;
        let sample = size(usize::from(raster.bit_depth).div_ceil(8));
        let sample = if raster.float { 4 } else { sample };
        let (height, width, channels) = (
            size(raster.height as usize),
            size(raster.width as usize),
            size(raster.channels),
        );
        Py::new(
            py,
            Self {
                shape: [height, width, channels],
                strides: [width * channels * sample, channels * sample, sample],
                raster,
            },
        )
    }
}

#[pymethods]
impl Plane {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("view is null"));
        }
        if flags & ffi::PyBUF_WRITABLE == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("image pixels are read-only"));
        }
        let buffer = slf.get();
        let raster = &buffer.raster;
        let format: &CStr = match (raster.float, raster.signed, raster.bit_depth) {
            (true, _, _) => c"f",
            (false, true, ..=8) => c"b",
            (false, true, ..=16) => c"h",
            (false, true, _) => c"i",
            (false, false, ..=8) => c"B",
            (false, false, ..=16) => c"H",
            (false, false, _) => c"I",
        };
        // SAFETY: `view` is non-null. The data, shape and strides live in the
        // frozen object, which `obj` keeps alive, and are never written again.
        // shortcut: 16-bit and float rely on the allocator aligning the byte
        // buffer, which it does on every wheel target; store typed samples if
        // that stops being true.
        unsafe {
            (*view).obj = slf.clone().into_any().into_ptr();
            (*view).buf = raster.data.as_ptr().cast::<c_void>().cast_mut();
            (*view).len = raster.data.len() as ffi::Py_ssize_t;
            (*view).readonly = 1;
            (*view).itemsize = buffer.strides[2];
            (*view).format = if flags & ffi::PyBUF_FORMAT == ffi::PyBUF_FORMAT {
                format.as_ptr().cast_mut()
            } else {
                std::ptr::null_mut()
            };
            // Gray is two dimensional, the way NumPy and Pillow shape it.
            (*view).ndim = if raster.channels == 1 { 2 } else { 3 };
            (*view).shape = buffer.shape.as_ptr().cast_mut();
            (*view).strides = buffer.strides.as_ptr().cast_mut();
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
    }
}

struct Loaded {
    planes: Vec<Py<Plane>>,
    palette: Option<Py<Plane>>,
    cicp: Option<Cicp>,
    site: (f64, f64),
}

impl Loaded {
    fn new(
        py: Python<'_>,
        planes: Vec<Raster>,
        palette: Option<Raster>,
        cicp: Option<Cicp>,
        site: (f64, f64),
    ) -> PyResult<Self> {
        Ok(Self {
            planes: planes
                .into_iter()
                .map(|plane| Plane::new(py, plane))
                .collect::<PyResult<_>>()?,
            palette: palette.map(|palette| Plane::new(py, palette)).transpose()?,
            cicp,
            site,
        })
    }
}

/// What an image holds: its layout, planes and any palette.
type Pixels<'a> = (Layout, Vec<&'a Raster>, Option<&'a Raster>);

/// Where an image came from, when it came from a file.
#[derive(Clone)]
struct Origin {
    segment: Segment,
    /// The frame.
    index: usize,
    /// Whether the pixels no longer need the file's orientation applied.
    upright: bool,
}

/// An opened image, one frame of an animation, or one made from other pixels.
/// Pixels are decoded on first use and never change afterwards.
#[pyclass(frozen, module = "gambaran")]
struct Image {
    /// None for an image made in memory, which then has `converted` and `size`.
    origin: Option<Origin>,
    /// Threads a decode of this image, or an operation on it, may use.
    threads: NonZeroUsize,
    /// The profile that describes these pixels.
    icc: Option<Arc<[u8]>>,
    /// What a converted image holds; its pixels are loaded from the start.
    converted: Option<Layout>,
    /// The size of a derived image, which need not be the file's.
    size: Option<(u32, u32)>,
    loaded: OnceLock<Loaded>,
}

impl Image {
    fn new(segment: Segment, index: usize, upright: bool, threads: NonZeroUsize) -> Self {
        let icc = segment.info.icc_profile.clone();
        Self {
            origin: Some(Origin {
                segment,
                index,
                upright,
            }),
            threads,
            icc,
            converted: None,
            size: None,
            loaded: OnceLock::new(),
        }
    }

    /// What the file holds, as its header states it.
    fn file_layout(origin: &Origin) -> Layout {
        let info = &origin.segment.info;
        let space = if is_cmyk(info.original_color_type) {
            Space::Cmyk
        } else if info.original_color_type == SourceColorType::Palette && !origin.segment.animated {
            // Animation frames are composed, and the canvas has no palette.
            Space::Palette
        } else {
            match info.format.color_family() {
                ColorFamily::Yuv => Space::Yuv,
                ColorFamily::Gray => Space::Gray,
                ColorFamily::Rgb => Space::Rgb,
            }
        };
        let sample = if space == Space::Palette {
            SampleType::Integer
        } else {
            info.format.sample_type()
        };
        let depth = match space {
            Space::Palette => 8,
            _ => info.format.bits_per_sample() as u8,
        };
        let mut sub = (0, 0);
        if space == Space::Yuv {
            sub = native_subsampling(info.format, info.width, info.height);
            if info.transform.transposes() {
                sub = (sub.1, sub.0);
            }
        }
        Layout {
            space,
            alpha: alpha_channel(info.color_type).is_some(),
            depth,
            sample,
            sub,
            cicp: info.cicp,
            site: info.transform.site(site_of(
                info.chroma_location.unwrap_or(ChromaLocation::Left),
            )),
        }
    }

    /// Whether the values are light, as a float file's are.
    fn float_file(&self) -> bool {
        self.origin
            .as_ref()
            .is_some_and(|o| o.segment.info.format.sample_type() == SampleType::Float)
    }

    fn layout(&self) -> Layout {
        match (self.converted, &self.origin) {
            (Some(layout), _) => layout,
            (None, Some(origin)) => Self::file_layout(origin),
            (None, None) => unreachable!("an image made in memory states its layout"),
        }
    }

    fn count(&self) -> usize {
        let layout = self.layout();
        let colour = match layout.space {
            Space::Palette => return 1,
            Space::Gray => 1,
            Space::Rgb | Space::Yuv | Space::Lab | Space::Xyz => 3,
            Space::Cmyk => 4,
        };
        colour + usize::from(layout.alpha)
    }

    fn decode(&self) -> Result<Picture, ImgSeqError> {
        // Only a file is ever decoded: what is made in memory starts loaded.
        let Some(origin) = &self.origin else {
            return Err(ImgSeqError::new("there is no file to decode"));
        };
        let info = &origin.segment.info;
        let space = Self::file_layout(origin).space;
        let demand = if matches!(space, Space::Palette | Space::Cmyk) {
            Demand::RAW
        } else {
            Demand::ALL
        };
        let decoded = match origin.segment.decoder() {
            Some(decoder) => decoder.presentation(origin.index)?,
            None => {
                let demand = Demand {
                    packed: true,
                    ..demand
                };
                gambaran_kerangka::decode(info, demand)?
            }
        };
        let picture = Picture::native(decoded, info.cicp, info.chroma_location)?;
        // The header is what the caller has already been told.
        let planes = if space == Space::Yuv { self.count() } else { 1 };
        let matches = picture.planes.len() == planes
            && picture.palette.is_some() == (space == Space::Palette)
            && picture.planes.first().is_some_and(|first| {
                (first.width, first.height) == origin.segment.output_size()
                    && (space == Space::Yuv || first.channels == self.count())
            });
        if !matches {
            return Err(ImgSeqError::new(format!(
                "image '{}' did not decode as what its header states",
                info.label_path().display()
            )));
        }
        Ok(picture)
    }

    /// The file decoded no larger than a thumbnail of `to` needs, when nothing
    /// has been decoded yet and the format can do it.
    fn reduced(&self, py: Python<'_>, to: (u32, u32)) -> Option<(Layout, Picture)> {
        let origin = self.origin.as_ref()?;
        if self.loaded.get().is_some()
            || self.converted.is_some()
            || self.size.is_some()
            || origin.segment.decoder().is_some()
        {
            return None;
        }
        let info = &origin.segment.info;
        let layout = Self::file_layout(origin);
        let demand = Demand {
            packed: true,
            ..if layout.space == Space::Cmyk {
                Demand::RAW
            } else {
                Demand::ALL
            }
        };
        // Twice the size asked for leaves the kernel something to work with.
        let double = |side: u32| side.saturating_mul(2);
        let minimum = orientation_size(info.transform, double(to.0), double(to.1));
        py.detach(|| {
            threads::with(Some(self.threads), || {
                let decoded = gambaran_kerangka::decode_reduced(info, demand, minimum)?;
                let mut sub = (0, 0);
                if layout.space == Space::Yuv {
                    sub = native_subsampling(info.format, decoded.width, decoded.height);
                    if info.transform.transposes() {
                        sub = (sub.1, sub.0);
                    }
                }
                let picture = Picture::native(decoded, info.cicp, info.chroma_location).ok()?;
                let layout = Layout {
                    sub,
                    cicp: picture.cicp.or(layout.cicp),
                    site: picture.site,
                    ..layout
                };
                Some((layout, picture))
            })
        })
    }

    /// The decoded pixels and what they are.
    fn pixels(&self, py: Python<'_>) -> PyResult<Pixels<'_>> {
        let loaded = self.loaded(py)?;
        let layout = Layout {
            cicp: loaded.cicp.or(self.layout().cicp),
            site: loaded.site,
            ..self.layout()
        };
        let planes = loaded.planes.iter().map(|p| &p.get().raster).collect();
        let palette = loaded.palette.as_ref().map(|p| &p.get().raster);
        Ok((layout, planes, palette))
    }

    /// A new image made from this one's pixels.
    fn derived(
        &self,
        py: Python<'_>,
        layout: Layout,
        planes: Vec<Raster>,
        icc: Option<Arc<[u8]>>,
    ) -> PyResult<Self> {
        self.derived_with(py, layout, planes, None, icc)
    }

    /// [`Image::derived`], with the colour table of a palette image.
    fn derived_with(
        &self,
        py: Python<'_>,
        layout: Layout,
        planes: Vec<Raster>,
        palette: Option<Raster>,
        icc: Option<Arc<[u8]>>,
    ) -> PyResult<Self> {
        let mut made = Self::made(py, layout, planes, palette, icc, self.threads)?;
        made.origin.clone_from(&self.origin);
        Ok(made)
    }

    /// An image of pixels that have no file behind them.
    fn made(
        py: Python<'_>,
        layout: Layout,
        planes: Vec<Raster>,
        palette: Option<Raster>,
        icc: Option<Arc<[u8]>>,
        threads: NonZeroUsize,
    ) -> PyResult<Self> {
        let size = planes.first().map(|first| (first.width, first.height));
        let loaded = Loaded::new(py, planes, palette, layout.cicp, layout.site)?;
        Ok(Self {
            origin: None,
            threads,
            icc,
            converted: Some(layout),
            size,
            loaded: OnceLock::from(loaded),
        })
    }

    /// These pixels moved through `pipeline`. Without one from the caller, the
    /// source is read off the image.
    fn transformed(
        &self,
        py: Python<'_>,
        target: &Profile,
        pipeline: impl FnOnce(Layout) -> Result<Arc<icc::Pipeline>, ImgSeqError> + Send,
    ) -> PyResult<Self> {
        let (layout, planes, palette) = self.pixels(py)?;
        let threads = self.threads.get();
        let (layout, raster) = py
            .detach(|| {
                let (layout, raster) = interleaved(layout, &planes, palette)?;
                let moved =
                    pipeline(layout)?.apply(&raster, layout.space, layout.alpha, threads)?;
                let layout = Layout {
                    space: icc::space_of(&target.inner)?,
                    cicp: None,
                    ..layout
                };
                Ok::<_, ImgSeqError>((layout, moved))
            })
            .map_err(error)?;
        self.derived(py, layout, vec![raster], Some(Arc::clone(&target.bytes)))
    }

    fn resize_options(&self, kernel: &str, linear: bool) -> PyResult<resize::Options> {
        Ok(resize::Options {
            kernel: resize::kernel(kernel)
                .ok_or_else(|| PyValueError::new_err(format!("unknown kernel {kernel:?}")))?,
            linear,
            light: self.float_file(),
            threads: self.threads.get(),
        })
    }

    /// Hands the whole file this image came from to `read`.
    fn read_file<T: Send>(
        &self,
        py: Python<'_>,
        read: impl FnOnce(&[u8]) -> Option<T> + Send,
    ) -> PyResult<Option<T>> {
        let Some(origin) = &self.origin else {
            return Ok(None);
        };
        let source = &origin.segment.info.source;
        py.detach(|| {
            Ok(match source {
                Source::Path(path) => read(&std::fs::read(path)?),
                Source::Bytes { data, .. } => read(data),
            })
        })
    }

    fn loaded(&self, py: Python<'_>) -> PyResult<&Loaded> {
        if let Some(loaded) = self.loaded.get() {
            return Ok(loaded);
        }
        let picture = py
            .detach(|| threads::with(Some(self.threads), || self.decode()))
            .map_err(error)?;
        let loaded = Loaded::new(
            py,
            picture.planes,
            picture.palette,
            picture.cicp,
            picture.site,
        )?;
        Ok(self.loaded.get_or_init(|| loaded))
    }
}

/// Which kind of profile describes a layout.
fn family(space: Space) -> Space {
    match space {
        Space::Gray => Space::Gray,
        Space::Cmyk | Space::Lab | Space::Xyz => space,
        _ => Space::Rgb,
    }
}

fn check_size((width, height): (u32, u32)) -> PyResult<()> {
    let side = 1..=resize::MAX_SIDE;
    if side.contains(&width) && side.contains(&height) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "a side is 1 to {} pixels",
            resize::MAX_SIDE
        )))
    }
}

/// One interleaved raster: YUV and palettes become RGB, the rest is as it is.
fn interleaved<'a>(
    layout: Layout,
    planes: &[&'a Raster],
    palette: Option<&Raster>,
) -> Result<(Layout, Cow<'a, Raster>), ImgSeqError> {
    if matches!(layout.space, Space::Yuv | Space::Palette) {
        let (layout, mut made) = convert::convert(layout, planes, palette, Target::default())?;
        return Ok((layout, Cow::Owned(made.remove(0))));
    }
    let first = planes
        .first()
        .ok_or_else(|| ImgSeqError::new("an image has no pixels"))?;
    Ok((layout, Cow::Borrowed(first)))
}

/// A thumbnail's layout, pixels and the profile that now describes them.
type Thumbnail = (Layout, Raster, Option<Arc<[u8]>>);

/// Resizes to `to` as gray or RGB, in sRGB if the source says it is not.
fn thumbnail(
    layout: Layout,
    planes: &[&Raster],
    palette: Option<&Raster>,
    embedded: Option<&[u8]>,
    to: (u32, u32),
    options: resize::Options,
) -> Result<Thumbnail, ImgSeqError> {
    let (mut layout, raster) = interleaved(layout, planes, palette)?;
    let mut raster = raster.into_owned();
    // A thumbnail is for looking at: a broken profile, or one for other pixels,
    // is ignored rather than refused.
    let mut embedded = embedded
        .and_then(|bytes| icc::parse(bytes).ok())
        .filter(|profile| icc::space_of(profile).is_ok_and(|space| space == layout.space));
    if layout.space == Space::Cmyk && embedded.is_none() {
        let target = Target {
            space: Some(Space::Rgb),
            ..Target::default()
        };
        let (made, mut planes) = convert::convert(layout, &[&raster], None, target)?;
        (layout, raster) = (made, planes.remove(0));
    }
    let late = matches!(layout.space, Space::Gray | Space::Rgb);
    // Inks, Lab and XYZ are converted before filtering, the rest after, on fewer
    // pixels.
    let manage = embedded.is_some() || !late || !icc::is_srgb(layout.cicp);
    if late {
        let (made, mut planes) = resize::resize(layout, &[&raster], to, options)?;
        (layout, raster) = (made, planes.remove(0));
    }
    let mut bytes = None;
    if manage {
        let source = match embedded.take() {
            Some(source) => source,
            None => icc::assumed(layout.space, layout.cicp, options.light)?,
        };
        let space = if layout.space == Space::Gray {
            Space::Gray
        } else {
            Space::Rgb
        };
        let name = if space == Space::Gray { "gray" } else { "srgb" };
        let target =
            icc::builtin(name).ok_or_else(|| ImgSeqError::new("the sRGB profile is missing"))?;
        let encoded = icc::encode(&target)?;
        let pipeline = icc::Pipeline::new(source, target, icc::Options::default())?;
        raster = pipeline.apply(&raster, layout.space, layout.alpha, options.threads)?;
        bytes = Some(Arc::from(encoded));
        layout = Layout {
            space,
            cicp: None,
            ..layout
        };
    }
    if !late {
        let (made, mut planes) = resize::resize(layout, &[&raster], to, options)?;
        (layout, raster) = (made, planes.remove(0));
    }
    Ok((layout, raster, bytes))
}

fn is_cmyk(source: SourceColorType) -> bool {
    matches!(source, SourceColorType::Cmyk8 | SourceColorType::Cmyk16)
}

/// Turns the arguments of `convert()` into what to convert to.
fn target_of(
    mode: Option<&str>,
    bit_depth: Option<u8>,
    subsampling: Option<&str>,
    matrix: Option<&str>,
    full_range: Option<bool>,
) -> PyResult<Target> {
    let invalid = |message: String| Err(PyValueError::new_err(message));
    let (space, alpha, sample, fixed) = match mode {
        None => (None, None, None, None),
        Some("L") => (
            Some(Space::Gray),
            Some(false),
            Some(if bit_depth == Some(32) {
                SampleType::Float
            } else {
                SampleType::Integer
            }),
            None,
        ),
        Some("LA") => (Some(Space::Gray), Some(true), None, None),
        Some("F") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Float),
            Some(32),
        ),
        Some("I;16") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Integer),
            Some(16),
        ),
        Some("I;16S") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Signed),
            Some(16),
        ),
        Some("I;32") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Integer),
            Some(32),
        ),
        Some("I;32S" | "I") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Signed),
            Some(32),
        ),
        Some("RGB") => (Some(Space::Rgb), Some(false), None, None),
        Some("RGBA") => (Some(Space::Rgb), Some(true), None, None),
        Some("CMYK") => (Some(Space::Cmyk), Some(false), None, None),
        Some("CMYKA") => (Some(Space::Cmyk), Some(true), None, None),
        Some("LAB") => (Some(Space::Lab), Some(false), None, None),
        Some("LABA") => (Some(Space::Lab), Some(true), None, None),
        Some("XYZ") => (Some(Space::Xyz), Some(false), None, None),
        Some("XYZA") => (Some(Space::Xyz), Some(true), None, None),
        Some("YUV") => (
            Some(Space::Yuv),
            Some(false),
            Some(SampleType::Integer),
            None,
        ),
        Some("YUVA") => (
            Some(Space::Yuv),
            Some(true),
            Some(SampleType::Integer),
            None,
        ),
        Some("P") => {
            return invalid(
                "convert() cannot make a palette image: that needs a palette chosen first".into(),
            );
        }
        Some(other) => return invalid(format!("unknown mode {other:?}")),
    };
    if !matches!(bit_depth, None | Some(8 | 10 | 12 | 16 | 32)) {
        return invalid("bit_depth is 8, 10, 12, 16 or 32 (float)".into());
    }
    let bit_depth = match (fixed, bit_depth) {
        (Some(fixed), None) => Some(fixed),
        (Some(fixed), Some(given)) if fixed == given => Some(fixed),
        (Some(_), Some(_)) if mode == Some("F") => {
            return invalid("mode F is always 32-bit float".into());
        }
        (Some(fixed), Some(_)) => return invalid(format!("this mode is always {fixed} bits")),
        (None, depth) => depth,
    };
    if space == Some(Space::Yuv) {
        if !matches!(bit_depth, None | Some(8 | 10 | 12)) {
            return invalid("YUV is 8, 10 or 12 bit".into());
        }
    } else if subsampling.is_some() || matrix.is_some() || full_range.is_some() {
        return invalid("subsampling, matrix and full_range are for YUV only".into());
    }
    let sub = match subsampling {
        None => None,
        Some("4:2:0") => Some((1, 1)),
        Some("4:2:2") => Some((1, 0)),
        Some("4:4:4") => Some((0, 0)),
        Some(other) => return invalid(format!("unknown subsampling {other:?}")),
    };
    let matrix = match matrix {
        None => None,
        Some("bt601") => Some(6),
        Some("bt709") => Some(1),
        Some("bt2020") => Some(9),
        Some(other) => return invalid(format!("unknown matrix {other:?}")),
    };
    Ok(Target {
        space,
        alpha,
        sample,
        depth: bit_depth,
        sub,
        matrix,
        full_range,
        weights: None,
    })
}

#[pymethods]
impl Image {
    /// Width in pixels, after orientation.
    #[getter]
    fn width(&self) -> u32 {
        self.size().0
    }

    /// Height in pixels, after orientation.
    #[getter]
    fn height(&self) -> u32 {
        self.size().1
    }

    #[getter]
    fn size(&self) -> (u32, u32) {
        let file = || self.origin.as_ref().map(|o| o.segment.output_size());
        self.size.or_else(file).unwrap_or_default()
    }

    /// "L", "I;16", "I;16S", "I;32", "I;32S", "LA", "F", "RGB", "RGBA", "P",
    /// "CMYK", "CMYKA", "YUV" or "YUVA".
    #[getter]
    fn mode(&self) -> &'static str {
        let layout = self.layout();
        match (layout.space, layout.alpha) {
            (Space::Palette, _) => "P",
            (Space::Gray, false) => match (layout.depth, layout.sample) {
                (_, SampleType::Float) => "F",
                (32, SampleType::Signed) => "I;32S",
                (32, SampleType::Integer) => "I;32",
                (_, SampleType::Signed) => "I;16S",
                (1 | 2 | 4 | 8, SampleType::Integer) => "L",
                _ => "I;16",
            },
            (Space::Gray, true) => "LA",
            (Space::Rgb, false) => "RGB",
            (Space::Rgb, true) => "RGBA",
            (Space::Cmyk, false) => "CMYK",
            (Space::Cmyk, true) => "CMYKA",
            (Space::Lab, false) => "LAB",
            (Space::Lab, true) => "LABA",
            (Space::Xyz, false) => "XYZ",
            (Space::Xyz, true) => "XYZA",
            (Space::Yuv, false) => "YUV",
            (Space::Yuv, true) => "YUVA",
        }
    }

    #[getter]
    fn channels(&self) -> usize {
        self.count()
    }

    /// "4:2:0", "4:2:2", "4:4:0" or "4:4:4" for YUV, otherwise None.
    #[getter]
    fn subsampling(&self) -> Option<&'static str> {
        let layout = self.layout();
        let name = match layout.sub {
            (1, 1) => "4:2:0",
            (1, 0) => "4:2:2",
            (0, 1) => "4:4:0",
            _ => "4:4:4",
        };
        (layout.space == Space::Yuv).then_some(name)
    }

    /// `(across, down)`: where chroma sample 0 sits on the luma grid, 0 on the
    /// first sample, 0.5 between two, 1 on the second. None unless subsampled.
    #[getter]
    fn chroma_site(&self) -> Option<(f64, f64)> {
        let layout = self.layout();
        if layout.space != Space::Yuv || layout.sub == (0, 0) {
            return None;
        }
        // An axis that is not subsampled has its samples on the luma ones.
        let axis = |sub, site| if sub == 0 { 0.0 } else { site };
        Some((
            axis(layout.sub.0, layout.site.0),
            axis(layout.sub.1, layout.site.1),
        ))
    }

    /// `(primaries, transfer, matrix, full_range)` as H.273 codes, if stated.
    /// Some HEIC files state it only in the stream, which decodes the image.
    #[getter]
    fn cicp(&self, py: Python<'_>) -> PyResult<Option<(u8, u8, u8, bool)>> {
        let layout = self.layout();
        let mut cicp = layout.cicp;
        if self.converted.is_none() && layout.space == Space::Yuv && cicp.is_none() {
            cicp = self.loaded(py)?.cicp;
        }
        Ok(cicp.map(|c| (c.primaries, c.transfer, c.matrix, c.full_range)))
    }

    /// Bits per sample; 9 to 16 are stored in a 16-bit word, 32 is float or an
    /// integer word.
    #[getter]
    fn bit_depth(&self) -> u8 {
        self.layout().depth
    }

    #[getter]
    fn is_float(&self) -> bool {
        self.layout().sample == SampleType::Float
    }

    /// The ICC profile that describes these pixels, if there is one.
    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.icc.as_ref().map(|profile| PyBytes::new(py, profile))
    }

    /// `icc_profile`, parsed. Raises `ValueError` if it cannot be read.
    #[getter]
    fn profile(&self) -> PyResult<Option<Profile>> {
        self.icc.clone().map(Profile::read).transpose()
    }

    /// The same pixels, now said to be in `profile` (or in none). Nothing is
    /// converted; use `icc_transform` for that.
    fn with_profile(&self, py: Python<'_>, profile: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let profile = profile.map(Profile::of).transpose()?;
        if let Some(profile) = &profile {
            let space = icc::space_of(&profile.inner).map_err(error)?;
            if family(space) != family(self.layout().space) {
                return Err(PyValueError::new_err(
                    "the profile is for another kind of pixels than the image holds",
                ));
            }
        }
        // Pixels already read are shared; the rest are still read on first use.
        let loaded = self.loaded.get().map_or_else(OnceLock::new, |loaded| {
            OnceLock::from(Loaded {
                planes: loaded.planes.iter().map(|p| p.clone_ref(py)).collect(),
                palette: loaded.palette.as_ref().map(|p| p.clone_ref(py)),
                cicp: loaded.cicp,
                site: loaded.site,
            })
        });
        Ok(Self {
            origin: self.origin.clone(),
            threads: self.threads,
            icc: profile.map(|profile| profile.bytes),
            converted: self.converted,
            size: self.size,
            loaded,
        })
    }

    /// EXIF, with the orientation tag reset when the pixels are already upright.
    #[getter]
    fn exif<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        let origin = self.origin.as_ref()?;
        let mut exif = origin.segment.info.exif.as_ref()?.to_vec();
        if origin.upright {
            reset_orientation(&mut exif);
        }
        Some(PyBytes::new(py, &exif))
    }

    #[getter]
    fn dpi(&self) -> Option<(f64, f64)> {
        self.origin.as_ref()?.segment.info.dpi
    }

    /// The EXIF orientation code the file states (1 is upright).
    #[getter]
    fn orientation(&self) -> u8 {
        self.origin
            .as_ref()
            .map_or(1, |o| o.segment.info.orientation.to_exif())
    }

    /// Frames of an animation, or pages of a TIFF. An image made from another is
    /// the one it was made from.
    #[getter]
    fn n_frames(&self) -> usize {
        match (&self.converted, &self.origin) {
            (None, Some(origin)) => match origin.segment.info.extra.pages {
                0 => origin.segment.presentations.len(),
                pages => pages,
            },
            _ => 1,
        }
    }

    #[getter]
    fn is_animated(&self) -> bool {
        self.converted.is_none() && self.origin.as_ref().is_some_and(|o| o.segment.animated)
    }

    /// Times an animation repeats (0 is forever), if the file says.
    #[getter]
    fn loop_count(&self) -> Option<u32> {
        self.origin.as_ref()?.segment.loop_count
    }

    /// Seconds this frame is shown, or None for a still image.
    #[getter]
    fn duration(&self) -> Option<f64> {
        let origin = self.origin.as_ref()?;
        let ticks = origin.segment.presentations.get(origin.index)?.duration?;
        let rate = origin.segment.rate;
        Some(ticks as f64 * rate.den as f64 / rate.num as f64)
    }

    /// Frame or page `index` of the image, as an image of its own.
    fn frame(slf: Bound<'_, Self>, index: usize) -> PyResult<Bound<'_, Self>> {
        let image = slf.get();
        if index >= image.n_frames() {
            return Err(PyIndexError::new_err("frame index out of range"));
        }
        match &image.origin {
            Some(origin) if image.converted.is_none() && origin.segment.info.extra.pages > 0 => {
                let info = slf
                    .py()
                    .detach(|| {
                        gambaran_kerangka::formats::tiff::page_info(
                            &origin.segment.info,
                            index,
                            origin.upright,
                        )
                    })
                    .map_err(error)?;
                check_pixels(info.width, info.height, info.extra.max_pixels)?;
                Bound::new(
                    slf.py(),
                    Self::new(Segment::still(info), 0, origin.upright, image.threads),
                )
            }
            Some(origin) if image.converted.is_none() => Bound::new(
                slf.py(),
                Self::new(origin.segment.clone(), index, origin.upright, image.threads),
            ),
            _ => Ok(slf),
        }
    }

    /// A new image holding these pixels as `mode`, or as gray or RGB(A).
    ///
    /// What is not given is kept from this image. `bit_depth=32` is float.
    /// `subsampling` ("4:2:0", "4:2:2", "4:4:4"), `matrix` ("bt601", "bt709",
    /// "bt2020") and `full_range` are for "YUV" and "YUVA"; an odd size stays
    /// 4:4:4. CMYK is converted without a profile. `weights` is what red, green
    /// and blue count for in gray, `(0.2126, 0.7152, 0.0722)` (BT.709) unless given.
    #[pyo3(signature = (
        mode = None, *, bit_depth = None, subsampling = None, matrix = None, full_range = None,
        weights = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn convert(
        &self,
        py: Python<'_>,
        mode: Option<&str>,
        bit_depth: Option<u8>,
        subsampling: Option<&str>,
        matrix: Option<&str>,
        full_range: Option<bool>,
        weights: Option<(f32, f32, f32)>,
    ) -> PyResult<Self> {
        let mut target = target_of(mode, bit_depth, subsampling, matrix, full_range)?;
        if let Some((red, green, blue)) = weights {
            if target.space != Some(Space::Gray)
                || ![red, green, blue].iter().all(|w| w.is_finite())
            {
                return Err(PyValueError::new_err(
                    "weights are three numbers, for converting to \"L\", \"LA\" or \"F\"",
                ));
            }
            target.weights = Some([red, green, blue]);
        }
        let (layout, planes, palette) = self.pixels(py)?;
        let (layout, planes) = py
            .detach(|| convert::convert(layout, &planes, palette, target))
            .map_err(error)?;
        // A profile is for gray, RGB or inks, and says nothing true about
        // pixels converted from one of those into another.
        let kept = family(self.layout().space) == family(layout.space);
        let icc = self.icc.clone().filter(|_| kept);
        self.derived(py, layout, planes, icc)
    }

    /// A new image of `size` `(width, height)` pixels, or `scale` times this
    /// one. `scale` is a number or `(across, down)`.
    ///
    /// `kernel` is any of pic-scale's, such as "nearest", "linear", "cubic",
    /// "mitchell", "spline36", "lanczos3" or "ewa-lanczos3", or one of ours:
    /// "area", "sinc", "sincfast", "jinc", "parzen", "cosine", "lanczossharp"
    /// and "mks2021"; the stubs list them all. `linear=True` filters light instead of encoded values.
    /// The layout is kept, except that a palette is expanded.
    #[pyo3(signature = (size = None, kernel = "lanczos3", *, scale = None, linear = false))]
    fn resize(
        &self,
        py: Python<'_>,
        size: Option<(u32, u32)>,
        kernel: &str,
        scale: Option<&Bound<'_, PyAny>>,
        linear: bool,
    ) -> PyResult<Self> {
        let to = match (size, scale) {
            (Some(size), None) => size,
            (None, Some(scale)) => {
                let (across, down) = scale
                    .extract::<f64>()
                    .map(|both| (both, both))
                    .or_else(|_| scale.extract::<(f64, f64)>())?;
                if !(across > 0.0 && down > 0.0) {
                    return Err(PyValueError::new_err("scale must be above zero"));
                }
                let side = |length: u32, by: f64| (f64::from(length) * by).round().max(1.0) as u32;
                (side(self.width(), across), side(self.height(), down))
            }
            _ => return Err(PyValueError::new_err("give either size or scale")),
        };
        let options = self.resize_options(kernel, linear)?;
        check_size(to)?;
        let (layout, planes, palette) = self.pixels(py)?;
        let (layout, planes) = py
            .detach(|| {
                if layout.space == Space::Palette {
                    let (layout, planes) =
                        convert::convert(layout, &planes, palette, Target::default())?;
                    let planes: Vec<&Raster> = planes.iter().collect();
                    resize::resize(layout, &planes, to, options)
                } else {
                    resize::resize(layout, &planes, to, options)
                }
            })
            .map_err(error)?;
        self.derived(py, layout, planes, self.icc.clone())
    }

    /// A smaller copy that fits inside `size` `(width, height)`, as gray or RGB.
    /// Never enlarges. With `crop=True` it fills the box and cuts the overflow
    /// off both sides. A profile other than sRGB is converted to sRGB.
    #[pyo3(signature = (size, *, kernel = "lanczos3", crop = false, linear = false))]
    fn thumbnail(
        &self,
        py: Python<'_>,
        size: (u32, u32),
        kernel: &str,
        crop: bool,
        linear: bool,
    ) -> PyResult<Self> {
        check_size(size)?;
        let options = self.resize_options(kernel, linear)?;
        let (width, height) = (self.width(), self.height());
        let across = f64::from(size.0) / f64::from(width);
        let down = f64::from(size.1) / f64::from(height);
        let by = if crop {
            across.max(down)
        } else {
            across.min(down)
        }
        .min(1.0);
        let side = |length: u32| (f64::from(length) * by).round().max(1.0) as u32;
        let to = (side(width), side(height));
        // Averaging light needs every pixel, not what a codec scaled in gamma.
        let reduced = if linear { None } else { self.reduced(py, to) };
        let (layout, planes, palette) = match &reduced {
            Some((layout, picture)) => (
                *layout,
                picture.planes.iter().collect(),
                picture.palette.as_ref(),
            ),
            None => self.pixels(py)?,
        };
        let embedded = self.icc.as_deref();
        let (layout, raster, icc) = py
            .detach(|| {
                let (layout, raster, icc) =
                    thumbnail(layout, &planes, palette, embedded, to, options)?;
                let kept = (raster.width.min(size.0), raster.height.min(size.1));
                let raster = if kept == (raster.width, raster.height) {
                    raster
                } else {
                    resize::centre(&raster, kept)
                };
                Ok::<_, ImgSeqError>((layout, raster, icc))
            })
            .map_err(error)?;
        self.derived(py, layout, vec![raster], icc)
    }

    /// HDR (PQ, HLG or linear float) brought into an SDR `profile`.
    ///
    /// `method` is "bt2408", "reinhard", "reinhard-tuned", "reinhard-extended",
    /// "reinhard-jodie", "filmic", "filmic-spline", "aces", "agx", "agx-punchy",
    /// "agx-golden", "agx-custom" or "clamp". `space` is where it applies: "rgb"
    /// maps each channel's light, "yrg" only the luminance, "jzazbz" only the
    /// perceived lightness. `look` is for "agx-custom": a dict of "slope",
    /// "power", "saturation" and "offset", each a number or one per channel.
    /// The peaks are in cd/m²; `content_peak` defaults to what the file states, else 1000.
    /// The pixels are read as `input_profile`, else the file's PQ or HLG colour
    /// codes, else its profile. The depth stays, except that float becomes 16.
    #[pyo3(signature = (
        profile = None, *, method = "bt2408", content_peak = None, display_peak = 203.0,
        space = "rgb", exposure = 1.0, look = None, input_profile = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn tonemap(
        &self,
        py: Python<'_>,
        profile: Option<&Bound<'_, PyAny>>,
        method: &str,
        content_peak: Option<f32>,
        display_peak: f32,
        space: &str,
        exposure: f32,
        look: Option<&Bound<'_, PyDict>>,
        input_profile: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let target = match profile {
            Some(profile) => Profile::of(profile)?,
            None => Profile::of(pyo3::types::PyString::new(py, "srgb").as_any())?,
        };
        if icc::space_of(&target.inner).map_err(error)? != Space::Rgb {
            return Err(PyValueError::new_err(
                "tonemap() needs an RGB target profile",
            ));
        }
        let given = input_profile.map(Profile::of).transpose()?;
        let content_peak = content_peak
            .or_else(|| self.content_peak())
            .unwrap_or(1000.0);
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if ![content_peak, display_peak, exposure]
            .into_iter()
            .all(positive)
        {
            return Err(PyValueError::new_err(
                "content_peak, display_peak and exposure are positive numbers",
            ));
        }
        if !matches!(space, "rgb" | "yrg" | "jzazbz") {
            return Err(PyValueError::new_err(format!("unknown space {space:?}")));
        }
        if look.is_some() && method != "agx-custom" {
            return Err(PyValueError::new_err("look is for \"agx-custom\""));
        }
        let look = look.map(agx_look).transpose()?;
        let options = profile::options("relative", false, "tetrahedral", true, false, true, false)?;
        let settings = tone::Settings {
            method,
            space,
            look,
            content_peak,
            display_peak,
            exposure,
        };
        let (layout, planes, palette) = self.pixels(py)?;
        if layout.sample == SampleType::Signed
            || (layout.sample == SampleType::Integer && layout.depth == 32)
        {
            return Err(PyValueError::new_err(
                "tonemap() takes unsigned integer or float samples",
            ));
        }
        let embedded = self.icc.as_deref();
        let float_file = self.float_file();
        let threads = self.threads.get();
        let (layout, raster) = py
            .detach(|| {
                let (mut layout, raster) = interleaved(layout, &planes, palette)?;
                let mut raster = raster.into_owned();
                let source = match given {
                    Some(source) => source.inner,
                    // The file's codes come before a profile that, for HDR, is
                    // only a fallback for readers that do not know them.
                    None => match (
                        embedded,
                        icc::assumed(layout.space, layout.cicp, float_file),
                    ) {
                        (_, Ok(coded)) if tone::transfer_of(&coded).is_some() => coded,
                        (Some(bytes), _) => icc::parse(bytes)?,
                        (None, coded) => coded?,
                    },
                };
                if layout.space != Space::Rgb {
                    let wanted = Target {
                        space: Some(Space::Rgb),
                        ..Target::default()
                    };
                    let (made, mut planes) = convert::convert(layout, &[&raster], None, wanted)?;
                    (layout, raster) = (made, planes.remove(0));
                }
                let light = tone::map(&raster, &source, &target.inner, settings, threads)?;
                let coded = tone::encode(&light, &target.inner, options, layout.alpha, threads)?;
                // Float comes out as 16 bits, the rest at the depth it had.
                let wanted = Target {
                    depth: Some(if layout.depth == 32 { 16 } else { layout.depth }),
                    ..Target::default()
                };
                let floats = Layout {
                    depth: 32,
                    sample: SampleType::Float,
                    cicp: None,
                    ..layout
                };
                let (layout, mut planes) = convert::convert(floats, &[&coded], None, wanted)?;
                let mapped = planes.remove(0);
                Ok::<_, ImgSeqError>((layout, mapped))
            })
            .map_err(error)?;
        self.derived(py, layout, vec![raster], Some(Arc::clone(&target.bytes)))
    }

    /// A new image with these pixels moved into another ICC `profile`: a
    /// `Profile`, bytes, or a built-in name.
    ///
    /// The pixels are read as `input_profile`, else the embedded one, else what
    /// the file's colour codes say, else sRGB (linear for float files). The mode
    /// follows the target profile and the depth stays. The other options are
    /// those of `Transform`, which is cheaper for many images.
    #[pyo3(signature = (
        profile, *, intent = "relative", input_profile = None,
        black_point_compensation = false, interpolation = "tetrahedral", high_precision = false,
        fixed_point = true, use_cicp = true, extended_range = false
    ))]
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn icc_transform(
        &self,
        py: Python<'_>,
        profile: &Bound<'_, PyAny>,
        intent: &str,
        input_profile: Option<&Bound<'_, PyAny>>,
        black_point_compensation: bool,
        interpolation: &str,
        high_precision: bool,
        fixed_point: bool,
        use_cicp: bool,
        extended_range: bool,
    ) -> PyResult<Self> {
        let source_layout = self.layout();
        if source_layout.sample == SampleType::Signed
            || (source_layout.sample == SampleType::Integer && source_layout.depth == 32)
        {
            return Err(PyValueError::new_err(
                "icc_transform() takes unsigned integer or float samples",
            ));
        }
        let options = profile::options(
            intent,
            black_point_compensation,
            interpolation,
            high_precision,
            fixed_point,
            use_cicp,
            extended_range,
        )?;
        let target = Profile::of(profile)?;
        let given = input_profile.map(Profile::of).transpose()?;
        let embedded = self.icc.as_deref();
        let float_file = self.float_file();
        let to = target.inner.clone();
        self.transformed(py, &target, move |layout| {
            let source = match given {
                Some(source) => source.inner,
                None => match embedded {
                    Some(bytes) => icc::parse(bytes)?,
                    None => icc::assumed(layout.space, layout.cicp, float_file)?,
                },
            };
            icc::Pipeline::new(source, to, options).map(Arc::new)
        })
    }

    /// Whether the image has an alpha channel, as `vips` spells it.
    fn hasalpha(&self) -> bool {
        self.layout().alpha
    }

    /// Decodes the pixels now instead of on first use.
    fn load(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.loaded(slf.py())?;
        Ok(slf)
    }

    /// The decoded planes: one for interleaved and palette images, Y, U, V and
    /// any alpha for YUV.
    #[getter]
    fn planes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.loaded(py)?.planes.iter().map(|p| p.clone_ref(py)))
    }

    /// The brightest the file says it gets, in cd/m², for HDR files that say.
    #[getter]
    fn content_peak(&self) -> Option<f32> {
        self.origin.as_ref()?.segment.info.extra.content_peak
    }

    /// Bits per index the palette file stored: 1, 2, 4 or 8. None otherwise.
    #[getter]
    fn palette_bit_depth(&self) -> Option<u8> {
        if self.layout().space != Space::Palette {
            return None;
        }
        let bits = |origin: &Origin| origin.segment.info.extra.palette_bits;
        Some(self.origin.as_ref().and_then(bits).unwrap_or(8))
    }

    /// The `(entries, 3 or 4)` colour table of a "P" image.
    #[getter]
    fn palette(&self, py: Python<'_>) -> PyResult<Option<Py<Plane>>> {
        if self.layout().space != Space::Palette {
            return Ok(None);
        }
        Ok(self.loaded(py)?.palette.as_ref().map(|p| p.clone_ref(py)))
    }

    /// Every plane's samples, one after another.
    fn tobytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let planes = &self.loaded(py)?.planes;
        let length = planes.iter().map(|p| p.get().raster.data.len()).sum();
        PyBytes::new_with(py, length, |mut out| {
            for plane in planes {
                let data = &plane.get().raster.data;
                let (head, tail) = out.split_at_mut(data.len());
                head.copy_from_slice(data);
                out = tail;
            }
            Ok(())
        })
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let py = slf.py();
        let [plane] = slf.get().loaded(py)?.planes.as_slice() else {
            return Err(PyBufferError::new_err(
                "a YUV image is planar: use .planes or .convert()",
            ));
        };
        // SAFETY: the plane exports itself and becomes the view's owner.
        if unsafe { ffi::PyObject_GetBuffer(plane.as_ptr(), view, flags) } != 0 {
            return Err(PyErr::fetch(py));
        }
        Ok(())
    }

    /// NumPy only asks this when the buffer export failed, and would otherwise
    /// hide why behind an object array.
    #[pyo3(signature = (*_args, **_kwargs))]
    fn __array__(
        &self,
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        self.loaded(py)?;
        Err(PyTypeError::new_err(
            "a YUV image is planar: use .planes or .convert()",
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "<gambaran.Image {}x{} {} {}-bit frames={}>",
            self.width(),
            self.height(),
            self.mode(),
            self.bit_depth(),
            self.n_frames(),
        )
    }
}

fn source_of(source: &Bound<'_, PyAny>) -> PyResult<Source> {
    if let Ok(path) = source.extract::<PathBuf>() {
        return Ok(Source::from_path(path));
    }
    let buffer = PyBuffer::<u8>::get(source)
        .map_err(|_| PyTypeError::new_err("source must be a path or a bytes-like object"))?;
    Ok(Source::from_bytes(buffer.to_vec(source.py())?))
}

fn check_pixels(width: u32, height: u32, max_pixels: Option<u64>) -> PyResult<()> {
    if max_pixels.is_some_and(|limit| u64::from(width) * u64::from(height) > limit) {
        return Err(DecodeError::new_err(format!(
            "{width}x{height} is more pixels than max_pixels allows"
        )));
    }
    Ok(())
}

/// Slope, power, saturation and offset of a custom AgX look.
fn agx_look(look: &Bound<'_, PyDict>) -> PyResult<[[f32; 3]; 4]> {
    let mut values = [[1.0; 3], [1.0; 3], [1.0; 3], [0.0; 3]];
    for (key, value) in look.iter() {
        let at = match key.extract::<String>()?.as_str() {
            "slope" => 0,
            "power" => 1,
            "saturation" => 2,
            "offset" => 3,
            other => return Err(PyValueError::new_err(format!("unknown look key {other:?}"))),
        };
        values[at] = match value.extract::<f32>() {
            Ok(all) => [all; 3],
            Err(_) => value.extract::<(f32, f32, f32)>()?.into(),
        };
    }
    if !values.iter().flatten().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err("a look is made of numbers"));
    }
    Ok(values)
}

/// -1 is every core; otherwise the count itself.
fn thread_count(threads: i64) -> PyResult<NonZeroUsize> {
    if threads == -1 {
        let cores = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
        return Ok(cores.min(NonZeroUsize::new(threads::MAX).unwrap_or(NonZeroUsize::MIN)));
    }
    usize::try_from(threads)
        .ok()
        .and_then(NonZeroUsize::new)
        .filter(|count| count.get() <= threads::MAX)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "threads is -1 for every core, or 1 to {}",
                threads::MAX
            ))
        })
}

/// Opens an image from a path or bytes. Only the header is read.
///
/// `threads` is how many a decode of this image may use, -1 for every core.
/// Some formats are always single-threaded. `max_pixels` refuses a larger
/// picture before it is decoded, for input you do not trust. `allow_truncated`
/// keeps what a cut-off or damaged PNG still holds and leaves the rest zero, as
/// it does for the raw formats (farbfeld, binary netpbm, uncompressed BMP and
/// TGA); a cut-off JPEG decodes either way.
#[pyfunction]
#[pyo3(signature = (
    source, *, apply_orientation = true, threads = -1, max_pixels = None, allow_truncated = false
))]
fn open(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    apply_orientation: bool,
    threads: i64,
    max_pixels: Option<u64>,
    allow_truncated: bool,
) -> PyResult<Image> {
    let threads = thread_count(threads)?;
    let source = source_of(source)?;
    // The readers wrap every failure with the path; keep a missing or unreadable
    // file the OSError Python callers expect.
    if let Source::Path(path) = &source {
        std::fs::File::open(path)?;
    }
    let options = ProbeOptions {
        apply_rotation: apply_orientation,
        export_icc_profile: true,
        export_exif: true,
    };
    let mut segment = py
        .detach(|| {
            // The rate only matters to callers resampling onto a clock, which
            // this module does not: frames are read by their own index.
            gambaran_kerangka::decoder::probe_segment_source_with(
                source,
                Rate::from_fps(1000, 1),
                options,
            )
        })
        .map_err(error)?;
    // Only headers have been read, so nothing the size of the picture exists yet.
    check_pixels(segment.info.width, segment.info.height, max_pixels)?;
    segment.info.extra.max_pixels = max_pixels;
    segment.info.extra.allow_truncated = allow_truncated;
    if allow_truncated {
        py.detach(|| gambaran_kerangka::truncated::pad(&mut segment.info))
            .map_err(error)?;
    }
    Ok(Image::new(segment, 0, apply_orientation, threads))
}

#[pymodule(gil_used = false)]
fn _gambaran(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("DecodeError", module.py().get_type::<DecodeError>())?;
    module.add_class::<Plane>()?;
    module.add_class::<Image>()?;
    module.add_class::<Profile>()?;
    module.add_class::<gain::GainMap>()?;
    module.add_class::<Transform>()?;
    module.add_function(wrap_pyfunction!(open, module)?)?;
    edit::register(module)?;
    Ok(())
}
