//! gambaran native module: open an image, read its header, decode on demand.

mod convert;

use std::num::NonZeroUsize;
use std::{
    ffi::{CStr, c_int, c_void},
    path::PathBuf,
    sync::OnceLock,
};

use gambaran_dasar::{
    animation::{Rate, Segment},
    color::Cicp,
    decoder::{Demand, ProbeOptions, Source},
    error::ImgSeqError,
    exif::reset_orientation,
    layout::SourceColorType,
    pixel::{ColorFamily, SampleType, alpha_channel},
    raster::{Picture, Raster, native_subsampling},
    threads,
};

use crate::convert::{Layout, Space, Target};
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
        let format: &CStr = match (raster.float, raster.bit_depth) {
            (true, _) => c"f",
            (false, ..=8) => c"B",
            (false, _) => c"H",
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

/// An opened image, one frame of an animation, or the result of a conversion.
/// Pixels are decoded on first use and never change afterwards.
#[pyclass(frozen, module = "gambaran")]
struct Image {
    segment: Segment,
    index: usize,
    /// Whether the file's orientation was asked for.
    upright: bool,
    /// Threads a decode of this image may use.
    threads: NonZeroUsize,
    /// What a converted image holds; its pixels are loaded from the start.
    converted: Option<Layout>,
    loaded: OnceLock<Loaded>,
}

impl Image {
    fn new(segment: Segment, index: usize, upright: bool, threads: NonZeroUsize) -> Self {
        Self {
            segment,
            index,
            upright,
            threads,
            converted: None,
            loaded: OnceLock::new(),
        }
    }

    /// What the file holds, as its header states it.
    fn file_layout(&self) -> Layout {
        let info = &self.segment.info;
        let space = if is_cmyk(info.original_color_type) {
            Space::Cmyk
        } else if info.original_color_type == SourceColorType::Palette && !self.segment.animated {
            // Animation frames are composed, and the canvas has no palette.
            Space::Palette
        } else {
            match info.format.color_family() {
                ColorFamily::Yuv => Space::Yuv,
                ColorFamily::Gray => Space::Gray,
                ColorFamily::Rgb => Space::Rgb,
            }
        };
        let float = info.format.sample_type() == SampleType::Float;
        let depth = match space {
            Space::Palette => 8,
            _ if float => 32,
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
            sub,
            cicp: info.cicp,
            site: (0.0, 0.5),
        }
    }

    fn layout(&self) -> Layout {
        self.converted.unwrap_or_else(|| self.file_layout())
    }

    fn count(&self) -> usize {
        let layout = self.layout();
        let colour = match layout.space {
            Space::Palette => return 1,
            Space::Gray => 1,
            Space::Rgb | Space::Yuv => 3,
            Space::Cmyk => 4,
        };
        colour + usize::from(layout.alpha)
    }

    fn decode(&self) -> Result<Picture, ImgSeqError> {
        let info = &self.segment.info;
        let space = self.file_layout().space;
        let demand = if matches!(space, Space::Palette | Space::Cmyk) {
            Demand::RAW
        } else {
            Demand::ALL
        };
        let decoded = match self.segment.decoder() {
            Some(decoder) => decoder.presentation(self.index)?,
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
                (first.width, first.height) == self.segment.output_size()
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
    let (space, alpha) = match mode {
        None => (None, None),
        Some("L") => (Some(Space::Gray), Some(false)),
        Some("LA") => (Some(Space::Gray), Some(true)),
        Some("F") => (Some(Space::Gray), Some(false)),
        Some("RGB") => (Some(Space::Rgb), Some(false)),
        Some("RGBA") => (Some(Space::Rgb), Some(true)),
        Some("CMYK") => (Some(Space::Cmyk), Some(false)),
        Some("CMYKA") => (Some(Space::Cmyk), Some(true)),
        Some("YUV") => (Some(Space::Yuv), Some(false)),
        Some("YUVA") => (Some(Space::Yuv), Some(true)),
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
    let bit_depth = match (mode, bit_depth) {
        (Some("F"), None | Some(32)) => Some(32),
        (Some("F"), _) => return invalid("mode F is always 32-bit float".into()),
        (_, depth) => depth,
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
        depth: bit_depth,
        sub,
        matrix,
        full_range,
    })
}

#[pymethods]
impl Image {
    /// Width in pixels, after orientation.
    #[getter]
    fn width(&self) -> u32 {
        self.segment.output_size().0
    }

    /// Height in pixels, after orientation.
    #[getter]
    fn height(&self) -> u32 {
        self.segment.output_size().1
    }

    #[getter]
    fn size(&self) -> (u32, u32) {
        self.segment.output_size()
    }

    /// "L", "LA", "F", "RGB", "RGBA", "P", "CMYK", "CMYKA", "YUV" or "YUVA".
    #[getter]
    fn mode(&self) -> &'static str {
        let layout = self.layout();
        match (layout.space, layout.alpha) {
            (Space::Palette, _) => "P",
            (Space::Gray, false) if layout.depth == 32 => "F",
            (Space::Gray, false) => "L",
            (Space::Gray, true) => "LA",
            (Space::Rgb, false) => "RGB",
            (Space::Rgb, true) => "RGBA",
            (Space::Cmyk, false) => "CMYK",
            (Space::Cmyk, true) => "CMYKA",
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

    /// Bits per sample; 9 to 16 are 16-bit with the value low, 32 is float.
    #[getter]
    fn bit_depth(&self) -> u8 {
        self.layout().depth
    }

    #[getter]
    fn is_float(&self) -> bool {
        self.layout().depth == 32
    }

    /// The embedded ICC profile, if it describes these pixels. Not applied.
    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        let info = &self.segment.info;
        // A profile is for gray, RGB or inks, and says nothing true about
        // pixels converted from one of those into another.
        let family = |space| match space {
            Space::Gray => Space::Gray,
            Space::Cmyk => Space::Cmyk,
            _ => Space::Rgb,
        };
        let original = family(self.file_layout().space);
        let kept = family(self.layout().space) == original;
        let profile = info.icc_profile.as_ref().filter(|_| kept)?;
        Some(PyBytes::new(py, profile))
    }

    /// EXIF, with the orientation tag reset when the pixels are already upright.
    #[getter]
    fn exif<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        let mut exif = self.segment.info.exif.as_ref()?.to_vec();
        if self.upright {
            reset_orientation(&mut exif);
        }
        Some(PyBytes::new(py, &exif))
    }

    #[getter]
    fn dpi(&self) -> Option<(f64, f64)> {
        self.segment.info.dpi
    }

    /// The EXIF orientation code the file states (1 is upright).
    #[getter]
    fn orientation(&self) -> u8 {
        self.segment.info.orientation.to_exif()
    }

    /// A converted image is the one frame it was made from.
    #[getter]
    fn n_frames(&self) -> usize {
        match self.converted {
            Some(_) => 1,
            None => self.segment.presentations.len(),
        }
    }

    #[getter]
    fn is_animated(&self) -> bool {
        self.converted.is_none() && self.segment.animated
    }

    /// Times an animation repeats (0 is forever), if the file says.
    #[getter]
    fn loop_count(&self) -> Option<u32> {
        self.segment.loop_count
    }

    /// Seconds this frame is shown, or None for a still image.
    #[getter]
    fn duration(&self) -> Option<f64> {
        let ticks = self.segment.presentations.get(self.index)?.duration?;
        let rate = self.segment.rate;
        Some(ticks as f64 * rate.den as f64 / rate.num as f64)
    }

    /// Frame `index` of the image, as an image of its own.
    fn frame(slf: Bound<'_, Self>, index: usize) -> PyResult<Bound<'_, Self>> {
        let image = slf.get();
        if index >= image.n_frames() {
            return Err(PyIndexError::new_err("frame index out of range"));
        }
        if image.converted.is_some() {
            return Ok(slf);
        }
        Bound::new(
            slf.py(),
            Self::new(image.segment.clone(), index, image.upright, image.threads),
        )
    }

    /// A new image holding these pixels as `mode`, or as gray or RGB(A).
    ///
    /// What is not given is kept from this image. `bit_depth=32` is float.
    /// `subsampling` ("4:2:0", "4:2:2", "4:4:4"), `matrix` ("bt601", "bt709",
    /// "bt2020") and `full_range` are for "YUV" and "YUVA"; an odd size stays
    /// 4:4:4. CMYK is converted without a profile.
    #[pyo3(signature = (mode = None, *, bit_depth = None, subsampling = None, matrix = None, full_range = None))]
    fn convert(
        &self,
        py: Python<'_>,
        mode: Option<&str>,
        bit_depth: Option<u8>,
        subsampling: Option<&str>,
        matrix: Option<&str>,
        full_range: Option<bool>,
    ) -> PyResult<Self> {
        let target = target_of(mode, bit_depth, subsampling, matrix, full_range)?;
        let loaded = self.loaded(py)?;
        let layout = Layout {
            cicp: loaded.cicp.or(self.layout().cicp),
            site: loaded.site,
            ..self.layout()
        };
        let planes: Vec<&Raster> = loaded.planes.iter().map(|p| &p.get().raster).collect();
        let palette = loaded.palette.as_ref().map(|p| &p.get().raster);
        let (layout, planes) = py
            .detach(|| convert::convert(layout, &planes, palette, target))
            .map_err(error)?;
        let loaded = Loaded::new(py, planes, None, layout.cicp, layout.site)?;
        Ok(Self {
            segment: self.segment.clone(),
            index: self.index,
            upright: self.upright,
            threads: self.threads,
            converted: Some(layout),
            loaded: OnceLock::from(loaded),
        })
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
/// Some formats are always single-threaded.
#[pyfunction]
#[pyo3(signature = (source, *, apply_orientation = true, threads = -1))]
fn open(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    apply_orientation: bool,
    threads: i64,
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
    let segment = py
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
    Ok(Image::new(segment, 0, apply_orientation, threads))
}

#[pymodule(gil_used = false)]
fn _gambaran(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("DecodeError", module.py().get_type::<DecodeError>())?;
    module.add_class::<Plane>()?;
    module.add_class::<Image>()?;
    module.add_function(wrap_pyfunction!(open, module)?)?;
    Ok(())
}
