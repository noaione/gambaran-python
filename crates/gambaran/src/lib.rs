//! gambaran native module: open an image, read its header, decode on demand.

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
};
use pyo3::{
    buffer::PyBuffer,
    create_exception,
    exceptions::{PyBufferError, PyException, PyIndexError, PyOSError, PyTypeError},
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

/// What the pixels of an image hold.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Interleaved gray or RGB, with any alpha last.
    Direct,
    Palette,
    Cmyk,
    Yuv,
}

struct Loaded {
    planes: Vec<Py<Plane>>,
    palette: Option<Py<Plane>>,
    cicp: Option<Cicp>,
}

/// An opened image, or one frame of an animation. Pixels are decoded on first
/// use and never change afterwards.
#[pyclass(frozen, module = "gambaran")]
struct Image {
    segment: Segment,
    index: usize,
    /// Whether the file's orientation was asked for.
    upright: bool,
    /// What [`Image::convert`] asked for: gray or RGB, as `float32` if true.
    converted: Option<bool>,
    loaded: OnceLock<Loaded>,
}

impl Image {
    fn new(segment: Segment, index: usize, upright: bool, converted: Option<bool>) -> Self {
        Self {
            segment,
            index,
            upright,
            converted,
            loaded: OnceLock::new(),
        }
    }

    fn kind(&self) -> Kind {
        let info = &self.segment.info;
        if self.converted.is_some() {
            Kind::Direct
        } else if matches!(
            info.original_color_type,
            SourceColorType::Cmyk8 | SourceColorType::Cmyk16
        ) {
            Kind::Cmyk
        } else if info.original_color_type == SourceColorType::Palette && !self.segment.animated {
            // Animation frames are composed, and the canvas has no palette.
            Kind::Palette
        } else if info.format.color_family() == ColorFamily::Yuv {
            Kind::Yuv
        } else {
            Kind::Direct
        }
    }

    fn alpha(&self) -> bool {
        alpha_channel(self.segment.info.color_type).is_some()
    }

    fn count(&self) -> usize {
        let alpha = usize::from(self.alpha());
        match self.kind() {
            Kind::Palette => 1,
            Kind::Cmyk => 4 + alpha,
            Kind::Yuv => 3 + alpha,
            Kind::Direct if self.segment.info.format.color_family() == ColorFamily::Gray => {
                1 + alpha
            }
            Kind::Direct => 3 + alpha,
        }
    }

    fn decode(&self) -> Result<Picture, ImgSeqError> {
        let info = &self.segment.info;
        let kind = self.kind();
        let demand = if matches!(kind, Kind::Palette | Kind::Cmyk) {
            Demand::RAW
        } else {
            Demand::ALL
        };
        let decoded = match self.segment.decoder() {
            Some(decoder) => decoder.presentation(self.index)?,
            None => gambaran_kerangka::decode(info, demand)?,
        };
        let picture = if let Some(float32) = self.converted {
            let mut raster = Raster::from_decoded(decoded, info.cicp, info.chroma_location)?;
            if float32 {
                raster = raster.into_float()?;
            }
            Picture {
                planes: vec![raster],
                palette: None,
                cicp: None,
            }
        } else {
            Picture::native(decoded, info.cicp, info.chroma_location)?
        };
        // The header is what the caller has already been told.
        let planes = if kind == Kind::Yuv { self.count() } else { 1 };
        let matches = picture.planes.len() == planes
            && picture.palette.is_some() == (kind == Kind::Palette)
            && picture.planes.first().is_some_and(|first| {
                (first.width, first.height) == self.segment.output_size()
                    && (kind == Kind::Yuv || first.channels == self.count())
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
        let picture = py.detach(|| self.decode()).map_err(error)?;
        let loaded = Loaded {
            planes: picture
                .planes
                .into_iter()
                .map(|plane| Plane::new(py, plane))
                .collect::<PyResult<_>>()?,
            palette: picture
                .palette
                .map(|palette| Plane::new(py, palette))
                .transpose()?,
            cicp: picture.cicp,
        };
        Ok(self.loaded.get_or_init(|| loaded))
    }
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

    /// "L", "LA", "RGB", "RGBA", "P", "CMYK", "CMYKA", "YUV" or "YUVA".
    #[getter]
    fn mode(&self) -> &'static str {
        let alpha = self.alpha();
        match self.kind() {
            Kind::Palette => "P",
            Kind::Cmyk if alpha => "CMYKA",
            Kind::Cmyk => "CMYK",
            Kind::Yuv if alpha => "YUVA",
            Kind::Yuv => "YUV",
            Kind::Direct => ["L", "LA", "RGB", "RGBA"][self.count() - 1],
        }
    }

    #[getter]
    fn channels(&self) -> usize {
        self.count()
    }

    /// "4:2:0", "4:2:2", "4:4:0" or "4:4:4" for YUV, otherwise None.
    #[getter]
    fn subsampling(&self) -> Option<&'static str> {
        if self.kind() != Kind::Yuv {
            return None;
        }
        let info = &self.segment.info;
        let (mut across, mut down) = native_subsampling(info.format, info.width, info.height);
        if info.transform.transposes() {
            (across, down) = (down, across);
        }
        Some(match (across, down) {
            (1, 1) => "4:2:0",
            (1, 0) => "4:2:2",
            (0, 1) => "4:4:0",
            _ => "4:4:4",
        })
    }

    /// `(primaries, transfer, matrix, full_range)` as H.273 codes, if stated.
    /// Some HEIC files state it only in the stream, which decodes the image.
    #[getter]
    fn cicp(&self, py: Python<'_>) -> PyResult<Option<(u8, u8, u8, bool)>> {
        let mut cicp = self.segment.info.cicp;
        if self.kind() == Kind::Yuv && cicp.is_none() {
            cicp = self.loaded(py)?.cicp;
        }
        Ok(cicp.map(|c| (c.primaries, c.transfer, c.matrix, c.full_range)))
    }

    /// Bits per sample; above 8 the samples are 16-bit with the value low.
    #[getter]
    fn bit_depth(&self) -> u8 {
        if self.converted == Some(true) {
            return 32;
        }
        match self.kind() {
            Kind::Palette => 8,
            _ => self.segment.info.format.bits_per_sample() as u8,
        }
    }

    #[getter]
    fn is_float(&self) -> bool {
        self.converted == Some(true) || self.segment.info.format.sample_type() == SampleType::Float
    }

    /// The embedded ICC profile, if it describes these pixels. Not applied.
    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        let info = &self.segment.info;
        // A CMYK profile says nothing true about the RGB made from those inks.
        let converted_inks = self.converted.is_some()
            && matches!(
                info.original_color_type,
                SourceColorType::Cmyk8 | SourceColorType::Cmyk16
            );
        let profile = info.icc_profile.as_ref().filter(|_| !converted_inks)?;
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

    #[getter]
    fn n_frames(&self) -> usize {
        self.segment.presentations.len()
    }

    #[getter]
    fn is_animated(&self) -> bool {
        self.segment.animated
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
    fn frame(&self, index: usize) -> PyResult<Self> {
        if index >= self.n_frames() {
            return Err(PyIndexError::new_err("frame index out of range"));
        }
        Ok(Self::new(
            self.segment.clone(),
            index,
            self.upright,
            self.converted,
        ))
    }

    /// This frame as interleaved "L", "LA", "RGB" or "RGBA".
    ///
    /// With `float32` the samples are floats and integer white is 1.0. CMYK is
    /// converted without its profile.
    #[pyo3(signature = (*, float32 = false))]
    fn convert(&self, float32: bool) -> Self {
        // shortcut: decodes again rather than converting what is loaded, add
        // that when convert() after load() shows up in a profile.
        Self::new(
            self.segment.clone(),
            self.index,
            self.upright,
            Some(float32),
        )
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
        if self.kind() != Kind::Palette {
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

/// Opens an image from a path or bytes. Only the header is read.
#[pyfunction]
#[pyo3(signature = (source, *, apply_orientation = true))]
fn open(py: Python<'_>, source: &Bound<'_, PyAny>, apply_orientation: bool) -> PyResult<Image> {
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
    Ok(Image::new(segment, 0, apply_orientation, None))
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
