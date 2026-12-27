//! gambaran native module: open an image, read its header, decode on demand.

mod edit;
mod gain;
mod profile;

use std::{
    ffi::{CStr, c_int, c_void},
    num::NonZeroUsize,
    path::PathBuf,
    sync::Arc,
};

use gambaran::{
    self, Image as CoreImage, OpenOptions,
    convert::{Space, Target},
    family, icc, resize, tone,
};
use gambaran_dasar::{
    decoder::Source, error::ImgSeqError, pixel::SampleType, raster::Raster, threads,
};
use pyo3::{
    buffer::PyBuffer,
    create_exception,
    exceptions::{PyBufferError, PyException, PyIndexError, PyOSError, PyTypeError, PyValueError},
    ffi,
    prelude::*,
    types::{PyBytes, PyDict, PyTuple},
};

use crate::profile::{Profile, Transform};

create_exception!(
    gambaran,
    DecodeError,
    PyException,
    "Raised when an image cannot be read or decoded."
);

pub(crate) fn error(error: ImgSeqError) -> PyErr {
    match error {
        ImgSeqError::Io(error) => PyOSError::new_err(error),
        other => DecodeError::new_err(other.to_string()),
    }
}

/// One read-only array of decoded samples.
#[pyclass(frozen, module = "gambaran")]
struct Plane {
    raster: Arc<Raster>,
    shape: [ffi::Py_ssize_t; 3],
    strides: [ffi::Py_ssize_t; 3],
}

impl Plane {
    fn new(py: Python<'_>, raster: Arc<Raster>) -> PyResult<Py<Self>> {
        let size = |value: usize| value as ffi::Py_ssize_t;
        let sample = size(usize::from(raster.bit_depth).div_ceil(8));
        let sample = if raster.float { 4 } else { sample };
        let (height, width, channels) = (
            size(raster.height as usize),
            size(raster.width as usize),
            size(raster.channels),
        );
        let row_stride = width
            .checked_mul(channels)
            .and_then(|n| n.checked_mul(sample))
            .ok_or_else(|| PyValueError::new_err("image strides overflow"))?;
        Py::new(
            py,
            Self {
                shape: [height, width, channels],
                strides: [row_stride, channels * sample, sample],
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

/// An opened image, one frame of an animation, or one made from other pixels.
#[pyclass(frozen, module = "gambaran")]
pub struct Image {
    pub(crate) inner: CoreImage,
}

impl Image {
    pub(crate) fn core(&self) -> &CoreImage {
        &self.inner
    }

    pub(crate) fn from_core(inner: CoreImage) -> Self {
        Self { inner }
    }
}

/// Width in pixels, after orientation.
#[allow(clippy::missing_errors_doc)]
#[pymethods]
impl Image {
    #[getter]
    fn width(&self) -> u32 {
        self.core().width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.core().height()
    }

    #[getter]
    fn size(&self) -> (u32, u32) {
        self.core().size()
    }

    #[getter]
    fn mode(&self) -> &'static str {
        self.core().mode()
    }

    #[getter]
    fn channels(&self) -> usize {
        self.core().channels()
    }

    #[getter]
    fn subsampling(&self) -> Option<&'static str> {
        self.core().subsampling()
    }

    #[getter]
    fn chroma_site(&self) -> Option<(f64, f64)> {
        self.core().chroma_site()
    }

    #[getter]
    fn cicp(&self) -> PyResult<Option<(u8, u8, u8, bool)>> {
        Ok(self
            .core()
            .cicp()
            .map_err(error)?
            .map(|c| (c.primaries, c.transfer, c.matrix, c.full_range)))
    }

    #[getter]
    fn bit_depth(&self) -> u8 {
        self.core().bit_depth()
    }

    #[getter]
    fn is_float(&self) -> bool {
        self.core().is_float()
    }

    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.core()
            .icc_profile()
            .map(|bytes| PyBytes::new(py, bytes.as_ref()))
    }

    #[getter]
    fn profile(&self) -> PyResult<Option<Profile>> {
        self.core()
            .profile()
            .map_err(error)
            .map(|profile| profile.map(Profile::from_core))
    }

    fn with_profile(&self, profile: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let profile = profile.map(Profile::of).transpose()?;
        if let Some(profile) = &profile {
            let space = icc::space_of(&profile.inner.inner).map_err(error)?;
            if family(space) != family(self.core().layout().space) {
                return Err(PyValueError::new_err(
                    "the profile is for another kind of pixels than the image holds",
                ));
            }
        }
        self.core()
            .with_profile(profile.as_ref().map(|p| &p.inner))
            .map(Self::from_core)
            .map_err(error)
    }

    #[getter]
    fn exif<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.core()
            .exif()
            .map(|exif| PyBytes::new(py, exif.as_slice()))
    }

    #[getter]
    fn dpi(&self) -> Option<(f64, f64)> {
        self.core().dpi()
    }

    #[getter]
    fn orientation(&self) -> u8 {
        self.core().orientation()
    }

    #[getter]
    fn n_frames(&self) -> usize {
        self.core().n_frames()
    }

    #[getter]
    fn is_animated(&self) -> bool {
        self.core().is_animated()
    }

    #[getter]
    fn loop_count(&self) -> Option<u32> {
        self.core().loop_count()
    }

    #[getter]
    fn duration(&self) -> Option<f64> {
        self.core().duration()
    }

    /// Frame or page `index` of the image, as an image of its own.
    fn frame(&self, index: usize) -> PyResult<Self> {
        if index >= self.core().n_frames() {
            return Err(PyIndexError::new_err("frame index out of range"));
        }
        self.core().frame(index).map(Self::from_core).map_err(error)
    }

    /// A new image holding these pixels as `mode`, or as gray or RGB(A).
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
        let made = py.detach(|| self.core().convert(target)).map_err(error)?;
        Ok(Self::from_core(made))
    }

    /// A new image of `size` or `scale` times this one.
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
        let options = self
            .core()
            .resize_options(kernel, linear)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        check_size(to)?;
        let made = py
            .detach(|| self.core().resize(to, options))
            .map_err(error)?;
        Ok(Self::from_core(made))
    }

    /// A smaller copy that fits inside `size`, as gray or RGB. Never enlarges.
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
        let options = self
            .core()
            .resize_options(kernel, linear)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let made = py
            .detach(|| self.core().thumbnail(size, options, crop))
            .map_err(error)?;
        Ok(Self::from_core(made))
    }

    /// HDR (PQ, HLG or linear float) brought into an SDR `profile`.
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
            None => Profile::builtin("srgb")?,
        };
        if icc::space_of(&target.inner.inner).map_err(error)? != Space::Rgb {
            return Err(PyValueError::new_err(
                "tonemap() needs an RGB target profile",
            ));
        }
        let given = input_profile.map(Profile::of).transpose()?;
        let content_peak = content_peak
            .or_else(|| self.core().content_peak())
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
        let layout = self.core().layout();
        if layout.sample == SampleType::Signed
            || (layout.sample == SampleType::Integer && layout.depth == 32)
        {
            return Err(PyValueError::new_err(
                "tonemap() takes unsigned integer or float samples",
            ));
        }
        let settings = tone::Settings {
            method,
            space,
            look,
            content_peak,
            display_peak,
            exposure,
        };
        let made = py
            .detach(|| {
                self.core()
                    .tonemap(&target.inner, given.as_ref().map(|p| &p.inner), settings)
            })
            .map_err(error)?;
        Ok(Self::from_core(made))
    }

    /// A new image with these pixels moved into another ICC `profile`.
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
        let source_layout = self.core().layout();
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
        let made = py
            .detach(|| {
                self.core()
                    .icc_transform(&target.inner, given.as_ref().map(|p| &p.inner), options)
            })
            .map_err(error)?;
        Ok(Self::from_core(made))
    }

    fn hasalpha(&self) -> bool {
        self.core().has_alpha()
    }

    fn load(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.core().load().map_err(error)?;
        Ok(slf)
    }

    #[getter]
    fn planes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let (_, planes, _) = self.core().plane_handles().map_err(error)?;
        let planes = planes
            .into_iter()
            .map(|plane| Plane::new(py, plane))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, planes)
    }

    #[getter]
    fn content_peak(&self) -> Option<f32> {
        self.core().content_peak()
    }

    #[getter]
    fn palette_bit_depth(&self) -> Option<u8> {
        self.core().palette_bit_depth()
    }

    #[getter]
    fn palette(&self, py: Python<'_>) -> PyResult<Option<Py<Plane>>> {
        self.core()
            .palette()
            .map_err(error)?
            .map(|table| Plane::new(py, table))
            .transpose()
    }

    fn tobytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.core().tobytes().map_err(error)?))
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let py = slf.py();
        let (_, planes, _) = slf.get().core().plane_handles().map_err(error)?;
        let [plane] = planes.as_slice() else {
            return Err(PyBufferError::new_err(
                "a YUV image is planar: use .planes or .convert()",
            ));
        };
        let plane = Plane::new(py, Arc::clone(plane))?;
        // SAFETY: the plane exports itself and becomes the view's owner.
        if unsafe { ffi::PyObject_GetBuffer(plane.as_ptr(), view, flags) } != 0 {
            return Err(PyErr::fetch(py));
        }
        Ok(())
    }

    #[pyo3(signature = (*_args, **_kwargs))]
    fn __array__(
        &self,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        self.core().load().map_err(error)?;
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

/// Opens an image from a path or bytes. Only the header is read.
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
    let options = OpenOptions {
        apply_orientation,
        threads,
        max_pixels,
        allow_truncated,
    };
    py.detach(|| gambaran::open(source, options))
        .map(Image::from_core)
        .map_err(error)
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
