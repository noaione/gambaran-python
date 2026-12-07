//! gambaran native module: open an image, read its header, decode on demand.

use std::{
    ffi::{CStr, c_int, c_void},
    path::PathBuf,
    sync::OnceLock,
};

use gambaran_dasar::{
    animation::{Rate, Segment},
    decoder::{Demand, ProbeOptions, Source},
    error::ImgSeqError,
    pixel::{ColorFamily, SampleType, alpha_channel},
    raster::Raster,
};
use pyo3::{
    buffer::PyBuffer,
    create_exception,
    exceptions::{PyBufferError, PyException, PyIndexError, PyOSError, PyTypeError},
    ffi,
    prelude::*,
    types::PyBytes,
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

/// The decoded pixels, with the shape the buffer protocol points at.
struct Loaded {
    raster: Raster,
    shape: [ffi::Py_ssize_t; 3],
    strides: [ffi::Py_ssize_t; 3],
}

/// An opened image, or one frame of an animation. Pixels are decoded on first
/// use and never change afterwards.
#[pyclass(frozen, module = "gambaran")]
struct Image {
    segment: Segment,
    index: usize,
    loaded: OnceLock<Loaded>,
}

impl Image {
    fn new(segment: Segment, index: usize) -> Self {
        Self {
            segment,
            index,
            loaded: OnceLock::new(),
        }
    }

    fn decode(&self) -> Result<Loaded, ImgSeqError> {
        let info = &self.segment.info;
        let decoded = match self.segment.decoder() {
            Some(decoder) => decoder.presentation(self.index)?,
            None => gambaran_kerangka::decode(info, Demand::ALL)?,
        };
        let raster = Raster::from_decoded(decoded, info.cicp)?;
        // The header is what the caller has already been told.
        let (width, height) = self.segment.output_size();
        if (raster.width, raster.height) != (width, height) || raster.channels != self.count() {
            return Err(ImgSeqError::new(format!(
                "image '{}' decoded as {}x{} with {} channels, not what its header states",
                info.label_path().display(),
                raster.width,
                raster.height,
                raster.channels,
            )));
        }
        let sample =
            raster.data.len() / (width as usize * height as usize * raster.channels).max(1);
        let (height, width, channels) = (
            raster.height as ffi::Py_ssize_t,
            raster.width as ffi::Py_ssize_t,
            raster.channels as ffi::Py_ssize_t,
        );
        let sample = sample as ffi::Py_ssize_t;
        Ok(Loaded {
            shape: [height, width, channels],
            strides: [width * channels * sample, channels * sample, sample],
            raster,
        })
    }

    fn loaded(&self, py: Python<'_>) -> PyResult<&Loaded> {
        if let Some(loaded) = self.loaded.get() {
            return Ok(loaded);
        }
        let loaded = py.detach(|| self.decode()).map_err(error)?;
        Ok(self.loaded.get_or_init(|| loaded))
    }

    fn count(&self) -> usize {
        let info = &self.segment.info;
        let colour = if info.format.color_family() == ColorFamily::Gray {
            1
        } else {
            3
        };
        colour + usize::from(alpha_channel(info.color_type).is_some())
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

    /// "L", "LA", "RGB" or "RGBA". CMYK and YUV files are converted to RGB.
    #[getter]
    fn mode(&self) -> &'static str {
        ["L", "LA", "RGB", "RGBA"][self.count() - 1]
    }

    #[getter]
    fn channels(&self) -> usize {
        self.count()
    }

    /// Bits per sample; above 8 the samples are 16-bit with the value low.
    #[getter]
    fn bit_depth(&self) -> u8 {
        self.segment.info.format.bits_per_sample() as u8
    }

    #[getter]
    fn is_float(&self) -> bool {
        self.segment.info.format.sample_type() == SampleType::Float
    }

    /// The embedded ICC profile. It is not applied to the pixels.
    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        let profile = self.segment.info.icc_profile.as_ref()?;
        Some(PyBytes::new(py, profile))
    }

    #[getter]
    fn exif<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        let exif = self.segment.info.exif.as_ref()?;
        Some(PyBytes::new(py, exif))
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
        Ok(Self::new(self.segment.clone(), index))
    }

    /// Decodes the pixels now instead of on first use.
    fn load(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.loaded(slf.py())?;
        Ok(slf)
    }

    fn tobytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.loaded(py)?.raster.data))
    }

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
        let loaded = slf.get().loaded(slf.py())?;
        let raster = &loaded.raster;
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
            (*view).itemsize = loaded.strides[2];
            (*view).format = if flags & ffi::PyBUF_FORMAT == ffi::PyBUF_FORMAT {
                format.as_ptr().cast_mut()
            } else {
                std::ptr::null_mut()
            };
            // Gray is two dimensional, the way NumPy and Pillow shape it.
            (*view).ndim = if raster.channels == 1 { 2 } else { 3 };
            (*view).shape = loaded.shape.as_ptr().cast_mut();
            (*view).strides = loaded.strides.as_ptr().cast_mut();
            (*view).suboffsets = std::ptr::null_mut();
            (*view).internal = std::ptr::null_mut();
        }
        Ok(())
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
    Ok(Image::new(segment, 0))
}

#[pymodule(gil_used = false)]
fn _gambaran(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("DecodeError", module.py().get_type::<DecodeError>())?;
    module.add_class::<Image>()?;
    module.add_function(wrap_pyfunction!(open, module)?)?;
    Ok(())
}
