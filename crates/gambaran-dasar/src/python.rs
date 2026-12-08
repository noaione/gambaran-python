//! Reading a `gambaran.Image` from another extension module.
//!
//! A `#[pyclass]` compiled into two extension modules is two different Python
//! types, so another project cannot downcast to gambaran's. It reads these
//! attributes instead and takes the pixels from the same object through the
//! buffer protocol, which borrows them without a copy:
//!
//! ```ignore
//! let layout: ImageLayout = image.extract()?;
//! let pixels = pyo3::buffer::PyBuffer::<u8>::get(&image)?;
//! ```

use pyo3::{exceptions::PyValueError, prelude::*, types::PyAnyMethods};

/// What the pixel buffer of a `gambaran.Image` holds.
///
/// The buffer is C-contiguous `height x width x channels` of `u8` for 8 bits,
/// `u16` with the value in the low bits from 9 to 16, and `f32` when `float`.
/// Palette and YUV images have no such buffer and are refused: the caller asks
/// for `image.convert()` first, or reads YUV planes through [`YuvLayout`].
#[derive(Clone, Debug)]
pub struct ImageLayout {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub bit_depth: u8,
    pub float: bool,
    /// "L", "LA", "F", "RGB", "RGBA", "CMYK" or "CMYKA".
    pub mode: String,
    pub icc_profile: Option<Vec<u8>>,
    pub exif: Option<Vec<u8>>,
}

impl<'a, 'py> FromPyObject<'a, 'py> for ImageLayout {
    type Error = PyErr;

    fn extract(image: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let layout = Self {
            width: image.getattr("width")?.extract()?,
            height: image.getattr("height")?.extract()?,
            channels: image.getattr("channels")?.extract()?,
            bit_depth: image.getattr("bit_depth")?.extract()?,
            float: image.getattr("is_float")?.extract()?,
            mode: image.getattr("mode")?.extract()?,
            icc_profile: image.getattr("icc_profile")?.extract()?,
            exif: image.getattr("exif")?.extract()?,
        };
        if !matches!(
            layout.mode.as_str(),
            "L" | "LA" | "F" | "RGB" | "RGBA" | "CMYK" | "CMYKA"
        ) {
            return Err(PyValueError::new_err(format!(
                "a {} image is not one interleaved buffer; call convert() first",
                layout.mode
            )));
        }
        Ok(layout)
    }
}

/// What the planes of a YUV `gambaran.Image` hold.
///
/// The pixels are in `image.planes`: Y, U, V and then alpha, each a
/// C-contiguous `height x width` buffer of `u8` for 8 bits and `u16` with the
/// value in the low bits above that. Every other mode is refused.
#[derive(Clone, Debug)]
pub struct YuvLayout {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub alpha: bool,
    /// "4:2:0", "4:2:2", "4:4:0" or "4:4:4".
    pub subsampling: String,
    /// See `Image.chroma_site`; `None` for 4:4:4.
    pub chroma_site: Option<(f64, f64)>,
    /// `(primaries, transfer, matrix, full_range)` as H.273 codes, if stated.
    pub cicp: Option<(u8, u8, u8, bool)>,
    pub icc_profile: Option<Vec<u8>>,
    pub exif: Option<Vec<u8>>,
}

impl<'a, 'py> FromPyObject<'a, 'py> for YuvLayout {
    type Error = PyErr;

    fn extract(image: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let mode: String = image.getattr("mode")?.extract()?;
        if !matches!(mode.as_str(), "YUV" | "YUVA") {
            return Err(PyValueError::new_err(format!(
                "a {mode} image has no YUV planes"
            )));
        }
        Ok(Self {
            width: image.getattr("width")?.extract()?,
            height: image.getattr("height")?.extract()?,
            bit_depth: image.getattr("bit_depth")?.extract()?,
            alpha: mode == "YUVA",
            subsampling: image.getattr("subsampling")?.extract()?,
            chroma_site: image.getattr("chroma_site")?.extract()?,
            cicp: image.getattr("cicp")?.extract()?,
            icc_profile: image.getattr("icc_profile")?.extract()?,
            exif: image.getattr("exif")?.extract()?,
        })
    }
}
