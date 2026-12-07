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
/// for `image.convert()` first.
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
