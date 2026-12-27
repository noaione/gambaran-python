//! Python wrapper for gain maps.

use gambaran::gain::GainMap as CoreGainMap;
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::{Image, error};

/// The gain map of an image.
#[pyclass(frozen, module = "gambaran")]
pub struct GainMap {
    inner: CoreGainMap,
}

fn three([r, g, b]: [f32; 3]) -> (f32, f32, f32) {
    (r, g, b)
}

#[pymethods]
impl GainMap {
    #[getter]
    fn image(&self, py: Python<'_>) -> PyResult<Py<Image>> {
        Py::new(py, Image::from_core(self.inner.image.clone()))
    }

    #[getter]
    fn min(&self) -> (f32, f32, f32) {
        three(self.inner.min)
    }

    #[getter]
    fn max(&self) -> (f32, f32, f32) {
        three(self.inner.max)
    }

    #[getter]
    fn gamma(&self) -> (f32, f32, f32) {
        three(self.inner.gamma)
    }

    #[getter]
    fn offset_base(&self) -> (f32, f32, f32) {
        three(self.inner.offset_base)
    }

    #[getter]
    fn offset_alternate(&self) -> (f32, f32, f32) {
        three(self.inner.offset_alternate)
    }

    #[getter]
    fn headroom_base(&self) -> f32 {
        self.inner.headroom_base
    }

    #[getter]
    fn headroom_alternate(&self) -> f32 {
        self.inner.headroom_alternate
    }

    #[getter]
    fn use_base_colour(&self) -> bool {
        self.inner.use_base_colour
    }
}

#[pymethods]
impl Image {
    /// The gain map the file carries, or None.
    #[getter]
    fn gain_map(&self) -> PyResult<Option<GainMap>> {
        self.core()
            .gain_map()
            .map_err(error)
            .map(|found| found.map(|inner| GainMap { inner }))
    }

    /// The picture with its gain map applied.
    #[pyo3(signature = (headroom = None))]
    fn apply_gain_map(&self, py: Python<'_>, headroom: Option<f32>) -> PyResult<Self> {
        if headroom.is_some_and(|h| !(h.is_finite() && h >= 1.0)) {
            return Err(PyValueError::new_err("headroom is 1.0 (SDR) or more"));
        }
        let core = self.core();
        match py.detach(|| core.apply_gain_map(headroom)) {
            Ok(inner) => Ok(Self::from_core(inner)),
            Err(error) if error.to_string().contains("no gain map") => {
                Err(PyValueError::new_err("the image has no gain map"))
            }
            Err(error) => Err(crate::error(error)),
        }
    }
}
