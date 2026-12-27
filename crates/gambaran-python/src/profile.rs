//! Python wrapper for the pure profile and transform types.

use std::sync::Arc;

use gambaran::{
    icc,
    profile::{CurveSpec, CurveView, Parts, PrimariesSpec, Profile as CoreProfile, WhitePointSpec},
};
use moxcms::{InterpolationMethod, RenderingIntent};
use pyo3::{
    IntoPyObjectExt,
    buffer::PyBuffer,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyTuple},
};

type Pair = (f64, f64);
type Curves = (Py<PyAny>, Py<PyAny>, Py<PyAny>);

fn invalid(message: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(message.to_string())
}

fn rounded_pair((x, y): Pair) -> Pair {
    let short = |v: f64| (v * 1e4).round() / 1e4;
    (short(x), short(y))
}

fn primaries_spec(value: &Bound<'_, PyAny>) -> PyResult<PrimariesSpec> {
    if let Ok(name) = value.extract::<String>() {
        return Ok(PrimariesSpec::Named(name));
    }
    let [red, green, blue]: [Pair; 3] = value.extract()?;
    Ok(PrimariesSpec::Pairs([red, green, blue]))
}

fn white_spec(value: &Bound<'_, PyAny>) -> PyResult<WhitePointSpec> {
    match value.extract::<String>() {
        Ok(name) => Ok(WhitePointSpec::Named(name)),
        Err(_) => Ok(WhitePointSpec::Pair(value.extract()?)),
    }
}

fn curve_spec(value: &Bound<'_, PyAny>) -> PyResult<CurveSpec> {
    if let Ok(name) = value.extract::<String>() {
        return Ok(CurveSpec::Name(name));
    }
    if let Ok(gamma) = value.extract::<f32>() {
        return Ok(CurveSpec::Gamma(gamma));
    }
    let values: Vec<f32> = value.extract()?;
    Ok(CurveSpec::Table(values))
}

fn transfers_spec(value: &Bound<'_, PyAny>) -> PyResult<[CurveSpec; 3]> {
    let [red, green, blue]: [Bound<'_, PyAny>; 3] = value.extract()?;
    Ok([curve_spec(&red)?, curve_spec(&green)?, curve_spec(&blue)?])
}

fn curve_view_to_py(py: Python<'_>, view: CurveView) -> PyResult<Py<PyAny>> {
    match view {
        CurveView::Gamma(gamma) => gamma.into_py_any(py),
        CurveView::Named(name) => name.into_py_any(py),
        CurveView::Terms(values) => PyTuple::new(py, values)?.into_py_any(py),
        CurveView::Table(values) => values.into_py_any(py),
    }
}

/// The options `Transform` and `icc_transform` share.
#[allow(clippy::fn_params_excessive_bools)]
pub fn options(
    intent: &str,
    black_point_compensation: bool,
    interpolation: &str,
    high_precision: bool,
    fixed_point: bool,
    use_cicp: bool,
    extended_range: bool,
) -> PyResult<icc::Options> {
    Ok(icc::Options {
        intent: match intent {
            "perceptual" => RenderingIntent::Perceptual,
            "relative" => RenderingIntent::RelativeColorimetric,
            "saturation" => RenderingIntent::Saturation,
            "absolute" => RenderingIntent::AbsoluteColorimetric,
            other => return Err(invalid(format!("unknown intent {other:?}"))),
        },
        interpolation: match interpolation {
            "linear" => InterpolationMethod::Linear,
            "tetrahedral" => InterpolationMethod::Tetrahedral,
            "pyramid" => InterpolationMethod::Pyramid,
            "prism" => InterpolationMethod::Prism,
            other => return Err(invalid(format!("unknown interpolation {other:?}"))),
        },
        black_point_compensation,
        high_precision,
        fixed_point,
        use_cicp,
        extended_range,
    })
}

/// An ICC profile that can be read, built and changed.
#[pyclass(frozen, name = "Profile", module = "gambaran")]
pub struct Profile {
    pub(crate) inner: CoreProfile,
}

impl Profile {
    pub(crate) fn from_core(inner: CoreProfile) -> Self {
        Self { inner }
    }

    pub(crate) fn builtin(name: &str) -> PyResult<Self> {
        CoreProfile::builtin(name)
            .map(Self::from_core)
            .map_err(invalid)
    }

    /// A `Profile`, a built-in name, or the bytes of an ICC file.
    pub fn of(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(profile) = value.cast::<Self>() {
            return Ok(Self::from_core(profile.get().inner.clone()));
        }
        if let Ok(name) = value.extract::<String>() {
            return Self::builtin(&name);
        }
        let bytes = PyBuffer::<u8>::get(value)
            .map_err(|_| PyTypeError::new_err("a profile is a Profile, a name or bytes"))?
            .to_vec(value.py())?;
        CoreProfile::read(Arc::from(bytes))
            .map(Self::from_core)
            .map_err(invalid)
    }
}

#[pymethods]
impl Profile {
    /// `source` is a built-in name, the bytes of an ICC file, or a `Profile`.
    #[new]
    fn new(source: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::of(source)
    }

    /// An RGB profile from its parts. `transfers` gives each channel its own.
    #[staticmethod]
    #[pyo3(signature = (
        primaries, *, white_point = None, transfer = None, transfers = None,
        description = None, copyright = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn rgb(
        primaries: &Bound<'_, PyAny>,
        white_point: Option<&Bound<'_, PyAny>>,
        transfer: Option<&Bound<'_, PyAny>>,
        transfers: Option<&Bound<'_, PyAny>>,
        description: Option<String>,
        copyright: Option<String>,
    ) -> PyResult<Self> {
        let primaries = primaries_spec(primaries)?;
        let white_point = white_point.map(white_spec).transpose()?;
        let transfer = transfer.map(curve_spec).transpose()?;
        let transfers = transfers.map(transfers_spec).transpose()?;
        CoreProfile::rgb(
            primaries,
            white_point,
            transfer,
            transfers,
            description,
            copyright,
        )
        .map(Self::from_core)
        .map_err(invalid)
    }

    /// The profile H.273 colour codes describe, as video and AVIF files use.
    #[staticmethod]
    fn from_cicp(primaries: u8, transfer: u8) -> PyResult<Self> {
        CoreProfile::from_cicp(primaries, transfer)
            .map(Self::from_core)
            .map_err(invalid)
    }

    /// A gray profile from its parts.
    #[staticmethod]
    #[pyo3(signature = (
        transfer = None, *, white_point = None, description = None, copyright = None
    ))]
    fn gray(
        transfer: Option<&Bound<'_, PyAny>>,
        white_point: Option<&Bound<'_, PyAny>>,
        description: Option<String>,
        copyright: Option<String>,
    ) -> PyResult<Self> {
        let transfer = transfer.map(curve_spec).transpose()?;
        let white_point = white_point.map(white_spec).transpose()?;
        CoreProfile::gray(transfer, white_point, description, copyright)
            .map(Self::from_core)
            .map_err(invalid)
    }

    /// A copy with some parts changed.
    #[pyo3(signature = (
        *, primaries = None, white_point = None, transfer = None, transfers = None,
        description = None, copyright = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn replace(
        &self,
        primaries: Option<&Bound<'_, PyAny>>,
        white_point: Option<&Bound<'_, PyAny>>,
        transfer: Option<&Bound<'_, PyAny>>,
        transfers: Option<&Bound<'_, PyAny>>,
        description: Option<String>,
        copyright: Option<String>,
    ) -> PyResult<Self> {
        self.inner
            .replace(Parts {
                primaries: primaries.map(primaries_spec).transpose()?,
                white_point: white_point.map(white_spec).transpose()?,
                transfer: transfer.map(curve_spec).transpose()?,
                transfers: transfers.map(transfers_spec).transpose()?,
                description,
                copyright,
            })
            .map(Self::from_core)
            .map_err(invalid)
    }

    /// The H.273 primaries and transfer codes the profile carries, if any.
    #[getter]
    fn cicp(&self) -> Option<(u8, u8)> {
        self.inner.cicp()
    }

    /// "RGB", "GRAY", "CMYK" or another ICC colour space.
    #[getter]
    fn color_space(&self) -> String {
        format!("{:?}", self.inner.color_space()).to_uppercase()
    }

    #[getter]
    fn description(&self) -> Option<String> {
        self.inner.description()
    }

    #[getter]
    fn copyright(&self) -> Option<String> {
        self.inner.copyright()
    }

    /// The xy of red, green and blue, for an RGB profile without tables.
    #[getter]
    fn primaries(&self) -> Option<(Pair, Pair, Pair)> {
        self.inner
            .primaries()
            .map(|[red, green, blue]| (rounded_pair(red), rounded_pair(green), rounded_pair(blue)))
    }

    /// The xy of the profile's white, for RGB and gray.
    #[getter]
    fn white_point(&self) -> Option<Pair> {
        self.inner.white_point().map(rounded_pair)
    }

    /// A name, a gamma, parametric terms or a table; `None` for profiles built
    /// from tables, and when the three channels differ (see `transfers`).
    #[getter]
    fn transfer(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .transfer()
            .map(|view| curve_view_to_py(py, view))
            .transpose()
    }

    /// The curve of each of red, green and blue.
    #[getter]
    fn transfers(&self, py: Python<'_>) -> PyResult<Option<Curves>> {
        self.inner
            .transfers()
            .map(|[red, green, blue]| {
                Ok((
                    curve_view_to_py(py, red)?,
                    curve_view_to_py(py, green)?,
                    curve_view_to_py(py, blue)?,
                ))
            })
            .transpose()
    }

    /// The ICC file.
    fn tobytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.bytes())
    }

    fn __bytes__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.tobytes(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "<gambaran.Profile {} {:?}>",
            self.color_space(),
            self.description().unwrap_or_default()
        )
    }
}

/// A transform between two profiles, made once and applied to many images.
#[pyclass(frozen, name = "Transform", module = "gambaran")]
pub struct Transform {
    inner: gambaran::profile::Transform,
}

#[pymethods]
impl Transform {
    #[new]
    #[pyo3(signature = (
        source, target, *, intent = "relative", black_point_compensation = false,
        interpolation = "tetrahedral", high_precision = false, fixed_point = true, use_cicp = true,
        extended_range = false
    ))]
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn new(
        source: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        intent: &str,
        black_point_compensation: bool,
        interpolation: &str,
        high_precision: bool,
        fixed_point: bool,
        use_cicp: bool,
        extended_range: bool,
    ) -> PyResult<Self> {
        let options = options(
            intent,
            black_point_compensation,
            interpolation,
            high_precision,
            fixed_point,
            use_cicp,
            extended_range,
        )?;
        let source = Profile::of(source)?;
        let target = Profile::of(target)?;
        gambaran::profile::Transform::new(source.inner, target.inner, options)
            .map(|inner| Self { inner })
            .map_err(invalid)
    }

    /// `image` read as the source profile and moved into the target one,
    /// whatever profile the image carries.
    fn apply(&self, py: Python<'_>, image: &Bound<'_, crate::Image>) -> PyResult<crate::Image> {
        let core = image.get().core();
        py.detach(|| self.inner.apply(core))
            .map(crate::Image::from_core)
            .map_err(crate::error)
    }

    #[getter]
    fn source(&self) -> Profile {
        Profile::from_core(self.inner.source().clone())
    }

    #[getter]
    fn target(&self) -> Profile {
        Profile::from_core(self.inner.target().clone())
    }
}
