//! `gambaran.Profile`: an ICC profile that can be read, built and changed.

use std::sync::Arc;

use moxcms::{
    CicpColorPrimaries, CicpProfile, ColorPrimaries, ColorProfile, DataColorSpace,
    InterpolationMethod, LocalizableString, Matrix3d, MatrixCoefficients, ProfileText,
    RenderingIntent, ToneReprCurve, TransferCharacteristics, XyY, Xyz, Xyzd, adaption_matrix_d,
};
use pyo3::{
    IntoPyObjectExt,
    buffer::PyBuffer,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyTuple},
};

use gambaran_operasi::icc;

/// The white every ICC profile adapts its colours to.
const D50: Xyz = Xyz {
    x: 0.9642,
    y: 1.0,
    z: 0.8249,
};

const D65_XY: (f64, f64) = (0.3127, 0.3290);
const D50_XY: (f64, f64) = (0.3457, 0.3585);

type Pair = (f64, f64);

/// Red, green and blue, as `describe` reports them.
type Curves = (Py<PyAny>, Py<PyAny>, Py<PyAny>);

/// H.273 colour primaries by name. The first name of a code is what is reported.
const PRIMARIES: &[(&str, u8)] = &[
    ("bt709", 1),
    ("srgb", 1),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("bt601", 6),
    ("smpte240", 7),
    ("film", 8),
    ("bt2020", 9),
    ("xyz", 10),
    ("smpte431", 11),
    ("dci-p3", 11),
    ("display-p3", 12),
    ("smpte432", 12),
    ("ebu3213", 22),
];

/// H.273 transfer characteristics by name.
const TRANSFERS: &[(&str, u8)] = &[
    ("bt709", 1),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("bt601", 6),
    ("smpte240", 7),
    ("linear", 8),
    ("log100", 9),
    ("log100-sqrt10", 10),
    ("iec61966-2-4", 11),
    ("bt1361", 12),
    ("srgb", 13),
    ("bt2020-10", 14),
    ("bt2020-12", 15),
    ("pq", 16),
    ("smpte428", 17),
    ("hlg", 18),
];

fn code_of(table: &[(&str, u8)], value: &Bound<'_, PyAny>) -> Option<u8> {
    let name = value.extract::<String>().ok()?;
    table
        .iter()
        .find(|(known, _)| *known == name)
        .map(|&(_, code)| code)
}

fn colour_codes(primaries: u8, transfer: u8) -> PyResult<CicpProfile> {
    Ok(CicpProfile {
        color_primaries: CicpColorPrimaries::try_from(primaries).map_err(invalid)?,
        transfer_characteristics: TransferCharacteristics::try_from(transfer).map_err(invalid)?,
        matrix_coefficients: MatrixCoefficients::Identity,
        full_range: true,
    })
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

fn invalid(message: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(message.to_string())
}

/// How the profile took its own white to D50. Old profiles state only the white.
fn adaptation(profile: &ColorProfile) -> Matrix3d {
    profile.chromatic_adaptation.unwrap_or_else(|| {
        profile
            .media_white_point
            .map_or(Matrix3d::IDENTITY, |white| {
                adaption_matrix_d(white.to_xyz(), D50)
            })
    })
}

/// The chromaticity of a D50-adapted colour, as it was before adapting.
fn chromaticity(back: &Matrix3d, adapted: Xyzd) -> Pair {
    let [x, y, z] = back
        .v
        .map(|row| row[0] * adapted.x + row[1] * adapted.y + row[2] * adapted.z);
    let sum = x + y + z;
    (x / sum, y / sum)
}

fn white_of(profile: &ColorProfile) -> Pair {
    let d50 = Xyzd {
        x: f64::from(D50.x),
        y: f64::from(D50.y),
        z: f64::from(D50.z),
    };
    chromaticity(&adaptation(profile).inverse(), d50)
}

fn primaries_of(profile: &ColorProfile) -> [Pair; 3] {
    let back = adaptation(profile).inverse();
    [
        profile.red_colorant,
        profile.green_colorant,
        profile.blue_colorant,
    ]
    .map(|colorant| chromaticity(&back, colorant))
}

fn uses_tables(profile: &ColorProfile) -> bool {
    profile.lut_a_to_b_perceptual.is_some()
        || profile.lut_a_to_b_colorimetric.is_some()
        || profile.lut_a_to_b_saturation.is_some()
        || profile.lut_b_to_a_perceptual.is_some()
        || profile.lut_b_to_a_colorimetric.is_some()
        || profile.lut_b_to_a_saturation.is_some()
}

fn pair(value: (f64, f64)) -> PyResult<Pair> {
    let (x, y) = value;
    if x >= 0.0 && y > 0.0 && x + y <= 1.0 {
        Ok(value)
    } else {
        Err(invalid(format!("({x}, {y}) is not an xy chromaticity")))
    }
}

fn white_from(value: &Bound<'_, PyAny>) -> PyResult<Pair> {
    match value.extract::<String>().as_deref() {
        Ok("d65") => Ok(D65_XY),
        Ok("d50") => Ok(D50_XY),
        Ok(other) => Err(invalid(format!("unknown white point {other:?}"))),
        Err(_) => pair(value.extract()?),
    }
}

/// Three chromaticities, and the white they come with if they were named.
fn primaries_from(value: &Bound<'_, PyAny>) -> PyResult<([Pair; 3], Option<Pair>)> {
    if let Ok(name) = value.extract::<String>() {
        let named = if let Some(code) = code_of(PRIMARIES, value) {
            let mut profile = ColorProfile::new_srgb();
            profile.update_rgb_colorimetry_from_cicp(colour_codes(code, 13)?);
            profile
        } else {
            match name.as_str() {
                "adobe-rgb" | "prophoto" | "aces2065-1" | "acescg" => icc::builtin(&name),
                _ => None,
            }
            .ok_or_else(|| invalid(format!("unknown primaries {name:?}")))?
        };
        return Ok((primaries_of(&named), Some(white_of(&named))));
    }
    let [red, green, blue]: [Pair; 3] = value.extract()?;
    Ok(([pair(red)?, pair(green)?, pair(blue)?], None))
}

/// A name, a gamma, ICC parametric terms or a table of linear values.
fn curve_from(value: &Bound<'_, PyAny>) -> PyResult<ToneReprCurve> {
    if let Ok(name) = value.extract::<String>() {
        let code = code_of(TRANSFERS, value)
            .ok_or_else(|| invalid(format!("unknown transfer {name:?}")))?;
        // moxcms writes sRGB and linear as curves, the odd ones as tables.
        let code = TransferCharacteristics::try_from(code).map_err(invalid)?;
        return ToneReprCurve::try_from(code).map_err(invalid);
    }
    if let Ok(gamma) = value.extract::<f32>() {
        return if gamma > 0.0 && gamma.is_finite() {
            Ok(ToneReprCurve::Parametric(vec![gamma]))
        } else {
            Err(invalid("a gamma is above zero"))
        };
    }
    let values: Vec<f32> = value.extract()?;
    if !values.iter().all(|v| v.is_finite()) {
        return Err(invalid("a transfer curve holds finite numbers"));
    }
    match values.len() {
        1 | 3 | 4 | 5 | 7 => Ok(ToneReprCurve::Parametric(values)),
        8..=65_536 if values.iter().all(|v| (0.0..=1.0).contains(v)) => Ok(ToneReprCurve::Lut(
            values
                .iter()
                .map(|v| (v * 65_535.0).round() as u16)
                .collect(),
        )),
        _ => Err(invalid(
            "a transfer is 1, 3, 4, 5 or 7 parametric terms, or 8 to 65536 values from 0 to 1",
        )),
    }
}

fn text_of(text: Option<&ProfileText>) -> Option<String> {
    Some(match text? {
        ProfileText::PlainString(value) => value.clone(),
        ProfileText::Localizable(values) => values.first()?.value.clone(),
        ProfileText::Description(value) => value.ascii_string.clone(),
    })
}

fn text(value: String) -> ProfileText {
    ProfileText::Localizable(vec![LocalizableString::new(
        "en".to_owned(),
        "US".to_owned(),
        value,
    )])
}

/// What `replace` and the constructors set.
#[derive(Default)]
struct Parts<'a, 'py> {
    primaries: Option<&'a Bound<'py, PyAny>>,
    white_point: Option<&'a Bound<'py, PyAny>>,
    transfer: Option<&'a Bound<'py, PyAny>>,
    /// One curve each for red, green and blue.
    transfers: Option<&'a Bound<'py, PyAny>>,
    description: Option<String>,
    copyright: Option<String>,
}

/// An ICC profile. It does not change; `replace` makes another, for RGB and gray
/// profiles that are not built from lookup tables.
#[pyclass(frozen, name = "Profile", module = "gambaran")]
pub struct Profile {
    pub inner: ColorProfile,
    pub bytes: Arc<[u8]>,
}

impl Profile {
    fn share(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            bytes: Arc::clone(&self.bytes),
        }
    }

    /// A `Profile`, a built-in name, or the bytes of an ICC file.
    pub fn of(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(profile) = value.cast::<Self>() {
            return Ok(profile.get().share());
        }
        if let Ok(name) = value.extract::<String>() {
            let inner =
                icc::builtin(&name).ok_or_else(|| invalid(format!("unknown profile {name:?}")))?;
            return Self::written(&inner);
        }
        let bytes = PyBuffer::<u8>::get(value)
            .map_err(|_| PyTypeError::new_err("a profile is a Profile, a name or bytes"))?
            .to_vec(value.py())?;
        Self::read(bytes.into())
    }

    pub fn read(bytes: Arc<[u8]>) -> PyResult<Self> {
        let inner = icc::parse(&bytes).map_err(invalid)?;
        Ok(Self { inner, bytes })
    }

    /// Reads back what was written, so that what is applied is what is embedded.
    fn written(profile: &ColorProfile) -> PyResult<Self> {
        Self::read(icc::encode(profile).map_err(invalid)?.into())
    }

    fn changed(mut profile: ColorProfile, parts: Parts<'_, '_>) -> PyResult<Self> {
        let space = profile.color_space;
        let colorimetry = parts.primaries.is_some() || parts.white_point.is_some();
        let curves = parts.transfer.is_some() || parts.transfers.is_some();
        // moxcms does not write lookup tables back as it read them.
        if uses_tables(&profile) || !matches!(space, DataColorSpace::Rgb | DataColorSpace::Gray) {
            return Err(invalid(
                "this profile is built from lookup tables and cannot be changed",
            ));
        }
        if parts.transfer.is_some() && parts.transfers.is_some() {
            return Err(invalid("give transfer or transfers, not both"));
        }
        // Colour codes would speak over new values: keep them only while both
        // the primaries and the curve still have a name.
        if colorimetry || curves {
            let old = profile.cicp.take();
            let primaries = if !colorimetry {
                old.map(|cicp| cicp.color_primaries as u8)
            } else if parts.white_point.is_none() {
                parts.primaries.and_then(|value| code_of(PRIMARIES, value))
            } else {
                None
            };
            let transfer = if curves {
                parts.transfer.and_then(|value| code_of(TRANSFERS, value))
            } else {
                old.map(|cicp| cicp.transfer_characteristics as u8)
            };
            if let (Some(primaries), Some(transfer)) = (primaries, transfer) {
                profile.cicp = Some(colour_codes(primaries, transfer)?);
            }
        }
        if colorimetry {
            let named = parts.primaries.map(primaries_from).transpose()?;
            if named.is_some() && space == DataColorSpace::Gray {
                return Err(invalid("a gray profile has no primaries"));
            }
            let white = match parts.white_point {
                Some(value) => white_from(value)?,
                None => named
                    .and_then(|(_, white)| white)
                    .unwrap_or_else(|| white_of(&profile)),
            };
            let [red, green, blue] = named.map_or_else(
                || {
                    if space == DataColorSpace::Gray {
                        primaries_of(&ColorProfile::new_srgb())
                    } else {
                        primaries_of(&profile)
                    }
                },
                |(primaries, _)| primaries,
            );
            let chroma = |(x, y): Pair| moxcms::Chromaticity {
                x: x as f32,
                y: y as f32,
            };
            let mut made = ColorProfile::new_srgb();
            made.update_rgb_colorimetry(
                XyY {
                    x: white.0,
                    y: white.1,
                    yb: 1.0,
                },
                ColorPrimaries {
                    red: chroma(red),
                    green: chroma(green),
                    blue: chroma(blue),
                },
            );
            profile.chromatic_adaptation = made.chromatic_adaptation;
            profile.white_point = made.white_point;
            profile.media_white_point = made.media_white_point;
            if space == DataColorSpace::Rgb {
                profile.red_colorant = made.red_colorant;
                profile.green_colorant = made.green_colorant;
                profile.blue_colorant = made.blue_colorant;
            }
        }
        if let Some(value) = parts.transfer {
            let curve = curve_from(value)?;
            if space == DataColorSpace::Gray {
                profile.gray_trc = Some(curve);
            } else {
                profile.red_trc = Some(curve.clone());
                profile.green_trc = Some(curve.clone());
                profile.blue_trc = Some(curve);
            }
        }
        if let Some(value) = parts.transfers {
            if space == DataColorSpace::Gray {
                return Err(invalid("a gray profile has one curve"));
            }
            let [red, green, blue]: [Bound<'_, PyAny>; 3] = value.extract()?;
            profile.red_trc = Some(curve_from(&red)?);
            profile.green_trc = Some(curve_from(&green)?);
            profile.blue_trc = Some(curve_from(&blue)?);
        }
        if let Some(description) = parts.description {
            profile.description = Some(text(description));
        }
        if let Some(copyright) = parts.copyright {
            profile.copyright = Some(text(copyright));
        }
        Self::written(&profile)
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
        py: Python<'_>,
        primaries: &Bound<'_, PyAny>,
        white_point: Option<&Bound<'_, PyAny>>,
        transfer: Option<&Bound<'_, PyAny>>,
        transfers: Option<&Bound<'_, PyAny>>,
        description: Option<String>,
        copyright: Option<String>,
    ) -> PyResult<Self> {
        let d65 = D65_XY.into_bound_py_any(py)?;
        let srgb = "srgb".into_bound_py_any(py)?;
        // Named primaries bring their own white.
        let white_point = match white_point {
            None if primaries.extract::<String>().is_err() => Some(&d65),
            given => given,
        };
        Self::changed(
            ColorProfile::new_srgb(),
            Parts {
                primaries: Some(primaries),
                white_point,
                transfer: transfer.or_else(|| transfers.is_none().then_some(&srgb)),
                transfers,
                description: Some(description.unwrap_or_else(|| "custom RGB".to_owned())),
                copyright,
            },
        )
    }

    /// The profile H.273 colour codes describe, as video and AVIF files use.
    #[staticmethod]
    fn from_cicp(primaries: u8, transfer: u8) -> PyResult<Self> {
        let mut profile = ColorProfile::new_srgb();
        profile.red_trc = None;
        // Its answer is false even when it worked: look for the curve.
        profile.update_rgb_colorimetry_from_cicp(colour_codes(primaries, transfer)?);
        if profile.red_trc.is_none() {
            return Err(invalid(format!(
                "no profile for primaries {primaries} and transfer {transfer}"
            )));
        }
        profile.description = Some(text(format!("CICP {primaries}/{transfer}")));
        Self::written(&profile)
    }

    /// A gray profile from its parts.
    #[staticmethod]
    #[pyo3(signature = (
        transfer = None, *, white_point = None, description = None, copyright = None
    ))]
    fn gray(
        py: Python<'_>,
        transfer: Option<&Bound<'_, PyAny>>,
        white_point: Option<&Bound<'_, PyAny>>,
        description: Option<String>,
        copyright: Option<String>,
    ) -> PyResult<Self> {
        let srgb = "srgb".into_bound_py_any(py)?;
        Self::changed(
            ColorProfile::new_gray_with_gamma(2.2),
            Parts {
                primaries: None,
                white_point,
                transfer: Some(transfer.unwrap_or(&srgb)),
                transfers: None,
                description: Some(description.unwrap_or_else(|| "custom gray".to_owned())),
                copyright,
            },
        )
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
        Self::changed(
            self.inner.clone(),
            Parts {
                primaries,
                white_point,
                transfer,
                transfers,
                description,
                copyright,
            },
        )
    }

    /// The H.273 primaries and transfer codes the profile carries, if any.
    #[getter]
    fn cicp(&self) -> Option<(u8, u8)> {
        self.inner.cicp.map(|cicp| {
            (
                cicp.color_primaries as u8,
                cicp.transfer_characteristics as u8,
            )
        })
    }

    /// "RGB", "GRAY", "CMYK" or another ICC colour space.
    #[getter]
    fn color_space(&self) -> String {
        format!("{:?}", self.inner.color_space).to_uppercase()
    }

    #[getter]
    fn description(&self) -> Option<String> {
        text_of(self.inner.description.as_ref())
    }

    #[getter]
    fn copyright(&self) -> Option<String> {
        text_of(self.inner.copyright.as_ref())
    }

    /// The xy of red, green and blue, for an RGB profile without tables.
    #[getter]
    fn primaries(&self) -> Option<(Pair, Pair, Pair)> {
        if self.inner.color_space != DataColorSpace::Rgb || uses_tables(&self.inner) {
            return None;
        }
        let [red, green, blue] = primaries_of(&self.inner).map(rounded);
        Some((red, green, blue))
    }

    /// The xy of the profile's white, for RGB and gray.
    #[getter]
    fn white_point(&self) -> Option<Pair> {
        matches!(
            self.inner.color_space,
            DataColorSpace::Rgb | DataColorSpace::Gray
        )
        .then(|| rounded(white_of(&self.inner)))
    }

    /// A name, a gamma, parametric terms or a table; `None` for profiles built
    /// from tables, and when the three channels differ (see `transfers`).
    #[getter]
    fn transfer(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let profile = &self.inner;
        if uses_tables(profile) {
            return Ok(None);
        }
        let curve = match profile.color_space {
            DataColorSpace::Gray => profile.gray_trc.as_ref(),
            DataColorSpace::Rgb
                if profile.red_trc == profile.green_trc && profile.red_trc == profile.blue_trc =>
            {
                // Colour codes name the curve better than its samples do.
                if let Some((_, code)) = self.cicp()
                    && let Some((name, _)) = TRANSFERS.iter().find(|(_, known)| *known == code)
                {
                    return name.into_py_any(py).map(Some);
                }
                profile.red_trc.as_ref()
            }
            _ => None,
        };
        curve.map(|curve| describe(py, curve)).transpose()
    }

    /// The curve of each of red, green and blue.
    #[getter]
    fn transfers(&self, py: Python<'_>) -> PyResult<Option<Curves>> {
        let profile = &self.inner;
        if uses_tables(profile) || profile.color_space != DataColorSpace::Rgb {
            return Ok(None);
        }
        let (Some(red), Some(green), Some(blue)) =
            (&profile.red_trc, &profile.green_trc, &profile.blue_trc)
        else {
            return Ok(None);
        };
        Ok(Some((
            describe(py, red)?,
            describe(py, green)?,
            describe(py, blue)?,
        )))
    }

    /// The ICC file.
    fn tobytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.bytes)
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

fn rounded((x, y): Pair) -> Pair {
    let short = |v: f64| (v * 1e4).round() / 1e4;
    (short(x), short(y))
}

/// A curve as `replace` would take it back.
fn describe(py: Python<'_>, curve: &ToneReprCurve) -> PyResult<Py<PyAny>> {
    // ICC stores 16 fraction bits, which turns 2.4 into 2.399994.
    let short = |v: f32| (f64::from(v) * 1e4).round() / 1e4;
    match curve {
        ToneReprCurve::Parametric(terms) => {
            let srgb = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.040_45];
            if terms.len() == 1 {
                short(terms[0]).into_py_any(py)
            } else if terms.len() == 5 && terms.iter().zip(srgb).all(|(a, b)| (a - b).abs() < 1e-3)
            {
                "srgb".into_py_any(py)
            } else {
                PyTuple::new(py, terms.iter().map(|&v| short(v)))?.into_py_any(py)
            }
        }
        ToneReprCurve::Lut(table) => match table.as_slice() {
            [] => 1.0.into_py_any(py),
            // One entry is a gamma in 8.8 fixed point.
            [gamma] => (f64::from(*gamma) / 256.0).into_py_any(py),
            _ => table
                .iter()
                .map(|&v| f64::from(v) / 65_535.0)
                .collect::<Vec<_>>()
                .into_py_any(py),
        },
    }
}

/// A transform between two profiles, made once and applied to many images.
#[pyclass(frozen, name = "Transform", module = "gambaran")]
pub struct Transform {
    source: Profile,
    target: Profile,
    pipeline: Arc<icc::Pipeline>,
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
        let pipeline = icc::Pipeline::new(source.inner.clone(), target.inner.clone(), options)
            .map_err(invalid)?;
        Ok(Self {
            source,
            target,
            pipeline: Arc::new(pipeline),
        })
    }

    /// `image` read as the source profile and moved into the target one,
    /// whatever profile the image carries.
    fn apply(&self, py: Python<'_>, image: &Bound<'_, crate::Image>) -> PyResult<crate::Image> {
        let pipeline = Arc::clone(&self.pipeline);
        image
            .get()
            .transformed(py, &self.target, move |_| Ok(pipeline))
    }

    #[getter]
    fn source(&self) -> Profile {
        self.source.share()
    }

    #[getter]
    fn target(&self) -> Profile {
        self.target.share()
    }
}
