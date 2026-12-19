//! ICC profiles and colour transforms.

use std::sync::Arc;

use gambaran_dasar::error::{ImgSeqError, Result};
use gambaran_operasi::icc;
use moxcms::{
    CicpColorPrimaries, CicpProfile, ColorPrimaries, ColorProfile, DataColorSpace,
    InterpolationMethod, LocalizableString, Matrix3d, MatrixCoefficients, ProfileText,
    RenderingIntent, ToneReprCurve, TransferCharacteristics, XyY, Xyz, Xyzd, adaption_matrix_d,
};

/// A chromaticity pair.
pub type Pair = (f64, f64);

/// The white every ICC profile adapts its colours to.
const D50: Xyz = Xyz {
    x: 0.9642,
    y: 1.0,
    z: 0.8249,
};

pub(crate) const D65_XY: Pair = (0.3127, 0.3290);
pub(crate) const D50_XY: Pair = (0.3457, 0.3585);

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

fn invalid(message: impl std::fmt::Display) -> ImgSeqError {
    ImgSeqError::new(message.to_string())
}

/// The ICC options `tonemap()` and gain-map application share.
pub(crate) fn default_options() -> icc::Options {
    icc::Options {
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
        interpolation: InterpolationMethod::Tetrahedral,
        high_precision: true,
        fixed_point: false,
        use_cicp: true,
        extended_range: false,
    }
}

fn colour_codes(primaries: u8, transfer: u8) -> Result<CicpProfile> {
    Ok(CicpProfile {
        color_primaries: CicpColorPrimaries::try_from(primaries).map_err(invalid)?,
        transfer_characteristics: TransferCharacteristics::try_from(transfer).map_err(invalid)?,
        matrix_coefficients: MatrixCoefficients::Identity,
        full_range: true,
    })
}

/// A name, gamma, parametric terms or table for a transfer curve.
#[derive(Clone, Debug, PartialEq)]
pub enum CurveSpec {
    Name(String),
    Gamma(f32),
    Table(Vec<f32>),
}

/// A white point name or xy chromaticity.
#[derive(Clone, Debug, PartialEq)]
pub enum WhitePointSpec {
    Named(String),
    Pair(Pair),
}

/// Primaries by name or three xy chromaticities.
#[derive(Clone, Debug, PartialEq)]
pub enum PrimariesSpec {
    Named(String),
    Pairs([Pair; 3]),
}

/// The fields `Profile::replace` may change.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    pub primaries: Option<PrimariesSpec>,
    pub white_point: Option<WhitePointSpec>,
    pub transfer: Option<CurveSpec>,
    /// One curve each for red, green and blue.
    pub transfers: Option<[CurveSpec; 3]>,
    pub description: Option<String>,
    pub copyright: Option<String>,
}

/// A parsed transfer curve, as a caller can display it.
#[derive(Clone, Debug, PartialEq)]
pub enum CurveView {
    Gamma(f64),
    Named(&'static str),
    Terms(Vec<f64>),
    Table(Vec<f64>),
}

/// An ICC profile that does not change; `replace` makes another.
#[derive(Clone, Debug)]
pub struct Profile {
    pub inner: ColorProfile,
    pub bytes: Arc<[u8]>,
}

impl Profile {
    /// Reads a profile from ICC bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the bytes are not a readable profile.
    pub fn read(bytes: Arc<[u8]>) -> Result<Self> {
        let inner = icc::parse(&bytes)?;
        Ok(Self { inner, bytes })
    }

    /// Reads a built-in profile by name, encoding it so the bytes applied are
    /// the profile described.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the name is unknown or cannot be written.
    pub fn builtin(name: &str) -> Result<Self> {
        let inner =
            icc::builtin(name).ok_or_else(|| invalid(format!("unknown profile {name:?}")))?;
        Self::written(&inner)
    }

    /// Reads back what was written, so that what is applied is what is embedded.
    fn written(profile: &ColorProfile) -> Result<Self> {
        Self::read(icc::encode(profile)?.into())
    }

    fn changed(mut profile: ColorProfile, parts: Parts) -> Result<Self> {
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
                parts.primaries.as_ref().and_then(primaries_code)
            } else {
                None
            };
            let transfer = if curves {
                parts.transfer.as_ref().and_then(transfer_code)
            } else {
                old.map(|cicp| cicp.transfer_characteristics as u8)
            };
            if let (Some(primaries), Some(transfer)) = (primaries, transfer) {
                profile.cicp = Some(colour_codes(primaries, transfer)?);
            }
        }
        if colorimetry {
            let named = parts.primaries.as_ref().map(primaries_from).transpose()?;
            if named.is_some() && space == DataColorSpace::Gray {
                return Err(invalid("a gray profile has no primaries"));
            }
            let white = match &parts.white_point {
                Some(value) => white_from(value)?,
                None => named
                    .as_ref()
                    .and_then(|(_, white)| *white)
                    .unwrap_or_else(|| white_of(&profile)),
            };
            let [red, green, blue] = named.map(|(primaries, _)| primaries).unwrap_or_else(|| {
                if space == DataColorSpace::Gray {
                    primaries_of(&ColorProfile::new_srgb())
                } else {
                    primaries_of(&profile)
                }
            });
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
        if let Some(value) = &parts.transfer {
            let curve = curve_from(value)?;
            if space == DataColorSpace::Gray {
                profile.gray_trc = Some(curve);
            } else {
                profile.red_trc = Some(curve.clone());
                profile.green_trc = Some(curve.clone());
                profile.blue_trc = Some(curve);
            }
        }
        if let Some(values) = &parts.transfers {
            if space == DataColorSpace::Gray {
                return Err(invalid("a gray profile has one curve"));
            }
            profile.red_trc = Some(curve_from(&values[0])?);
            profile.green_trc = Some(curve_from(&values[1])?);
            profile.blue_trc = Some(curve_from(&values[2])?);
        }
        if let Some(description) = parts.description {
            profile.description = Some(text(description));
        }
        if let Some(copyright) = parts.copyright {
            profile.copyright = Some(text(copyright));
        }
        Self::written(&profile)
    }

    /// An RGB profile from its parts.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when a value or the resulting profile cannot be
    /// written.
    #[allow(clippy::too_many_arguments)]
    pub fn rgb(
        primaries: PrimariesSpec,
        white_point: Option<WhitePointSpec>,
        transfer: Option<CurveSpec>,
        transfers: Option<[CurveSpec; 3]>,
        description: Option<String>,
        copyright: Option<String>,
    ) -> Result<Self> {
        let white_point = match white_point {
            None if matches!(primaries, PrimariesSpec::Pairs(_)) => {
                Some(WhitePointSpec::Pair(D65_XY))
            }
            given => given,
        };
        let transfer = transfer.or_else(|| {
            transfers
                .is_none()
                .then(|| CurveSpec::Name("srgb".to_owned()))
        });
        Self::changed(
            ColorProfile::new_srgb(),
            Parts {
                primaries: Some(primaries),
                white_point,
                transfer,
                transfers,
                description: Some(description.unwrap_or_else(|| "custom RGB".to_owned())),
                copyright,
            },
        )
    }

    /// The profile H.273 colour codes describe.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the codes have no RGB profile.
    pub fn from_cicp(primaries: u8, transfer: u8) -> Result<Self> {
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
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when a value or the resulting profile cannot be
    /// written.
    pub fn gray(
        transfer: Option<CurveSpec>,
        white_point: Option<WhitePointSpec>,
        description: Option<String>,
        copyright: Option<String>,
    ) -> Result<Self> {
        Self::changed(
            ColorProfile::new_gray_with_gamma(2.2),
            Parts {
                primaries: None,
                white_point,
                transfer: Some(transfer.unwrap_or_else(|| CurveSpec::Name("srgb".to_owned()))),
                transfers: None,
                description: Some(description.unwrap_or_else(|| "custom gray".to_owned())),
                copyright,
            },
        )
    }

    /// A copy with some parts changed.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the profile cannot be changed.
    pub fn replace(&self, parts: Parts) -> Result<Self> {
        Self::changed(self.inner.clone(), parts)
    }

    /// The H.273 primaries and transfer codes the profile carries, if any.
    #[must_use]
    pub fn cicp(&self) -> Option<(u8, u8)> {
        self.inner.cicp.map(|cicp| {
            (
                cicp.color_primaries as u8,
                cicp.transfer_characteristics as u8,
            )
        })
    }

    /// The ICC colour space.
    #[must_use]
    pub fn color_space(&self) -> DataColorSpace {
        self.inner.color_space
    }

    /// The profile description.
    #[must_use]
    pub fn description(&self) -> Option<String> {
        text_of(self.inner.description.as_ref())
    }

    /// The profile copyright.
    #[must_use]
    pub fn copyright(&self) -> Option<String> {
        text_of(self.inner.copyright.as_ref())
    }

    /// The xy of red, green and blue, for an RGB profile without tables.
    #[must_use]
    pub fn primaries(&self) -> Option<[Pair; 3]> {
        if self.inner.color_space != DataColorSpace::Rgb || uses_tables(&self.inner) {
            return None;
        }
        Some(primaries_of(&self.inner))
    }

    /// The xy of the profile's white, for RGB and gray.
    #[must_use]
    pub fn white_point(&self) -> Option<Pair> {
        matches!(
            self.inner.color_space,
            DataColorSpace::Rgb | DataColorSpace::Gray
        )
        .then(|| white_of(&self.inner))
    }

    /// The shared transfer curve, if all colour channels have one.
    #[must_use]
    pub fn transfer(&self) -> Option<CurveView> {
        let profile = &self.inner;
        if uses_tables(profile) {
            return None;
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
                    return Some(CurveView::Named(name));
                }
                profile.red_trc.as_ref()
            }
            _ => None,
        };
        curve.map(curve_view)
    }

    /// The curve of each of red, green and blue.
    #[must_use]
    pub fn transfers(&self) -> Option<[CurveView; 3]> {
        let profile = &self.inner;
        if uses_tables(profile) || profile.color_space != DataColorSpace::Rgb {
            return None;
        }
        let (Some(red), Some(green), Some(blue)) =
            (&profile.red_trc, &profile.green_trc, &profile.blue_trc)
        else {
            return None;
        };
        Some([curve_view(red), curve_view(green), curve_view(blue)])
    }

    /// The encoded ICC bytes.
    #[must_use]
    pub fn bytes(&self) -> &Arc<[u8]> {
        &self.bytes
    }
}

/// A transform between two profiles, made once and applied to many images.
#[derive(Clone)]
pub struct Transform {
    source: Profile,
    target: Profile,
    pipeline: Arc<icc::Pipeline>,
}

impl Transform {
    /// Builds a transform from `source` to `target`.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the transform cannot be built.
    pub fn new(source: Profile, target: Profile, options: icc::Options) -> Result<Self> {
        let pipeline = icc::Pipeline::new(source.inner.clone(), target.inner.clone(), options)?;
        Ok(Self {
            source,
            target,
            pipeline: Arc::new(pipeline),
        })
    }

    /// Applies the transform to an image.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the pixels cannot be transformed.
    pub fn apply(&self, image: &crate::Image) -> Result<crate::Image> {
        let pipeline = Arc::clone(&self.pipeline);
        image.transformed(&self.target, move |_| Ok(pipeline))
    }

    /// The source profile.
    #[must_use]
    pub fn source(&self) -> &Profile {
        &self.source
    }

    /// The target profile.
    #[must_use]
    pub fn target(&self) -> &Profile {
        &self.target
    }
}

fn uses_tables(profile: &ColorProfile) -> bool {
    profile.lut_a_to_b_perceptual.is_some()
        || profile.lut_a_to_b_colorimetric.is_some()
        || profile.lut_a_to_b_saturation.is_some()
        || profile.lut_b_to_a_perceptual.is_some()
        || profile.lut_b_to_a_colorimetric.is_some()
        || profile.lut_b_to_a_saturation.is_some()
}

fn code_of(table: &[(&str, u8)], name: &str) -> Option<u8> {
    table
        .iter()
        .find(|(known, _)| *known == name)
        .map(|&(_, code)| code)
}

fn pair(value: Pair) -> Result<Pair> {
    let (x, y) = value;
    if x >= 0.0 && y > 0.0 && x + y <= 1.0 {
        Ok(value)
    } else {
        Err(invalid(format!("({x}, {y}) is not an xy chromaticity")))
    }
}

fn white_from(value: &WhitePointSpec) -> Result<Pair> {
    match value {
        WhitePointSpec::Named(name) => match name.as_str() {
            "d65" => Ok(D65_XY),
            "d50" => Ok(D50_XY),
            other => Err(invalid(format!("unknown white point {other:?}"))),
        },
        WhitePointSpec::Pair(value) => pair(*value),
    }
}

/// Three chromaticities, and the white they come with if they were named.
fn primaries_from(value: &PrimariesSpec) -> Result<([Pair; 3], Option<Pair>)> {
    match value {
        PrimariesSpec::Named(name) => {
            let named = if let Some(code) = code_of(PRIMARIES, name) {
                let mut profile = ColorProfile::new_srgb();
                profile.update_rgb_colorimetry_from_cicp(colour_codes(code, 13)?);
                profile
            } else {
                match name.as_str() {
                    "adobe-rgb" | "prophoto" | "aces2065-1" | "acescg" => icc::builtin(name),
                    _ => None,
                }
                .ok_or_else(|| invalid(format!("unknown primaries {name:?}")))?
            };
            Ok((primaries_of(&named), Some(white_of(&named))))
        }
        PrimariesSpec::Pairs([red, green, blue]) => {
            Ok(([pair(*red)?, pair(*green)?, pair(*blue)?], None))
        }
    }
}

fn primaries_code(value: &PrimariesSpec) -> Option<u8> {
    match value {
        PrimariesSpec::Named(name) => code_of(PRIMARIES, name),
        PrimariesSpec::Pairs(_) => None,
    }
}

fn transfer_code(value: &CurveSpec) -> Option<u8> {
    match value {
        CurveSpec::Name(name) => code_of(TRANSFERS, name),
        CurveSpec::Gamma(_) | CurveSpec::Table(_) => None,
    }
}

/// A name, a gamma, ICC parametric terms or a table of linear values.
fn curve_from(value: &CurveSpec) -> Result<ToneReprCurve> {
    match value {
        CurveSpec::Name(name) => {
            let code = code_of(TRANSFERS, name)
                .ok_or_else(|| invalid(format!("unknown transfer {name:?}")))?;
            // moxcms writes sRGB and linear as curves, the odd ones as tables.
            let code = TransferCharacteristics::try_from(code).map_err(invalid)?;
            ToneReprCurve::try_from(code).map_err(invalid)
        }
        CurveSpec::Gamma(gamma) => {
            if *gamma > 0.0 && gamma.is_finite() {
                Ok(ToneReprCurve::Parametric(vec![*gamma]))
            } else {
                Err(invalid("a gamma is above zero"))
            }
        }
        CurveSpec::Table(values) => {
            if !values.iter().all(|v| v.is_finite()) {
                return Err(invalid("a transfer curve holds finite numbers"));
            }
            match values.len() {
                1 | 3 | 4 | 5 | 7 => Ok(ToneReprCurve::Parametric(values.clone())),
                8..=65_536 if values.iter().all(|v| (0.0..=1.0).contains(v)) => {
                    Ok(ToneReprCurve::Lut(
                        values
                            .iter()
                            .map(|v| (v * 65_535.0).round() as u16)
                            .collect(),
                    ))
                }
                _ => Err(invalid(
                    "a transfer is 1, 3, 4, 5 or 7 parametric terms, or 8 to 65536 values from 0 to 1",
                )),
            }
        }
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

fn curve_view(curve: &ToneReprCurve) -> CurveView {
    // ICC stores 16 fraction bits, which turns 2.4 into 2.399994.
    let short = |v: f32| (f64::from(v) * 1e4).round() / 1e4;
    match curve {
        ToneReprCurve::Parametric(terms) => {
            let srgb = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.040_45];
            if terms.len() == 1 {
                CurveView::Gamma(short(terms[0]))
            } else if terms.len() == 5 && terms.iter().zip(srgb).all(|(a, b)| (a - b).abs() < 1e-3)
            {
                CurveView::Named("srgb")
            } else {
                CurveView::Terms(terms.iter().map(|&v| short(v)).collect())
            }
        }
        ToneReprCurve::Lut(table) => match table.as_slice() {
            [] => CurveView::Gamma(1.0),
            // One entry is a gamma in 8.8 fixed point.
            [gamma] => CurveView::Gamma(f64::from(*gamma) / 256.0),
            _ => CurveView::Table(table.iter().map(|&v| f64::from(v) / 65_535.0).collect()),
        },
    }
}
