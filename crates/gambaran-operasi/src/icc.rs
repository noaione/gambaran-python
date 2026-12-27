//! ICC colour management.

use std::{
    borrow::Cow,
    sync::{Arc, Mutex, PoisonError},
};

use gambaran_dasar::{
    color::Cicp,
    error::{ImgSeqError, Result},
    pixel::SampleType,
    raster::Raster,
};
use moxcms::{
    BarycentricWeightScale, CicpColorPrimaries, CicpProfile, ColorProfile, DataColorSpace,
    InterpolationMethod, Layout as Channels, LocalizableString, Matrix3d, MatrixCoefficients,
    ProfileClass, ProfileText, RenderingIntent, ToneCurveEvaluator, ToneReprCurve,
    TransferCharacteristics, TransformExecutor, TransformOptions, Xyzd,
};

use crate::convert::{Space, load_into, raster_with, reserve, sample_bytes, store_into, white};

/// H.273 codes.
const BT709: u8 = 1;
const UNSPECIFIED: u8 = 2;
const LINEAR: u8 = 8;
const SRGB: u8 = 13;

fn failed(error: impl std::fmt::Display) -> ImgSeqError {
    ImgSeqError::new(format!("colour transform failed: {error}"))
}

/// The profiles that need no file.
#[must_use]
pub fn builtin(name: &str) -> Option<ColorProfile> {
    Some(match name {
        "srgb" => ColorProfile::new_srgb(),
        "display-p3" => ColorProfile::new_display_p3(),
        "adobe-rgb" => ColorProfile::new_adobe_rgb(),
        "prophoto" => ColorProfile::new_pro_photo_rgb(),
        "bt2020" => ColorProfile::new_bt2020(),
        "bt2020-pq" => ColorProfile::new_bt2020_pq(),
        "bt2020-hlg" => ColorProfile::new_bt2020_hlg(),
        "display-p3-pq" => ColorProfile::new_display_p3_pq(),
        "dci-p3" => ColorProfile::new_dci_p3(),
        "aces2065-1" => ColorProfile::new_aces_aces_2065_1_linear(),
        "acescg" => ColorProfile::new_aces_cg_linear(),
        "lab" => lab(),
        "gray" => gray(),
        _ => return None,
    })
}

/// moxcms's Lab says its connection space is XYZ, which makes it hand out XYZ.
fn lab() -> ColorProfile {
    let mut profile = ColorProfile::new_lab();
    profile.pcs = DataColorSpace::Lab;
    profile.description = Some(ProfileText::Localizable(vec![LocalizableString::new(
        "en".to_owned(),
        "US".to_owned(),
        "Lab".to_owned(),
    )]));
    profile
}

/// Gray with the sRGB curve, so that gray and sRGB agree on what a value means.
fn gray() -> ColorProfile {
    let mut profile = ColorProfile::new_gray_with_gamma(2.2);
    profile.gray_trc = ColorProfile::new_srgb().red_trc;
    profile.description = Some(ProfileText::Localizable(vec![LocalizableString::new(
        "en".to_owned(),
        "US".to_owned(),
        "Gray (sRGB curve)".to_owned(),
    )]));
    profile
}

/// The bytes to embed for a built-in profile.
///
/// # Errors
///
/// Returns [`ImgSeqError`] if the profile cannot be written.
pub fn encode(profile: &ColorProfile) -> Result<Vec<u8>> {
    profile.encode().map_err(failed)
}

/// # Errors
///
/// Returns [`ImgSeqError`] when the bytes are not a profile this can read.
pub fn parse(bytes: &[u8]) -> Result<ColorProfile> {
    ColorProfile::new_from_slice(bytes).map_err(failed)
}

/// The same primaries and white, with no curve.
#[must_use]
pub fn linear(mut profile: ColorProfile) -> ColorProfile {
    let straight = Some(moxcms::ToneReprCurve::Parametric(vec![1.0]));
    profile.red_trc = straight.clone();
    profile.green_trc = straight.clone();
    profile.blue_trc = straight;
    profile.cicp = None;
    // The name it had, such as sRGB's, no longer describes it.
    profile.description = Some(ProfileText::Localizable(vec![LocalizableString::new(
        "en".to_owned(),
        "US".to_owned(),
        "linear light".to_owned(),
    )]));
    profile
}

/// A colour description that names primaries and a curve, as a profile.
fn from_cicp(cicp: Cicp) -> Option<ColorProfile> {
    if cicp.primaries == UNSPECIFIED || cicp.transfer == UNSPECIFIED {
        return None;
    }
    let named = CicpProfile {
        color_primaries: CicpColorPrimaries::try_from(cicp.primaries).ok()?,
        transfer_characteristics: TransferCharacteristics::try_from(cicp.transfer).ok()?,
        matrix_coefficients: MatrixCoefficients::Identity,
        full_range: true,
    };
    // Not `update_rgb_colorimetry_from_cicp`'s answer, which is false even when
    // it worked: look at whether the curve arrived.
    let mut profile = ColorProfile::new_srgb();
    profile.red_trc = None;
    profile.update_rgb_colorimetry_from_cicp(named);
    profile.red_trc.is_some().then_some(profile)
}

/// Whether pixels described this way are already sRGB, near enough.
#[must_use]
pub fn is_srgb(cicp: Option<Cicp>) -> bool {
    cicp.is_none_or(|c| {
        matches!(c.primaries, BT709 | UNSPECIFIED)
            && matches!(c.transfer, BT709 | SRGB | UNSPECIFIED)
    })
}

/// What pixels with no profile are taken to be: what the file's colour codes
/// say, or sRGB, linear for float. Inks have no such default.
///
/// # Errors
///
/// Returns [`ImgSeqError`] for CMYK, Lab and XYZ.
pub fn assumed(space: Space, cicp: Option<Cicp>, float: bool) -> Result<ColorProfile> {
    let described = cicp.and_then(from_cicp);
    let light = || {
        from_cicp(Cicp {
            primaries: BT709,
            transfer: LINEAR,
            matrix: 0,
            full_range: true,
        })
    };
    match space {
        Space::Cmyk | Space::Lab | Space::Xyz => Err(ImgSeqError::new(
            "a CMYK, Lab or XYZ image with no profile needs input_profile",
        )),
        Space::Gray => {
            let mut profile = gray();
            if float {
                profile.gray_trc = light().and_then(|p| p.red_trc);
            }
            Ok(profile)
        }
        _ => Ok(described
            .or_else(|| float.then(light).flatten())
            .unwrap_or_else(ColorProfile::new_srgb)),
    }
}

/// The layout pixels of `profile` have.
///
/// # Errors
///
/// Returns [`ImgSeqError`] for a colour space moxcms cannot transform.
pub fn space_of(profile: &ColorProfile) -> Result<Space> {
    match profile.color_space {
        DataColorSpace::Rgb => Ok(Space::Rgb),
        DataColorSpace::Gray => Ok(Space::Gray),
        DataColorSpace::Cmyk => Ok(Space::Cmyk),
        DataColorSpace::Lab => Ok(Space::Lab),
        DataColorSpace::Xyz => Ok(Space::Xyz),
        other => Err(failed(format!("{other:?} profiles are not supported"))),
    }
}

fn channels_of(space: Space) -> (Channels, usize) {
    match space {
        Space::Gray => (Channels::Gray, 1),
        // moxcms spells four inks as four channels.
        Space::Cmyk => (Channels::Rgba, 4),
        _ => (Channels::Rgb, 3),
    }
}

/// How a transform is made.
#[derive(Clone, Copy)]
pub struct Options {
    pub intent: RenderingIntent,
    pub black_point_compensation: bool,
    pub interpolation: InterpolationMethod,
    pub high_precision: bool,
    pub fixed_point: bool,
    pub use_cicp: bool,
    pub extended_range: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            // Closer to LittleCMS than moxcms's own default.
            interpolation: InterpolationMethod::Tetrahedral,
            high_precision: false,
            fixed_point: true,
            use_cicp: true,
            extended_range: false,
        }
    }
}

impl Options {
    fn moxcms(self) -> TransformOptions {
        TransformOptions {
            rendering_intent: self.intent,
            allow_use_cicp_transfer: self.use_cicp,
            prefer_fixed_point: self.fixed_point,
            interpolation_method: self.interpolation,
            barycentric_weight_scale: if self.high_precision {
                BarycentricWeightScale::High
            } else {
                BarycentricWeightScale::Low
            },
            allow_extended_range_rgb_xyz: self.extended_range,
        }
    }
}

/// Runs a transform over whole rows on `threads` threads.
fn apply<T: Copy + Default + Send + Sync>(
    executor: &(dyn TransformExecutor<T> + Send + Sync),
    source: &[T],
    (from, to): (usize, usize),
    width: usize,
    threads: usize,
) -> Result<Vec<T>> {
    let pixels = source.len() / from;
    let mut out = vec![T::default(); pixels * to];
    if pixels == 0 || width == 0 {
        return Ok(out);
    }
    let rows = pixels / width;
    let each = rows.div_ceil(threads.max(1)).max(1) * width;
    std::thread::scope(|scope| {
        let workers: Vec<_> = source
            .chunks(each * from)
            .zip(out.chunks_mut(each * to))
            .map(|(input, output)| scope.spawn(move || executor.transform(input, output)))
            .collect();
        workers.into_iter().try_for_each(|worker| {
            worker
                .join()
                .map_err(|_| failed("a worker panicked"))?
                .map_err(failed)
        })
    })?;
    Ok(out)
}

/// An RGB profile whose three channels all follow `gray`'s curve.
fn as_rgb(gray: &ColorProfile) -> ColorProfile {
    let mut profile = ColorProfile::new_srgb();
    profile.red_trc.clone_from(&gray.gray_trc);
    profile.green_trc.clone_from(&gray.gray_trc);
    profile.blue_trc.clone_from(&gray.gray_trc);
    profile.cicp = None;
    profile
}

/// XYZ samples as what they are, a linear matrix space. moxcms would otherwise
/// sample this plain matrix onto a coarse grid and turn pure red orange.
fn xyz_as_matrix() -> ColorProfile {
    // ICC encodes XYZ with 1.0 at 32768 of 65535.
    let one = 65_535.0 / 32_768.0;
    let mut profile = ColorProfile::new_srgb();
    let axis = |x, y, z| Xyzd { x, y, z };
    profile.red_colorant = axis(one, 0.0, 0.0);
    profile.green_colorant = axis(0.0, one, 0.0);
    profile.blue_colorant = axis(0.0, 0.0, one);
    let linear = Some(ToneReprCurve::Parametric(vec![1.0]));
    profile.red_trc.clone_from(&linear);
    profile.green_trc.clone_from(&linear);
    profile.blue_trc = linear;
    profile.cicp = None;
    profile
}

enum Executor {
    Byte(Arc<dyn TransformExecutor<u8> + Send + Sync>),
    Word(Arc<dyn TransformExecutor<u16> + Send + Sync>),
    Float(Arc<dyn TransformExecutor<f32> + Send + Sync>),
}

/// One moxcms transform and the channels it moves.
struct Leg {
    executor: Executor,
    from: usize,
    to: usize,
    /// moxcms joins float gray to nothing, so it is given the same thing as RGB.
    widen: bool,
}

impl Leg {
    fn new(
        source: &ColorProfile,
        target: &ColorProfile,
        depth: u8,
        options: Options,
    ) -> Result<Self> {
        let (mut from_layout, from) = channels_of(space_of(source)?);
        let (to_layout, to) = channels_of(space_of(target)?);
        let widen = depth == 32 && from == 1 && source.gray_trc.is_some();
        let mut options = options;
        let source = if source.color_space == DataColorSpace::Xyz
            && source.profile_class == ProfileClass::ColorSpace
        {
            // Its coefficients are past what fixed point holds.
            options.fixed_point = false;
            Cow::Owned(xyz_as_matrix())
        } else if widen {
            from_layout = Channels::Rgb;
            Cow::Owned(as_rgb(source))
        } else {
            Cow::Borrowed(source)
        };
        macro_rules! make {
            ($create:ident) => {
                source
                    .$create(from_layout, target, to_layout, options.moxcms())
                    .map_err(failed)?
            };
        }
        let executor = match depth {
            8 => Executor::Byte(make!(create_transform_8bit)),
            10 => Executor::Word(make!(create_transform_10bit)),
            12 => Executor::Word(make!(create_transform_12bit)),
            16 => Executor::Word(make!(create_transform_16bit)),
            _ => Executor::Float(make!(create_transform_f32)),
        };
        Ok(Self {
            executor,
            from,
            to,
            widen,
        })
    }

    fn floats(&self, input: &[f32], width: usize, threads: usize) -> Result<Vec<f32>> {
        let Executor::Float(executor) = &self.executor else {
            return Err(failed("expected a float transform"));
        };
        if self.widen {
            let wide: Vec<f32> = input.iter().flat_map(|&v| [v, v, v]).collect();
            return apply(executor.as_ref(), &wide, (3, self.to), width, threads);
        }
        apply(
            executor.as_ref(),
            input,
            (self.from, self.to),
            width,
            threads,
        )
    }

    /// Moves samples as stored in an image.
    fn bytes(&self, input: &[u8], width: usize, threads: usize) -> Result<Vec<u8>> {
        let counts = (self.from, self.to);
        Ok(match &self.executor {
            Executor::Byte(executor) => apply(executor.as_ref(), input, counts, width, threads)?,
            Executor::Word(executor) => {
                let words: Vec<u16> = input
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_ne_bytes(*b))
                    .collect();
                apply(executor.as_ref(), &words, counts, width, threads)?
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect()
            }
            Executor::Float(_) => {
                let mut floats = Vec::new();
                load_into(input, 32, SampleType::Float, &mut floats);
                self.floats(&floats, width, threads)?
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect()
            }
        })
    }
}

/// Where two legs meet: wide enough for real colours, with D50 white as in the
/// ICC connection space, so that scaling it is scaling XYZ.
const MEETING_GAMMA: f32 = 1.8;

fn meeting() -> ColorProfile {
    let mut profile = ColorProfile::new_pro_photo_rgb();
    let curve = Some(ToneReprCurve::Parametric(vec![MEETING_GAMMA]));
    profile.red_trc.clone_from(&curve);
    profile.green_trc.clone_from(&curve);
    profile.blue_trc = curve;
    profile.cicp = None;
    profile
}

fn power(value: f32, exponent: f32) -> f32 {
    value.abs().powf(exponent).copysign(value)
}

/// Luminance of colours in the meeting space.
fn luminance(values: &[f32]) -> impl Iterator<Item = f32> + '_ {
    values.as_chunks::<3>().0.iter().map(|pixel| {
        pixel
            .iter()
            .zip([0.288_040, 0.711_874, 0.000_086])
            .map(|(&v, weight)| power(v, MEETING_GAMMA) * weight)
            .sum()
    })
}

fn lightness(y: f32) -> f32 {
    if y > 216.0 / 24_389.0 {
        116.0 * y.cbrt() - 16.0
    } else {
        y * 24_389.0 / 27.0
    }
}

fn luminance_of(lightness: f32) -> f32 {
    if lightness > 8.0 {
        ((lightness + 16.0) / 116.0).powi(3)
    } else {
        lightness * 27.0 / 24_389.0
    }
}

// The two functions below follow LittleCMS (`cmssamp.c`), so that black point
// compensation looks as people expect it to.
// shortcut: no fixed perceptual black for version 4 table profiles, since
// moxcms does not tell the version.

/// The luminance of the darkest colour a profile that is read from makes.
fn source_black(profile: &ColorProfile, options: Options) -> Result<f32> {
    let meeting = meeting();
    let space = space_of(profile)?;
    // A press has an ink limit, so ask its perceptual table what black is.
    let ink_limited = space == Space::Cmyk
        && profile.profile_class == ProfileClass::OutputDevice
        && options.intent == RenderingIntent::RelativeColorimetric;
    let (device, intent): (Vec<f32>, _) = if ink_limited {
        let perceptual = Options {
            intent: RenderingIntent::Perceptual,
            ..options
        };
        let ink = Leg::new(&meeting, profile, 32, perceptual)?.floats(&[0.0; 3], 1, 1)?;
        (ink, options.intent)
    } else {
        let black = match space {
            Space::Gray => vec![0.0],
            Space::Cmyk => vec![1.0; 4],
            Space::Lab => vec![0.0, 128.0 / 255.0, 128.0 / 255.0],
            _ => vec![0.0; 3],
        };
        (black, options.intent)
    };
    let seen =
        Leg::new(profile, &meeting, 32, Options { intent, ..options })?.floats(&device, 1, 1)?;
    // Darker than L* 50, or it is not a black.
    Ok(luminance(&seen)
        .next()
        .unwrap_or(0.0)
        .clamp(0.0, luminance_of(50.0)))
}

/// The same for a profile that is written to. A table may crush its shadows, so
/// the black is read off the curve a grey ramp makes through it and back.
fn destination_black(profile: &ColorProfile, options: Options) -> Result<f32> {
    if profile.lut_b_to_a_perceptual.is_none() && profile.lut_b_to_a_colorimetric.is_none() {
        return source_black(profile, options);
    }
    let relative = options.intent == RenderingIntent::RelativeColorimetric;
    let meeting = meeting();
    let ramp: Vec<f32> = (0..256).map(|n| n as f32 * 100.0 / 255.0).collect();
    let greys: Vec<f32> = ramp
        .iter()
        .flat_map(|&l| [power(luminance_of(l), 1.0 / MEETING_GAMMA); 3])
        .collect();
    let device = Leg::new(&meeting, profile, 32, options)?.floats(&greys, ramp.len(), 1)?;
    let back = Options {
        intent: RenderingIntent::RelativeColorimetric,
        ..options
    };
    let seen = Leg::new(profile, &meeting, 32, back)?.floats(&device, ramp.len(), 1)?;
    let mut out: Vec<f32> = luminance(&seen).map(lightness).collect();
    for n in (0..out.len() - 1).rev() {
        out[n] = out[n].min(out[n + 1]);
    }
    let (min, max) = (out[0], out[out.len() - 1]);
    if max <= min {
        return Ok(0.0);
    }
    let straight = ramp
        .iter()
        .zip(&out)
        .all(|(&i, &o)| i <= min + 0.2 * (max - min) || (i - o).abs() < 4.0);
    if relative && straight {
        return source_black(profile, options);
    }
    let (low, high) = if relative { (0.1, 0.5) } else { (0.03, 0.25) };
    let shadows: Vec<(f64, f64)> = ramp
        .iter()
        .zip(&out)
        .map(|(&x, &o)| (f64::from(x), f64::from((o - min) / (max - min))))
        .filter(|&(_, y)| y >= low && y < high)
        .collect();
    let root = if shadows.len() < 3 {
        0.0
    } else {
        zero_of_fitted_parabola(&shadows)
    };
    Ok(luminance_of(root.clamp(0.0, 50.0) as f32))
}

/// Least squares `y = ax^2 + bx + c` through the points, and where it is zero.
fn zero_of_fitted_parabola(points: &[(f64, f64)]) -> f64 {
    let mut s = [0.0; 5];
    let mut r = [0.0; 3];
    for &(x, y) in points {
        let mut term = 1.0;
        for (power, sum) in s.iter_mut().enumerate() {
            *sum += term;
            if power < 3 {
                r[power] += term * y;
            }
            term *= x;
        }
    }
    let system = Matrix3d {
        v: [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]],
    };
    let [c, b, a] = system
        .inverse()
        .v
        .map(|row| row[0] * r[0] + row[1] * r[1] + row[2] * r[2]);
    if a.abs() < 1e-10 {
        return if b.abs() < 1e-10 { 0.0 } else { -c / b };
    }
    let discriminant = b * b - 4.0 * a * c;
    if discriminant <= 0.0 {
        0.0
    } else {
        (-b + discriminant.sqrt()) / (2.0 * a)
    }
}

/// Black point compensation: linear light scaled about white. Every matrix or
/// gray profile has its white where the connection space does, so scaling its
/// light is scaling XYZ, and no table has to be sampled any differently.
struct Shift {
    curves: Vec<(Curve, Curve)>,
    scale: f32,
}

type Curve = Box<dyn ToneCurveEvaluator + Send + Sync>;

impl Shift {
    /// `None` for a profile built from tables, which has no such curves.
    fn new(profile: &ColorProfile, scale: f32) -> Result<Option<Self>> {
        let tables = [
            &profile.lut_a_to_b_perceptual,
            &profile.lut_a_to_b_colorimetric,
            &profile.lut_b_to_a_perceptual,
            &profile.lut_b_to_a_colorimetric,
        ]
        .iter()
        .any(|table| table.is_some());
        let curves = match profile.color_space {
            DataColorSpace::Gray => vec![&profile.gray_trc],
            DataColorSpace::Rgb => vec![&profile.red_trc, &profile.green_trc, &profile.blue_trc],
            _ => return Ok(None),
        };
        if tables || curves.iter().any(|curve| curve.is_none()) {
            return Ok(None);
        }
        let curves = curves
            .into_iter()
            .flatten()
            .map(|curve| {
                Ok((
                    curve.make_linear_evaluator().map_err(failed)?,
                    curve.make_gamma_evaluator().map_err(failed)?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Some(Self { curves, scale }))
    }

    fn run(&self, values: &mut [f32]) {
        for pixel in values.chunks_exact_mut(self.curves.len()) {
            for (value, (decode, encode)) in pixel.iter_mut().zip(&self.curves) {
                let light = decode.evaluate_value(value.abs()).copysign(*value);
                let light = self.scale.mul_add(light, 1.0 - self.scale);
                // Below black there is nothing darker to show.
                *value = encode.evaluate_value(light.max(0.0));
            }
        }
    }
}

enum Plan {
    /// One transform on samples as they are.
    Direct(Leg),
    /// In float, with black point compensation on a side that allows it, and a
    /// second transform when the pair had to meet in the middle.
    Floats {
        before: Option<Shift>,
        first: Leg,
        after: Option<Shift>,
        second: Option<Leg>,
    },
}

/// A transform between two profiles, built once per sample type and reused.
pub struct Pipeline {
    source: ColorProfile,
    target: ColorProfile,
    options: Options,
    plans: Mutex<Vec<(u8, Arc<Plan>)>>,
}

impl Pipeline {
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when either profile is of a kind with no mode.
    pub fn new(source: ColorProfile, target: ColorProfile, options: Options) -> Result<Self> {
        space_of(&source)?;
        space_of(&target)?;
        Ok(Self {
            source,
            target,
            options,
            plans: Mutex::new(Vec::new()),
        })
    }

    fn plan(&self, depth: u8) -> Result<Arc<Plan>> {
        // A poisoned list still holds only whole plans.
        let mut plans = self.plans.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, plan)) = plans.iter().find(|(made, _)| *made == depth) {
            return Ok(Arc::clone(plan));
        }
        let plan = Arc::new(self.build(depth)?);
        plans.push((depth, Arc::clone(&plan)));
        Ok(plan)
    }

    fn build(&self, depth: u8) -> Result<Plan> {
        let (source, target, options) = (&self.source, &self.target, self.options);
        let mut scale = None;
        // Absolute colorimetry keeps blacks where they are.
        if options.black_point_compensation
            && options.intent != RenderingIntent::AbsoluteColorimetric
        {
            let from = source_black(source, options)?;
            let to = destination_black(target, options)?;
            if (from - to).abs() > 5e-4 {
                scale = Some((1.0 - to) / (1.0 - from));
            }
        }
        let Some(scale) = scale else {
            return match Leg::new(source, target, depth, options) {
                Ok(leg) => Ok(Plan::Direct(leg)),
                // moxcms joins some pairs to nothing, such as one press to
                // another.
                Err(error) => Self::meet(source, target, None, options).map_err(|_| error),
            };
        };
        let after = Shift::new(target, scale)?;
        let before = if after.is_some() {
            None
        } else {
            Shift::new(source, scale)?
        };
        if (before.is_some() || after.is_some())
            && let Ok(first) = Leg::new(source, target, 32, options)
        {
            return Ok(Plan::Floats {
                before,
                first,
                after,
                second: None,
            });
        }
        Self::meet(source, target, Some(scale), options)
    }

    fn meet(
        source: &ColorProfile,
        target: &ColorProfile,
        scale: Option<f32>,
        options: Options,
    ) -> Result<Plan> {
        let meeting = meeting();
        Ok(Plan::Floats {
            before: None,
            first: Leg::new(source, &meeting, 32, options)?,
            after: match scale {
                Some(scale) => Shift::new(&meeting, scale)?,
                None => None,
            },
            second: Some(Leg::new(&meeting, target, 32, options)?),
        })
    }

    /// Moves an interleaved raster in `space` into the target profile. Alpha
    /// goes across untouched.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the source profile does not fit the pixels,
    /// or the pair cannot be joined.
    pub fn apply(
        &self,
        raster: &Raster,
        space: Space,
        alpha: bool,
        threads: usize,
    ) -> Result<Raster> {
        if space_of(&self.source)? != space {
            return Err(failed(format!(
                "the input profile is {:?}, which these pixels are not",
                self.source.color_space
            )));
        }
        let (from, to) = (channels_of(space).1, channels_of(space_of(&self.target)?).1);
        let depth = raster.bit_depth;
        let bytes = sample_bytes(depth);
        let width = raster.width as usize;
        let pixels = width * raster.height as usize;
        let plan = self.plan(depth)?;

        let mut coverage = Vec::new();
        let colour: std::borrow::Cow<'_, [u8]> = if !alpha && raster.channels == from {
            std::borrow::Cow::Borrowed(&raster.data)
        } else {
            let mut colour = reserve(pixels * from * bytes)?;
            for pixel in raster.data.chunks_exact(raster.channels * bytes) {
                colour.extend_from_slice(&pixel[..from * bytes]);
                if alpha {
                    coverage.extend_from_slice(&pixel[from * bytes..]);
                }
            }
            std::borrow::Cow::Owned(colour)
        };

        let converted = match plan.as_ref() {
            Plan::Direct(leg) => leg.bytes(&colour, width, threads)?,
            Plan::Floats {
                before,
                first,
                after,
                second,
            } => {
                let top = if depth == 32 { 1.0 } else { white(depth) };
                let sample = raster.sample();
                let mut values = Vec::new();
                load_into(&colour, depth, sample, &mut values);
                values.iter_mut().for_each(|v| *v /= top);
                if let Some(shift) = before {
                    shift.run(&mut values);
                }
                let mut out = first.floats(&values, width, threads)?;
                if let Some(shift) = after {
                    shift.run(&mut out);
                }
                if let Some(second) = second {
                    out = second.floats(&out, width, threads)?;
                }
                let mut data = reserve(out.len() * bytes)?;
                store_into(depth, sample, out.into_iter().map(|v| v * top), &mut data);
                data
            }
        };

        let data = if alpha {
            let mut data = reserve(pixels * (to + 1) * bytes)?;
            for (pixel, a) in converted
                .chunks_exact(to * bytes)
                .zip(coverage.chunks_exact(bytes))
            {
                data.extend_from_slice(pixel);
                data.extend_from_slice(a);
            }
            data
        } else {
            converted
        };
        Ok(raster_with(
            raster.width,
            raster.height,
            to + usize::from(alpha),
            depth,
            raster.sample(),
            data,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parabola_is_found_where_it_crosses_zero() {
        let points: Vec<(f64, f64)> = (5..20)
            .map(f64::from)
            .map(|x| (x, 0.01 * (x - 3.0) * (x + 40.0)))
            .collect();
        assert!((zero_of_fitted_parabola(&points) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn colour_codes_make_a_profile() {
        let described = |primaries, transfer| {
            from_cicp(Cicp {
                primaries,
                transfer,
                matrix: 0,
                full_range: true,
            })
        };
        let p3 = described(12, SRGB).expect("display p3");
        assert_ne!(p3.red_colorant, ColorProfile::new_srgb().red_colorant);
        assert!(described(BT709, LINEAR).is_some());
        assert!(described(UNSPECIFIED, SRGB).is_none());
    }

    #[test]
    fn float_pipeline_keeps_float_samples() {
        let srgb = ColorProfile::new_srgb();
        let linear_srgb = linear(srgb.clone());
        let pipeline = Pipeline::new(
            linear_srgb,
            srgb,
            Options {
                black_point_compensation: true,
                ..Options::default()
            },
        )
        .expect("pipeline");
        let data: Vec<u8> = [0.5f32, 0.25, 0.75]
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        let raster = raster_with(1, 1, 3, 32, SampleType::Float, data);
        let out = pipeline
            .apply(&raster, Space::Rgb, false, 1)
            .expect("apply");
        assert_eq!(out.sample(), SampleType::Float);
        let got: Vec<f32> = out
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect();
        assert!((got[0] - 0.735).abs() < 0.02, "{got:?}");
        assert!((got[1] - 0.537).abs() < 0.02, "{got:?}");
        assert!((got[2] - 0.881).abs() < 0.02, "{got:?}");
    }
}
