//! ICC colour management.

use gambaran_dasar::{
    color::Cicp,
    error::{ImgSeqError, Result},
    raster::Raster,
};
use moxcms::{
    CicpColorPrimaries, CicpProfile, ColorProfile, DataColorSpace, Layout as Channels,
    LocalizableString, MatrixCoefficients, ProfileText, RenderingIntent, TransferCharacteristics,
    TransformExecutor, TransformOptions,
};

use crate::convert::{Space, raster_of, reserve, sample_bytes, shuffle};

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
        "gray" => gray(),
        _ => return None,
    })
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
/// Returns [`ImgSeqError`] for CMYK.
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
        Space::Cmyk => Err(ImgSeqError::new(
            "a CMYK image with no profile needs input_profile",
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
/// Returns [`ImgSeqError`] for a Lab, XYZ or other profile no mode holds.
pub fn space_of(profile: &ColorProfile) -> Result<Space> {
    match profile.color_space {
        DataColorSpace::Rgb => Ok(Space::Rgb),
        DataColorSpace::Gray => Ok(Space::Gray),
        DataColorSpace::Cmyk => Ok(Space::Cmyk),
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
    let rows = pixels / width.max(1);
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

fn float_gray(
    raster: &Raster,
    alpha: bool,
    source: &ColorProfile,
    target: &ColorProfile,
    intent: RenderingIntent,
    threads: usize,
) -> Result<Raster> {
    let pick: &[usize] = if alpha { &[0, 0, 0, 1] } else { &[0, 0, 0] };
    let rgb = shuffle(raster, pick)?;
    let source = as_rgb(source);
    if space_of(target)? != Space::Gray {
        return transform(&rgb, Space::Rgb, alpha, &source, target, intent, threads);
    }
    let target = as_rgb(target);
    let moved = transform(&rgb, Space::Rgb, alpha, &source, &target, intent, threads)?;
    let pick: &[usize] = if alpha { &[0, 3] } else { &[0] };
    shuffle(&moved, pick)
}

/// Moves an interleaved raster in `space` from one profile to another. Alpha
/// goes across untouched.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when a profile does not fit the pixels, or the pair
/// cannot be joined.
pub fn transform(
    raster: &Raster,
    space: Space,
    alpha: bool,
    source: &ColorProfile,
    target: &ColorProfile,
    intent: RenderingIntent,
    threads: usize,
) -> Result<Raster> {
    if space_of(source)? != space {
        return Err(failed(format!(
            "the input profile is {:?}, which these pixels are not",
            source.color_space
        )));
    }
    // moxcms joins float gray to nothing, so say the same thing as RGB.
    if space == Space::Gray && raster.float && source.gray_trc.is_some() {
        return float_gray(raster, alpha, source, target, intent, threads);
    }
    let (from_layout, from) = channels_of(space);
    let (to_layout, to) = channels_of(space_of(target)?);
    let depth = raster.bit_depth;
    let bytes = sample_bytes(depth);
    let width = raster.width as usize;
    let pixels = width * raster.height as usize;

    let mut colour = reserve(pixels * from * bytes)?;
    let mut coverage = Vec::new();
    for pixel in raster.data.chunks_exact(raster.channels * bytes) {
        colour.extend_from_slice(&pixel[..from * bytes]);
        if alpha {
            coverage.extend_from_slice(&pixel[from * bytes..]);
        }
    }

    let options = TransformOptions {
        rendering_intent: intent,
        ..TransformOptions::default()
    };
    macro_rules! make {
        ($create:ident) => {
            source
                .$create(from_layout, target, to_layout, options)
                .map_err(failed)?
        };
    }
    let words = |data: &[u8]| -> Vec<u16> {
        data.as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect()
    };
    let counts = (from, to);
    let converted: Vec<u8> = match depth {
        8 => apply(
            make!(create_transform_8bit).as_ref(),
            &colour,
            counts,
            width,
            threads,
        )?,
        32 => {
            let input: Vec<f32> = colour
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect();
            let executor = make!(create_transform_f32);
            apply(executor.as_ref(), &input, counts, width, threads)?
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect()
        }
        _ => {
            let executor = match depth {
                10 => make!(create_transform_10bit),
                12 => make!(create_transform_12bit),
                _ => make!(create_transform_16bit),
            };
            apply(executor.as_ref(), &words(&colour), counts, width, threads)?
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect()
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
    Ok(raster_of(
        raster.width,
        raster.height,
        to + usize::from(alpha),
        depth,
        data,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
