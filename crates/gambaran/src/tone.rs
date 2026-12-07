//! HDR to SDR, by `gainforge`.

use gainforge::{
    AgxCustomLook, AgxLook, FilmicSplineParameters, GainHdrMetadata, GamutClipping,
    MappingColorSpace, RgbToneMapperParameters, ToneMapping, ToneMappingMethod,
};
use gambaran_dasar::{
    error::{ImgSeqError, Result},
    raster::Raster,
};
use moxcms::{CicpProfile, ColorProfile, MatrixCoefficients, Rgb, TransferCharacteristics};

use crate::{
    convert::{Space, raster_of, reserve},
    icc,
};

/// The luminance of SDR white, which `gainforge` assumes.
pub const SDR_WHITE: f32 = 203.0;

/// What the curve is asked to be.
#[derive(Clone, Copy, Debug)]
pub struct Settings<'a> {
    pub method: &'a str,
    /// "rgb", "yrg" or "jzazbz".
    pub space: &'a str,
    /// Slope, power, saturation and offset of "agx-custom", for red, green and
    /// blue.
    pub look: Option<[[f32; 3]; 4]>,
    /// Both in cd/m².
    pub content_peak: f32,
    pub display_peak: f32,
    pub exposure: f32,
}

impl Settings<'_> {
    fn method(&self) -> Result<ToneMappingMethod> {
        let peaks = GainHdrMetadata {
            content_max_brightness: self.content_peak,
            display_max_brightness: self.display_peak,
        };
        Ok(match self.method {
            "bt2408" => ToneMappingMethod::Itu2408(peaks),
            "reinhard-tuned" => ToneMappingMethod::TunedReinhard(peaks),
            "reinhard" => ToneMappingMethod::Reinhard,
            "reinhard-extended" => ToneMappingMethod::ExtendedReinhard {
                max_luma: self.content_peak / SDR_WHITE,
            },
            "reinhard-jodie" => ToneMappingMethod::ReinhardJodie,
            "filmic" => ToneMappingMethod::Filmic,
            "filmic-spline" => ToneMappingMethod::FilmicSpline(FilmicSplineParameters::default()),
            "aces" => ToneMappingMethod::Aces,
            "agx" => ToneMappingMethod::Agx(AgxLook::Agx),
            "agx-punchy" => ToneMappingMethod::Agx(AgxLook::Punchy),
            "agx-golden" => ToneMappingMethod::Agx(AgxLook::Golden),
            "agx-custom" => {
                let [slope, power, saturation, offset] = self
                    .look
                    .ok_or_else(|| ImgSeqError::new("\"agx-custom\" needs a look"))?
                    .map(|[r, g, b]| Rgb::new(r, g, b));
                ToneMappingMethod::Agx(AgxLook::Custom(AgxCustomLook {
                    slope,
                    power,
                    saturation,
                    offset,
                }))
            }
            "clamp" => ToneMappingMethod::Clamp,
            other => {
                return Err(ImgSeqError::new(format!(
                    "unknown tone mapping method {other:?}"
                )));
            }
        })
    }

    /// `transfer` is the curve of the source, which decides what its linear 1.0
    /// stands for.
    ///
    /// Always linear RGB: `gainforge`'s Yrg tints neutral gray, and its JzAzBz
    /// puts curves made for light onto a perceptual lightness. The other two
    /// spaces are [`by_lightness`]'s.
    fn space(&self, transfer: TransferCharacteristics) -> MappingColorSpace {
        let mut exposure = self.exposure;
        // BT.2408 reads 1.0 as the content peak, but `gainforge` hands it PQ
        // with 1.0 at 10000 cd/m² and HLG with 1.0 at SDR white.
        if self.method == "bt2408" {
            let unit = if transfer == TransferCharacteristics::Hlg {
                SDR_WHITE
            } else {
                10000.0
            };
            exposure *= unit / self.content_peak;
        }
        MappingColorSpace::Rgb(RgbToneMapperParameters {
            exposure,
            gamut_clipping: GamutClipping::Clip,
        })
    }
}

fn not_hdr() -> ImgSeqError {
    ImgSeqError::new("the source is not PQ or HLG, so there is nothing to map")
}

/// The curve of `source`, when it is one with highlights above SDR white.
#[must_use]
pub fn transfer_of(source: &ColorProfile) -> Option<TransferCharacteristics> {
    source
        .cicp
        .map(|cicp| cicp.transfer_characteristics)
        .filter(|transfer| {
            matches!(
                transfer,
                TransferCharacteristics::Smpte2084 | TransferCharacteristics::Hlg
            )
        })
}

/// Linear light with 1.0 at SDR white, as 16-bit PQ in the same primaries, which
/// is what the tone mappers read. Alpha stays linear.
pub fn pq_from_light(raster: &Raster, source: &mut ColorProfile) -> Result<Raster> {
    let primaries = source
        .cicp
        .map_or(moxcms::CicpColorPrimaries::Bt709, |c| c.color_primaries);
    source.cicp = Some(CicpProfile {
        color_primaries: primaries,
        transfer_characteristics: TransferCharacteristics::Smpte2084,
        matrix_coefficients: MatrixCoefficients::Identity,
        full_range: true,
    });
    let pq = |light: f32| {
        let power = (light * SDR_WHITE / 10000.0)
            .clamp(0.0, 1.0)
            .powf(0.159_301_76);
        ((0.835_937_5 + 18.851_563 * power) / (1.0 + 18.6875 * power)).powf(78.84375)
    };
    let channels = raster.channels;
    let mut data = reserve(raster.data.len() / 2)?;
    for (index, sample) in raster.data.as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_ne_bytes(*sample);
        let coded = if channels == 4 && index % 4 == 3 {
            value.clamp(0.0, 1.0)
        } else {
            pq(value.max(0.0))
        };
        data.extend_from_slice(&((coded * 65535.0).round() as u16).to_ne_bytes());
    }
    Ok(raster_of(raster.width, raster.height, channels, 16, data))
}

fn rows<T: Copy + Default + Send + Sync + std::fmt::Debug>(
    mapper: &ToneMapping<T>,
    samples: &[T],
    row: usize,
    threads: usize,
) -> Result<Vec<T>> {
    let mut out = vec![T::default(); samples.len()];
    let height = samples.len() / row;
    let share = height.div_ceil(threads.clamp(1, height.max(1))).max(1) * row;
    std::thread::scope(|scope| {
        let workers: Vec<_> = samples
            .chunks(share)
            .zip(out.chunks_mut(share))
            .map(|(from, to)| {
                scope.spawn(move || {
                    from.chunks_exact(row)
                        .zip(to.chunks_exact_mut(row))
                        .try_for_each(|(from, to)| mapper.tonemap_lane(from, to))
                })
            })
            .collect();
        workers.into_iter().try_for_each(|worker| {
            worker
                .join()
                .map_err(|_| ImgSeqError::new("tone mapping panicked"))?
                .map_err(|error| ImgSeqError::new(format!("tone mapping failed: {error}")))
        })
    })?;
    Ok(out)
}

/// An RGB or RGBA raster of 10, 12, 14 or 16 bits, from `source` (PQ or HLG)
/// into `target`, at the same depth.
pub fn tonemap(
    raster: &Raster,
    source: &ColorProfile,
    target: &ColorProfile,
    settings: Settings<'_>,
    threads: usize,
) -> Result<Raster> {
    let transfer = transfer_of(source).ok_or_else(not_hdr)?;
    let (method, space) = (settings.method()?, settings.space(transfer));
    let row = raster.width as usize * raster.channels;
    let alpha = raster.channels == 4;
    macro_rules! mapper {
        ($rgb:ident, $rgba:ident) => {
            if alpha {
                gainforge::$rgba(source, target, method, space)
            } else {
                gainforge::$rgb(source, target, method, space)
            }
            .map_err(|error| ImgSeqError::new(format!("tone mapping failed: {error}")))?
        };
    }
    // Not the 8-bit one, which comes out far darker than the others.
    let mapper = match raster.bit_depth {
        10 => mapper!(create_tone_mapper_rgb10, create_tone_mapper_rgba10),
        12 => mapper!(create_tone_mapper_rgb12, create_tone_mapper_rgba12),
        14 => mapper!(create_tone_mapper_rgb14, create_tone_mapper_rgba14),
        16 => mapper!(create_tone_mapper_rgb16, create_tone_mapper_rgba16),
        other => {
            return Err(ImgSeqError::new(format!(
                "{other}-bit samples cannot be tone mapped"
            )));
        }
    };
    let samples: Vec<u16> = raster
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&bytes| u16::from_ne_bytes(bytes))
        .collect();
    let data = rows(&mapper, &samples, row, threads)?
        .into_iter()
        .flat_map(u16::to_ne_bytes)
        .collect();
    Ok(raster_of(
        raster.width,
        raster.height,
        raster.channels,
        raster.bit_depth,
        data,
    ))
}

const PQ_M1: f32 = 0.159_301_76;
const PQ_M2: f32 = 78.84375;

fn pq_eotf(coded: f32, power: f32) -> f32 {
    let p = coded.max(0.0).powf(1.0 / power);
    ((p - 0.835_937_5).max(0.0) / (18.851_563 - 18.6875 * p)).powf(1.0 / PQ_M1)
}

fn pq_oetf(light: f32, power: f32) -> f32 {
    let p = light.max(0.0).powf(PQ_M1);
    ((0.835_937_5 + 18.851_563 * p) / (1.0 + 18.6875 * p)).powf(power)
}

type Matrix = [[f32; 3]; 3];

fn times(matrix: &Matrix, v: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// `JzAzBz` (Safdar et al., 2017), of absolute XYZ with a D65 white.
// The constants are as published.
#[allow(clippy::excessive_precision)]
mod jz {
    use super::{Matrix, pq_eotf, pq_oetf, times};

    const B: f32 = 1.15;
    const G: f32 = 0.66;
    const D: f32 = -0.56;
    const D0: f32 = 1.629_55e-11;
    /// The exponent, 1.7 times PQ's.
    const P: f32 = 134.034_38;
    const LMS: Matrix = [
        [0.414_789_72, 0.579_999, 0.014_648],
        [-0.201_51, 1.120_649, 0.053_100_8],
        [-0.016_600_8, 0.264_8, 0.668_479_9],
    ];
    const FROM_LMS: Matrix = [
        [1.924_226_4, -1.004_792_3, 0.037_651_4],
        [0.350_316_76, 0.726_481_2, -0.065_384_42],
        [-0.090_982_81, -0.312_728_3, 1.522_766_6],
    ];
    const IAB: Matrix = [
        [0.5, 0.5, 0.0],
        [3.524, -4.066_708, 0.542_708],
        [0.199_076, 1.096_799, -1.295_875],
    ];
    const FROM_IAB: Matrix = [
        [1.0, 0.138_605_04, 0.058_047_32],
        [1.0, -0.138_605_04, -0.058_047_32],
        [1.0, -0.096_019_24, -0.811_891_9],
    ];

    pub fn of([x, y, z]: [f32; 3]) -> [f32; 3] {
        let shifted = [B * x - (B - 1.0) * z, G * y - (G - 1.0) * x, z];
        let lms = times(&LMS, shifted).map(|v| pq_oetf(v / 10000.0, P));
        let [i, a, b] = times(&IAB, lms);
        [(1.0 + D) * i / (1.0 + D * i) - D0, a, b]
    }

    pub fn to_xyz([j, a, b]: [f32; 3]) -> [f32; 3] {
        let j = j + D0;
        let i = j / (1.0 + D - D * j);
        let lms = times(&FROM_IAB, [i, a, b]).map(|v| pq_eotf(v, P) * 10000.0);
        let [x, y, z] = times(&FROM_LMS, lms);
        let x = (x + (B - 1.0) * z) / B;
        [x, (y + (G - 1.0) * x) / G, z]
    }

    /// The luminance of the neutral that is as light as `j`.
    pub fn gray_luminance(j: f32, white: [f32; 3]) -> f32 {
        // LMS of a neutral are all but equal to a constant times luminance.
        let scale = |v: [f32; 3]| times(&LMS, v)[1];
        let [x, y, z] = white;
        let k = scale([B * x - (B - 1.0) * z, G * y - (G - 1.0) * x, z]);
        let j = j + D0;
        pq_eotf(j / (1.0 + D - D * j), P) * 10000.0 / k
    }
}

/// D65 with a luminance of one.
const D65: [f32; 3] = [0.950_456, 1.0, 1.089_058];
/// Bradford, from the D50 that profile colorants are given in.
const D50_TO_D65: Matrix = [
    [0.955_576_6, -0.023_039_3, 0.063_163_6],
    [-0.028_289_5, 1.009_941_6, 0.021_007_7],
    [0.012_298_2, -0.020_483, 1.329_909_8],
];

fn inverse(m: Matrix) -> Matrix {
    let cofactor = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let determinant: f32 = (0..3).map(|c| m[0][c] * cofactor(0, c)).sum();
    std::array::from_fn(|r| std::array::from_fn(|c| cofactor(c, r) / determinant))
}

/// Maps only how light a pixel is, in Yrg (its chromaticity stays) or `JzAzBz`
/// (its perceived colour does), and gives linear light in the source primaries
/// with 1.0 at display white. `raster` is 16 bits or fewer, PQ or HLG.
pub fn by_lightness(
    raster: &Raster,
    source: &ColorProfile,
    target: &ColorProfile,
    settings: Settings<'_>,
    threads: usize,
) -> Result<Raster> {
    let transfer = transfer_of(source).ok_or_else(not_hdr)?;
    let perceptual = settings.space == "jzazbz";
    let mapper = gainforge::create_tone_mapper_rgb16(
        source,
        target,
        settings.method()?,
        MappingColorSpace::Rgb(RgbToneMapperParameters {
            exposure: 1.0,
            gamut_clipping: GamutClipping::Clip,
        }),
    )
    .map_err(|error| ImgSeqError::new(format!("tone mapping failed: {error}")))?;
    // What the curve's input of 1.0 is, in SDR whites.
    let unit = if settings.method == "bt2408" {
        settings.content_peak / SDR_WHITE
    } else {
        1.0
    };
    let top = (1u32 << raster.bit_depth) - 1;
    let linear: Vec<f32> = (0..=top)
        .map(|code| {
            let coded = code as f32 / top as f32;
            settings.exposure
                * if transfer == TransferCharacteristics::Hlg {
                    let scene = if coded <= 0.5 {
                        coded * coded / 3.0
                    } else {
                        (((coded - 0.559_910_7) / 0.178_832_77).exp() + 0.284_668_92) / 12.0
                    };
                    scene.powf(1.2) * 1000.0 / SDR_WHITE
                } else {
                    pq_eotf(coded, PQ_M2) * 10000.0 / SDR_WHITE
                }
        })
        .collect();
    let colorants = source.rgb_to_xyz_matrix().to_f32().v;
    let to_xyz: Matrix = std::array::from_fn(|r| {
        std::array::from_fn(|c| (0..3).map(|k| D50_TO_D65[r][k] * colorants[k][c]).sum())
    });
    let from_xyz = inverse(to_xyz);
    let luma = colorants[1];

    let channels = raster.channels;
    let width = raster.width as usize;
    let mut out = vec![0.0f32; raster.data.len() / 2];
    let share = (raster.height as usize).div_ceil(threads.clamp(1, raster.height as usize))
        * width
        * channels;
    let row = |from: &[u8], to: &mut [f32]| -> Result<()> {
        let sample = |n: usize| u16::from_ne_bytes([from[2 * n], from[2 * n + 1]]);
        let light = |n: usize| linear[usize::from(sample(n)).min(top as usize)];
        // The curve is asked about neutrals as light as each pixel.
        let mut neutral = Vec::with_capacity(width * 3);
        let mut lightness = Vec::with_capacity(width);
        for x in 0..width {
            let rgb = [0, 1, 2].map(|c| light(x * channels + c));
            let (gray, colour) = if perceptual {
                let jab = jz::of(times(&to_xyz, rgb).map(|v| v * SDR_WHITE));
                (jz::gray_luminance(jab[0], D65) / SDR_WHITE, jab)
            } else {
                (times(&[luma, [0.0; 3], [0.0; 3]], rgb)[0], rgb)
            };
            neutral.extend_from_slice(&[gray / unit; 3]);
            lightness.push((gray, colour));
        }
        mapper
            .tonemap_linearized_lane(&mut neutral)
            .map_err(|error| ImgSeqError::new(format!("tone mapping failed: {error}")))?;
        for (x, (gray, colour)) in lightness.into_iter().enumerate() {
            let mapped = neutral[x * 3 + 1].max(0.0);
            let rgb = if perceptual {
                let light = jz::of(D65.map(|v| v * mapped * SDR_WHITE))[0];
                // Colourfulness falls with lightness, and never grows.
                let keep = (light / colour[0].max(1e-9)).min(1.0);
                let xyz = jz::to_xyz([light, colour[1] * keep, colour[2] * keep]);
                times(&from_xyz, xyz).map(|v| v / SDR_WHITE)
            } else if gray > 0.0 {
                colour.map(|v| v * mapped / gray)
            } else {
                [0.0; 3]
            };
            for c in 0..3 {
                to[x * channels + c] = rgb[c].clamp(0.0, 1.0);
            }
            if channels == 4 {
                to[x * 4 + 3] = f32::from(sample(x * 4 + 3)) / top as f32;
            }
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = raster
            .data
            .chunks(share * 2)
            .zip(out.chunks_mut(share))
            .map(|(from, to)| {
                let row = &row;
                scope.spawn(move || {
                    from.chunks_exact(width * channels * 2)
                        .zip(to.chunks_exact_mut(width * channels))
                        .try_for_each(|(from, to)| row(from, to))
                })
            })
            .collect();
        workers.into_iter().try_for_each(|worker| {
            worker
                .join()
                .map_err(|_| ImgSeqError::new("tone mapping panicked"))?
        })
    })?;
    let mut data = reserve(out.len() * 4)?;
    data.extend(out.into_iter().flat_map(f32::to_ne_bytes));
    Ok(raster_of(raster.width, raster.height, channels, 32, data))
}

/// Linear light in `source`'s primaries into `target`, still as floats.
pub fn encode_light(
    raster: &Raster,
    source: &ColorProfile,
    target: &ColorProfile,
    options: icc::Options,
    alpha: bool,
    threads: usize,
) -> Result<Raster> {
    let light = icc::linear(source.clone());
    icc::Pipeline::new(light, target.clone(), options)?.apply(raster, Space::Rgb, alpha, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jzazbz_goes_back_to_where_it_came_from() {
        for xyz in [[95.0, 100.0, 109.0], [41.0, 21.0, 2.0], [1.0, 0.5, 8.0]] {
            let back = jz::to_xyz(jz::of(xyz));
            for (a, b) in xyz.iter().zip(back) {
                assert!((a - b).abs() < 0.02 * a.max(1.0), "{xyz:?} {back:?}");
            }
        }
        let gray = jz::gray_luminance(jz::of(D65.map(|v| v * 203.0))[0], D65);
        assert!((gray - 203.0).abs() < 0.5, "{gray}");
    }
}
