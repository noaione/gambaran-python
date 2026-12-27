//! HDR to SDR: `gainforge`'s curves, applied to linear light here.
//!
//! Only the curves are used. Its own pipeline takes luminance weights from the
//! D50 adapted profile matrix, comes out far darker at 8 bits, hands BT.2408
//! values on another scale than it reads, tints gray in its Yrg space and puts
//! curves made for light onto a perceptual lightness in its `JzAzBz` one.

use gainforge::{
    AgxCustomLook, AgxLook, FilmicSplineParameters, GainHdrMetadata, GamutClipping,
    MappingColorSpace, RgbToneMapperParameters, ToneMappingMethod,
};
use gambaran_dasar::{
    error::{ImgSeqError, Result},
    raster::Raster,
};
use moxcms::{ColorProfile, Rgb, TransferCharacteristics, Xyzd};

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
}

fn failed(error: impl std::fmt::Display) -> ImgSeqError {
    ImgSeqError::new(format!("tone mapping failed: {error}"))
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

const PQ_M1: f32 = 0.159_301_76;
const PQ_M2: f32 = 78.84375;

fn pq_eotf(coded: f32, power: f32) -> f32 {
    let p = coded.clamp(0.0, 1.0).powf(1.0 / power);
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
        let j = (j + D0).max(0.0);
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
        let j = (j + D0).max(0.0);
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

/// How the stored samples become light, 1.0 being SDR white.
enum Decode {
    /// PQ, or HLG's scene light, by code value.
    Table(Vec<f32>),
    /// Float samples, which are light already.
    Light,
}

/// The tone mapped picture as linear floats in `target`'s primaries, 1.0 being
/// display white. `raster` is RGB or RGBA: PQ or HLG integers as `source`
/// describes, or linear floats with 1.0 at SDR white.
pub fn map(
    raster: &Raster,
    source: &ColorProfile,
    target: &ColorProfile,
    settings: Settings<'_>,
    threads: usize,
) -> Result<Raster> {
    let float = raster.bit_depth == 32;
    let transfer = match transfer_of(source) {
        _ if float => None,
        Some(transfer) => Some(transfer),
        None => {
            return Err(ImgSeqError::new(
                "the source is not PQ or HLG, so there is nothing to map",
            ));
        }
    };
    let hlg = transfer == Some(TransferCharacteristics::Hlg);
    let decode = if float {
        Decode::Light
    } else {
        let top = (1u32 << raster.bit_depth) - 1;
        Decode::Table(
            (0..=top)
                .map(|code| {
                    let coded = code as f32 / top as f32;
                    if !hlg {
                        pq_eotf(coded, PQ_M2) * 10000.0 / SDR_WHITE
                    } else if coded <= 0.5 {
                        coded * coded / 3.0
                    } else {
                        (((coded - 0.559_910_7) / 0.178_832_77).exp() + 0.284_668_92) / 12.0
                    }
                })
                .collect(),
        )
    };

    // Profile colorants are adapted to D50; luminance and JzAzBz want D65.
    let colorants = source.rgb_to_xyz_matrix().to_f32().v;
    let to_xyz: Matrix = std::array::from_fn(|r| {
        std::array::from_fn(|c| (0..3).map(|k| D50_TO_D65[r][k] * colorants[k][c]).sum())
    });
    let from_xyz = inverse(to_xyz);
    let luma = to_xyz[1];
    // Colorants are adapted to D50 and rounded, so the transform leaves a
    // neutral a few f32 steps off; relative colorimetry wants white as white.
    let gamut: Matrix = source.transform_matrix(target).to_f32().v.map(|row| {
        let sum = row[0] + row[1] + row[2];
        row.map(|v| if sum.is_normal() { v / sum } else { v })
    });

    // The curves find their own luminance weights in the profile given.
    let mut weighed = source.clone();
    let colorant = |c: usize| {
        Xyzd::new(
            f64::from(to_xyz[0][c]),
            f64::from(to_xyz[1][c]),
            f64::from(to_xyz[2][c]),
        )
    };
    weighed.red_colorant = colorant(0);
    weighed.green_colorant = colorant(1);
    weighed.blue_colorant = colorant(2);
    let mapper = gainforge::create_tone_mapper_rgb16(
        &weighed,
        target,
        settings.method()?,
        MappingColorSpace::Rgb(RgbToneMapperParameters {
            exposure: 1.0,
            gamut_clipping: GamutClipping::Clip,
        }),
    )
    .map_err(failed)?;
    // What the curve's input of 1.0 is, in SDR whites: BT.2408 reads it as the
    // content peak.
    let unit = if settings.method == "bt2408" {
        settings.content_peak / SDR_WHITE
    } else {
        1.0
    };

    let channels = raster.channels;
    let width = raster.width as usize;
    let size = usize::from(raster.bit_depth.div_ceil(8));
    let row_bytes = width * channels * size;
    let row = |from: &[u8], to: &mut [f32]| -> Result<()> {
        let light = |n: usize| match &decode {
            Decode::Light => f32::from_ne_bytes(std::array::from_fn(|b| from[4 * n + b])).max(0.0),
            Decode::Table(table) => {
                let code = if size == 1 {
                    usize::from(from[n])
                } else {
                    usize::from(u16::from_ne_bytes([from[2 * n], from[2 * n + 1]]))
                };
                table[code.min(table.len() - 1)]
            }
        };
        // What the curve is asked about: the channels, or a neutral as light as
        // the pixel.
        let mut asked = Vec::with_capacity(width * 3);
        let mut pixels = Vec::with_capacity(width);
        for x in 0..width {
            let mut rgb = [0, 1, 2].map(|c| light(x * channels + c));
            if hlg {
                // BT.2100's system gamma, on luminance, for a 1000 cd/m² screen.
                let scene = times(&[luma, [0.0; 3], [0.0; 3]], rgb)[0];
                let gain = scene.max(0.0).powf(0.2) * 1000.0 / SDR_WHITE;
                rgb = rgb.map(|v| v * gain);
            }
            let rgb = rgb.map(|v| v * settings.exposure);
            let (gray, colour) = match settings.space {
                "jzazbz" => {
                    let jab = jz::of(times(&to_xyz, rgb).map(|v| v * SDR_WHITE));
                    (jz::gray_luminance(jab[0], D65) / SDR_WHITE, jab)
                }
                "yrg" => (times(&[luma, [0.0; 3], [0.0; 3]], rgb)[0], rgb),
                _ => (0.0, rgb),
            };
            let ask = if settings.space == "rgb" {
                rgb
            } else {
                [gray; 3]
            };
            asked.extend_from_slice(&ask.map(|v| v / unit));
            pixels.push((gray, colour));
        }
        mapper.tonemap_linearized_lane(&mut asked).map_err(failed)?;
        for (x, (gray, colour)) in pixels.into_iter().enumerate() {
            let answer = [asked[x * 3], asked[x * 3 + 1], asked[x * 3 + 2]];
            let rgb = match settings.space {
                "jzazbz" => {
                    let light = jz::of(D65.map(|v| v * answer[1].max(0.0) * SDR_WHITE))[0];
                    // Colourfulness falls with lightness, and never grows.
                    let keep = (light / colour[0].max(1e-9)).min(1.0);
                    let xyz = jz::to_xyz([light, colour[1] * keep, colour[2] * keep]);
                    times(&from_xyz, xyz).map(|v| v / SDR_WHITE)
                }
                "yrg" if gray > 0.0 => colour.map(|v| v * answer[1].max(0.0) / gray),
                "yrg" => [0.0; 3],
                _ => answer,
            };
            // Into the target's colours; what is too bright keeps its hue.
            let moved = times(&gamut, rgb).map(|v| v.max(0.0));
            let over = moved.into_iter().fold(1.0, f32::max);
            for c in 0..3 {
                to[x * channels + c] = if over.is_finite() {
                    moved[c] / over
                } else if moved[c].is_finite() {
                    0.0
                } else {
                    1.0
                };
            }
            if channels == 4 {
                let n = x * 4 + 3;
                to[n] = match &decode {
                    Decode::Light => light(n).min(1.0),
                    Decode::Table(table) => {
                        let code = if size == 1 {
                            f32::from(from[n])
                        } else {
                            f32::from(u16::from_ne_bytes([from[2 * n], from[2 * n + 1]]))
                        };
                        code / (table.len() - 1) as f32
                    }
                };
            }
        }
        Ok(())
    };

    let mut out = vec![0.0f32; raster.data.len() / size];
    if raster.height == 0 || raster.width == 0 {
        return Ok(raster_of(
            raster.width,
            raster.height,
            channels,
            32,
            Vec::new(),
        ));
    }
    if raster.height == 0 || raster.width == 0 {
        return Ok(raster_of(
            raster.width,
            raster.height,
            channels,
            32,
            Vec::new(),
        ));
    }
    let share = (raster.height as usize).div_ceil(threads.clamp(1, raster.height as usize));
    std::thread::scope(|scope| {
        let workers: Vec<_> = raster
            .data
            .chunks(share * row_bytes)
            .zip(out.chunks_mut(share * width * channels))
            .map(|(from, to)| {
                let row = &row;
                scope.spawn(move || {
                    from.chunks_exact(row_bytes)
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

/// Linear light in `target`'s primaries through its curve, still as floats.
pub fn encode(
    raster: &Raster,
    target: &ColorProfile,
    options: icc::Options,
    alpha: bool,
    threads: usize,
) -> Result<Raster> {
    let light = icc::linear(target.clone());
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

    #[test]
    fn out_of_range_pq_and_jzazbz_stay_finite() {
        assert!(pq_eotf(1.2, PQ_M2).is_finite());
        assert!(pq_eotf(-0.5, PQ_M2).is_finite());
        let xyz = jz::to_xyz([-1.0, 2.0, -2.0]);
        assert!(xyz.into_iter().all(f32::is_finite), "{xyz:?}");
        assert!(jz::gray_luminance(-1.0, D65).is_finite());
    }
}
