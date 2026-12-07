//! HDR to SDR, by `gainforge`.

use gainforge::{
    AgxLook, FilmicSplineParameters, GainHdrMetadata, GamutClipping, MappingColorSpace,
    RgbToneMapperParameters, ToneMapping, ToneMappingMethod,
};
use gambaran_dasar::{
    error::{ImgSeqError, Result},
    raster::Raster,
};
use moxcms::{CicpProfile, ColorProfile, MatrixCoefficients, TransferCharacteristics};

use crate::convert::{raster_of, reserve};

/// The luminance of SDR white, which `gainforge` assumes.
pub const SDR_WHITE: f32 = 203.0;

/// What the curve is asked to be.
#[derive(Clone, Copy, Debug)]
pub struct Settings<'a> {
    pub method: &'a str,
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
    /// Only linear RGB: `gainforge`'s Yrg tints neutral gray, and its JzAzBz
    /// puts curves made for light onto a perceptual lightness.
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
    let transfer = transfer_of(source).ok_or_else(|| {
        ImgSeqError::new("the source is not PQ or HLG, so there is nothing to map")
    })?;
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
