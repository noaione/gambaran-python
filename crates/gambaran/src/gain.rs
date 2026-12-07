//! Gain maps: reading the second picture, and applying it.

use std::sync::Arc;

use gambaran_dasar::{
    color::Cicp,
    decoder::{ProbeOptions, Source},
    error::{ImgSeqError, Result},
    raster::Raster,
};
use gambaran_kerangka::{
    animation::Rate,
    gainmap::{self, Params},
};
use moxcms::{ColorProfile, ToneReprCurve};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::{
    Image,
    convert::{self, Layout, Space, Target, load_into, raster_of, reserve, store_into},
    error, icc, interleaved, profile,
};

/// The gain map of an image: `image` is the map, and the rest says how to read
/// it. Per channel values are red, green and blue. `min`, `max` and the
/// headrooms are in stops.
#[pyclass(frozen, get_all, module = "gambaran")]
pub struct GainMap {
    image: Py<Image>,
    min: (f32, f32, f32),
    max: (f32, f32, f32),
    gamma: (f32, f32, f32),
    offset_base: (f32, f32, f32),
    offset_alternate: (f32, f32, f32),
    headroom_base: f32,
    headroom_alternate: f32,
    use_base_colour: bool,
}

/// The same primaries and white, with no curve.
fn linear(mut profile: ColorProfile) -> ColorProfile {
    let straight = Some(ToneReprCurve::Parametric(vec![1.0]));
    profile.red_trc = straight.clone();
    profile.green_trc = straight.clone();
    profile.blue_trc = straight;
    profile.cicp = None;
    profile
}

/// Colour as floats, whatever it was.
fn float_rgb(layout: Layout, raster: Raster) -> Result<(Layout, Raster)> {
    let wanted = Target {
        space: Some(Space::Rgb),
        depth: Some(32),
        ..Target::default()
    };
    let (layout, mut planes) = convert::convert(layout, &[&raster], None, wanted)?;
    Ok((layout, planes.remove(0)))
}

fn floats(raster: &Raster) -> Vec<f32> {
    let mut values = Vec::new();
    load_into(&raster.data, raster.bit_depth, &mut values);
    values
}

/// `weight` of the map applied to linear `base`, which is changed in place.
/// The map is RGB and stretched over the picture bilinearly.
fn apply(
    base: &mut [f32],
    (width, height, channels): (usize, usize, usize),
    map: &[f32],
    (map_width, map_height, map_channels): (usize, usize, usize),
    params: &Params,
    weight: f32,
) {
    // Where each pixel centre falls in the map: two samples and how far between.
    let place = |at: usize, from: usize, to: usize| {
        let point = ((at as f32 + 0.5) * to as f32 / from as f32 - 0.5).clamp(0.0, to as f32 - 1.0);
        let low = point as usize;
        (low, (low + 1).min(to - 1), point - low as f32)
    };
    for (y, line) in base.chunks_exact_mut(width * channels).enumerate() {
        let (top, bottom, down) = place(y, height, map_height);
        for (x, pixel) in line.chunks_exact_mut(channels).enumerate() {
            let (left, right, across) = place(x, width, map_width);
            for (c, value) in pixel.iter_mut().take(3).enumerate() {
                let sample = |x: usize, y: usize| map[(y * map_width + x) * map_channels + c];
                let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
                let stored = mix(
                    mix(sample(left, top), sample(right, top), across),
                    mix(sample(left, bottom), sample(right, bottom), across),
                    down,
                );
                let stops = mix(
                    params.min[c],
                    params.max[c],
                    stored.max(0.0).powf(1.0 / params.gamma[c]),
                );
                *value = (*value + params.offset_base[c]) * (stops * weight).exp2()
                    - params.offset_alternate[c];
            }
        }
    }
}

impl Image {
    /// The parameters, the map turned the way this image is, and its colours.
    fn found_gain_map(&self, py: Python<'_>) -> PyResult<Option<(gainmap::GainMap, Image)>> {
        let Some(mut found) = self.read_file(py, gainmap::find)? else {
            return Ok(None);
        };
        let Some(origin) = &self.origin else {
            return Ok(None);
        };
        let upright = origin.upright;
        let options = ProbeOptions {
            apply_rotation: upright,
            export_icc_profile: false,
            export_exif: false,
        };
        let bytes = std::mem::take(&mut found.image);
        let segment = py
            .detach(|| {
                gambaran_kerangka::decoder::probe_segment_source_with(
                    Source::from_bytes(bytes),
                    Rate::from_fps(1000, 1),
                    options,
                )
            })
            .map_err(error)?;
        let map = Image::new(segment, 0, upright, self.threads);
        // A map with no orientation of its own is stored the way the picture is.
        let turn = (upright && !found.upright).then(|| {
            gambaran_dasar::pixel::Transform::from_orientation(origin.segment.info.orientation)
        });
        let (layout, planes, palette) = map.pixels(py)?;
        let (layout, raster) = py
            .detach(|| {
                let (layout, raster) = interleaved(layout, &planes, palette)?;
                let raster = raster.into_owned();
                let raster = match turn {
                    Some(turn) => raster.transformed(turn)?,
                    None => raster,
                };
                Ok::<_, ImgSeqError>((layout, raster))
            })
            .map_err(error)?;
        let map = Image::made(py, layout, vec![raster], None, None, self.threads)?;
        Ok(Some((found, map)))
    }
}

#[pymethods]
impl Image {
    /// The gain map the file carries, or None.
    #[getter]
    fn gain_map(&self, py: Python<'_>) -> PyResult<Option<GainMap>> {
        let Some((found, image)) = self.found_gain_map(py)? else {
            return Ok(None);
        };
        let three = |[r, g, b]: [f32; 3]| (r, g, b);
        let params = found.params;
        Ok(Some(GainMap {
            image: Py::new(py, image)?,
            min: three(params.min),
            max: three(params.max),
            gamma: three(params.gamma),
            offset_base: three(params.offset_base),
            offset_alternate: three(params.offset_alternate),
            headroom_base: params.headroom_base,
            headroom_alternate: params.headroom_alternate,
            use_base_colour: params.use_base_colour,
        }))
    }

    /// The picture with its gain map applied, as linear float RGB(A) with 1.0 at
    /// SDR white.
    ///
    /// `headroom` is how many times brighter than SDR white the display goes;
    /// None applies the whole map. `tonemap()` and `icc_transform()` take the
    /// result as it is.
    #[pyo3(signature = (headroom = None))]
    fn apply_gain_map(&self, py: Python<'_>, headroom: Option<f32>) -> PyResult<Self> {
        if headroom.is_some_and(|h| !(h.is_finite() && h >= 1.0)) {
            return Err(PyValueError::new_err("headroom is 1.0 (SDR) or more"));
        }
        let Some((found, map)) = self.found_gain_map(py)? else {
            return Err(PyValueError::new_err("the image has no gain map"));
        };
        let options = profile::options("relative", false, "tetrahedral", true, false, true, false)?;
        let params = found.params;
        let span = params.headroom_alternate - params.headroom_base;
        let reached = headroom.map_or(1.0, |h| {
            ((h.log2() - params.headroom_base) / span).clamp(0.0, 1.0)
        });
        // A map that leads down, from HDR to SDR, is applied backwards.
        let weight = if span == 0.0 || reached.is_nan() {
            0.0
        } else {
            reached * span.signum()
        };
        let (layout, planes, palette) = self.pixels(py)?;
        let (map_layout, map_planes, map_palette) = map.pixels(py)?;
        let embedded = self.icc.as_deref();
        let threads = self.threads.get();
        let (layout, raster, bytes) = py
            .detach(|| {
                let (layout, raster) = interleaved(layout, &planes, palette)?;
                let source = match embedded {
                    Some(bytes) => icc::parse(bytes)?,
                    None => icc::assumed(layout.space, layout.cicp, false)?,
                };
                if icc::space_of(&source)? != Space::Rgb {
                    return Err(ImgSeqError::new("a gain map needs an RGB picture"));
                }
                let (mut layout, raster) = float_rgb(layout, raster.into_owned())?;
                let light = linear(source.clone());
                let pipeline = icc::Pipeline::new(source, light.clone(), options)?;
                let raster = pipeline.apply(&raster, layout.space, layout.alpha, threads)?;
                let mut values = floats(&raster);

                // The colours the map was made in, when not the picture's own.
                let alternate = if params.use_base_colour {
                    None
                } else if let Some(bytes) = &found.alternate_icc {
                    Some(icc::parse(bytes)?)
                } else {
                    found
                        .alternate_primaries
                        .map(|primaries| {
                            let named = Cicp {
                                primaries,
                                transfer: 13,
                                matrix: 0,
                                full_range: true,
                            };
                            icc::assumed(Space::Rgb, Some(named), false)
                        })
                        .transpose()?
                };
                let light = match alternate.map(linear) {
                    Some(alternate) => {
                        let matrix = light.transform_matrix(&alternate).to_f32().v;
                        for pixel in values.chunks_exact_mut(raster.channels) {
                            let from = [pixel[0], pixel[1], pixel[2]];
                            for (value, row) in pixel.iter_mut().zip(matrix) {
                                *value = row.iter().zip(from).map(|(m, v)| m * v).sum();
                            }
                        }
                        alternate
                    }
                    None => light,
                };

                let (map_layout, map) = interleaved(map_layout, &map_planes, map_palette)?;
                let (_, map) = float_rgb(map_layout, map.into_owned())?;
                apply(
                    &mut values,
                    (
                        raster.width as usize,
                        raster.height as usize,
                        raster.channels,
                    ),
                    &floats(&map),
                    (map.width as usize, map.height as usize, map.channels),
                    &params,
                    weight,
                );
                let mut data = reserve(values.len() * 4)?;
                store_into(32, values.into_iter(), &mut data);
                let made = raster_of(raster.width, raster.height, raster.channels, 32, data);
                layout.cicp = None;
                Ok((layout, made, icc::encode(&light)?))
            })
            .map_err(error)?;
        self.derived(py, layout, vec![raster], Some(Arc::from(bytes)))
    }
}
