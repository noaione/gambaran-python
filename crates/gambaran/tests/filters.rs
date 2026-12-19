//! Convolution and blurs, checked against reference calculations.

use std::f64::consts::PI;
use std::num::NonZeroUsize;

use gambaran::core::pixel::SampleType;
use gambaran::edit::{EditError, Samples, from_samples};
use gambaran::{Image, profile::Profile};

fn one() -> NonZeroUsize {
    NonZeroUsize::new(1).expect("one thread")
}

fn threads(count: usize) -> NonZeroUsize {
    NonZeroUsize::new(count).expect("threads")
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(
            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0x1234_5678_9ABC_DEF1),
        )
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(2_685_821_657_736_338_717)
    }

    fn range(&mut self, top: u32) -> u32 {
        (self.next() % u64::from(top)) as u32
    }

    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self, mean: f64, deviation: f64) -> f64 {
        let first = self.uniform().max(1e-12);
        let second = self.uniform();
        mean + deviation * (-2.0 * first.ln()).sqrt() * (2.0 * PI * second).cos()
    }
}

fn seed_of(shape: &[usize]) -> u64 {
    (shape.len() + shape[0]) as u64
}

fn noise_u8(shape: &[usize]) -> Vec<u8> {
    noise_u8_top(shape, 256)
}

fn noise_u8_top(shape: &[usize], top: u32) -> Vec<u8> {
    let mut rng = Rng::new(seed_of(shape));
    let count: usize = shape.iter().product();
    (0..count).map(|_| rng.range(top) as u8).collect()
}

fn noise_u16(shape: &[usize], top: u32) -> Vec<u16> {
    let mut rng = Rng::new(seed_of(shape));
    let count: usize = shape.iter().product();
    (0..count).map(|_| rng.range(top) as u16).collect()
}

fn from_u8(data: Vec<u8>, shape: Vec<usize>, count: usize) -> Image {
    from_samples(
        Samples::U8(data),
        shape,
        None,
        None,
        None,
        None,
        threads(count),
    )
    .expect("valid array")
}

fn from_u8_profile(data: Vec<u8>, shape: Vec<usize>, profile: Profile) -> Image {
    from_samples(
        Samples::U8(data),
        shape,
        None,
        None,
        None,
        Some(profile),
        one(),
    )
    .expect("valid array")
}

fn from_u16(data: Vec<u16>, shape: Vec<usize>) -> Image {
    from_samples(Samples::U16(data), shape, None, None, None, None, one()).expect("valid array")
}

fn from_f32(data: Vec<f32>, shape: Vec<usize>) -> Image {
    from_samples(Samples::F32(data), shape, None, None, None, None, one()).expect("valid array")
}

fn pixels_f64(image: &Image) -> Vec<f64> {
    let (_, planes, _) = image.plane_handles().expect("pixels");
    assert_eq!(planes.len(), 1);
    let raster = &planes[0];
    match (raster.sample(), raster.bit_depth) {
        (SampleType::Float, 32) => raster
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_ne_bytes(*b)))
            .collect(),
        (SampleType::Signed, 16) => raster
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f64::from(i16::from_ne_bytes(*b)))
            .collect(),
        (SampleType::Signed, 32) => raster
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(i32::from_ne_bytes(*b)))
            .collect(),
        (SampleType::Integer, 8) => raster.data.iter().map(|&v| f64::from(v)).collect(),
        (SampleType::Integer, depth) if depth <= 16 => raster
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f64::from(u16::from_ne_bytes(*b)))
            .collect(),
        (SampleType::Integer, 32) => raster
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(u32::from_ne_bytes(*b)))
            .collect(),
        other => panic!("unsupported sample type {other:?}"),
    }
}

fn pixel_depth(image: &Image) -> u8 {
    let (_, planes, _) = image.plane_handles().expect("pixels");
    planes[0].bit_depth
}

fn edge_index(i: i64, length: usize, mode: &str) -> Option<usize> {
    let l = length as i64;
    if (0..l).contains(&i) {
        return Some(i as usize);
    }
    match mode {
        "edge" => Some(i.clamp(0, l - 1) as usize),
        "constant" => None,
        "wrap" => Some(i.rem_euclid(l) as usize),
        "symmetric" => {
            let period = 2 * l;
            let m = i.rem_euclid(period);
            Some(if m < l {
                m as usize
            } else {
                (period - 1 - m) as usize
            })
        }
        "reflect" => {
            if l == 1 {
                return Some(0);
            }
            let period = 2 * (l - 1);
            let m = i.rem_euclid(period);
            Some(if m < l {
                m as usize
            } else {
                (period - m) as usize
            })
        }
        other => panic!("unknown edge mode {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn correlate(
    data: &[f64],
    width: usize,
    height: usize,
    channels: usize,
    kernel: &[f64],
    kernel_width: usize,
    kernel_height: usize,
    mode: &str,
) -> Vec<f64> {
    let (up, left) = (kernel_height / 2, kernel_width / 2);
    let mut out = vec![0.0; data.len()];
    for y in 0..height {
        for x in 0..width {
            for ky in 0..kernel_height {
                let source_y = y as i64 + ky as i64 - up as i64;
                let Some(my) = edge_index(source_y, height, mode) else {
                    continue;
                };
                for kx in 0..kernel_width {
                    let source_x = x as i64 + kx as i64 - left as i64;
                    let Some(mx) = edge_index(source_x, width, mode) else {
                        continue;
                    };
                    let weight = kernel[ky * kernel_width + kx];
                    for channel in 0..channels {
                        out[(y * width + x) * channels + channel] +=
                            weight * data[(my * width + mx) * channels + channel];
                    }
                }
            }
        }
    }
    out
}

fn rounded(values: &[f64], top: f64) -> Vec<f64> {
    values
        .iter()
        .map(|&v| (v + 0.5).floor().clamp(0.0, top))
        .collect()
}

fn max_abs_diff(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn as_f64(data: &[u8]) -> Vec<f64> {
    data.iter().map(|&v| f64::from(v)).collect()
}

fn as_f64_u16(data: &[u16]) -> Vec<f64> {
    data.iter().map(|&v| f64::from(v)).collect()
}

fn kernel_f32(kernel: &[f64], scale: Option<f64>) -> Vec<Vec<f32>> {
    let sum: f64 = kernel.iter().sum();
    let scale = scale.unwrap_or(if sum == 0.0 { 1.0 } else { sum });
    let width = (kernel.len() as f64).sqrt() as usize;
    kernel
        .chunks(width)
        .map(|row| row.iter().map(|&v| (v / scale) as f32).collect())
        .collect()
}

fn flat_kernel(rows: &[Vec<f32>]) -> Vec<f64> {
    rows.iter()
        .flat_map(|row| row.iter().map(|&v| f64::from(v)))
        .collect()
}

fn gaussian_kernel_size(sigma: f64) -> usize {
    let size = (((sigma - 0.8) / 0.3 + 1.0) * 2.0 + 1.0).max(3.0) as usize;
    if size.is_multiple_of(2) {
        size + 1
    } else {
        size
    }
}

fn gaussian_weights(sigma: f64) -> (Vec<f64>, usize) {
    let size = gaussian_kernel_size(sigma);
    let margin = size / 2;
    let mut weights: Vec<f64> = (0..size)
        .map(|index| {
            let at = index as f64 - margin as f64;
            (-0.5 * (at / sigma).powi(2)).exp()
        })
        .collect();
    let sum: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= sum;
    }
    (weights, margin)
}

fn gaussian(data: &[f64], width: usize, height: usize, channels: usize, sigma: f64) -> Vec<f64> {
    let (weights, margin) = gaussian_weights(sigma);
    let mut across = vec![0.0; data.len()];
    for y in 0..height {
        for x in 0..width {
            for (k, &weight) in weights.iter().enumerate() {
                let sx = (x as i64 + k as i64 - margin as i64).clamp(0, width as i64 - 1) as usize;
                for channel in 0..channels {
                    across[(y * width + x) * channels + channel] +=
                        weight * data[(y * width + sx) * channels + channel];
                }
            }
        }
    }
    let mut out = vec![0.0; data.len()];
    for y in 0..height {
        for x in 0..width {
            for (k, &weight) in weights.iter().enumerate() {
                let sy = (y as i64 + k as i64 - margin as i64).clamp(0, height as i64 - 1) as usize;
                for channel in 0..channels {
                    out[(y * width + x) * channels + channel] +=
                        weight * across[(sy * width + x) * channels + channel];
                }
            }
        }
    }
    out
}

fn weigh(data: &[f64], channels: usize, top: f64, divide: bool) -> Vec<f64> {
    let mut out = data.to_vec();
    for pixel in out.chunks_exact_mut(channels) {
        if let Some((alpha_value, colour)) = pixel.split_last_mut() {
            let alpha = *alpha_value / top;
            for value in colour {
                *value = if divide {
                    if alpha > 0.0 { *value / alpha } else { 0.0 }
                } else {
                    *value * alpha
                };
            }
        }
    }
    out
}

fn windows(
    data: &[f64],
    width: usize,
    height: usize,
    channels: usize,
    size: usize,
    want_min: bool,
) -> Vec<f64> {
    let margin = (size / 2) as i64;
    let mut out = vec![0.0; data.len()];
    for y in 0..height {
        for x in 0..width {
            for channel in 0..channels {
                let mut best = if want_min {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                for dy in 0..size as i64 {
                    let yy = (y as i64 + dy - margin).clamp(0, height as i64 - 1) as usize;
                    for dx in 0..size as i64 {
                        let xx = (x as i64 + dx - margin).clamp(0, width as i64 - 1) as usize;
                        let value = data[(yy * width + xx) * channels + channel];
                        best = if want_min {
                            best.min(value)
                        } else {
                            best.max(value)
                        };
                    }
                }
                out[(y * width + x) * channels + channel] = best;
            }
        }
    }
    out
}

fn expect_invalid<T>(result: Result<T, EditError>, needle: &str) {
    match result {
        Err(EditError::Invalid(message)) => {
            assert!(
                message.contains(needle),
                "expected {needle:?} in {message:?}"
            );
        }
        Err(other) => panic!("expected Invalid containing {needle:?}, got {other:?}"),
        Ok(_) => panic!("expected Invalid containing {needle:?}, got Ok"),
    }
}

const KERNEL: [f64; 9] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

#[test]
fn filter_is_a_correlation() {
    let numpy_modes = [
        ("clamp", "edge"),
        ("reflect", "symmetric"),
        ("reflect101", "reflect"),
        ("wrap", "wrap"),
        ("constant", "constant"),
    ];
    for shape in [
        vec![17, 23],
        vec![17, 23, 2],
        vec![17, 23, 3],
        vec![17, 23, 4],
    ] {
        let channels = shape.get(2).copied().unwrap_or(1);
        let array = noise_u8(&shape);
        let image = from_u8(array.clone(), shape.clone(), 1);
        let kernel = kernel_f32(&KERNEL, None);
        for (edge, mode) in numpy_modes {
            let got = pixels_f64(
                &image
                    .filter(kernel.clone(), None, 0.0, edge)
                    .expect("filter"),
            );
            let expected = rounded(
                &correlate(
                    &as_f64(&array),
                    23,
                    17,
                    channels,
                    &flat_kernel(&kernel),
                    3,
                    3,
                    mode,
                ),
                255.0,
            );
            assert!(
                max_abs_diff(&got, &expected) <= 1.0,
                "shape {shape:?}, edge {edge}"
            );
        }
    }
}

#[test]
fn filter_of_deep_images() {
    let kernel = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
    let rows: Vec<Vec<f32>> = kernel
        .iter()
        .map(|row| row.iter().map(|&v| v as f32).collect())
        .collect();
    let evaluate: Vec<f64> = rows.iter().flatten().map(|&v| f64::from(v)).collect();

    let u16_array = noise_u16(&[13, 19, 3], 65_536);
    let image = from_u16(u16_array.clone(), vec![13, 19, 3]);
    let got = pixels_f64(
        &image
            .filter(rows.clone(), Some(1.0), 0.25 * 65_535.0, "clamp")
            .expect("filter"),
    );
    let mut expected = correlate(&as_f64_u16(&u16_array), 19, 13, 3, &evaluate, 3, 3, "edge");
    for value in &mut expected {
        *value += 0.25 * 65_535.0;
    }
    let expected = rounded(&expected, 65_535.0);
    assert!(max_abs_diff(&got, &expected) <= 1.0);

    let float_array: Vec<f32> = noise_u8(&[13, 19, 3])
        .into_iter()
        .map(|v| v as f32 / 255.0)
        .collect();
    let floats: Vec<f64> = float_array.iter().map(|&v| f64::from(v)).collect();
    let image = from_f32(float_array, vec![13, 19, 3]);
    let got = pixels_f64(
        &image
            .filter(rows, Some(1.0), 0.25, "clamp")
            .expect("filter"),
    );
    let mut expected = correlate(&floats, 19, 13, 3, &evaluate, 3, 3, "edge");
    for value in &mut expected {
        *value += 0.25;
    }
    assert!(max_abs_diff(&got, &expected) <= 1e-4);
}

#[test]
fn filter_scale_and_offset() {
    let array = noise_u8(&[9, 9]);
    let image = from_u8(array.clone(), vec![9, 9], 1);
    let expected = as_f64(&array);
    let identity = vec![
        vec![0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0],
    ];
    assert_eq!(
        pixels_f64(
            &image
                .filter(identity.clone(), None, 0.0, "clamp")
                .expect("filter")
        ),
        expected
    );
    let halved: Vec<f64> = expected
        .iter()
        .map(|&v| f64::from((v / 2.0) as f32))
        .collect();
    assert_eq!(
        pixels_f64(
            &image
                .filter(identity.clone(), Some(2.0), 0.0, "clamp")
                .expect("filter")
        ),
        rounded(&halved, 255.0)
    );
    let brighter: Vec<f64> = expected.iter().map(|&v| (v + 10.0).min(255.0)).collect();
    assert_eq!(
        pixels_f64(
            &image
                .filter(identity.clone(), None, 10.0, "clamp")
                .expect("filter")
        ),
        brighter
    );
    let edge = image
        .filter(
            vec![
                vec![0.0, -1.0, 0.0],
                vec![-1.0, 4.0, -1.0],
                vec![0.0, -1.0, 0.0],
            ],
            None,
            0.0,
            "clamp",
        )
        .expect("filter");
    assert_eq!(pixel_depth(&edge), 8);
    assert_eq!(
        pixels_f64(
            &image
                .filter(vec![vec![1.0]], Some(1.0), 0.0, "clamp")
                .expect("filter")
        ),
        expected
    );
}

#[test]
fn filter_matches_pillow_with_rows_reversed() {
    for size in [3usize, 5] {
        let mut rng = Rng::new(size as u64);
        let count = size * size;
        let entries: Vec<f64> = (0..count).map(|_| f64::from(rng.range(9))).collect();
        let sum: f64 = entries.iter().sum();
        let weights: Vec<f64> = entries.iter().map(|&v| v / sum).collect();
        let mut reversed_weights = weights.clone();
        for y in 0..size / 2 {
            let other = size - 1 - y;
            for x in 0..size {
                reversed_weights.swap(y * size + x, other * size + x);
            }
        }
        let reversed_rows: Vec<Vec<f32>> = reversed_weights
            .chunks(size)
            .map(|row| row.iter().map(|&v| v as f32).collect())
            .collect();
        let used: Vec<f64> = reversed_rows
            .iter()
            .flatten()
            .map(|&v| f64::from(v))
            .collect();
        let array = noise_u8(&[21, 29, 3]);
        let image = from_u8(array.clone(), vec![21, 29, 3], 1);
        let got = pixels_f64(
            &image
                .filter(reversed_rows, None, 0.0, "clamp")
                .expect("filter"),
        );
        let expected = rounded(
            &correlate(&as_f64(&array), 29, 21, 3, &used, size, size, "edge"),
            255.0,
        );
        let margin = size / 2;
        for y in margin..21 - margin {
            for x in margin..29 - margin {
                for channel in 0..3 {
                    let at = (y * 29 + x) * 3 + channel;
                    assert!(
                        (got[at] - expected[at]).abs() <= 1.0,
                        "size {size} at ({x}, {y}) channel {channel}"
                    );
                }
            }
        }
    }
}

#[test]
fn filter_keeps_what_the_image_has() {
    let profile = Profile::builtin("display-p3").expect("display-p3");
    let image = from_u8_profile(noise_u8(&[8, 9, 3]), vec![8, 9, 3], profile);
    let made = image
        .filter(vec![vec![1.0]], None, 0.0, "clamp")
        .expect("filter");
    assert_eq!(made.mode(), "RGB");
    assert_eq!(made.size(), image.size());
    assert!(made.profile().expect("profile").is_some());
}

#[test]
fn filter_refuses_bad_kernels() {
    let image = from_u8(noise_u8(&[5, 5]), vec![5, 5], 1);
    let bad = vec![
        vec![],
        vec![vec![]],
        vec![vec![1.0, 2.0]],
        vec![vec![1.0], vec![2.0]],
        vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0], vec![7.0, 8.0]],
        vec![vec![f32::NAN]],
    ];
    for kernel in bad {
        expect_invalid(image.filter(kernel, None, 0.0, "clamp"), "kernel");
    }
}

#[test]
fn filter_refuses_bad_scale_and_edge() {
    let image = from_u8(noise_u8(&[5, 5]), vec![5, 5], 1);
    expect_invalid(
        image.filter(vec![vec![1.0]], Some(0.0), 0.0, "clamp"),
        "scale",
    );
    expect_invalid(image.filter(vec![vec![1.0]], None, 0.0, "mirror"), "edge");
}

#[test]
fn filter_uses_every_thread_count() {
    let array = noise_u8(&[40, 50, 3]);
    let kernel = kernel_f32(&KERNEL, None);
    let one = from_u8(array.clone(), vec![40, 50, 3], 1)
        .filter(kernel.clone(), None, 0.0, "clamp")
        .expect("filter");
    let many = from_u8(array, vec![40, 50, 3], 4)
        .filter(kernel, None, 0.0, "clamp")
        .expect("filter");
    assert_eq!(pixels_f64(&one), pixels_f64(&many));
}

#[test]
fn gaussian_blur_matches_the_sum() {
    for shape in [
        vec![23, 31],
        vec![23, 31, 2],
        vec![23, 31, 3],
        vec![23, 31, 4],
    ] {
        let channels = shape.get(2).copied().unwrap_or(1);
        let array = noise_u8(&shape);
        let image = from_u8(array.clone(), shape.clone(), 1);
        let values = as_f64(&array);
        for sigma in [0.5f32, 1.0, 2.5, 6.0] {
            let got = pixels_f64(&image.blur(sigma, "gaussian").expect("blur"));
            let expected = if channels % 2 == 0 {
                let weighed = weigh(&values, channels, 255.0, false);
                let blurred = gaussian(&weighed, 31, 23, channels, f64::from(sigma));
                weigh(&blurred, channels, 255.0, true)
            } else {
                gaussian(&values, 31, 23, channels, f64::from(sigma))
            };
            let expected = rounded(&expected, 255.0);
            assert!(
                max_abs_diff(&got, &expected) <= 1.0,
                "shape {shape:?}, sigma {sigma}"
            );
        }
    }
}

#[test]
fn gaussian_blur_of_deep_images() {
    let u16_array = noise_u16(&[19, 17, 4], 65_536);
    let image = from_u16(u16_array.clone(), vec![19, 17, 4]);
    let got = pixels_f64(&image.blur(1.5, "gaussian").expect("blur"));
    let weighed = weigh(&as_f64_u16(&u16_array), 4, 65_535.0, false);
    let blurred = gaussian(&weighed, 17, 19, 4, 1.5);
    let expected = rounded(&weigh(&blurred, 4, 65_535.0, true), 65_535.0);
    assert!(max_abs_diff(&got, &expected) <= 1.0);

    let float_array: Vec<f32> = noise_u8(&[19, 17, 4])
        .into_iter()
        .map(|v| v as f32 / 255.0)
        .collect();
    let floats: Vec<f64> = float_array.iter().map(|&v| f64::from(v)).collect();
    let image = from_f32(float_array, vec![19, 17, 4]);
    let got = pixels_f64(&image.blur(1.5, "gaussian").expect("blur"));
    let weighed = weigh(&floats, 4, 1.0, false);
    let blurred = gaussian(&weighed, 17, 19, 4, 1.5);
    let expected = weigh(&blurred, 4, 1.0, true);
    assert!(max_abs_diff(&got, &expected) <= 1e-3);
}

#[test]
fn blur_does_not_bleed_colour_from_clear_pixels() {
    let mut rgba = vec![0u8; 9 * 9 * 4];
    for y in 0..9 {
        for x in 0..9 {
            let at = (y * 9 + x) * 4;
            if x < 4 {
                rgba[at..at + 4].copy_from_slice(&[200, 30, 30, 255]);
            } else {
                rgba[at..at + 4].copy_from_slice(&[0, 255, 0, 0]);
            }
        }
    }
    let image = from_u8(rgba, vec![9, 9, 4], 1);
    for method in ["gaussian", "box", "stack"] {
        let out = pixels_f64(&image.blur(2.0, method).expect("blur"));
        let mut seen = false;
        for pixel in out.as_chunks::<4>().0.iter() {
            if pixel[3] > 0.0 {
                seen = true;
                assert!((pixel[0] - 200.0).abs() <= 2.0, "{method}");
                assert!((pixel[1] - 30.0).abs() <= 2.0, "{method}");
                assert!((pixel[2] - 30.0).abs() <= 2.0, "{method}");
            }
        }
        assert!(seen, "{method}");
    }
}

#[test]
fn box_blur_is_the_mean_of_the_window() {
    let array = noise_u8(&[21, 25, 3]);
    let image = from_u8(array.clone(), vec![21, 25, 3], 1);
    let got = pixels_f64(&image.blur(2.0, "box").expect("blur"));
    let kernel = vec![1.0 / 25.0; 25];
    let expected = rounded(
        &correlate(&as_f64(&array), 25, 21, 3, &kernel, 5, 5, "edge"),
        255.0,
    );
    for y in 2..19 {
        for x in 2..23 {
            for channel in 0..3 {
                let at = (y * 25 + x) * 3 + channel;
                assert!((got[at] - expected[at]).abs() <= 1.0, "at ({x}, {y})");
            }
        }
    }
}

#[test]
fn blur_keeps_flat_pictures_flat_and_nothing_at_zero() {
    for method in ["gaussian", "box", "stack"] {
        let flat = vec![77u8; 16 * 20 * 3];
        let image = from_u8(flat.clone(), vec![16, 20, 3], 1);
        assert_eq!(
            pixels_f64(&image.blur(3.0, method).expect("blur")),
            as_f64(&flat),
            "{method}"
        );
        let array = noise_u8(&[7, 9, 3]);
        let image = from_u8(array.clone(), vec![7, 9, 3], 1);
        assert_eq!(
            pixels_f64(&image.blur(0.0, method).expect("blur")),
            as_f64(&array),
            "{method}"
        );
    }
}

#[test]
fn stack_blur_is_close_to_a_gaussian() {
    let (width, height) = (100usize, 80usize);
    let mut rng = Rng::new(2);
    let mut values: Vec<f64> = (0..width * height).map(|_| rng.normal(0.0, 3.0)).collect();
    for x in 0..width {
        let mut sum = 0.0;
        for y in 0..height {
            sum += values[y * width + x];
            values[y * width + x] = sum;
        }
    }
    for y in 0..height {
        let mut sum = 0.0;
        for x in 0..width {
            sum += values[y * width + x];
            values[y * width + x] = sum;
        }
    }
    let smooth: Vec<u8> = values
        .iter()
        .map(|&v| v.rem_euclid(256.0).clamp(0.0, 255.0) as u8)
        .collect();
    let image = from_u8(smooth, vec![height, width], 1);
    let exact = pixels_f64(&image.blur(3.0, "gaussian").expect("blur"));
    let stack = pixels_f64(&image.blur(6.0, "stack").expect("blur"));
    let mut total = 0.0;
    let mut count = 0usize;
    for y in 10..height - 10 {
        for x in 10..width - 10 {
            total += (exact[y * width + x] - stack[y * width + x]).abs();
            count += 1;
        }
    }
    assert!(total / (count as f64) < 2.0);
}

#[test]
fn blur_keeps_what_the_image_has() {
    let profile = Profile::builtin("display-p3").expect("display-p3");
    let image = from_u8_profile(noise_u8(&[8, 9, 3]), vec![8, 9, 3], profile);
    let made = image.blur(1.0, "gaussian").expect("blur");
    assert_eq!((made.mode(), made.size()), ("RGB", image.size()));
    assert!(made.profile().expect("profile").is_some());
}

#[test]
fn blur_gives_the_same_with_any_thread_count() {
    let array = noise_u8(&[60, 70, 4]);
    for method in ["gaussian", "box", "stack"] {
        let one = from_u8(array.clone(), vec![60, 70, 4], 1)
            .blur(3.0, method)
            .expect("blur");
        let many = from_u8(array.clone(), vec![60, 70, 4], 4)
            .blur(3.0, method)
            .expect("blur");
        assert_eq!(pixels_f64(&one), pixels_f64(&many), "{method}");
    }
}

#[test]
fn blur_refuses_bad_radii() {
    let image = from_u8(noise_u8(&[5, 5]), vec![5, 5], 1);
    for radius in [-1.0f32, f32::NAN, f32::INFINITY, 1001.0] {
        expect_invalid(image.blur(radius, "gaussian"), "radius");
    }
}

#[test]
fn blur_refuses_unknown_methods() {
    let image = from_u8(noise_u8(&[5, 5]), vec![5, 5], 1);
    expect_invalid(image.blur(1.0, "tent"), "method");
}

#[test]
fn min_and_max_filters_match_reference() {
    for shape in [
        vec![17, 23],
        vec![17, 23, 2],
        vec![17, 23, 3],
        vec![17, 23, 4],
    ] {
        let channels = shape.get(2).copied().unwrap_or(1);
        let array = noise_u8(&shape);
        let image = from_u8(array.clone(), shape.clone(), 1);
        let values = as_f64(&array);
        for size in [1usize, 3, 5, 9] {
            assert_eq!(
                pixels_f64(&image.min_filter(size).expect("min")),
                windows(&values, 23, 17, channels, size, true),
                "min size {size} shape {shape:?}"
            );
            assert_eq!(
                pixels_f64(&image.max_filter(size).expect("max")),
                windows(&values, 23, 17, channels, size, false),
                "max size {size} shape {shape:?}"
            );
        }
    }
}

#[test]
fn min_and_max_filters_of_deep_images() {
    let u16_array = noise_u16(&[15, 19, 3], 65_536);
    let image = from_u16(u16_array.clone(), vec![15, 19, 3]);
    let values = as_f64_u16(&u16_array);
    assert_eq!(
        pixels_f64(&image.min_filter(5).expect("min")),
        windows(&values, 19, 15, 3, 5, true)
    );
    assert_eq!(
        pixels_f64(&image.max_filter(5).expect("max")),
        windows(&values, 19, 15, 3, 5, false)
    );

    let float_array: Vec<f32> = noise_u16(&[15, 19, 3], 65_536)
        .into_iter()
        .map(|v| (f64::from(v) / 65_535.0) as f32)
        .collect();
    let floats: Vec<f64> = float_array.iter().map(|&v| f64::from(v)).collect();
    let image = from_f32(float_array, vec![15, 19, 3]);
    assert_eq!(
        pixels_f64(&image.min_filter(5).expect("min")),
        windows(&floats, 19, 15, 3, 5, true)
    );
    assert_eq!(
        pixels_f64(&image.max_filter(5).expect("max")),
        windows(&floats, 19, 15, 3, 5, false)
    );
}

#[test]
fn min_and_max_filters_match_pillow() {
    let array = noise_u8(&[21, 29, 3]);
    let image = from_u8(array.clone(), vec![21, 29, 3], 1);
    let values = as_f64(&array);
    let minimum = windows(&values, 29, 21, 3, 5, true);
    let maximum = windows(&values, 29, 21, 3, 5, false);
    let got_min = pixels_f64(&image.min_filter(5).expect("min"));
    let got_max = pixels_f64(&image.max_filter(5).expect("max"));
    for y in 2..19 {
        for x in 2..27 {
            for channel in 0..3 {
                let at = (y * 29 + x) * 3 + channel;
                assert_eq!(got_min[at], minimum[at]);
                assert_eq!(got_max[at], maximum[at]);
            }
        }
    }
}

#[test]
fn min_and_max_filters_are_the_same_with_any_thread_count() {
    let array = noise_u8(&[70, 50, 3]);
    for want_min in [true, false] {
        let one = from_u8(array.clone(), vec![70, 50, 3], 1);
        let many = from_u8(array.clone(), vec![70, 50, 3], 4);
        let first = if want_min {
            one.min_filter(7).expect("min")
        } else {
            one.max_filter(7).expect("max")
        };
        let second = if want_min {
            many.min_filter(7).expect("min")
        } else {
            many.max_filter(7).expect("max")
        };
        assert_eq!(pixels_f64(&first), pixels_f64(&second));
    }
}

#[test]
fn min_and_max_filters_refuse_bad_sizes() {
    let image = from_u8(noise_u8(&[5, 5]), vec![5, 5], 1);
    for size in [0usize, 2, 4, 257, usize::MAX] {
        expect_invalid(image.min_filter(size), "size");
        expect_invalid(image.max_filter(size), "size");
    }
}
