//! Resampling, in whatever layout the pixels are already in.

use std::sync::{Arc, Mutex, PoisonError};

use gambaran_dasar::{
    error::{ImgSeqError, Result},
    pixel::SampleType,
    raster::Raster,
};
use pic_scale::{
    ImageSize, ImageStore, ImageStoreMut, Resampling, ResamplingFunction, Scaler, ThreadingPolicy,
};

use crate::{
    convert::{
        Layout, Space, Target, convert, load_into, raster_of, raster_with, reserve, sample_bytes,
        store_into, top,
    },
    fixed,
    kernels::Filter,
};

/// The largest side a resize will make.
pub const MAX_SIDE: u32 = 1 << 16;

/// What does the resampling.
#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    /// One of pic-scale's.
    Scaler(ResamplingFunction),
    /// The exact area average, which pic-scale's `area` is not.
    Area,
    /// One pic-scale lacks, written out in [`crate::kernels`].
    Filter(Filter),
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub kernel: Kernel,
    /// Filter light rather than encoded values.
    pub linear: bool,
    /// The values already are light, as in float files. Converting an integer
    /// image to float does not make it so.
    pub light: bool,
    pub threads: usize,
}

/// The kernel a name means: every one pic-scale has, under its own name, and the
/// ones written here.
#[must_use]
pub fn kernel(name: &str) -> Option<Kernel> {
    let filter = |filter| Some(Kernel::Filter(filter));
    match name {
        "area" => Some(Kernel::Area),
        "sinc" => filter(Filter::Sinc),
        "sincfast" => filter(Filter::SincFast),
        "jinc" => filter(Filter::Jinc),
        "parzen" => filter(Filter::Parzen),
        "cosine" => filter(Filter::Cosine),
        "lanczossharp" => filter(Filter::LanczosSharp),
        "mks2021" => filter(Filter::Mks2021),
        _ => pic_scale_kernel(name).map(Kernel::Scaler),
    }
}

fn pic_scale_kernel(name: &str) -> Option<ResamplingFunction> {
    use ResamplingFunction as F;
    Some(match name {
        "bilinear" => F::Bilinear,
        "nearest" => F::Nearest,
        "cubic" => F::Cubic,
        "mitchell-netravalli" => F::MitchellNetravalli,
        "catmull-rom" => F::CatmullRom,
        "hermite" => F::Hermite,
        "bspline" => F::BSpline,
        "hann" => F::Hann,
        "bicubic" => F::Bicubic,
        "hamming" => F::Hamming,
        "hanning" => F::Hanning,
        "ewa-hanning" => F::EwaHanning,
        "blackman" => F::Blackman,
        "ewa-blackman" => F::EwaBlackman,
        "welch" => F::Welch,
        "quadric" => F::Quadric,
        "ewa-quadric" => F::EwaQuadric,
        "gaussian" => F::Gaussian,
        "sphinx" => F::Sphinx,
        "bartlett" => F::Bartlett,
        "robidoux" => F::Robidoux,
        "ewa-robidoux" => F::EwaRobidoux,
        "robidoux-sharp" => F::RobidouxSharp,
        "ewa-robidoux-sharp" => F::EwaRobidouxSharp,
        "spline16" => F::Spline16,
        "spline36" => F::Spline36,
        "spline64" => F::Spline64,
        "kaiser" => F::Kaiser,
        "bartlett-hann" => F::BartlettHann,
        "box" => F::Box,
        "bohman" => F::Bohman,
        "lanczos2" => F::Lanczos2,
        "lanczos3" => F::Lanczos3,
        "lanczos4" => F::Lanczos4,
        "lanczos5" => F::Lanczos5,
        "lanczos6" => F::Lanczos6,
        "lanczos2-jinc" => F::Lanczos2Jinc,
        "lanczos3-jinc" => F::Lanczos3Jinc,
        "lanczos4-jinc" => F::Lanczos4Jinc,
        "lanczos5-jinc" => F::Lanczos5Jinc,
        "lanczos6-jinc" => F::Lanczos6Jinc,
        "ewa-lanczos3" => F::EwaLanczos3,
        "ginseng" => F::Ginseng,
        "ewa-ginseng" => F::EwaGinseng,
        "ewa-lanczos-sharp" => F::EwaLanczosSharp,
        "ewa-lanczos4-sharpest" => F::EwaLanczos4Sharpest,
        "ewa-lanczos-soft" => F::EwaLanczosSoft,
        "haasn-soft" => F::HaasnSoft,
        "lagrange2" => F::Lagrange2,
        "lagrange3" => F::Lagrange3,
        "ewa-mitchell-netravalli" => F::EwaMitchellNetravalli,
        "ewa-catmull-rom" => F::EwaCatmullRom,
        // The names vips and Pillow use.
        "linear" => F::Bilinear,
        "mitchell" => F::MitchellNetravalli,
        _ => return None,
    })
}

fn failed(error: impl std::fmt::Display) -> ImgSeqError {
    ImgSeqError::new(format!("resize failed: {error}"))
}

fn run<T, const N: usize>(
    plan: std::result::Result<Arc<Resampling<T, N>>, pic_scale::PicScaleError>,
    source: &[T],
    from: (usize, usize),
    to: (usize, usize),
    depth: u8,
) -> Result<Vec<T>>
where
    T: Copy + Default + std::fmt::Debug,
{
    let plan = plan.map_err(failed)?;
    let length = to.0 * to.1 * N;
    let mut out = Vec::new();
    out.try_reserve_exact(length)
        .map_err(|_| ImgSeqError::new("image does not fit in memory"))?;
    out.resize(length, T::default());
    let mut store = ImageStore::<T, N>::borrow(source, from.0, from.1).map_err(failed)?;
    store.bit_depth = usize::from(depth);
    let mut target = ImageStoreMut::<T, N>::borrow(&mut out, to.0, to.1).map_err(failed)?;
    target.bit_depth = usize::from(depth);
    plan.resample(&store, &mut target).map_err(failed)?;
    Ok(out)
}

/// For each output along an axis: the first sample it reads, and the weight of
/// each sample from there on.
pub(crate) type Taps = Vec<(usize, Vec<f32>)>;

/// For each of `to` outputs along an axis of `from` samples: the first sample it
/// covers, and the share of itself that each sample it covers makes up.
pub(crate) fn coverage(from: usize, to: usize) -> Taps {
    let (from, to) = (from as u64, to as u64);
    (0..to)
        .map(|index| {
            // In units of 1 / (from * to) every edge is a whole number.
            let (low, high) = (index * from, (index + 1) * from);
            let shares = (low / to..high.div_ceil(to))
                .map(|at| (((at + 1) * to).min(high) - (at * to).max(low)) as f32 / from as f32)
                .collect();
            ((low / to) as usize, shares)
        })
        .collect()
}

/// The taps of `filter` along an axis, the way ImageMagick and Pillow lay them:
/// shrinking stretches the kernel over the samples that land on one output, and
/// a tap past the edge is dropped with the rest renormalised, not repeated.
pub(crate) fn taps(filter: Filter, from: usize, to: usize) -> Taps {
    let ratio = to as f64 / from as f64;
    let stretch = ratio.recip().max(1.0);
    let support = (filter.support() * stretch).max(0.5);
    (0..to)
        .map(|index| {
            let centre = (index as f64 + 0.5) / ratio;
            let start = (centre - support + 0.5).max(0.0) as usize;
            let stop = ((centre + support + 0.5).min(from as f64) as usize).max(start + 1);
            let mut weights: Vec<f64> = (start..stop)
                .map(|at| filter.weight((at as f64 + 0.5 - centre) / stretch))
                .collect();
            let sum: f64 = weights.iter().sum();
            if sum.abs() > 1e-12 {
                weights.iter_mut().for_each(|weight| *weight /= sum);
            } else {
                // A kernel that sums to nothing here says nothing: take the nearest.
                weights.fill(0.0);
                weights[(centre as usize).min(from - 1) - start] = 1.0;
            }
            (
                start,
                weights.into_iter().map(|weight| weight as f32).collect(),
            )
        })
        .collect()
}

/// Hands `out`, lines `row` long, to up to `threads` threads in blocks of whole
/// lines. `fill` gets a block and the index of its first line.
///
/// There are several blocks to a thread and each takes the next one when it is
/// done, so a slow core (or one a busy neighbour has taken) does not hold up the
/// rest. The threads are scoped and made for the call: a pool kept between calls
/// would not survive a process `fork`.
pub(crate) fn fill_blocks<T: Send>(
    out: &mut [T],
    row: usize,
    threads: usize,
    fill: impl Fn(usize, &mut [T]) + Sync,
) {
    let lines = out.len() / row;
    let threads = threads.clamp(1, lines.max(1));
    if threads == 1 {
        fill(0, out);
        return;
    }
    let share = lines.div_ceil(threads * 4);
    let queue = Mutex::new(out.chunks_mut(share * row).enumerate());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
                    let Some((block, chunk)) = next else { break };
                    fill(block * share, chunk);
                }
            });
        }
    });
}

/// [`fill_blocks`], a line at a time.
pub(crate) fn fill_lines<T: Send>(
    out: &mut [T],
    row: usize,
    threads: usize,
    fill: impl Fn(usize, &mut [T]) + Sync,
) {
    fill_blocks(out, row, threads, |first, block| {
        for (y, line) in block.chunks_exact_mut(row).enumerate() {
            fill(first + y, line);
        }
    });
}

/// Floats past the last sample of a buffer read across, so a lane wider than a
/// pixel (RGB is read four at a time) may overread the final pixel.
const PAD: usize = 1;

/// One line across: output pixel `x` is the weights of `taps[x]` over `src` from
/// its first sample on, `N` channels at a time. They are read as `L` lanes, a
/// whole vector wide, so the compiler multiplies a pixel in one step; the extra
/// lane of a three channel pixel is the next one's first and is dropped.
fn across_pixels<const N: usize, const L: usize>(src: &[f32], line: &mut [f32], taps: &Taps) {
    for (pixel, (start, weights)) in line.as_chunks_mut::<N>().0.iter_mut().zip(taps) {
        let mut sum = [0.0f32; L];
        for (window, weight) in src[start * N..].windows(L).step_by(N).zip(weights) {
            let window: &[f32; L] = window.try_into().expect("a window is L long");
            for (sum, sample) in sum.iter_mut().zip(window) {
                *sum += sample * weight;
            }
        }
        pixel.copy_from_slice(&sum[..N]);
    }
}

/// [`across_pixels`] for one channel, where the lanes run along the taps instead.
fn across_gray(src: &[f32], line: &mut [f32], taps: &Taps) {
    for (out, (start, weights)) in line.iter_mut().zip(taps) {
        let samples = &src[*start..start + weights.len()];
        let (wide_weights, tail_weights) = weights.as_chunks::<8>();
        let (wide_samples, tail_samples) = samples.as_chunks::<8>();
        let mut lanes = [0.0f32; 8];
        for (weights, samples) in wide_weights.iter().zip(wide_samples) {
            for ((lane, weight), sample) in lanes.iter_mut().zip(weights).zip(samples) {
                *lane += weight * sample;
            }
        }
        let mut sum: f32 = lanes.iter().sum();
        for (weight, sample) in tail_weights.iter().zip(tail_samples) {
            sum += weight * sample;
        }
        *out = sum;
    }
}

/// Any other channel count, a sample at a time.
fn across_channels(src: &[f32], line: &mut [f32], taps: &Taps, channels: usize) {
    for (pixel, (start, weights)) in line.chunks_exact_mut(channels).zip(taps) {
        for (from, weight) in src[start * channels..].chunks_exact(channels).zip(weights) {
            for (sum, sample) in pixel.iter_mut().zip(from) {
                *sum += sample * weight;
            }
        }
    }
}

/// Every one of `rows` lines of `width` pixels, resampled across by `taps`. The
/// result has [`PAD`] floats past its end.
fn horizontal(
    src: &[f32],
    rows: usize,
    width: usize,
    channels: usize,
    taps: &Taps,
    threads: usize,
) -> Vec<f32> {
    let row = taps.len() * channels;
    let mut out = vec![0.0f32; row * rows + PAD];
    fill_lines(&mut out[..row * rows], row, threads, |y, line| {
        let src = &src[y * width * channels..];
        match channels {
            1 => across_gray(src, line, taps),
            2 => across_pixels::<2, 2>(src, line, taps),
            3 => across_pixels::<3, 4>(src, line, taps),
            4 => across_pixels::<4, 4>(src, line, taps),
            _ => across_channels(src, line, taps, channels),
        }
    });
    out
}

/// How many floats of each line one sweep of [`vertical`] works on: small enough
/// that the input lines a run of output lines share stay in the first-level
/// cache, which is what cuts the reads from the level below.
const TILE: usize = 256;

/// Lines `row` floats long, resampled down by `taps`: each output line is the
/// weighted sum of whole input lines, which is a run of multiplications the
/// length of the picture. The result has [`PAD`] floats past its end.
fn vertical(src: &[f32], row: usize, taps: &Taps, threads: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; row * taps.len() + PAD];
    fill_blocks(
        &mut out[..row * taps.len()],
        row,
        threads,
        |first, block| {
            for from in (0..row).step_by(TILE) {
                let span = from..(from + TILE).min(row);
                for (y, line) in block.chunks_exact_mut(row).enumerate() {
                    let (start, shares) = &taps[first + y];
                    let line = &mut line[span.clone()];
                    let mut sources = src[start * row..]
                        .chunks_exact(row)
                        .map(|s| &s[span.clone()]);
                    // Four lines to a sweep, so the output is read and written a
                    // quarter as often.
                    for group in shares.chunks(4) {
                        if let [a, b, c, d] = *group
                            && let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
                                sources.next(),
                                sources.next(),
                                sources.next(),
                                sources.next(),
                            )
                        {
                            let samples = s0.iter().zip(s1).zip(s2).zip(s3);
                            for (sum, (((p, q), r), t)) in line.iter_mut().zip(samples) {
                                *sum += p * a + q * b + r * c + t * d;
                            }
                        } else {
                            for share in group {
                                let Some(source) = sources.next() else { break };
                                for (sum, sample) in line.iter_mut().zip(source) {
                                    *sum += sample * share;
                                }
                            }
                        }
                    }
                }
            }
        },
    );
    out
}

/// Scales every colour of `line` by its pixel's coverage, the last channel, in
/// units of `scale`.
fn premultiply<const N: usize>(line: &mut [f32], scale: f32) {
    for pixel in line.as_chunks_mut::<N>().0 {
        let covered = pixel[N - 1] * scale;
        for colour in &mut pixel[..N - 1] {
            *colour *= covered;
        }
    }
}

/// [`premultiply`] for a channel count with no case of its own.
fn premultiply_any(line: &mut [f32], channels: usize, scale: f32) {
    for pixel in line.chunks_exact_mut(channels) {
        let covered = pixel[channels - 1] * scale;
        pixel[..channels - 1].iter_mut().for_each(|v| *v *= covered);
    }
}

/// [`unpremultiply`] for a channel count with no case of its own.
fn unpremultiply_any(line: &mut [f32], channels: usize, scale: f32) {
    for pixel in line.chunks_exact_mut(channels) {
        let covered = pixel[channels - 1] * scale;
        let undo = if covered > 1e-6 { covered.recip() } else { 0.0 };
        pixel[..channels - 1].iter_mut().for_each(|v| *v *= undo);
    }
}

/// The reverse of [`premultiply`]; a pixel with no coverage has no colour.
fn unpremultiply<const N: usize>(line: &mut [f32], scale: f32) {
    for pixel in line.as_chunks_mut::<N>().0 {
        let covered = pixel[N - 1] * scale;
        let undo = if covered > 1e-6 { covered.recip() } else { 0.0 };
        for colour in &mut pixel[..N - 1] {
            *colour *= undo;
        }
    }
}

/// Resamples with the weights given along each axis. The area average and every
/// kernel of ours are this and differ only in the weights.
fn separable(
    raster: &Raster,
    to: (u32, u32),
    alpha: bool,
    wide: &Taps,
    tall: &Taps,
    threads: usize,
) -> Result<Raster> {
    if fixed::takes(raster, alpha) {
        fixed::resample(raster, to, wide, tall, threads)
    } else {
        separable_float(raster, to, alpha, wide, tall, threads)
    }
}

/// [`separable`] in float, across and then down or the other way round.
pub(crate) fn separable_float(
    raster: &Raster,
    to: (u32, u32),
    alpha: bool,
    wide: &Taps,
    tall: &Taps,
    threads: usize,
) -> Result<Raster> {
    let channels = raster.channels;
    let (width, height) = (raster.width as usize, raster.height as usize);
    let opaque = top(raster.sample(), raster.bit_depth);
    let mut values = Vec::with_capacity(raster.data.len() / sample_bytes(raster.bit_depth) + PAD);
    load_into(&raster.data, raster.bit_depth, raster.sample(), &mut values);
    // Premultiplied, so colour under transparent pixels does not bleed out.
    let scale = opaque.recip();
    if alpha {
        let line = width * channels;
        fill_lines(
            &mut values[..line * height],
            line,
            threads,
            |_, line| match channels {
                2 => premultiply::<2>(line, scale),
                4 => premultiply::<4>(line, scale),
                _ => premultiply_any(line, channels, scale),
            },
        );
    }
    values.push(0.0);
    // Either order gives the same picture, up to rounding; do the one that
    // multiplies less. A line across is `width` pixels in and `to.0` out.
    let reach = |taps: &Taps| taps.iter().map(|(_, weights)| weights.len()).sum::<usize>();
    let (across, down) = (reach(wide), reach(tall));
    let across_first = height * across + to.0 as usize * down;
    let down_first = width * down + to.1 as usize * across;
    let row = to.0 as usize * channels;
    let mut out = if down_first < across_first {
        let mid = vertical(&values, width * channels, tall, threads);
        drop(values);
        horizontal(&mid, to.1 as usize, width, channels, wide, threads)
    } else {
        let mid = horizontal(&values, height, width, channels, wide, threads);
        drop(values);
        vertical(&mid, row, tall, threads)
    };
    out.truncate(row * to.1 as usize);
    if alpha {
        fill_lines(&mut out, row, threads, |_, line| match channels {
            2 => unpremultiply::<2>(line, scale),
            4 => unpremultiply::<4>(line, scale),
            _ => unpremultiply_any(line, channels, scale),
        });
    }
    let mut data = reserve(out.len() * sample_bytes(raster.bit_depth))?;
    store_into(
        raster.bit_depth,
        raster.sample(),
        out.into_iter(),
        &mut data,
    );
    Ok(raster_with(
        to.0,
        to.1,
        channels,
        raster.bit_depth,
        raster.sample(),
        data,
    ))
}

/// One to four interleaved channels; `alpha` says the last one is coverage.
fn packed(raster: &Raster, to: (u32, u32), alpha: bool, options: Options) -> Result<Raster> {
    let from = (raster.width as usize, raster.height as usize);
    let function = match options.kernel {
        Kernel::Scaler(function) => function,
        // pic-scale's `area` spans twice the scale, so ours is the average.
        Kernel::Area => {
            let (wide, tall) = (
                coverage(from.0, to.0 as usize),
                coverage(from.1, to.1 as usize),
            );
            return separable(raster, to, alpha, &wide, &tall, options.threads);
        }
        Kernel::Filter(filter) => {
            let (wide, tall) = (
                taps(filter, from.0, to.0 as usize),
                taps(filter, from.1, to.1 as usize),
            );
            return separable(raster, to, alpha, &wide, &tall, options.threads);
        }
    };
    let size = (to.0 as usize, to.1 as usize);
    let (source, target) = (
        ImageSize::new(from.0, from.1),
        ImageSize::new(size.0, size.1),
    );
    let mut scaler = Scaler::new(function);
    scaler.set_threading_policy(if options.threads > 1 {
        ThreadingPolicy::Fixed(options.threads)
    } else {
        ThreadingPolicy::Single
    });
    let depth = raster.bit_depth;
    let data = match (sample_bytes(depth), raster.sample()) {
        (1, _) => {
            let input = raster.data.as_slice();
            match raster.channels {
                1 => run(
                    scaler.plan_planar_resampling(source, target),
                    input,
                    from,
                    size,
                    depth,
                ),
                2 => run(
                    scaler.plan_gray_alpha_resampling(source, target, alpha),
                    input,
                    from,
                    size,
                    depth,
                ),
                3 => run(
                    scaler.plan_rgb_resampling(source, target),
                    input,
                    from,
                    size,
                    depth,
                ),
                _ => run(
                    scaler.plan_rgba_resampling(source, target, alpha),
                    input,
                    from,
                    size,
                    depth,
                ),
            }?
        }
        (2, SampleType::Integer) => {
            let input: Vec<u16> = raster
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_ne_bytes(*b))
                .collect();
            let bits = usize::from(depth);
            let out = match raster.channels {
                1 => run(
                    scaler.plan_planar_resampling16(source, target, bits),
                    &input,
                    from,
                    size,
                    depth,
                ),
                2 => run(
                    scaler.plan_gray_alpha_resampling16(source, target, alpha, bits),
                    &input,
                    from,
                    size,
                    depth,
                ),
                3 => run(
                    scaler.plan_rgb_resampling16(source, target, bits),
                    &input,
                    from,
                    size,
                    depth,
                ),
                _ => run(
                    scaler.plan_rgba_resampling16(source, target, alpha, bits),
                    &input,
                    from,
                    size,
                    depth,
                ),
            }?;
            out.iter().flat_map(|v| v.to_ne_bytes()).collect()
        }
        (_, _) => {
            let mut input = Vec::new();
            load_into(&raster.data, depth, raster.sample(), &mut input);
            let out = match raster.channels {
                1 => run(
                    scaler.plan_planar_resampling_f32(source, target),
                    &input,
                    from,
                    size,
                    depth,
                ),
                2 => run(
                    scaler.plan_gray_alpha_resampling_f32(source, target, alpha),
                    &input,
                    from,
                    size,
                    depth,
                ),
                3 => run(
                    scaler.plan_rgb_resampling_f32(source, target),
                    &input,
                    from,
                    size,
                    depth,
                ),
                _ => run(
                    scaler.plan_rgba_resampling_f32(source, target, alpha),
                    &input,
                    from,
                    size,
                    depth,
                ),
            }?;
            let mut data = Vec::new();
            store_into(depth, raster.sample(), out.into_iter(), &mut data);
            data
        }
    };
    Ok(raster_with(
        to.0,
        to.1,
        raster.channels,
        depth,
        raster.sample(),
        data,
    ))
}

/// The transfer curve linear filtering goes through, by H.273 code.
#[derive(Clone, Copy)]
enum Curve {
    Linear,
    Srgb,
    Pq,
    Hlg,
}

/// SMPTE ST 2084.
const PQ: (f32, f32, f32, f32, f32) = (
    2610.0 / 16384.0,
    2523.0 / 4096.0 * 128.0,
    3424.0 / 4096.0,
    2413.0 / 4096.0 * 32.0,
    2392.0 / 4096.0 * 32.0,
);

/// ARIB STD-B67.
const HLG: (f32, f32, f32) = (0.178_832_77, 0.284_668_92, 0.559_910_7);

impl Curve {
    // shortcut: everything not named is taken to be sRGB, which the gamma 2.2
    // spaces are close to; read the curve from the profile if one ever shows it.
    fn of(transfer: Option<u8>) -> Self {
        match transfer {
            Some(8) => Self::Linear,
            Some(16) => Self::Pq,
            Some(18) => Self::Hlg,
            _ => Self::Srgb,
        }
    }

    /// Encoded value to light, both with white or peak at 1.
    fn decode(self, v: f32) -> f32 {
        match self {
            Self::Linear => v,
            Self::Srgb if v <= 0.040_45 => v / 12.92,
            Self::Srgb => ((v + 0.055) / 1.055).powf(2.4),
            Self::Pq => {
                let (m1, m2, c1, c2, c3) = PQ;
                let p = v.powf(1.0 / m2);
                ((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1)
            }
            Self::Hlg if v <= 0.5 => v * v / 3.0,
            Self::Hlg => {
                let (a, b, c) = HLG;
                (((v - c) / a).exp() + b) / 12.0
            }
        }
    }

    fn encode(self, v: f32) -> f32 {
        match self {
            Self::Linear => v,
            Self::Srgb if v <= 0.003_130_8 => v * 12.92,
            Self::Srgb => 1.055 * v.powf(1.0 / 2.4) - 0.055,
            Self::Pq => {
                let (m1, m2, c1, c2, c3) = PQ;
                let p = v.powf(m1);
                ((c1 + c2 * p) / (1.0 + c3 * p)).powf(m2)
            }
            Self::Hlg if v <= 1.0 / 12.0 => (3.0 * v).sqrt(),
            Self::Hlg => {
                let (a, b, c) = HLG;
                a * (12.0 * v - b).ln() + c
            }
        }
    }
}

/// Resamples light: through the transfer curve into float, and back.
fn linear(
    raster: &Raster,
    to: (u32, u32),
    alpha: bool,
    curve: Curve,
    options: Options,
) -> Result<Raster> {
    if matches!(curve, Curve::Linear) {
        return packed(raster, to, alpha, options);
    }
    if raster.sample() == SampleType::Signed
        || (raster.sample() == SampleType::Integer && raster.bit_depth > 16)
    {
        return packed(raster, to, alpha, options);
    }
    let channels = raster.channels;
    let colour = channels - usize::from(alpha);
    let top = top(raster.sample(), raster.bit_depth);
    // Integers have few enough values to look up.
    let table: Vec<f32> = if raster.float {
        Vec::new()
    } else {
        (0..=top as u32)
            .map(|v| curve.decode(v as f32 / top))
            .collect()
    };
    let mut values = Vec::new();
    load_into(&raster.data, raster.bit_depth, raster.sample(), &mut values);
    for pixel in values.chunks_exact_mut(channels) {
        for (index, value) in pixel.iter_mut().enumerate() {
            *value = if index < colour && raster.float {
                curve.decode(value.abs()).copysign(*value)
            } else if index < colour {
                table[(*value as usize).min(table.len() - 1)]
            } else {
                *value / top
            };
        }
    }
    let data = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    // Both are as large as the source in float, so neither outlives its last use.
    drop(values);
    let light = raster_of(raster.width, raster.height, channels, 32, data);
    let resized = packed(&light, to, alpha, options)?;
    drop(light);
    let mut values = Vec::new();
    load_into(&resized.data, 32, SampleType::Float, &mut values);
    for pixel in values.chunks_exact_mut(channels) {
        for (index, value) in pixel.iter_mut().enumerate() {
            if index < colour && raster.float {
                *value = curve.encode(value.abs()).copysign(*value);
            } else if index < colour {
                *value = curve.encode(value.clamp(0.0, 1.0));
            }
            *value *= top;
        }
    }
    let mut data = reserve(values.len() * sample_bytes(raster.bit_depth))?;
    store_into(
        raster.bit_depth,
        raster.sample(),
        values.into_iter(),
        &mut data,
    );
    Ok(raster_with(
        to.0,
        to.1,
        channels,
        raster.bit_depth,
        raster.sample(),
        data,
    ))
}

/// Five channels, which no plan takes: one channel at a time.
// shortcut: CMYK with alpha is filtered without premultiplying.
fn each_channel(raster: &Raster, to: (u32, u32), options: Options) -> Result<Raster> {
    let bytes = sample_bytes(raster.bit_depth);
    let pixel = raster.channels * bytes;
    let pixels = to.0 as usize * to.1 as usize;
    let mut data = reserve(pixels.saturating_mul(pixel))?;
    data.resize(pixels * pixel, 0);
    for channel in 0..raster.channels {
        let plane = raster
            .data
            .chunks_exact(pixel)
            .flat_map(|p| &p[channel * bytes..(channel + 1) * bytes])
            .copied()
            .collect();
        let plane = raster_of(raster.width, raster.height, 1, raster.bit_depth, plane);
        let resized = packed(&plane, to, false, options)?;
        for (target, sample) in data
            .chunks_exact_mut(pixel)
            .zip(resized.data.chunks_exact(bytes))
        {
            target[channel * bytes..(channel + 1) * bytes].copy_from_slice(sample);
        }
    }
    Ok(raster_of(
        to.0,
        to.1,
        raster.channels,
        raster.bit_depth,
        data,
    ))
}

/// Light cannot be filtered in YUV, so go through RGB and come back to the same
/// subsampling, matrix and range.
fn linear_yuv(
    layout: Layout,
    planes: &[&Raster],
    to: (u32, u32),
    options: Options,
) -> Result<(Layout, Vec<Raster>)> {
    let (rgb, made) = convert(layout, planes, None, Target::default())?;
    let made: Vec<&Raster> = made.iter().collect();
    let (rgb, resized) = resize(rgb, &made, to, options)?;
    let resized: Vec<&Raster> = resized.iter().collect();
    let back = Target {
        space: Some(Space::Yuv),
        alpha: Some(layout.alpha),
        depth: Some(layout.depth),
        sample: Some(SampleType::Integer),
        sub: Some(layout.sub),
        // Zero says the planes are already RGB, which has no matrix to restore.
        matrix: layout.cicp.map(|c| c.matrix).filter(|&matrix| matrix != 0),
        full_range: layout.cicp.map(|c| c.full_range),
        weights: None,
    };
    convert(rgb, &resized, None, back)
}

/// Resizes an image to `to`. Palettes have to be expanded first. `linear` means
/// nothing for inks, which are not light.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when a YUV layout cannot be converted for linear
/// filtering, or the result does not fit in memory.
pub fn resize(
    layout: Layout,
    planes: &[&Raster],
    to: (u32, u32),
    options: Options,
) -> Result<(Layout, Vec<Raster>)> {
    let first = *planes
        .first()
        .ok_or_else(|| ImgSeqError::new("an image has no pixels"))?;
    if (first.width, first.height) == to {
        return Ok((layout, planes.iter().map(|&plane| plane.clone()).collect()));
    }
    if options.linear && layout.space == Space::Yuv {
        return linear_yuv(layout, planes, to, options);
    }
    if layout.space != Space::Yuv {
        // Ours take any number of channels.
        let any_count = !matches!(options.kernel, Kernel::Scaler(_));
        let raster = if first.channels > 4 && !any_count {
            each_channel(first, to, options)?
        } else if options.linear && matches!(layout.space, Space::Gray | Space::Rgb) {
            let curve = if options.light {
                Curve::Linear
            } else {
                Curve::of(layout.cicp.map(|c| c.transfer))
            };
            linear(first, to, layout.alpha, curve, options)?
        } else {
            // The fourth channel of CMYK is ink, not coverage.
            packed(first, to, layout.alpha, options)?
        };
        return Ok((layout, vec![raster]));
    }
    // An odd size cannot stay subsampled.
    let sub = if to.0.is_multiple_of(1 << layout.sub.0) && to.1.is_multiple_of(1 << layout.sub.1) {
        layout.sub
    } else {
        (0, 0)
    };
    // shortcut: each plane is filtered on its own, which moves left sited chroma
    // by a fraction of a sample, and alpha is not premultiplied into the planes.
    let resized = planes
        .iter()
        .enumerate()
        .map(|(index, plane)| {
            let size = if index == 1 || index == 2 {
                (to.0 >> sub.0, to.1 >> sub.1)
            } else {
                to
            };
            if (plane.width, plane.height) == size {
                Ok((*plane).clone())
            } else {
                packed(plane, size, false, options)
            }
        })
        .collect::<Result<_>>()?;
    Ok((Layout { sub, ..layout }, resized))
}

/// The `size` pixels at the middle of an interleaved raster.
#[must_use]
pub fn centre(raster: &Raster, size: (u32, u32)) -> Raster {
    let pixel = raster.channels * sample_bytes(raster.bit_depth);
    let row = raster.width as usize * pixel;
    let left = (raster.width - size.0) as usize / 2 * pixel;
    let top = (raster.height - size.1) as usize / 2;
    let data = raster
        .data
        .chunks_exact(row)
        .skip(top)
        .take(size.1 as usize)
        .flat_map(|line| &line[left..left + size.0 as usize * pixel])
        .copied()
        .collect();
    raster_with(
        size.0,
        size.1,
        raster.channels,
        raster.bit_depth,
        raster.sample(),
        data,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_curve_undoes_itself() {
        for curve in [Curve::Linear, Curve::Srgb, Curve::Pq, Curve::Hlg] {
            for step in 0..=20 {
                let v = step as f32 / 20.0;
                let back = curve.encode(curve.decode(v));
                assert!((back - v).abs() < 1e-3, "{v} {back}");
            }
        }
    }

    #[test]
    fn linear_light_keeps_fine_detail_brighter() {
        let stripes = raster_of(4, 1, 1, 8, vec![0, 255, 0, 255]);
        let options = Options {
            kernel: Kernel::Scaler(ResamplingFunction::Bilinear),
            linear: true,
            light: false,
            threads: 1,
        };
        let light = linear(&stripes, (2, 1), false, Curve::Srgb, options).unwrap();
        let plain = packed(&stripes, (2, 1), false, options).unwrap();
        for (light, plain) in light.data.iter().zip(&plain.data) {
            assert!(*light > plain + 20, "{light} {plain}");
        }
    }
}
