//! Resampling eight-bit pictures in fixed point.
//!
//! The float path widens a picture to `f32` first, which is four times the bytes
//! to move and the thing that bounds it. This one reads the bytes as they are,
//! multiplies by `i16` weights into `i32` sums, and keeps what passes between
//! the two directions in `i16`. It is all integer arithmetic, so what any
//! compiler makes of it gives the same bytes.
//!
//! It is plain Rust written so the compiler can vectorise it: lanes are
//! fixed-size arrays, and the project builds x86-64 with AVX2 on and aarch64 with
//! NEON, so no detection at run time and no intrinsics are needed.
//!
//! Precision. A weight is Q14: one is 16384, and the quantised weights of an
//! output are made to add up to exactly that, so a flat area stays flat to the
//! bit. The first pass hands the second its result times 64 in an `i16`, which
//! leaves room for the overshoot of a kernel with negative lobes and a
//! resolution of a sixty-fourth of a level. The second pass rounds once to the
//! byte. That is closer to the float path than a byte in the middle would be.

use std::borrow::Cow;

use gambaran_dasar::{error::Result, pixel::SampleType, raster::Raster};

use crate::{
    convert::raster_of,
    resize::{Taps, fill_blocks},
};

/// One in a weight: the bits after its point.
const WEIGHT_BITS: u32 = 14;
const ONE: i32 = 1 << WEIGHT_BITS;

/// The bits after the point in what the first pass hands the second.
const MID_BITS: u32 = 6;

/// Samples past the end of a buffer read across, so a lane wider than a pixel
/// (RGB is read four at a time) may overread the final pixel.
const PAD: usize = 1;

/// From how many taps an output takes, on average, [`across_planes`] beats
/// [`across_pixels`]: taking a line apart is a cost per sample that the taps have
/// to repay.
const PLANAR_FROM: usize = 6;

/// How many samples of a line one sweep of [`vertical`] works on.
const TILE: usize = 512;

/// For each output along an axis: the first sample it reads, and the weights.
type Fixed = Vec<(usize, Vec<i16>)>;

/// Weights as Q14, adjusted so each output's add up to one exactly.
fn quantise(taps: &Taps) -> Fixed {
    taps.iter()
        .map(|(start, weights)| {
            let mut fixed: Vec<i16> = weights
                .iter()
                .map(|weight| (weight * ONE as f32).round() as i16)
                .collect();
            let sum: i32 = fixed.iter().map(|&weight| i32::from(weight)).sum();
            // The largest takes what rounding left over.
            if let Some(largest) = fixed.iter_mut().max_by_key(|weight| weight.unsigned_abs()) {
                *largest = (i32::from(*largest) + ONE - sum) as i16;
            }
            (*start, fixed)
        })
        .collect()
}

/// A sample of either width, as the `i32` the sums are made of.
trait Sample: Copy + Send + Sync {
    const ZERO: Self;
    fn wide(self) -> i32;

    /// The weights of one output over the samples they cover: the lanes run along
    /// the taps, so none is wasted and the sums only meet at the end.
    fn dot(samples: &[Self], weights: &[i16]) -> i32 {
        dot_portable(samples, weights)
    }
}

impl Sample for u8 {
    const ZERO: Self = 0;

    #[cfg(target_arch = "aarch64")]
    fn dot(samples: &[u8], weights: &[i16]) -> i32 {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { neon::dot_u8(samples, weights) }
    }

    #[inline(always)]
    fn wide(self) -> i32 {
        i32::from(self)
    }
}

impl Sample for i16 {
    const ZERO: Self = 0;

    #[cfg(target_arch = "aarch64")]
    fn dot(samples: &[i16], weights: &[i16]) -> i32 {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { neon::dot_i16(samples, weights) }
    }

    #[inline(always)]
    fn wide(self) -> i32 {
        i32::from(self)
    }
}

/// One of the two passes' ends: what it reads and what its sums become.
trait Stage {
    type In: Sample;
    type Out: Copy + Default + Send + Sync;
    fn finish(sum: i32) -> Self::Out;

    /// One output line, the lines `rows` weighted by `weights`. Each row is at
    /// least as long as `out`.
    fn combine(rows: &[&[Self::In]], weights: &[i16], out: &mut [Self::Out])
    where
        Self: Sized,
    {
        combine_portable::<Self>(rows, weights, out, 0);
    }
}

/// The first pass: bytes in, the middle's `i16` out.
struct Widen;

impl Stage for Widen {
    type In = u8;
    type Out = i16;

    #[cfg(target_arch = "aarch64")]
    fn combine(rows: &[&[u8]], weights: &[i16], out: &mut [i16]) {
        // SAFETY: NEON is part of the aarch64 baseline.
        let done = unsafe { neon::combine_widen(rows, weights, out) };
        combine_portable::<Self>(rows, weights, out, done);
    }

    #[inline(always)]
    fn finish(sum: i32) -> i16 {
        const SHIFT: u32 = WEIGHT_BITS - MID_BITS;
        ((sum + (1 << (SHIFT - 1))) >> SHIFT).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }
}

/// The second pass: the middle in, bytes out.
struct Narrow;

impl Stage for Narrow {
    type In = i16;
    type Out = u8;

    #[cfg(target_arch = "aarch64")]
    fn combine(rows: &[&[i16]], weights: &[i16], out: &mut [u8]) {
        // SAFETY: NEON is part of the aarch64 baseline.
        let done = unsafe { neon::combine_narrow(rows, weights, out) };
        combine_portable::<Self>(rows, weights, out, done);
    }

    #[inline(always)]
    fn finish(sum: i32) -> u8 {
        const SHIFT: u32 = WEIGHT_BITS + MID_BITS;
        ((sum + (1 << (SHIFT - 1))) >> SHIFT).clamp(0, 255) as u8
    }
}

/// One line across: output pixel `x` is the weights of `taps[x]` over `src` from
/// its first sample on. `N` channels are read as `L` lanes, so the compiler
/// multiplies a pixel in one step; the extra lane of a three channel pixel is the
/// next one's first and is dropped.
fn across_pixels<S: Stage, const N: usize, const L: usize>(
    src: &[S::In],
    line: &mut [S::Out],
    taps: &Fixed,
) {
    for (pixel, (start, weights)) in line.as_chunks_mut::<N>().0.iter_mut().zip(taps) {
        let mut sum = [0i32; L];
        for (window, &weight) in src[start * N..].windows(L).step_by(N).zip(weights) {
            let window: &[S::In; L] = window.try_into().expect("a window is L long");
            let weight = i32::from(weight);
            for (sum, sample) in sum.iter_mut().zip(window) {
                *sum += weight * sample.wide();
            }
        }
        for (out, &sum) in pixel.iter_mut().zip(&sum) {
            *out = S::finish(sum);
        }
    }
}

/// [`Sample::dot`] in plain Rust, which the compiler vectorises as it can.
#[inline(always)]
fn dot_portable<T: Sample>(samples: &[T], weights: &[i16]) -> i32 {
    let (wide_weights, tail_weights) = weights.as_chunks::<8>();
    let (wide_samples, tail_samples) = samples.as_chunks::<8>();
    let mut lanes = [0i32; 8];
    for (weights, samples) in wide_weights.iter().zip(wide_samples) {
        for ((lane, &weight), sample) in lanes.iter_mut().zip(weights).zip(samples) {
            *lane += i32::from(weight) * sample.wide();
        }
    }
    let mut sum: i32 = lanes.iter().sum();
    for (&weight, sample) in tail_weights.iter().zip(tail_samples) {
        sum += i32::from(weight) * sample.wide();
    }
    sum
}

/// [`across_pixels`] for one channel.
fn across_gray<S: Stage>(src: &[S::In], line: &mut [S::Out], taps: &Fixed) {
    for (out, (start, weights)) in line.iter_mut().zip(taps) {
        *out = S::finish(S::In::dot(&src[*start..start + weights.len()], weights));
    }
}

/// [`across_pixels`] for `N` channels, one channel at a time: `planes` holds the
/// line taken apart into one run of samples for each, so each output is the
/// efficient [`dot`] and what costs is a pass that only moves samples about.
fn across_planes<S: Stage, const N: usize>(
    src: &[S::In],
    line: &mut [S::Out],
    taps: &Fixed,
    planes: &mut [Vec<S::In>; N],
) {
    for (index, pixel) in src.as_chunks::<N>().0.iter().enumerate() {
        for (plane, &sample) in planes.iter_mut().zip(pixel) {
            plane[index] = sample;
        }
    }
    for (pixel, (start, weights)) in line.as_chunks_mut::<N>().0.iter_mut().zip(taps) {
        for (out, plane) in pixel.iter_mut().zip(planes.iter()) {
            *out = S::finish(S::In::dot(&plane[*start..start + weights.len()], weights));
        }
    }
}

/// The line `y` of `src` with [`PAD`] samples past it to overread: borrowed, but
/// for the last line of a buffer with nothing past it, which is copied.
fn line_of<T: Sample>(src: &[T], y: usize, stride: usize) -> Cow<'_, [T]> {
    let from = &src[y * stride..];
    if from.len() >= stride + PAD {
        Cow::Borrowed(from)
    } else {
        let mut line = from.to_vec();
        line.resize(stride + PAD, T::ZERO);
        Cow::Owned(line)
    }
}

/// Every one of `rows` lines of `width` pixels, resampled across. The result has
/// [`PAD`] samples past its end.
fn horizontal<S: Stage>(
    src: &[S::In],
    rows: usize,
    width: usize,
    channels: usize,
    taps: &Fixed,
    threads: usize,
) -> Vec<S::Out> {
    let row = taps.len() * channels;
    let stride = width * channels;
    let planar =
        taps.iter().map(|(_, weights)| weights.len()).sum::<usize>() >= PLANAR_FROM * taps.len();
    let mut out = vec![S::Out::default(); row * rows + PAD];
    fill_blocks(&mut out[..row * rows], row, threads, |first, block| {
        // The line taken apart, allocated only when this thread uses a planar path.
        let mut three =
            (channels == 3 && planar).then(|| [(); 3].map(|()| vec![S::In::ZERO; width]));
        let mut four = (channels != 1 && channels != 3 && planar)
            .then(|| [(); 4].map(|()| vec![S::In::ZERO; width]));
        for (y, line) in block.chunks_exact_mut(row).enumerate() {
            let from = line_of(src, first + y, stride);
            match (channels, planar) {
                (1, _) => across_gray::<S>(&from, line, taps),
                (3, true) => {
                    across_planes::<S, 3>(&from[..stride], line, taps, three.as_mut().unwrap())
                }
                (3, false) => across_pixels::<S, 3, 4>(&from, line, taps),
                (_, true) => {
                    across_planes::<S, 4>(&from[..stride], line, taps, four.as_mut().unwrap())
                }
                (_, false) => across_pixels::<S, 4, 4>(&from, line, taps),
            }
        }
    });
    out
}

/// [`Stage::combine`] in plain Rust, from sample `from` on: four lines to a
/// sweep, so the sums are read and written a quarter as often. A short last group
/// repeats its last line at weight zero, and the first group sets the sums rather
/// than adding to them.
fn combine_portable<S: Stage>(rows: &[&[S::In]], weights: &[i16], out: &mut [S::Out], from: usize) {
    let mut sums = [0i32; TILE];
    for (at, out) in (from..).step_by(TILE).zip(out[from..].chunks_mut(TILE)) {
        let span = at..at + out.len();
        let sums = &mut sums[..out.len()];
        for (index, (group, group_weights)) in rows.chunks(4).zip(weights.chunks(4)).enumerate() {
            let mut lines = [&group[0][span.clone()]; 4];
            let mut taps = [0i32; 4];
            for (k, (line, &weight)) in group.iter().zip(group_weights).enumerate() {
                lines[k] = &line[span.clone()];
                taps[k] = i32::from(weight);
            }
            for k in group.len()..4 {
                lines[k] = lines[group.len() - 1];
            }
            let [a, b, c, d] = taps;
            let [s0, s1, s2, s3] = lines;
            let samples = s0.iter().zip(s1).zip(s2).zip(s3);
            if index == 0 {
                for (sum, (((p, q), r), t)) in sums.iter_mut().zip(samples) {
                    *sum = a * p.wide() + b * q.wide() + c * r.wide() + d * t.wide();
                }
            } else {
                for (sum, (((p, q), r), t)) in sums.iter_mut().zip(samples) {
                    *sum += a * p.wide() + b * q.wide() + c * r.wide() + d * t.wide();
                }
            }
        }
        for (out, &sum) in out.iter_mut().zip(sums.iter()) {
            *out = S::finish(sum);
        }
    }
}

/// Lines `row` samples long, resampled down: each output line is the weighted sum
/// of whole input lines. The result has [`PAD`] samples past its end.
fn vertical<S: Stage>(src: &[S::In], row: usize, taps: &Fixed, threads: usize) -> Vec<S::Out> {
    let mut out = vec![S::Out::default(); row * taps.len() + PAD];
    fill_blocks(
        &mut out[..row * taps.len()],
        row,
        threads,
        |first, block| {
            let mut rows: Vec<&[S::In]> = Vec::new();
            // A tile of every line at a time, so the input lines that neighbouring
            // outputs share stay in the first-level cache.
            for from in (0..row).step_by(TILE) {
                let span = from..(from + TILE).min(row);
                for (y, line) in block.chunks_exact_mut(row).enumerate() {
                    let (start, weights) = &taps[first + y];
                    rows.clear();
                    rows.extend(
                        src[start * row..]
                            .chunks_exact(row)
                            .take(weights.len())
                            .map(|line| &line[span.clone()]),
                    );
                    S::combine(&rows, weights, &mut line[span.clone()]);
                }
            }
        },
    );
    out
}

/// Whether [`resample`] takes a picture: eight bits, one, three or four
/// channels, none of them coverage.
pub(crate) fn takes(raster: &Raster, alpha: bool) -> bool {
    raster.sample() == SampleType::Integer
        && raster.bit_depth == 8
        && !alpha
        && matches!(raster.channels, 1 | 3 | 4)
}

/// Resamples a picture [`takes`] takes, with the weights given along each axis.
///
/// # Errors
///
/// Does not fail today; it returns a result as the float path does.
pub(crate) fn resample(
    raster: &Raster,
    to: (u32, u32),
    wide: &Taps,
    tall: &Taps,
    threads: usize,
) -> Result<Raster> {
    let channels = raster.channels;
    let (width, height) = (raster.width as usize, raster.height as usize);
    let (wide, tall) = (quantise(wide), quantise(tall));
    // Either order gives the same picture, up to rounding; do the one that
    // multiplies less.
    let reach = |taps: &Fixed| taps.iter().map(|(_, weights)| weights.len()).sum::<usize>();
    let (across, down) = (reach(&wide), reach(&tall));
    let across_first = height * across + to.0 as usize * down;
    let down_first = width * down + to.1 as usize * across;
    let mut out = if down_first < across_first {
        let mid = vertical::<Widen>(&raster.data, width * channels, &tall, threads);
        horizontal::<Narrow>(&mid, to.1 as usize, width, channels, &wide, threads)
    } else {
        let mid = horizontal::<Widen>(&raster.data, height, width, channels, &wide, threads);
        vertical::<Narrow>(&mid, to.0 as usize * channels, &tall, threads)
    };
    out.truncate(to.0 as usize * channels * to.1 as usize);
    Ok(raster_of(to.0, to.1, channels, 8, out))
}

/// The same sums with NEON, which has the widening multiply-accumulate the
/// compiler does not reach for: `i16` times `i16` into `i32`, four or eight lanes
/// to an instruction. Each function does what its portable twin does, bit for bit.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{MID_BITS, WEIGHT_BITS};

    /// [`super::Sample::dot`] for bytes.
    #[target_feature(enable = "neon")]
    pub(super) fn dot_u8(samples: &[u8], weights: &[i16]) -> i32 {
        let n = samples.len().min(weights.len());
        let (samples, weights) = (&samples[..n], &weights[..n]);
        let mut i = 0;
        let mut low = vdupq_n_s32(0);
        let mut high = vdupq_n_s32(0);
        // SAFETY: each load reads inside the first `n` elements of both slices.
        unsafe {
            while i + 16 <= n {
                let x = vld1q_u8(samples.as_ptr().add(i));
                let a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(x)));
                let b = vreinterpretq_s16_u16(vmovl_high_u8(x));
                let wa = vld1q_s16(weights.as_ptr().add(i));
                let wb = vld1q_s16(weights.as_ptr().add(i + 8));
                low = vmlal_s16(low, vget_low_s16(a), vget_low_s16(wa));
                high = vmlal_high_s16(high, a, wa);
                low = vmlal_s16(low, vget_low_s16(b), vget_low_s16(wb));
                high = vmlal_high_s16(high, b, wb);
                i += 16;
            }
            if i + 8 <= n {
                let a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(samples.as_ptr().add(i))));
                let wa = vld1q_s16(weights.as_ptr().add(i));
                low = vmlal_s16(low, vget_low_s16(a), vget_low_s16(wa));
                high = vmlal_high_s16(high, a, wa);
                i += 8;
            }
        }
        let mut sum = vaddvq_s32(vaddq_s32(low, high));
        for (&sample, &weight) in samples[i..].iter().zip(&weights[i..]) {
            sum += i32::from(sample) * i32::from(weight);
        }
        sum
    }

    /// [`super::Sample::dot`] for the middle's `i16`.
    #[target_feature(enable = "neon")]
    pub(super) fn dot_i16(samples: &[i16], weights: &[i16]) -> i32 {
        let n = samples.len().min(weights.len());
        let (samples, weights) = (&samples[..n], &weights[..n]);
        let mut i = 0;
        let mut low = vdupq_n_s32(0);
        let mut high = vdupq_n_s32(0);
        // SAFETY: each load reads inside the first `n` elements of both slices.
        unsafe {
            while i + 8 <= n {
                let a = vld1q_s16(samples.as_ptr().add(i));
                let w = vld1q_s16(weights.as_ptr().add(i));
                low = vmlal_s16(low, vget_low_s16(a), vget_low_s16(w));
                high = vmlal_high_s16(high, a, w);
                i += 8;
            }
        }
        let mut sum = vaddvq_s32(vaddq_s32(low, high));
        for (&sample, &weight) in samples[i..].iter().zip(&weights[i..]) {
            sum += i32::from(sample) * i32::from(weight);
        }
        sum
    }

    /// The first pass's [`super::Stage::combine`]: sixteen samples at a time, the
    /// sums kept in registers through every tap and narrowed there. Returns how
    /// many samples it did, a multiple of sixteen; the rest is the caller's.
    #[target_feature(enable = "neon")]
    pub(super) fn combine_widen(rows: &[&[u8]], weights: &[i16], out: &mut [i16]) -> usize {
        let n = out.len();
        assert!(
            rows.iter().all(|row| row.len() >= n),
            "a row is shorter than the line"
        );
        let mut i = 0;
        // SAFETY: every row holds `n` samples, and each load or store is within
        // the first `n` of a row or of `out`.
        unsafe {
            while i + 16 <= n {
                let mut sums = [vdupq_n_s32(0); 4];
                for (row, &weight) in rows.iter().zip(weights) {
                    let x = vld1q_u8(row.as_ptr().add(i));
                    let a = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(x)));
                    let b = vreinterpretq_s16_u16(vmovl_high_u8(x));
                    sums[0] = vmlal_n_s16(sums[0], vget_low_s16(a), weight);
                    sums[1] = vmlal_high_n_s16(sums[1], a, weight);
                    sums[2] = vmlal_n_s16(sums[2], vget_low_s16(b), weight);
                    sums[3] = vmlal_high_n_s16(sums[3], b, weight);
                }
                const SHIFT: i32 = (WEIGHT_BITS - MID_BITS) as i32;
                let low = vcombine_s16(
                    vqrshrn_n_s32::<SHIFT>(sums[0]),
                    vqrshrn_n_s32::<SHIFT>(sums[1]),
                );
                let high = vcombine_s16(
                    vqrshrn_n_s32::<SHIFT>(sums[2]),
                    vqrshrn_n_s32::<SHIFT>(sums[3]),
                );
                vst1q_s16(out.as_mut_ptr().add(i), low);
                vst1q_s16(out.as_mut_ptr().add(i + 8), high);
                i += 16;
            }
        }
        i
    }

    /// The second pass's [`super::Stage::combine`], as [`combine_widen`].
    #[target_feature(enable = "neon")]
    pub(super) fn combine_narrow(rows: &[&[i16]], weights: &[i16], out: &mut [u8]) -> usize {
        let n = out.len();
        assert!(
            rows.iter().all(|row| row.len() >= n),
            "a row is shorter than the line"
        );
        let mut i = 0;
        // SAFETY: as in `combine_widen`.
        unsafe {
            while i + 16 <= n {
                let mut sums = [vdupq_n_s32(0); 4];
                for (row, &weight) in rows.iter().zip(weights) {
                    let a = vld1q_s16(row.as_ptr().add(i));
                    let b = vld1q_s16(row.as_ptr().add(i + 8));
                    sums[0] = vmlal_n_s16(sums[0], vget_low_s16(a), weight);
                    sums[1] = vmlal_high_n_s16(sums[1], a, weight);
                    sums[2] = vmlal_n_s16(sums[2], vget_low_s16(b), weight);
                    sums[3] = vmlal_high_n_s16(sums[3], b, weight);
                }
                const SHIFT: i32 = (WEIGHT_BITS + MID_BITS) as i32;
                let narrow = |x: int32x4_t| vqmovun_s32(vrshrq_n_s32::<SHIFT>(x));
                let low = vcombine_u16(narrow(sums[0]), narrow(sums[1]));
                let high = vcombine_u16(narrow(sums[2]), narrow(sums[3]));
                vst1q_u8(
                    out.as_mut_ptr().add(i),
                    vcombine_u8(vqmovn_u16(low), vqmovn_u16(high)),
                );
                i += 16;
            }
        }
        i
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kernels::Filter,
        resize::{coverage, separable_float, taps},
    };

    /// A xorshift, so the tests need no crate and repeat.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    const FILTERS: [Filter; 4] = [
        Filter::Sinc,
        Filter::Jinc,
        Filter::Mks2021,
        Filter::LanczosSharp,
    ];

    /// Every shape of weights the real resizes make: up, down, a few taps and many.
    fn shapes() -> Vec<Fixed> {
        let mut shapes = vec![quantise(&coverage(40, 7)), quantise(&coverage(9, 4))];
        for filter in FILTERS {
            for (from, to) in [(50, 17), (30, 60), (200, 9), (31, 31)] {
                shapes.push(quantise(&taps(filter, from, to)));
            }
        }
        shapes
    }

    fn raster(width: u32, height: u32, channels: usize, random: &mut Random) -> Raster {
        let data = (0..width as usize * height as usize * channels)
            .map(|_| random.below(256) as u8)
            .collect();
        raster_of(width, height, channels, 8, data)
    }

    #[test]
    fn the_weights_add_up_to_one_exactly() {
        for taps in shapes() {
            for (_, weights) in taps {
                assert_eq!(weights.iter().map(|&w| i32::from(w)).sum::<i32>(), ONE);
            }
        }
    }

    #[test]
    fn a_flat_picture_stays_flat() {
        for channels in [1, 3, 4] {
            for value in [0u8, 1, 128, 254, 255] {
                let flat = raster_of(23, 19, channels, 8, vec![value; 23 * 19 * channels]);
                for filter in FILTERS {
                    for to in [(11, 9), (46, 38), (23, 5)] {
                        let (wide, tall) = (taps(filter, 23, to.0), taps(filter, 19, to.1));
                        let out = resample(&flat, (to.0 as u32, to.1 as u32), &wide, &tall, 1)
                            .expect("it resamples");
                        assert!(out.data.iter().all(|&v| v == value), "{filter:?} {to:?}");
                    }
                }
            }
        }
    }

    /// The integers agree with the float path to a level, on noise (the hardest
    /// input) and on a picture of hard edges, which the kernels overshoot.
    #[test]
    fn it_agrees_with_the_float_path() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for channels in [1, 3, 4] {
            for (width, height) in [(61, 47), (130, 9), (7, 90)] {
                let noise = raster(width, height, channels, &mut random);
                let edges = raster_of(
                    width,
                    height,
                    channels,
                    8,
                    (0..width as usize * height as usize * channels)
                        .map(|i| if (i / channels / 3) % 2 == 0 { 0 } else { 255 })
                        .collect(),
                );
                for picture in [&noise, &edges] {
                    for filter in FILTERS {
                        for to in [(width / 2 + 1, height / 3 + 1), (width * 2 + 1, height + 7)] {
                            let wide = taps(filter, width as usize, to.0 as usize);
                            let tall = taps(filter, height as usize, to.1 as usize);
                            let fixed =
                                resample(picture, to, &wide, &tall, 1).expect("it resamples");
                            let float = separable_float(picture, to, false, &wide, &tall, 1)
                                .expect("it resamples");
                            let worst = fixed
                                .data
                                .iter()
                                .zip(&float.data)
                                .map(|(a, b)| a.abs_diff(*b))
                                .max()
                                .unwrap_or(0);
                            assert!(
                                worst <= 1,
                                "{filter:?} {channels}ch {width}x{height} to {to:?}: {worst}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// What NEON does, the portable code does too, to the bit: every length of
    /// line, so each tail, and the weights the resizes really use.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_and_portable_agree() {
        let mut random = Random(0x1234_5678_9abc_def1);
        for weights in shapes().iter().flat_map(|taps| taps.iter().map(|(_, w)| w)) {
            let bytes: Vec<u8> = (0..weights.len())
                .map(|_| random.below(256) as u8)
                .collect();
            let middle: Vec<i16> = (0..weights.len())
                .map(|_| (random.below(52_000) as i32 - 26_000) as i16)
                .collect();
            assert_eq!(u8::dot(&bytes, weights), dot_portable(&bytes, weights));
            assert_eq!(i16::dot(&middle, weights), dot_portable(&middle, weights));
        }
        for taps in shapes() {
            for (_, weights) in taps.iter().take(3) {
                for width in 1..70 {
                    let bytes: Vec<Vec<u8>> = weights
                        .iter()
                        .map(|_| (0..width).map(|_| random.below(256) as u8).collect())
                        .collect();
                    let rows: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
                    let (mut simd, mut plain) = (vec![0i16; width], vec![0i16; width]);
                    Widen::combine(&rows, weights, &mut simd);
                    combine_portable::<Widen>(&rows, weights, &mut plain, 0);
                    assert_eq!(simd, plain, "widen {width}");

                    let middle: Vec<Vec<i16>> = weights
                        .iter()
                        .map(|_| {
                            (0..width)
                                .map(|_| (random.below(52_000) as i32 - 26_000) as i16)
                                .collect()
                        })
                        .collect();
                    let rows: Vec<&[i16]> = middle.iter().map(Vec::as_slice).collect();
                    let (mut simd, mut plain) = (vec![0u8; width], vec![0u8; width]);
                    Narrow::combine(&rows, weights, &mut simd);
                    combine_portable::<Narrow>(&rows, weights, &mut plain, 0);
                    assert_eq!(simd, plain, "narrow {width}");
                }
            }
        }
    }

    #[test]
    fn takes_rejects_signed_bytes() {
        let unsigned = crate::convert::raster_with(1, 1, 1, 8, SampleType::Integer, vec![0]);
        let signed = crate::convert::raster_with(1, 1, 1, 8, SampleType::Signed, vec![0]);
        assert!(takes(&unsigned, false));
        assert!(!takes(&signed, false));
    }
}
