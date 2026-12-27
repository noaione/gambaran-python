//! 2x spline36 chroma upsampling.
//!
//! At exactly twice the size every output sample uses one of two fixed six tap
//! kernels per axis, so the weights are made once and the passes are plain
//! integer loops over whole rows, which the compiler vectorizes. The results
//! follow zimg's `Spline36`: the same siting and mirrored edges.

use crate::color::ChromaLocation;

/// Fraction bits of a weight.
const SHIFT: u32 = 14;
const TAPS: usize = 6;

/// One output sample: the first source sample it reads, relative to its own,
/// and the weights.
#[derive(Clone, Copy)]
struct Kernel {
    first: isize,
    weights: [i32; TAPS],
}

fn spline36(t: f64) -> f64 {
    let t = t.abs();
    if t < 1.0 {
        ((13.0 / 11.0 * t - 453.0 / 209.0) * t - 3.0 / 209.0) * t + 1.0
    } else if t < 2.0 {
        let u = t - 1.0;
        ((-6.0 / 11.0 * u + 270.0 / 209.0) * u - 156.0 / 209.0) * u
    } else if t < 3.0 {
        let u = t - 2.0;
        ((1.0 / 11.0 * u - 45.0 / 209.0) * u + 26.0 / 209.0) * u
    } else {
        0.0
    }
}

/// Where chroma sample 0 sits on the full size grid, across and down: 0 on the
/// first sample, 0.5 between the first two, 1 on the second.
#[must_use]
pub const fn site_of(location: ChromaLocation) -> (f64, f64) {
    use ChromaLocation as At;
    match location {
        At::Left => (0.0, 0.5),
        At::Center => (0.5, 0.5),
        At::TopLeft => (0.0, 0.0),
        At::Top => (0.5, 0.0),
        At::BottomLeft => (0.0, 1.0),
        At::Bottom => (0.5, 1.0),
    }
}

/// The kernel for a sample `delta` source samples away from its own.
fn kernel(delta: f64) -> Kernel {
    let first = delta.floor() as isize - 2;
    let exact: [f64; TAPS] = std::array::from_fn(|k| spline36(delta - (first + k as isize) as f64));
    let total: f64 = exact.iter().sum();
    let one = 1 << SHIFT;
    let mut weights = exact.map(|w| (w / total * f64::from(one)).round() as i32);
    // Rounding must not change what a flat area comes out as.
    let largest = (0..TAPS).max_by_key(|&k| weights[k]).unwrap_or(0);
    weights[largest] += one - weights.iter().sum::<i32>();
    Kernel { first, weights }
}

/// The two kernels of one axis. `site` is where chroma sample 0 sits on the full
/// size grid: 0 on the first sample, 0.5 between the two, 1 on the second.
fn kernels(doubled: bool, site: f64) -> [Kernel; 2] {
    if doubled {
        [kernel(-site / 2.0), kernel((1.0 - site) / 2.0)]
    } else {
        [kernel(0.0); 2]
    }
}

/// Reflects an index back into `0..len`, repeating the edge sample.
fn mirror(index: isize, len: usize) -> usize {
    let period = 2 * len as isize;
    let index = index.rem_euclid(period);
    index.min(period - 1 - index) as usize
}

pub(crate) fn resample<T>(
    plane: &[T],
    (from_width, from_height): (usize, usize),
    (width, height): (usize, usize),
    bits: u32,
    (across, down): (f64, f64),
) -> Vec<T>
where
    T: Copy + Default + Into<i32> + TryFrom<i32>,
{
    if width == 0 || height == 0 || from_width == 0 || from_height == 0 {
        return Vec::new();
    }
    let (double_x, double_y) = (from_width < width, from_height < height);
    let horizontal = kernels(double_x, across);
    let vertical = kernels(double_y, down);
    // Extra fraction bits kept between the passes, as many as an i32 has room for.
    let keep = (16 - bits.min(16)).min(4);
    let first_shift = SHIFT - keep;
    let last_shift = SHIFT + keep;
    let white = (1u32 << bits.min(31)).saturating_sub(1) as i32;
    let sample = |value: i32| {
        let value = ((value + (1 << (last_shift - 1))) >> last_shift).clamp(0, white);
        T::try_from(value).unwrap_or_default()
    };

    const PAD: usize = TAPS / 2;
    let mut out = vec![T::default(); width * height];
    // One vertically filtered row, with mirrored samples at both ends.
    let mut row = vec![0i32; from_width + 2 * PAD];
    for (y, target) in out.chunks_exact_mut(width).enumerate() {
        let (own, k) = if double_y {
            (y / 2, vertical[y % 2])
        } else {
            (y, vertical[0])
        };
        let lines: [&[T]; TAPS] = std::array::from_fn(|tap| {
            let at = mirror(own as isize + k.first + tap as isize, from_height);
            &plane[at * from_width..][..from_width]
        });
        let [a, b, c, d, e, f] = lines;
        let w = k.weights;
        let sources = a.iter().zip(b).zip(c).zip(d).zip(e).zip(f);
        for (value, (((((&a, &b), &c), &d), &e), &f)) in row[PAD..].iter_mut().zip(sources) {
            let sum = w[0] * a.into()
                + w[1] * b.into()
                + w[2] * c.into()
                + w[3] * d.into()
                + w[4] * e.into()
                + w[5] * f.into();
            *value = (sum + (1 << (first_shift - 1))) >> first_shift;
        }
        for pad in 0..PAD {
            let (left, right) = (pad as isize - PAD as isize, (from_width + pad) as isize);
            row[pad] = row[PAD + mirror(left, from_width)];
            row[PAD + from_width + pad] = row[PAD + mirror(right, from_width)];
        }

        if !double_x {
            for (out, &value) in target.iter_mut().zip(&row[PAD..]) {
                *out = sample(value << SHIFT);
            }
            continue;
        }
        let filter = |own: usize, k: Kernel| {
            let at = (own + PAD).wrapping_add_signed(k.first);
            let window: &[i32; TAPS] = row[at..at + TAPS].try_into().expect("six samples");
            sample(window.iter().zip(k.weights).map(|(&v, w)| v * w).sum())
        };
        let (pairs, last) = target.as_chunks_mut::<2>();
        for (own, pair) in pairs.iter_mut().enumerate() {
            *pair = [filter(own, horizontal[0]), filter(own, horizontal[1])];
        }
        // An odd width ends on the first sample of a pair.
        if let [out] = last {
            *out = filter(pairs.len(), horizontal[0]);
        }
    }
    out
}

/// Upsamples a chroma plane to `width` x `height`, where each axis of `from` is
/// either that size or half of it, rounded up. Samples are bytes up to 8 bits and
/// native endian words above.
#[must_use]
pub fn upsample_plane(
    plane: &[u8],
    from: (usize, usize),
    to: (usize, usize),
    bits: u32,
    site: (f64, f64),
) -> Vec<u8> {
    if bits <= 8 {
        return resample::<u8>(plane, from, to, bits, site);
    }
    let words: Vec<u16> = plane
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| u16::from_ne_bytes(*bytes))
        .collect();
    resample::<u16>(&words, from, to, bits, site)
        .iter()
        .flat_map(|word| word.to_ne_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_plane_stays_flat_at_every_size_and_siting() {
        use ChromaLocation as At;
        for location in [At::Left, At::Center, At::TopLeft, At::Bottom] {
            for (from, to) in [((1, 1), (1, 1)), ((1, 1), (2, 2)), ((3, 2), (5, 3))] {
                let out =
                    upsample_plane(&vec![200; from.0 * from.1], from, to, 8, site_of(location));
                assert_eq!(out, vec![200; to.0 * to.1]);
            }
        }
    }

    #[test]
    fn cosited_samples_are_kept_and_the_ones_between_are_spline36() {
        let plane = [0, 0, 0, 100, 0, 0];
        let out = upsample_plane(&plane, (6, 1), (12, 1), 8, site_of(ChromaLocation::Left));
        assert_eq!(out.iter().step_by(2).copied().collect::<Vec<_>>(), plane);
        // spline36 at half a sample is 0.599, and its negative lobe clips at 0.
        assert_eq!((out[5], out[7], out[3]), (60, 60, 0));
    }

    #[test]
    fn ten_bit_words_clip_at_their_own_white() {
        let plane: Vec<u8> = [0u16, 1023, 1023, 1023]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let out = upsample_plane(&plane, (4, 1), (8, 1), 10, site_of(ChromaLocation::Left));
        let words = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b));
        assert!(words.into_iter().all(|word| word <= 1023));
    }
}
