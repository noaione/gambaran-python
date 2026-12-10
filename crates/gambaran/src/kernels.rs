//! The resampling kernels pic-scale does not have, written out here.
//!
//! The definitions are ImageMagick's: each one was checked against the table
//! `-define filter:verbose=true` prints, to its six digits. A weight is what that
//! table calls the raw filter, before it is normalised over the taps of one
//! output sample.

use std::f64::consts::PI;

/// Where the Bessel function `J1` has its third zero, divided by pi: the
/// support of a plain `jinc`.
const JINC_SUPPORT: f64 = 3.238_315_484_166_236;

/// How much `lanczossharp` shrinks the kernel, which ImageMagick takes from
/// Nicolas Robidoux's search for the sharpest Lanczos that does not ring more.
const SHARP_BLUR: f64 = 0.981_250_564_426_935_6;

/// The taps of the sharpening that makes the Magic Kernel `mks2021`, from the
/// centre outwards. They sum to one, so the kernel still keeps flat areas flat.
const MKS_TAPS: [f64; 4] = [17.0 / 12.0, -35.0 / 144.0, 1.0 / 24.0, -1.0 / 144.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// The raw sinc, cut off at four samples.
    Sinc,
    /// ImageMagick's polynomial stand-in for `sinc`, which agrees with it to
    /// better than a millionth, so it is the same function here.
    SincFast,
    /// The circular cousin of sinc, `J1(pi x) / x`, cut off at its third zero.
    Jinc,
    /// Sinc under a cubic B-spline window.
    Parzen,
    /// Sinc under a cosine window three samples wide.
    Cosine,
    /// Lanczos 3, shrunk a little to be sharper.
    LanczosSharp,
    /// Magic Kernel Sharp 2021, a sharpened quadratic B-spline.
    Mks2021,
}

/// `sin(pi x) / (pi x)`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// The Bessel function of the first kind and order one, by its power series.
///
/// The series loses a few digits to cancellation from about ten on, which leaves
/// far more than a kernel needs and spares a table of approximation constants.
fn bessel_j1(x: f64) -> f64 {
    let half = x / 2.0;
    let square = -half * half;
    let (mut term, mut sum) = (half, half);
    for k in 1..60 {
        term *= square / (f64::from(k) * f64::from(k + 1));
        sum += term;
        if term.abs() < 1e-18 {
            break;
        }
    }
    sum
}

/// The cubic B-spline, with support two.
fn cubic_b(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        (3.0 * x * x * x - 6.0 * x * x + 4.0) / 6.0
    } else if x < 2.0 {
        (2.0 - x).powi(3) / 6.0
    } else {
        0.0
    }
}

/// The quadratic B-spline of width three halves, the Magic Kernel itself.
fn magic(x: f64) -> f64 {
    let x = x.abs();
    if x < 0.5 {
        0.75 - x * x
    } else if x < 1.5 {
        (x - 1.5).powi(2) / 2.0
    } else {
        0.0
    }
}

impl Filter {
    /// How far from its middle the kernel reaches, in samples at unit scale.
    #[must_use]
    pub fn support(self) -> f64 {
        match self {
            Self::Sinc | Self::SincFast | Self::Parzen => 4.0,
            Self::Jinc => JINC_SUPPORT,
            Self::Cosine => 3.0,
            // Shrunk, so its reach is too.
            Self::LanczosSharp => 3.0 * SHARP_BLUR,
            Self::Mks2021 => 4.5,
        }
    }

    /// The kernel at distance `x` from the middle of an output sample.
    #[must_use]
    pub fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        if x >= self.support() {
            return 0.0;
        }
        match self {
            Self::Sinc | Self::SincFast => sinc(x),
            Self::Jinc if x == 0.0 => PI / 2.0,
            Self::Jinc => bessel_j1(PI * x) / x,
            Self::Parzen => sinc(x) * cubic_b(x / 2.0),
            Self::Cosine => sinc(x) * (PI * x / 6.0).cos(),
            Self::LanczosSharp => sinc(x / SHARP_BLUR) * sinc(x / (3.0 * SHARP_BLUR)),
            Self::Mks2021 => {
                MKS_TAPS[0] * magic(x)
                    + (1..4)
                        .map(|k| MKS_TAPS[k] * (magic(x - k as f64) + magic(x + k as f64)))
                        .sum::<f64>()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Weights read off ImageMagick 7.1.2's tables, which print six digits, so some
    /// look like constants they are not exactly.
    #[allow(clippy::approx_constant)]
    const MAGICK: &[(Filter, f64, f64)] = &[
        (Filter::Sinc, 0.5, 0.63662),
        (Filter::Sinc, 1.5, -0.212207),
        (Filter::Sinc, 3.9, -0.0252213),
        (Filter::SincFast, 0.5, 0.63662),
        (Filter::SincFast, 3.9, -0.0252213),
        (Filter::Jinc, 0.0, 1.5708),
        (Filter::Jinc, 0.5, 1.13365),
        (Filter::Jinc, 1.0, 0.284615),
        (Filter::Jinc, 2.5, 0.0845054),
        (Filter::Jinc, 3.2, 0.00942636),
        (Filter::Parzen, 0.0, 0.666667),
        (Filter::Parzen, 0.5, 0.389598),
        (Filter::Parzen, 3.5, -0.000236838),
        (Filter::Cosine, 2.5, 0.0329539),
        (Filter::LanczosSharp, 0.5, 0.59519),
        (Filter::LanczosSharp, 1.5, -0.129491),
        (Filter::LanczosSharp, 2.9, 0.000226785),
        (Filter::Mks2021, 0.0, 1.00174),
        (Filter::Mks2021, 0.25, 0.898003),
        (Filter::Mks2021, 0.5, 0.586806),
        (Filter::Mks2021, 4.0, -0.000868056),
    ];

    #[test]
    fn the_weights_are_imagemagicks() {
        for &(filter, x, expected) in MAGICK {
            let weight = filter.weight(x);
            assert!(
                (weight - expected).abs() < 5e-6,
                "{filter:?} at {x}: {weight} against {expected}"
            );
        }
    }

    #[test]
    fn nothing_reaches_past_the_support() {
        for filter in [
            Filter::Sinc,
            Filter::SincFast,
            Filter::Jinc,
            Filter::Parzen,
            Filter::Cosine,
            Filter::LanczosSharp,
            Filter::Mks2021,
        ] {
            assert_eq!(filter.weight(filter.support()), 0.0, "{filter:?}");
            assert_eq!(filter.weight(-filter.support() - 1.0), 0.0, "{filter:?}");
        }
    }

    /// An interpolating kernel is one at the middle and zero on the other samples.
    #[test]
    fn the_interpolating_kernels_pass_through_the_samples() {
        for filter in [Filter::Sinc, Filter::SincFast, Filter::Cosine] {
            assert!((filter.weight(0.0) - 1.0).abs() < 1e-12);
            for at in 1..3 {
                assert!(filter.weight(f64::from(at)).abs() < 1e-12, "{filter:?}");
            }
        }
    }

    /// Whatever the phase, the kernel's taps add up to one.
    #[test]
    fn mks2021_keeps_flat_areas_flat() {
        for step in 0..20 {
            let phase = f64::from(step) / 20.0;
            let sum: f64 = (-5..=5)
                .map(|tap| Filter::Mks2021.weight(f64::from(tap) + phase))
                .sum();
            assert!((sum - 1.0).abs() < 1e-12, "{phase}: {sum}");
        }
    }
}
