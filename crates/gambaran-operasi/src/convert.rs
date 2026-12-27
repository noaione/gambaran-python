//! Conversion between the layouts an image can hold.
//!
//! Gray, RGB and CMYK are one interleaved raster; YUV is one raster per plane.
//! Everything converts from the pixels an image has now, so a chain of calls
//! loses what each step loses and nothing comes back.

use std::borrow::Cow;

use gambaran_dasar::{
    color::Cicp,
    convert::{matrix_of, yuv_to_rgb},
    error::{ImgSeqError, Result},
    layout::ColorType,
    pixel::{PixelFormat, SampleType, cmyk_to_rgb_interleaved},
    raster::Raster,
    upsample::upsample_plane,
};
use yuv::{BufferStoreMut, YuvConversionMode, YuvPlanarImageMut};

/// H.273 matrix codes used when a caller or a file does not choose.
const BT601: u8 = 6;
const UNSPECIFIED: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Gray,
    Rgb,
    Cmyk,
    /// Lab and XYZ come from a profile and leave through one.
    Lab,
    Xyz,
    Yuv,
    /// Indices beside a colour table; only ever a source.
    Palette,
}

/// What the rasters of an image hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub space: Space,
    pub alpha: bool,
    /// Bits per sample; 32 is `f32`, `u32` or `i32` depending on `sample`.
    pub depth: u8,
    pub sample: SampleType,
    /// Chroma subsampling as log2 steps across and down.
    pub sub: (i32, i32),
    pub cicp: Option<Cicp>,
    /// Where the chroma samples sit.
    pub site: (f64, f64),
}

/// What a conversion was asked for. `None` keeps what the source has.
#[derive(Clone, Copy, Debug, Default)]
pub struct Target {
    /// `None` is gray or RGB, whichever the source is nearer to.
    pub space: Option<Space>,
    pub alpha: Option<bool>,
    pub depth: Option<u8>,
    /// How the samples are stored; `None` follows the depth and the source.
    pub sample: Option<SampleType>,
    pub sub: Option<(i32, i32)>,
    pub matrix: Option<u8>,
    pub full_range: Option<bool>,
    /// What red, green and blue count for in gray; BT.709 when `None`.
    pub weights: Option<[f32; 3]>,
}

pub(crate) fn white(depth: u8) -> f32 {
    top(SampleType::Integer, depth)
}

/// Largest positive sample of this kind, which normalizes it to 1.
pub(crate) fn top(sample: SampleType, depth: u8) -> f32 {
    match sample {
        SampleType::Float => 1.0,
        SampleType::Signed => (1u64 << (depth - 1)) as f32,
        SampleType::Integer if depth >= 32 => u32::MAX as f32,
        SampleType::Integer => ((1u32 << depth) - 1) as f32,
    }
}

pub(crate) fn sample_bytes(depth: u8) -> usize {
    usize::from(depth).div_ceil(8)
}

/// Appends every sample of `bytes` as stored, integers not yet scaled.
pub fn load_into(bytes: &[u8], depth: u8, sample: SampleType, out: &mut Vec<f32>) {
    match (depth, sample) {
        (32, SampleType::Float) => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b)),
        ),
        (32, SampleType::Signed) => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_ne_bytes(*b) as f32),
        ),
        (32, SampleType::Integer) => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_ne_bytes(*b) as f32),
        ),
        (9.., SampleType::Signed) => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from(i16::from_ne_bytes(*b))),
        ),
        (9.., _) => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from(u16::from_ne_bytes(*b))),
        ),
        (_, SampleType::Signed) => out.extend(bytes.iter().map(|&v| f32::from(v as i8))),
        (_, _) => out.extend(bytes.iter().map(|&v| f32::from(v))),
    }
}

fn load(raster: &Raster) -> Vec<f32> {
    let mut out = Vec::with_capacity(raster.data.len() / sample_bytes(raster.bit_depth));
    load_into(&raster.data, raster.bit_depth, raster.sample(), &mut out);
    out
}

/// Appends samples already in the units of `depth`, rounding and clipping integers.
pub fn store_into(
    depth: u8,
    sample: SampleType,
    samples: impl Iterator<Item = f32>,
    data: &mut Vec<u8>,
) {
    let quantize64 = |value: f32, min: f64, max: f64| f64::from(value).clamp(min, max).round();
    // f32 represents every integer up to 2^24 exactly, so <=24-bit paths avoid f64 round-trips.
    let quantize32 = |value: f32, min: f32, max: f32| value.clamp(min, max).round();
    match (depth, sample) {
        (32, SampleType::Float) => data.extend(samples.flat_map(f32::to_ne_bytes)),
        (32, SampleType::Signed) => {
            data.extend(samples.flat_map(|v| {
                (quantize64(v, i32::MIN as f64, i32::MAX as f64) as i32).to_ne_bytes()
            }))
        }
        (32, SampleType::Integer) => data.extend(
            samples.flat_map(|v| (quantize64(v, 0.0, u32::MAX as f64) as u32).to_ne_bytes()),
        ),
        (9..=24, SampleType::Signed) => {
            let (min, max) = (
                -(1i32 << (depth - 1)) as f32,
                ((1i32 << (depth - 1)) - 1) as f32,
            );
            data.extend(samples.flat_map(|v| (quantize32(v, min, max) as i16).to_ne_bytes()));
        }
        (9..=24, _) => {
            let max = white(depth);
            data.extend(samples.flat_map(|v| (quantize32(v, 0.0, max) as u16).to_ne_bytes()));
        }
        (25.., SampleType::Signed) => {
            let (min, max) = (-(1i64 << (depth - 1)), (1i64 << (depth - 1)) - 1);
            data.extend(
                samples.flat_map(|v| (quantize64(v, min as f64, max as f64) as i16).to_ne_bytes()),
            );
        }
        (25.., _) => {
            let max = white(depth) as f64;
            data.extend(samples.flat_map(|v| (quantize64(v, 0.0, max) as u16).to_ne_bytes()));
        }
        (_, SampleType::Signed) => {
            let min = -(1i32 << (depth - 1)) as f32;
            let max = ((1i32 << (depth - 1)) - 1) as f32;
            data.extend(samples.map(|v| quantize32(v, min, max) as i8 as u8));
        }
        (_, _) => {
            let max = white(depth);
            data.extend(samples.map(|v| quantize32(v, 0.0, max) as u8));
        }
    }
}

pub fn reserve(size: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| ImgSeqError::new("image does not fit in memory"))?;
    Ok(data)
}

pub fn raster_of(width: u32, height: u32, channels: usize, depth: u8, data: Vec<u8>) -> Raster {
    let sample = if depth == 32 {
        SampleType::Float
    } else {
        SampleType::Integer
    };
    raster_with(width, height, channels, depth, sample, data)
}

/// Same as [`raster_of`], for a raster whose samples are not unsigned.
pub fn raster_with(
    width: u32,
    height: u32,
    channels: usize,
    depth: u8,
    sample: SampleType,
    data: Vec<u8>,
) -> Raster {
    Raster {
        width,
        height,
        channels,
        bit_depth: depth,
        float: sample == SampleType::Float,
        signed: sample == SampleType::Signed,
        data,
    }
}

fn store(
    width: u32,
    height: u32,
    channels: usize,
    depth: u8,
    sample: SampleType,
    samples: impl ExactSizeIterator<Item = f32>,
) -> Result<Raster> {
    let mut data = reserve(samples.len().saturating_mul(sample_bytes(depth)))?;
    store_into(depth, sample, samples, &mut data);
    Ok(raster_with(width, height, channels, depth, sample, data))
}

/// Rewrites a full range raster at another depth and channel layout. `map` fills
/// one output pixel from one input pixel, both with white at 1.
fn remap(
    raster: &Raster,
    channels: usize,
    depth: u8,
    sample: SampleType,
    map: impl Fn(&[f32], &mut [f32]),
) -> Result<Raster> {
    // A block at a time, so the float working copy stays small.
    const BLOCK: usize = 4096;
    let from = top(raster.sample(), raster.bit_depth);
    let to = top(sample, depth);
    let pixels = (raster.width as usize)
        .checked_mul(raster.height as usize)
        .ok_or_else(|| ImgSeqError::new("image does not fit in memory"))?;
    let byte_len = pixels
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(sample_bytes(depth)))
        .ok_or_else(|| ImgSeqError::new("image does not fit in memory"))?;
    let mut data = reserve(byte_len)?;
    let mut input = Vec::with_capacity(BLOCK * raster.channels);
    let mut output = vec![0.0f32; BLOCK * channels];
    let step = BLOCK * raster.channels * sample_bytes(raster.bit_depth);
    for block in raster.data.chunks(step.max(1)) {
        input.clear();
        load_into(block, raster.bit_depth, raster.sample(), &mut input);
        for value in &mut input {
            *value /= from;
        }
        let count = input.len() / raster.channels;
        let target = &mut output[..count * channels];
        for (source, pixel) in input
            .chunks_exact(raster.channels)
            .zip(target.chunks_exact_mut(channels))
        {
            map(source, pixel);
        }
        store_into(depth, sample, target.iter().map(|v| v * to), &mut data);
    }
    Ok(raster_with(
        raster.width,
        raster.height,
        channels,
        depth,
        sample,
        data,
    ))
}

/// Copies whole samples between channel layouts. Output channel `n` is input
/// channel `pick[n]`, or `opaque` where there is no such channel.
fn pick_channels<const B: usize, const IN: usize, const OUT: usize>(
    data: &[u8],
    pick: [usize; OUT],
    opaque: [u8; B],
    out: &mut [u8],
) {
    let source = data.as_chunks::<B>().0.as_chunks::<IN>().0;
    let target = out.as_chunks_mut::<B>().0.as_chunks_mut::<OUT>().0;
    for (to, from) in target.iter_mut().zip(source) {
        for (value, &at) in to.iter_mut().zip(&pick) {
            *value = from.get(at).copied().unwrap_or(opaque);
        }
    }
}

/// Writes 8-bit gray duplicated to RGB into `dst` (must hold `src.len() * 3` bytes).
unsafe fn gray_to_rgb8(src: &[u8], dst: *mut u8) {
    let mut at = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{uint8x16x3_t, vld1q_u8, vst3q_u8};
        while at + 16 <= src.len() {
            // SAFETY: caller guarantees `dst` has room for `src.len() * 3` bytes.
            unsafe {
                let v = vld1q_u8(src.as_ptr().add(at));
                vst3q_u8(dst.add(at * 3), uint8x16x3_t(v, v, v));
            }
            at += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: feature checked above; caller guarantees buffer sizes.
            at = unsafe { x86::gray_to_rgb8_avx2(src, dst) };
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: feature checked above; caller guarantees buffer sizes.
            at = unsafe { x86::gray_to_rgb8_ssse3(src, dst) };
        }
    }
    for &value in &src[at..] {
        // SAFETY: caller guarantees `dst` has room for `src.len() * 3` bytes.
        unsafe {
            let out = dst.add(at * 3);
            *out = value;
            *out.add(1) = value;
            *out.add(2) = value;
        }
        at += 1;
    }
}

/// Writes 8-bit gray duplicated to RGBA with constant `alpha` into `dst`.
unsafe fn gray_to_rgba8(src: &[u8], alpha: u8, dst: *mut u8) {
    let mut at = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{uint8x16x4_t, vdupq_n_u8, vld1q_u8, vst4q_u8};
        // SAFETY: NEON is guaranteed on aarch64.
        let a = unsafe { vdupq_n_u8(alpha) };
        while at + 16 <= src.len() {
            // SAFETY: caller guarantees `dst` has room for `src.len() * 4` bytes.
            unsafe {
                let v = vld1q_u8(src.as_ptr().add(at));
                vst4q_u8(dst.add(at * 4), uint8x16x4_t(v, v, v, a));
            }
            at += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: feature checked above; caller guarantees buffer sizes.
            at = unsafe { x86::gray_to_rgba8_avx2(src, alpha, dst) };
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: feature checked above; caller guarantees buffer sizes.
            at = unsafe { x86::gray_to_rgba8_ssse3(src, alpha, dst) };
        }
    }
    for &value in &src[at..] {
        // SAFETY: caller guarantees `dst` has room for `src.len() * 4` bytes.
        unsafe {
            let out = dst.add(at * 4);
            *out = value;
            *out.add(1) = value;
            *out.add(2) = value;
            *out.add(3) = alpha;
        }
        at += 1;
    }
}

/// Writes 8-bit RGB widened to RGBA with constant `alpha` into `dst`.
unsafe fn rgb_to_rgba8(src: &[u8], pixels: usize, alpha: u8, dst: *mut u8) {
    let mut at = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{uint8x16x4_t, vdupq_n_u8, vld3q_u8, vst4q_u8};
        // SAFETY: NEON is guaranteed on aarch64.
        let a = unsafe { vdupq_n_u8(alpha) };
        while at + 16 <= pixels {
            // SAFETY: caller guarantees `src` holds `pixels * 3` and `dst` holds `pixels * 4`.
            unsafe {
                let rgb = vld3q_u8(src.as_ptr().add(at * 3));
                vst4q_u8(dst.add(at * 4), uint8x16x4_t(rgb.0, rgb.1, rgb.2, a));
            }
            at += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: feature checked above; caller guarantees buffer sizes.
            at = unsafe { x86::rgb_to_rgba8_avx2(src, pixels, alpha, dst) };
        } else if is_x86_feature_detected!("ssse3") {
            // SAFETY: feature checked above; caller guarantees buffer sizes.
            at = unsafe { x86::rgb_to_rgba8_ssse3(src, pixels, alpha, dst) };
        }
    }
    while at < pixels {
        // SAFETY: caller guarantees `src` holds `pixels * 3` and `dst` holds `pixels * 4`.
        unsafe {
            let from = src.as_ptr().add(at * 3);
            let out = dst.add(at * 4);
            *out = *from;
            *out.add(1) = *from.add(1);
            *out.add(2) = *from.add(2);
            *out.add(3) = alpha;
        }
        at += 1;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gray_to_rgb8_avx2(src: &[u8], dst: *mut u8) -> usize {
        let m0 = _mm256_setr_epi8(
            0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9,
            9, 10, 10,
        );
        let m1 = _mm256_setr_epi8(
            10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 0, 0, 0, 1, 1, 1, 2, 2,
            2, 3, 3, 3, 4, 4, 4, 5,
        );
        let m2 = _mm256_setr_epi8(
            5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13,
            13, 14, 14, 14, 15, 15, 15,
        );
        let mut at = 0usize;
        while at + 32 <= src.len() {
            // SAFETY: caller guarantees `dst` holds `src.len() * 3` bytes.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(at).cast());
                let lo = _mm256_permute2x128_si256(v, v, 0x00);
                let hi = _mm256_permute2x128_si256(v, v, 0x11);
                let out = dst.add(at * 3);
                _mm256_storeu_si256(out.cast(), _mm256_shuffle_epi8(lo, m0));
                _mm256_storeu_si256(out.add(32).cast(), _mm256_shuffle_epi8(v, m1));
                _mm256_storeu_si256(out.add(64).cast(), _mm256_shuffle_epi8(hi, m2));
            }
            at += 32;
        }
        at
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gray_to_rgba8_avx2(src: &[u8], alpha: u8, dst: *mut u8) -> usize {
        let m0 = _mm256_setr_epi8(
            0, 0, 0, -1, 1, 1, 1, -1, 2, 2, 2, -1, 3, 3, 3, -1, 4, 4, 4, -1, 5, 5, 5, -1, 6, 6, 6,
            -1, 7, 7, 7, -1,
        );
        let m1 = _mm256_setr_epi8(
            8, 8, 8, -1, 9, 9, 9, -1, 10, 10, 10, -1, 11, 11, 11, -1, 12, 12, 12, -1, 13, 13, 13,
            -1, 14, 14, 14, -1, 15, 15, 15, -1,
        );
        let a_mask = _mm256_set1_epi32((u32::from(alpha) << 24) as i32);
        let mut at = 0usize;
        while at + 16 <= src.len() {
            // SAFETY: caller guarantees `dst` holds `src.len() * 4` bytes.
            unsafe {
                let lo = _mm_loadu_si128(src.as_ptr().add(at).cast());
                let v = _mm256_broadcastsi128_si256(lo);
                let out = dst.add(at * 4);
                _mm256_storeu_si256(
                    out.cast(),
                    _mm256_or_si256(_mm256_shuffle_epi8(v, m0), a_mask),
                );
                _mm256_storeu_si256(
                    out.add(32).cast(),
                    _mm256_or_si256(_mm256_shuffle_epi8(v, m1), a_mask),
                );
            }
            at += 16;
        }
        at
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn rgb_to_rgba8_avx2(
        src: &[u8],
        pixels: usize,
        alpha: u8,
        dst: *mut u8,
    ) -> usize {
        let perm = _mm256_setr_epi32(0, 1, 2, 3, 3, 4, 5, 6);
        let m = _mm256_setr_epi8(
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7,
            8, -1, 9, 10, 11, -1,
        );
        let a_mask = _mm256_set1_epi32((u32::from(alpha) << 24) as i32);
        let mut at = 0usize;
        // Stop 3 pixels early so the 32-byte load never reads past `pixels * 3`.
        while at + 11 <= pixels {
            // SAFETY: `at + 11 <= pixels` leaves 33 bytes in `src`, and `dst` holds `pixels * 4`.
            unsafe {
                let v = _mm256_loadu_si256(src.as_ptr().add(at * 3).cast());
                let p = _mm256_permutevar8x32_epi32(v, perm);
                let out = _mm256_or_si256(_mm256_shuffle_epi8(p, m), a_mask);
                _mm256_storeu_si256(dst.add(at * 4).cast(), out);
            }
            at += 8;
        }
        at
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn gray_to_rgb8_ssse3(src: &[u8], dst: *mut u8) -> usize {
        let m0 = _mm_setr_epi8(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5);
        let m1 = _mm_setr_epi8(5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10);
        let m2 = _mm_setr_epi8(
            10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15,
        );
        let mut at = 0usize;
        while at + 16 <= src.len() {
            // SAFETY: caller guarantees `dst` holds `src.len() * 3` bytes.
            unsafe {
                let v = _mm_loadu_si128(src.as_ptr().add(at).cast());
                let out = dst.add(at * 3);
                _mm_storeu_si128(out.cast(), _mm_shuffle_epi8(v, m0));
                _mm_storeu_si128(out.add(16).cast(), _mm_shuffle_epi8(v, m1));
                _mm_storeu_si128(out.add(32).cast(), _mm_shuffle_epi8(v, m2));
            }
            at += 16;
        }
        at
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn gray_to_rgba8_ssse3(src: &[u8], alpha: u8, dst: *mut u8) -> usize {
        let m0 = _mm_setr_epi8(0, 0, 0, -1, 1, 1, 1, -1, 2, 2, 2, -1, 3, 3, 3, -1);
        let m1 = _mm_setr_epi8(4, 4, 4, -1, 5, 5, 5, -1, 6, 6, 6, -1, 7, 7, 7, -1);
        let m2 = _mm_setr_epi8(8, 8, 8, -1, 9, 9, 9, -1, 10, 10, 10, -1, 11, 11, 11, -1);
        let m3 = _mm_setr_epi8(
            12, 12, 12, -1, 13, 13, 13, -1, 14, 14, 14, -1, 15, 15, 15, -1,
        );
        let a_mask = _mm_set1_epi32((u32::from(alpha) << 24) as i32);
        let mut at = 0usize;
        while at + 16 <= src.len() {
            // SAFETY: caller guarantees `dst` holds `src.len() * 4` bytes.
            unsafe {
                let v = _mm_loadu_si128(src.as_ptr().add(at).cast());
                let out = dst.add(at * 4);
                _mm_storeu_si128(out.cast(), _mm_or_si128(_mm_shuffle_epi8(v, m0), a_mask));
                _mm_storeu_si128(
                    out.add(16).cast(),
                    _mm_or_si128(_mm_shuffle_epi8(v, m1), a_mask),
                );
                _mm_storeu_si128(
                    out.add(32).cast(),
                    _mm_or_si128(_mm_shuffle_epi8(v, m2), a_mask),
                );
                _mm_storeu_si128(
                    out.add(48).cast(),
                    _mm_or_si128(_mm_shuffle_epi8(v, m3), a_mask),
                );
            }
            at += 16;
        }
        at
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn rgb_to_rgba8_ssse3(
        src: &[u8],
        pixels: usize,
        alpha: u8,
        dst: *mut u8,
    ) -> usize {
        let m = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        let a_mask = _mm_set1_epi32((u32::from(alpha) << 24) as i32);
        let mut at = 0usize;
        // Stop 2 pixels early so the 16-byte load never reads past `pixels * 3`.
        while at + 6 <= pixels {
            // SAFETY: `at + 6 <= pixels` gives 18 bytes remaining in `src`, and `dst` holds `pixels * 4`.
            unsafe {
                let v = _mm_loadu_si128(src.as_ptr().add(at * 3).cast());
                let out = _mm_or_si128(_mm_shuffle_epi8(v, m), a_mask);
                _mm_storeu_si128(dst.add(at * 4).cast(), out);
            }
            at += 4;
        }
        at
    }
}

/// [`pick_channels`] for a raster: no arithmetic, so the depth stays.
pub(crate) fn shuffle(raster: &Raster, pick: &[usize]) -> Result<Raster> {
    let depth = raster.bit_depth;
    let pixels = (raster.width as usize)
        .checked_mul(raster.height as usize)
        .ok_or_else(|| ImgSeqError::new("image does not fit in memory"))?;
    let byte_len = pixels
        .checked_mul(pick.len())
        .and_then(|n| n.checked_mul(sample_bytes(depth)))
        .ok_or_else(|| ImgSeqError::new("image does not fit in memory"))?;
    let mut data = reserve(byte_len)?;
    let mut opaque = Vec::new();
    let full = top(raster.sample(), depth);
    store_into(depth, raster.sample(), std::iter::once(full), &mut opaque);
    let fast = if sample_bytes(depth) == 1 {
        let dst = data.as_mut_ptr();
        match (raster.channels, pick) {
            (1, [0, 0, 0]) => {
                // SAFETY: `data` has capacity `pixels * 3`, and `gray_to_rgb8` writes all of it.
                unsafe {
                    gray_to_rgb8(&raster.data[..pixels], dst);
                    data.set_len(byte_len);
                }
                true
            }
            (1, [0, 0, 0, 1]) => {
                // SAFETY: `data` has capacity `pixels * 4`, and `gray_to_rgba8` writes all of it.
                unsafe {
                    gray_to_rgba8(&raster.data[..pixels], opaque[0], dst);
                    data.set_len(byte_len);
                }
                true
            }
            (3, [0, 1, 2, 3]) => {
                // SAFETY: `data` has capacity `pixels * 4`, and `rgb_to_rgba8` writes all of it.
                unsafe {
                    rgb_to_rgba8(&raster.data[..pixels * 3], pixels, opaque[0], dst);
                    data.set_len(byte_len);
                }
                true
            }
            _ => false,
        }
    } else {
        false
    };
    if !fast {
        data.resize(byte_len, 0);
        // The sizes are spelled out so that each copy loop has them as constants.
        macro_rules! copy {
            ($b:literal, $in:literal, $out:literal) => {
                pick_channels::<$b, $in, $out>(
                    &raster.data,
                    std::array::from_fn(|n| pick[n]),
                    std::array::from_fn(|n| opaque[n]),
                    &mut data,
                )
            };
        }
        macro_rules! outputs {
            ($b:literal, $in:literal) => {
                match pick.len() {
                    1 => copy!($b, $in, 1),
                    2 => copy!($b, $in, 2),
                    3 => copy!($b, $in, 3),
                    _ => copy!($b, $in, 4),
                }
            };
        }
        macro_rules! inputs {
            ($b:literal) => {
                match raster.channels {
                    1 => outputs!($b, 1),
                    2 => outputs!($b, 2),
                    3 => outputs!($b, 3),
                    _ => outputs!($b, 4),
                }
            };
        }
        match sample_bytes(depth) {
            1 => inputs!(1),
            2 => inputs!(2),
            4 => inputs!(4),
            _ => {
                return Err(ImgSeqError::new(format!(
                    "unsupported {depth}-bit sample width"
                )));
            }
        }
    }
    Ok(raster_with(
        raster.width,
        raster.height,
        pick.len(),
        depth,
        raster.sample(),
        data,
    ))
}

/// Converts gray or RGB, with alpha last, into gray or RGB.
fn direct(
    raster: Cow<'_, Raster>,
    alpha: bool,
    space: Space,
    keep: bool,
    depth: u8,
    sample: SampleType,
    weights: Option<[f32; 3]>,
) -> Result<Raster> {
    // BT.709, the primaries of sRGB. Pillow uses BT.601's weights instead.
    let [red, green, blue] = weights.unwrap_or([0.2126, 0.7152, 0.0722]);
    let gray_in = raster.channels < 3;
    let gray_out = space == Space::Gray;
    let channels = if gray_out { 1 } else { 3 } + usize::from(keep);
    if raster.bit_depth == depth && raster.sample() == sample && (gray_in || !gray_out) {
        if gray_in == gray_out && alpha == keep {
            return Ok(raster.into_owned());
        }
        let mut pick: Vec<usize> = (0..channels - usize::from(keep))
            .map(|n| if gray_in { 0 } else { n })
            .collect();
        if keep {
            // Past the last channel is opaque.
            pick.push(if alpha {
                raster.channels - 1
            } else {
                raster.channels
            });
        }
        return shuffle(&raster, &pick);
    }
    remap(
        &raster,
        channels,
        depth,
        sample,
        |from: &[f32], to: &mut [f32]| {
            if gray_out {
                to[0] = if gray_in {
                    from[0]
                } else {
                    red * from[0] + green * from[1] + blue * from[2]
                };
            } else if gray_in {
                to[..3].fill(from[0]);
            } else {
                to[..3].copy_from_slice(&from[..3]);
            }
            if keep {
                to[channels - 1] = if alpha { from[from.len() - 1] } else { 1.0 };
            }
        },
    )
}

/// Looks every index up in a table of ready made `N` byte pixels.
fn look_up<const N: usize>(indices: &[u8], table: &[u8], out: &mut [u8]) {
    let mut entries = [[0u8; N]; 256];
    for (entry, source) in entries.iter_mut().zip(table.as_chunks::<N>().0) {
        *entry = *source;
    }
    for (pixel, &index) in out.as_chunks_mut::<N>().0.iter_mut().zip(indices) {
        *pixel = entries[usize::from(index)];
    }
}

/// Expands 8-bit palette indices to 3-byte RGB directly into `dst`.
unsafe fn look_up_rgb8(indices: &[u8], table: &[u8], dst: *mut u8) {
    let mut entries = [[0u8; 4]; 256];
    for (entry, source) in entries.iter_mut().zip(table.as_chunks::<3>().0) {
        entry[..3].copy_from_slice(source);
    }
    if let Some((&last, body)) = indices.split_last() {
        for (at, &index) in body.iter().enumerate() {
            let word = entries[usize::from(index)];
            // SAFETY: `at < indices.len() - 1`, so a 4-byte store stays inside `indices.len() * 3`.
            unsafe {
                std::ptr::copy_nonoverlapping(word.as_ptr(), dst.add(at * 3), 4);
            }
        }
        let word = entries[usize::from(last)];
        // SAFETY: last pixel writes exactly 3 bytes at the tail of `indices.len() * 3`.
        unsafe {
            std::ptr::copy_nonoverlapping(word.as_ptr(), dst.add(body.len() * 3), 3);
        }
    }
}

/// Expands 8-bit palette indices to 4-byte RGBA directly into `dst`.
unsafe fn look_up_rgba8(indices: &[u8], table: &[u8], dst: *mut u8) {
    let mut entries = [[0u8; 4]; 256];
    for (entry, source) in entries.iter_mut().zip(table.as_chunks::<4>().0) {
        *entry = *source;
    }
    for (at, &index) in indices.iter().enumerate() {
        let word = entries[usize::from(index)];
        // SAFETY: caller guarantees `dst` has room for `indices.len() * 4` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(word.as_ptr(), dst.add(at * 4), 4);
        }
    }
}

fn expand_palette(indices: &Raster, palette: &Raster, alpha: bool) -> Result<Raster> {
    if indices.bit_depth != 8 {
        return Err(ImgSeqError::new("palette indices must be 8-bit"));
    }
    // The table is `height` entries of `width` channels.
    let entry = palette.width as usize;
    if entry == 0 {
        return Err(ImgSeqError::new("the palette has no channels"));
    }
    let depth = palette.bit_depth;
    let bytes = sample_bytes(depth);
    let channels = 3 + usize::from(alpha);
    let entries = palette.height as usize;
    if !indices.data.is_empty() {
        // An explicit loop vectorizes, unlike `Iterator::max` on `u8`.
        let mut largest = 0u8;
        for &index in &indices.data {
            if index > largest {
                largest = index;
            }
        }
        if usize::from(largest) >= entries {
            return Err(ImgSeqError::new("a palette index has no entry"));
        }
    }
    // The table in the layout wanted, so each pixel is one copy.
    let mut table = Vec::with_capacity(entries * channels * bytes);
    for colour in palette.data.chunks_exact(entry * bytes) {
        table.extend_from_slice(&colour[..channels.min(entry) * bytes]);
        if channels > entry {
            table.extend(std::iter::repeat_n(0xff, bytes));
        }
    }
    let byte_len = indices
        .data
        .len()
        .checked_mul(channels * bytes)
        .ok_or_else(|| ImgSeqError::new("image does not fit in memory"))?;
    let mut data = reserve(byte_len)?;
    match channels * bytes {
        3 => {
            // SAFETY: `data` has capacity `byte_len`, and `look_up_rgb8` writes all of it.
            unsafe {
                look_up_rgb8(&indices.data, &table, data.as_mut_ptr());
                data.set_len(byte_len);
            }
        }
        4 => {
            // SAFETY: `data` has capacity `byte_len`, and `look_up_rgba8` writes all of it.
            unsafe {
                look_up_rgba8(&indices.data, &table, data.as_mut_ptr());
                data.set_len(byte_len);
            }
        }
        6 => {
            data.resize(byte_len, 0);
            look_up::<6>(&indices.data, &table, &mut data);
        }
        8 => {
            data.resize(byte_len, 0);
            look_up::<8>(&indices.data, &table, &mut data);
        }
        _ => {
            return Err(ImgSeqError::new(format!(
                "unsupported {depth}-bit palette expansion"
            )));
        }
    }
    Ok(raster_of(
        indices.width,
        indices.height,
        channels,
        depth,
        data,
    ))
}

fn yuv444(depth: u8) -> Result<PixelFormat> {
    match depth {
        8 => Ok(PixelFormat::Yuv444P8),
        10 => Ok(PixelFormat::Yuv444P10),
        12 => Ok(PixelFormat::Yuv444P12),
        other => Err(ImgSeqError::new(format!(
            "{other} bit YUV cannot be converted"
        ))),
    }
}

/// The chroma plane at the size of the luma one.
fn full_chroma<'a>(layout: Layout, plane: &'a Raster, width: u32, height: u32) -> Cow<'a, [u8]> {
    let from = (plane.width as usize, plane.height as usize);
    let to = (width as usize, height as usize);
    if from == to {
        Cow::Borrowed(&plane.data)
    } else {
        Cow::Owned(upsample_plane(
            &plane.data,
            from,
            to,
            layout.depth.into(),
            layout.site,
        ))
    }
}

/// The source as interleaved gray or RGB at its own depth, alpha last. A
/// palette is expanded without alpha unless `layout.alpha` asks for it.
fn to_direct<'a>(
    layout: Layout,
    planes: &[&'a Raster],
    palette: Option<&Raster>,
) -> Result<Cow<'a, Raster>> {
    let first = *planes
        .first()
        .ok_or_else(|| ImgSeqError::new("an image has no pixels"))?;
    match layout.space {
        Space::Gray | Space::Rgb => Ok(Cow::Borrowed(first)),
        Space::Lab | Space::Xyz => Err(ImgSeqError::new(
            "Lab and XYZ pixels are converted with icc_transform",
        )),
        Space::Palette => {
            let palette = palette.ok_or_else(|| ImgSeqError::new("the palette is missing"))?;
            Ok(Cow::Owned(expand_palette(first, palette, layout.alpha)?))
        }
        Space::Cmyk => {
            let color_type = match (layout.depth, layout.alpha) {
                (8, false) => Some(ColorType::Cmyk8),
                (8, true) => Some(ColorType::Cmyka8),
                (16, false) => Some(ColorType::Cmyk16),
                (16, true) => Some(ColorType::Cmyka16),
                _ => None,
            };
            let channels = 3 + usize::from(layout.alpha);
            Ok(Cow::Owned(match color_type {
                Some(color_type) => Raster {
                    channels,
                    data: cmyk_to_rgb_interleaved(color_type, &first.data)?.1,
                    ..first.clone()
                },
                // Inks at a depth only a conversion made.
                None => remap(
                    first,
                    channels,
                    layout.depth,
                    first.sample(),
                    |from: &[f32], to: &mut [f32]| {
                        for ink in 0..3 {
                            to[ink] = (1.0 - from[ink]) * (1.0 - from[3]);
                        }
                        if layout.alpha {
                            to[3] = from[4];
                        }
                    },
                )?,
            }))
        }
        Space::Yuv => {
            let [y, u, v, ..] = planes else {
                return Err(ImgSeqError::new("a YUV image has three planes"));
            };
            let chroma_u = full_chroma(layout, u, y.width, y.height);
            let chroma_v = full_chroma(layout, v, y.width, y.height);
            let full = [y.data.as_slice(), chroma_u.as_ref(), chroma_v.as_ref()];
            let format = yuv444(layout.depth)?;
            let rgb = yuv_to_rgb(&full, format, y.width, y.height, layout.cicp, layout.site)?;
            let bytes = sample_bytes(layout.depth);
            let (channels, data) = match planes.get(3) {
                Some(alpha) => {
                    let mut data = Vec::with_capacity(rgb.len() / 3 * 4);
                    for (colour, a) in rgb
                        .chunks_exact(3 * bytes)
                        .zip(alpha.data.chunks_exact(bytes))
                    {
                        data.extend_from_slice(colour);
                        data.extend_from_slice(a);
                    }
                    (4, data)
                }
                None => (3, rgb),
            };
            Ok(Cow::Owned(Raster {
                channels,
                data,
                ..(*y).clone()
            }))
        }
    }
}

/// Averages neighbouring samples of a full size plane down by `sub`.
// shortcut: a box filter, which puts the result between the samples it averaged;
// use a real downscaler when resizing exists.
fn shrink(plane: &[f32], width: usize, (across, down): (i32, i32)) -> Vec<f32> {
    if width == 0 {
        return Vec::new();
    }
    let (step_x, step_y) = (1usize << across.clamp(0, 4), 1usize << down.clamp(0, 4));
    let height = plane.len() / width;
    let mut out = Vec::with_capacity(plane.len() / (step_x * step_y));
    for y in (0..height).step_by(step_y) {
        for x in (0..width).step_by(step_x) {
            let mut sum = 0.0;
            for dy in 0..step_y {
                for dx in 0..step_x {
                    sum += plane[(y + dy) * width + x + dx];
                }
            }
            out.push(sum / (step_x * step_y) as f32);
        }
    }
    out
}

/// Code value of zero signal and the size of its range, for one plane.
fn scale(depth: u8, full: bool, chroma: bool) -> (f32, f32) {
    let step = (1u32 << depth.saturating_sub(8).min(24)) as f32;
    match (full, chroma) {
        (true, false) => (0.0, white(depth)),
        (true, true) => (128.0 * step, white(depth)),
        (false, false) => (16.0 * step, 219.0 * step),
        (false, true) => (128.0 * step, 224.0 * step),
    }
}

/// Matrices that mean the same equations share a number.
fn equations(matrix: u8) -> u8 {
    match matrix {
        UNSPECIFIED | 5 => BT601,
        other => other,
    }
}

/// Changes subsampling, depth or range of YUV planes without leaving YUV.
fn requantize(layout: Layout, planes: &[&Raster], out: Layout) -> Result<Vec<Raster>> {
    let [y, u, v, ..] = planes else {
        return Err(ImgSeqError::new("a YUV image has three planes"));
    };
    let (width, height) = (y.width, y.height);
    let full = |cicp: Option<Cicp>| cicp.is_none_or(|c| c.full_range);
    let range = |plane: &Raster, chroma: bool| -> Result<Raster> {
        let from = scale(layout.depth, full(layout.cicp), chroma);
        let to = scale(out.depth, full(out.cicp), chroma);
        if from == to && layout.depth == out.depth {
            return Ok(plane.clone());
        }
        let samples = load(plane);
        let samples = samples.iter().map(|v| (v - from.0) / from.1 * to.1 + to.0);
        store(
            plane.width,
            plane.height,
            1,
            out.depth,
            SampleType::Integer,
            samples,
        )
    };
    let mut result = vec![range(y, false)?];
    for plane in [u, v] {
        if layout.sub == out.sub {
            result.push(range(plane, true)?);
            continue;
        }
        let whole = Raster {
            width,
            height,
            data: full_chroma(layout, plane, width, height).into_owned(),
            ..(**plane).clone()
        };
        let small = shrink(&load(&whole), width as usize, out.sub);
        let (w, h) = (width >> out.sub.0, height >> out.sub.1);
        let kept = store(
            w,
            h,
            1,
            layout.depth,
            SampleType::Integer,
            small.into_iter(),
        )?;
        result.push(range(&kept, true)?);
    }
    if out.alpha {
        result.push(match planes.get(3) {
            Some(alpha) => direct(
                Cow::Borrowed(alpha),
                false,
                Space::Gray,
                false,
                out.depth,
                out.sample,
                None,
            )?,
            None => opaque(width, height, out.depth, SampleType::Integer)?,
        });
    }
    Ok(result)
}

fn opaque(width: u32, height: u32, depth: u8, sample: SampleType) -> Result<Raster> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| ImgSeqError::new("image does not fit in memory"))?;
    store(
        width,
        height,
        1,
        depth,
        sample,
        std::iter::repeat_n(top(sample, depth), pixels),
    )
}

/// Encodes interleaved RGB at `depth` into three full size planes.
fn encode(rgb: &Raster, cicp: Cicp) -> Result<[Vec<u8>; 3]> {
    let (width, height, depth) = (rgb.width, rgb.height, rgb.bit_depth);
    let pixels = width as usize * height as usize;
    let (range, matrix) = matrix_of(Some(cicp))?;
    let stride = width
        .checked_mul(3)
        .ok_or_else(|| ImgSeqError::new("image row is too large"))?;
    macro_rules! image {
        ($y:ident, $u:ident, $v:ident) => {
            YuvPlanarImageMut {
                y_plane: BufferStoreMut::Borrowed(&mut $y),
                y_stride: width,
                u_plane: BufferStoreMut::Borrowed(&mut $u),
                u_stride: width,
                v_plane: BufferStoreMut::Borrowed(&mut $v),
                v_stride: width,
                width,
                height,
            }
        };
    }
    if depth == 8 {
        let (mut y, mut u, mut v) = (vec![0u8; pixels], vec![0u8; pixels], vec![0u8; pixels]);
        yuv::rgb_to_yuv444(
            &mut image!(y, u, v),
            &rgb.data,
            stride,
            range,
            matrix,
            YuvConversionMode::Balanced,
        )
        .map_err(ImgSeqError::from_display)?;
        return Ok([y, u, v]);
    }
    let words: Vec<u16> = rgb
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes(*b))
        .collect();
    let (mut y, mut u, mut v) = (vec![0u16; pixels], vec![0u16; pixels], vec![0u16; pixels]);
    let convert = match depth {
        10 => yuv::rgb10_to_i410,
        _ => yuv::rgb12_to_i412,
    };
    convert(&mut image!(y, u, v), &words, stride, range, matrix)
        .map_err(ImgSeqError::from_display)?;
    Ok([y, u, v].map(|plane| plane.iter().flat_map(|v| v.to_ne_bytes()).collect()))
}

/// Converts an image into `target`.
///
/// # Errors
///
/// Returns [`ImgSeqError`] for a matrix or depth with no conversion, and when
/// the result does not fit in memory.
pub fn convert(
    layout: Layout,
    planes: &[&Raster],
    palette: Option<&Raster>,
    target: Target,
) -> Result<(Layout, Vec<Raster>)> {
    let space = target.space.unwrap_or(match layout.space {
        Space::Gray => Space::Gray,
        _ => Space::Rgb,
    });
    let alpha = target.alpha.unwrap_or(layout.alpha);
    let mut depth = target.depth.unwrap_or(match layout.space {
        Space::Palette => palette.map_or(8, |table| table.bit_depth),
        // Asking for "L" is asking for integers, as in Pillow: float gray is "F".
        _ if layout.sample == SampleType::Float
            && space == Space::Gray
            && target.sample == Some(SampleType::Integer) =>
        {
            8
        }
        _ if space == Space::Yuv && layout.depth == 32 => 8,
        _ => layout.depth,
    });
    let sample = target.sample.unwrap_or_else(|| {
        if depth == 32 {
            SampleType::Float
        } else if space == layout.space && depth == layout.depth {
            layout.sample
        } else {
            SampleType::Integer
        }
    });
    if alpha && sample == SampleType::Signed {
        return Err(ImgSeqError::new("there is no signed gray and alpha mode"));
    }
    if sample == SampleType::Integer && depth == 32 && !matches!(space, Space::Gray | Space::Rgb) {
        return Err(ImgSeqError::new("a 32-bit integer image is gray"));
    }
    let first = *planes
        .first()
        .ok_or_else(|| ImgSeqError::new("an image has no pixels"))?;
    let mut out = Layout {
        space,
        alpha,
        depth,
        sample,
        sub: (0, 0),
        cicp: layout.cicp.map(|c| Cicp {
            matrix: 0,
            full_range: true,
            ..c
        }),
        site: layout.site,
    };

    // Within these spaces only the depth and the alpha can change.
    if space == layout.space && matches!(space, Space::Cmyk | Space::Lab | Space::Xyz) {
        let colours = if space == Space::Cmyk { 4 } else { 3 };
        let raster = remap(
            first,
            colours + usize::from(alpha),
            depth,
            out.sample,
            |from: &[f32], to: &mut [f32]| {
                to[..colours].copy_from_slice(&from[..colours]);
                if alpha {
                    to[colours] = if layout.alpha { from[colours] } else { 1.0 };
                }
            },
        )?;
        return Ok((out, vec![raster]));
    }
    if matches!(space, Space::Lab | Space::Xyz) {
        return Err(ImgSeqError::new(
            "Lab and XYZ pixels are converted with icc_transform",
        ));
    }

    if space != Space::Yuv {
        // A palette whose alpha is being dropped does not need to expand it.
        let layout = Layout {
            alpha: layout.alpha && (alpha || layout.space != Space::Palette),
            ..layout
        };
        let source = to_direct(layout, planes, palette)?;
        let raster = if space == Space::Cmyk {
            // Pillow's formula: the inks are the inverse and there is no black.
            let gray = source.channels < 3;
            remap(
                &source,
                4 + usize::from(alpha),
                depth,
                out.sample,
                |from: &[f32], to: &mut [f32]| {
                    for ink in 0..3 {
                        to[ink] = 1.0 - from[if gray { 0 } else { ink }];
                    }
                    to[3] = 0.0;
                    if alpha {
                        to[4] = if layout.alpha {
                            from[from.len() - 1]
                        } else {
                            1.0
                        };
                    }
                },
            )?
        } else {
            direct(
                source,
                layout.alpha,
                space,
                alpha,
                depth,
                sample,
                target.weights,
            )?
        };
        return Ok((out, vec![raster]));
    }

    // YUV is only defined here at the depths its coders use.
    if target.depth.is_none() {
        depth = depth.min(12);
    }
    yuv444(depth)?;
    let source = (layout.space == Space::Yuv)
        .then_some(layout.cicp)
        .flatten();
    let had = layout.space == Space::Yuv;
    let own = match source {
        Some(c) if c.matrix != 0 => c.matrix,
        _ => BT601,
    };
    let cicp = Cicp {
        primaries: layout.cicp.map_or(UNSPECIFIED, |c| c.primaries),
        transfer: layout.cicp.map_or(UNSPECIFIED, |c| c.transfer),
        matrix: target.matrix.unwrap_or(own),
        full_range: target
            .full_range
            .unwrap_or_else(|| source.is_none_or(|c| c.full_range)),
    };
    let wanted = target.sub.unwrap_or(if had { layout.sub } else { (0, 0) });
    // An odd size cannot be subsampled without inventing a column or a row.
    let valid_sub = (0..=4).contains(&wanted.0) && (0..=4).contains(&wanted.1);
    let sub = if valid_sub
        && first.width.is_multiple_of(1 << wanted.0)
        && first.height.is_multiple_of(1 << wanted.1)
    {
        wanted
    } else {
        (0, 0)
    };
    let shrunk = |from: i32, to: i32, site: f64| if from == to { site } else { 0.5 };
    let from_sub = if had { layout.sub } else { (0, 0) };
    out = Layout {
        depth,
        sub,
        cicp: Some(cicp),
        site: (
            shrunk(from_sub.0, sub.0, layout.site.0),
            shrunk(from_sub.1, sub.1, layout.site.1),
        ),
        ..out
    };

    let same_matrix =
        had && source.map_or(BT601, |c| equations(c.matrix)) == equations(cicp.matrix);
    if same_matrix {
        // A source that states nothing is full range bt.601.
        let layout = Layout {
            cicp: source,
            ..layout
        };
        return Ok((out, requantize(layout, planes, out)?));
    }

    let source = to_direct(layout, planes, palette)?;
    let rgb = direct(
        Cow::Borrowed(source.as_ref()),
        layout.alpha,
        Space::Rgb,
        false,
        depth,
        out.sample,
        None,
    )?;
    let (width, height) = (rgb.width, rgb.height);
    let [y, u, v] = encode(&rgb, cicp)?;
    let raster = |data, w: u32, h: u32| Raster {
        width: w,
        height: h,
        channels: 1,
        bit_depth: depth,
        float: false,
        signed: false,
        data,
    };
    let mut result = vec![raster(y, width, height)];
    for data in [u, v] {
        let whole = raster(data, width, height);
        result.push(if sub == (0, 0) {
            whole
        } else {
            let small = shrink(&load(&whole), width as usize, sub);
            store(
                width >> sub.0,
                height >> sub.1,
                1,
                depth,
                SampleType::Integer,
                small.into_iter(),
            )?
        });
    }
    if alpha {
        result.push(if layout.alpha {
            let channels = source.channels;
            remap(
                &source,
                1,
                depth,
                out.sample,
                |from: &[f32], to: &mut [f32]| to[0] = from[channels - 1],
            )?
        } else {
            opaque(width, height, depth, SampleType::Integer)?
        });
    }
    Ok((out, result))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raster(width: u32, height: u32, channels: usize, data: Vec<u8>) -> Raster {
        Raster {
            width,
            height,
            channels,
            bit_depth: 8,
            float: false,
            signed: false,
            data,
        }
    }

    fn layout(space: Space) -> Layout {
        Layout {
            space,
            alpha: false,
            depth: 8,
            sample: SampleType::Integer,
            sub: (0, 0),
            cicp: None,
            site: (0.0, 0.5),
        }
    }

    fn to(space: Space) -> Target {
        Target {
            space: Some(space),
            ..Target::default()
        }
    }

    #[test]
    fn rgb_to_limited_420_and_back_keeps_a_flat_colour() {
        let rgb = raster(4, 2, 3, [200, 40, 90].repeat(8));
        let target = Target {
            depth: Some(10),
            sub: Some((1, 1)),
            matrix: Some(1),
            full_range: Some(false),
            ..to(Space::Yuv)
        };
        let (made, planes) = convert(layout(Space::Rgb), &[&rgb], None, target).unwrap();
        assert_eq!((made.depth, made.sub, planes[1].width), (10, (1, 1), 2));
        let planes: Vec<&Raster> = planes.iter().collect();
        let back = Target {
            depth: Some(8),
            ..to(Space::Rgb)
        };
        let (_, back) = convert(made, &planes, None, back).unwrap();
        for (a, b) in back[0].data.iter().zip(&rgb.data) {
            assert!(a.abs_diff(*b) <= 1, "{a} {b}");
        }
    }

    #[test]
    fn yuv_range_and_depth_change_without_rgb() {
        let (y, c) = (raster(2, 2, 1, vec![255; 4]), raster(2, 2, 1, vec![128; 4]));
        let target = Target {
            depth: Some(10),
            full_range: Some(false),
            ..to(Space::Yuv)
        };
        let (_, planes) = convert(layout(Space::Yuv), &[&y, &c, &c], None, target).unwrap();
        let words: Vec<f32> = planes.iter().map(|plane| load(plane)[0]).collect();
        assert_eq!(words, [940.0, 512.0, 512.0]);
    }

    #[test]
    fn an_odd_size_is_not_subsampled() {
        let rgb = raster(3, 2, 3, vec![9; 18]);
        let target = Target {
            sub: Some((1, 1)),
            ..to(Space::Yuv)
        };
        let (made, planes) = convert(layout(Space::Rgb), &[&rgb], None, target).unwrap();
        assert_eq!((made.sub, planes[1].width), ((0, 0), 3));
    }

    #[test]
    fn channels_are_shuffled_without_touching_samples() {
        let gray = raster(2, 1, 2, vec![7, 100, 9, 200]);
        let rgba = direct(
            Cow::Borrowed(&gray),
            true,
            Space::Rgb,
            true,
            8,
            SampleType::Integer,
            None,
        )
        .unwrap();
        assert_eq!(rgba.data, [7, 7, 7, 100, 9, 9, 9, 200]);
        let ten = raster_of(1, 1, 1, 10, 5u16.to_ne_bytes().to_vec());
        let opaque = direct(
            Cow::Borrowed(&ten),
            false,
            Space::Gray,
            true,
            10,
            SampleType::Integer,
            None,
        )
        .unwrap();
        assert_eq!(load(&opaque), [5.0, 1023.0]);
    }

    #[test]
    fn a_palette_expands_with_or_without_its_alpha() {
        let indices = raster(2, 1, 1, vec![1, 0]);
        let table = raster(4, 2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let rgb = expand_palette(&indices, &table, false).unwrap();
        assert_eq!(rgb.data, [5, 6, 7, 1, 2, 3]);
        let rgba = expand_palette(&indices, &table, true).unwrap();
        assert_eq!(rgba.data, [5, 6, 7, 8, 1, 2, 3, 4]);
        assert!(expand_palette(&raster(1, 1, 1, vec![2]), &table, true).is_err());
    }

    #[test]
    fn rgb_survives_a_trip_through_cmyk() {
        let rgb = raster(2, 1, 3, vec![0, 128, 255, 10, 20, 30]);
        let (made, inks) = convert(layout(Space::Rgb), &[&rgb], None, to(Space::Cmyk)).unwrap();
        assert_eq!(inks[0].data[..4], [255, 127, 0, 0]);
        let (_, back) = convert(made, &[&inks[0]], None, to(Space::Rgb)).unwrap();
        assert_eq!(back[0].data, rgb.data);
    }

    #[test]
    fn shuffle_preserves_sample_type() {
        let signed = raster_with(
            1,
            1,
            1,
            16,
            SampleType::Signed,
            (-5i16).to_ne_bytes().to_vec(),
        );
        let out = shuffle(&signed, &[0, 0, 0]).unwrap();
        assert_eq!(out.sample(), SampleType::Signed);
        assert_eq!(out.bit_depth, 16);

        let uint32 = raster_with(
            1,
            1,
            1,
            32,
            SampleType::Integer,
            7u32.to_ne_bytes().to_vec(),
        );
        let out = shuffle(&uint32, &[0, 0, 0]).unwrap();
        assert_eq!(out.sample(), SampleType::Integer);
        assert_eq!(out.bit_depth, 32);
    }

    #[test]
    fn fast_shuffle_matches_scalar_across_lengths() {
        for pixels in 0..=65usize {
            let gray: Vec<u8> = (0..pixels).map(|i| (i * 37 + 11) as u8).collect();
            let rgb: Vec<u8> = (0..pixels * 3).map(|i| (i * 29 + 3) as u8).collect();

            let mut got = vec![0u8; pixels * 3];
            unsafe { gray_to_rgb8(&gray, got.as_mut_ptr()) };
            let want: Vec<u8> = gray.iter().flat_map(|&v| [v, v, v]).collect();
            assert_eq!(got, want, "gray_to_rgb8 len={pixels}");

            let mut got = vec![0u8; pixels * 4];
            unsafe { gray_to_rgba8(&gray, 0xAB, got.as_mut_ptr()) };
            let want: Vec<u8> = gray.iter().flat_map(|&v| [v, v, v, 0xAB]).collect();
            assert_eq!(got, want, "gray_to_rgba8 len={pixels}");

            let mut got = vec![0u8; pixels * 4];
            unsafe { rgb_to_rgba8(&rgb, pixels, 0xCD, got.as_mut_ptr()) };
            let want: Vec<u8> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2], 0xCD])
                .collect();
            assert_eq!(got, want, "rgb_to_rgba8 len={pixels}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_shuffle_kernels_match_scalar() {
        for pixels in 0..=65usize {
            let gray: Vec<u8> = (0..pixels).map(|i| (i * 37 + 11) as u8).collect();
            let rgb: Vec<u8> = (0..pixels * 3).map(|i| (i * 29 + 3) as u8).collect();
            let want_rgb: Vec<u8> = gray.iter().flat_map(|&v| [v, v, v]).collect();
            let want_gra: Vec<u8> = gray.iter().flat_map(|&v| [v, v, v, 0xAB]).collect();
            let want_rgba: Vec<u8> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2], 0xCD])
                .collect();
            if is_x86_feature_detected!("ssse3") {
                let mut got = want_rgb.clone();
                let done = unsafe { x86::gray_to_rgb8_ssse3(&gray, got.as_mut_ptr()) };
                assert_eq!(&got[..done * 3], &want_rgb[..done * 3]);

                let mut got = want_gra.clone();
                let done = unsafe { x86::gray_to_rgba8_ssse3(&gray, 0xAB, got.as_mut_ptr()) };
                assert_eq!(&got[..done * 4], &want_gra[..done * 4]);

                let mut got = want_rgba.clone();
                let done = unsafe { x86::rgb_to_rgba8_ssse3(&rgb, pixels, 0xCD, got.as_mut_ptr()) };
                assert_eq!(&got[..done * 4], &want_rgba[..done * 4]);
            }
            if is_x86_feature_detected!("avx2") {
                let mut got = want_rgb.clone();
                let done = unsafe { x86::gray_to_rgb8_avx2(&gray, got.as_mut_ptr()) };
                assert_eq!(&got[..done * 3], &want_rgb[..done * 3]);

                let mut got = want_gra.clone();
                let done = unsafe { x86::gray_to_rgba8_avx2(&gray, 0xAB, got.as_mut_ptr()) };
                assert_eq!(&got[..done * 4], &want_gra[..done * 4]);

                let mut got = want_rgba.clone();
                let done = unsafe { x86::rgb_to_rgba8_avx2(&rgb, pixels, 0xCD, got.as_mut_ptr()) };
                assert_eq!(&got[..done * 4], &want_rgba[..done * 4]);
            }
        }
    }
}
