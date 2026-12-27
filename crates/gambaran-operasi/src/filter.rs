//! The median filter, convolution, and reducing colours to a palette.

use std::{collections::HashMap, fmt::Debug, num::NonZeroUsize};

use gambaran_dasar::{
    error::{ImgSeqError, Result},
    raster::Raster,
};
use libblur::{
    AnisotropicRadius, BlurError, BlurImage, BlurImageMut, BoxBlurParameters, ConvolutionMode,
    EdgeMode, EdgeMode2D, FastBlurChannels, GaussianBlurParams, IeeeBinaryConvolutionMode,
    KernelShape, Scalar, ThreadingPolicy, box_blur, box_blur_f32, filter_2d, gaussian_blur,
    gaussian_blur_f32, stack_blur, stack_blur_f32,
};

use crate::{
    convert::{load_into, raster_with, reserve, sample_bytes, store_into, top},
    resize::{fill_blocks, fill_lines},
};

/// The widest median. Every pixel looks at the square of it.
pub const MAX_MEDIAN: usize = 31;

fn middle_of_nine(mut v: [f32; 9]) -> f32 {
    // The nineteen exchanges that leave the median in the middle.
    const NETWORK: [(usize, usize); 19] = [
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 1),
        (3, 4),
        (6, 7),
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 3),
        (5, 8),
        (4, 7),
        (3, 6),
        (1, 4),
        (2, 5),
        (4, 7),
        (4, 2),
        (6, 4),
        (4, 2),
    ];
    for (a, b) in NETWORK {
        let (low, high) = (v[a].min(v[b]), v[a].max(v[b]));
        v[a] = low;
        v[b] = high;
    }
    v[4]
}

/// The median of every `size` x `size` neighbourhood, channel by channel. Edge
/// pixels are repeated outwards, as Pillow and vips do.
pub fn median(raster: &Raster, size: usize, threads: usize) -> Result<Raster> {
    let (width, height) = (raster.width as usize, raster.height as usize);
    let channels = raster.channels;
    if width == 0 || height == 0 || channels == 0 {
        return Err(ImgSeqError::new("an image has no pixels"));
    }
    let row = width * channels;
    let mut values = Vec::new();
    values
        .try_reserve_exact(row * height)
        .map_err(|_| ImgSeqError::new("image does not fit in memory"))?;
    load_into(&raster.data, raster.bit_depth, raster.sample(), &mut values);
    let mut out = vec![0.0f32; row * height];
    let margin = size / 2;
    let values = values.as_slice();
    let threads = threads.min(height).max(1);
    let share = height.div_ceil(threads);
    std::thread::scope(|scope| {
        for (block, lines) in out.chunks_mut(share * row).enumerate() {
            scope.spawn(move || {
                let mut rows = Vec::with_capacity(size);
                let mut window = vec![0.0f32; size * size];
                let column =
                    |x: usize, offset: usize| (x + offset).saturating_sub(margin).min(width - 1);
                for (index, line) in lines.chunks_exact_mut(row).enumerate() {
                    let y = block * share + index;
                    rows.clear();
                    for offset in 0..size {
                        let from = (y + offset).saturating_sub(margin).min(height - 1);
                        rows.push(&values[from * row..][..row]);
                    }
                    for (pixel_index, target) in line.iter_mut().enumerate() {
                        let (x, channel) = (pixel_index / channels, pixel_index % channels);
                        for (down, source) in rows.iter().enumerate() {
                            for across in 0..size {
                                window[down * size + across] =
                                    source[column(x, across) * channels + channel];
                            }
                        }
                        *target = if let Ok(nine) = <[f32; 9]>::try_from(&*window) {
                            middle_of_nine(nine)
                        } else {
                            *window
                                .select_nth_unstable_by(size * size / 2, f32::total_cmp)
                                .1
                        };
                    }
                }
            });
        }
    });
    let mut data = reserve(out.len() * sample_bytes(raster.bit_depth))?;
    store_into(
        raster.bit_depth,
        raster.sample(),
        out.into_iter(),
        &mut data,
    );
    Ok(raster_with(
        raster.width,
        raster.height,
        channels,
        raster.bit_depth,
        raster.sample(),
        data,
    ))
}

/// The widest minimum or maximum. Each sample costs two passes of this many
/// comparisons.
pub const MAX_EXTREME: usize = 255;

#[derive(Clone, Copy)]
pub enum Extreme {
    Min,
    Max,
}

fn pick<T: PartialOrd, const MIN: bool>(a: T, b: T) -> T {
    let better = if MIN { b < a } else { b > a };
    if better { b } else { a }
}

/// The smallest or largest sample of every `size` x `size` window, as two
/// passes, across and then down, each a comparison of whole shifted lines that
/// the compiler vectorises. The edge is repeated outwards.
///
/// shortcut: cost grows with `size`; van Herk's scheme would not, when a window
/// wider than about 31 is wanted.
fn extreme_of<T, const MIN: bool>(
    src: &[T],
    (width, height): (usize, usize),
    channels: usize,
    size: usize,
    threads: usize,
) -> Vec<T>
where
    T: Copy + Default + PartialOrd + Send + Sync,
{
    let row = width * channels;
    if width == 0 || height == 0 || channels == 0 || src.is_empty() {
        return Vec::new();
    }
    let margin = size / 2;
    let mut across = vec![T::default(); src.len()];
    fill_blocks(&mut across, row, threads, |first, block| {
        let mut padded = vec![T::default(); row + 2 * margin * channels];
        for (y, out) in block.chunks_exact_mut(row).enumerate() {
            let line = &src[(first + y) * row..][..row];
            let (left, rest) = padded.split_at_mut(margin * channels);
            let (middle, right) = rest.split_at_mut(row);
            for (index, sample) in left.iter_mut().enumerate() {
                *sample = line[index % channels];
            }
            middle.copy_from_slice(line);
            for (index, sample) in right.iter_mut().enumerate() {
                *sample = line[row - channels + index % channels];
            }
            out.copy_from_slice(&padded[..row]);
            for shift in 1..size {
                for (out, &sample) in out.iter_mut().zip(&padded[shift * channels..]) {
                    *out = pick::<T, MIN>(*out, sample);
                }
            }
        }
    });
    let mut down = vec![T::default(); src.len()];
    fill_lines(&mut down, row, threads, |y, line| {
        let at = |step: usize| {
            let from = (y + step).saturating_sub(margin).min(height - 1);
            &across[from * row..][..row]
        };
        line.copy_from_slice(at(0));
        for step in 1..size {
            for (out, &sample) in line.iter_mut().zip(at(step)) {
                *out = pick::<T, MIN>(*out, sample);
            }
        }
    });
    down
}

/// The smallest or largest value of every `size` x `size` neighbourhood,
/// channel by channel (alpha too), as `median` does it.
pub fn extreme(raster: &Raster, size: usize, which: Extreme, threads: usize) -> Result<Raster> {
    let dims = (raster.width as usize, raster.height as usize);
    let channels = raster.channels;
    let run = |src: &[u8]| match which {
        Extreme::Min => extreme_of::<u8, true>(src, dims, channels, size, threads),
        Extreme::Max => extreme_of::<u8, false>(src, dims, channels, size, threads),
    };
    if raster.bit_depth == 8 {
        let data = run(&raster.data);
        return Ok(raster_with(
            raster.width,
            raster.height,
            channels,
            8,
            raster.sample(),
            data,
        ));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(raster.data.len() / sample_bytes(raster.bit_depth))
        .map_err(|_| ImgSeqError::new("image does not fit in memory"))?;
    load_into(&raster.data, raster.bit_depth, raster.sample(), &mut values);
    let out = match which {
        Extreme::Min => extreme_of::<f32, true>(&values, dims, channels, size, threads),
        Extreme::Max => extreme_of::<f32, false>(&values, dims, channels, size, threads),
    };
    drop(values);
    let mut data = reserve(out.len() * sample_bytes(raster.bit_depth))?;
    store_into(
        raster.bit_depth,
        raster.sample(),
        out.into_iter(),
        &mut data,
    );
    Ok(raster_with(
        raster.width,
        raster.height,
        channels,
        raster.bit_depth,
        raster.sample(),
        data,
    ))
}

/// How a filter reads past the edge of the picture.
pub fn edge_mode(name: &str) -> Option<EdgeMode> {
    Some(match name {
        "clamp" => EdgeMode::Clamp,
        "wrap" => EdgeMode::Wrap,
        "reflect" => EdgeMode::Reflect,
        "reflect101" => EdgeMode::Reflect101,
        "constant" => EdgeMode::Constant,
        _ => return None,
    })
}

/// `threads` means the same here as for the passes of ours: libblur is told how
/// many to use instead of picking from the cores.
fn policy(threads: usize) -> ThreadingPolicy {
    NonZeroUsize::new(threads)
        .filter(|threads| threads.get() > 1)
        .map_or(ThreadingPolicy::Single, ThreadingPolicy::Fixed)
}

fn failed(error: BlurError) -> ImgSeqError {
    ImgSeqError::new(error.to_string())
}

/// Runs `each` on a picture's channels in the layouts libblur has: one plane,
/// three or four interleaved. Gray with alpha has none, so its channels go
/// through as two planes.
fn lanes<T: Copy + Default + Debug>(
    src: &[T],
    (width, height): (u32, u32),
    channels: usize,
    each: &impl Fn(&BlurImage<T>, &mut BlurImageMut<T>) -> std::result::Result<(), BlurError>,
) -> Result<Vec<T>> {
    let layout = match channels {
        1 | 2 => FastBlurChannels::Plane,
        3 => FastBlurChannels::Channels3,
        _ => FastBlurChannels::Channels4,
    };
    if channels != 2 {
        let image = BlurImage::borrow(src, width, height, layout);
        let mut made = BlurImageMut::alloc(width, height, layout);
        each(&image, &mut made).map_err(failed)?;
        return Ok(made.data.borrow().to_vec());
    }
    let mut out = vec![T::default(); src.len()];
    for channel in 0..2 {
        let plane: Vec<T> = src.iter().skip(channel).step_by(2).copied().collect();
        let image = BlurImage::borrow(&plane, width, height, layout);
        let mut made = BlurImageMut::alloc(width, height, layout);
        each(&image, &mut made).map_err(failed)?;
        for (out, &value) in out
            .iter_mut()
            .skip(channel)
            .step_by(2)
            .zip(made.data.borrow())
        {
            *out = value;
        }
    }
    Ok(out)
}

/// Multiplies every colour sample by its alpha, or divides it out again.
fn weigh(values: &mut [f32], channels: usize, top: f32, divide: bool) {
    for pixel in values.chunks_exact_mut(channels) {
        let (alpha, colour) = pixel.split_last_mut().expect("a pixel has channels");
        let alpha = *alpha / top;
        for value in colour {
            *value = match (divide, alpha > 0.0) {
                (false, _) => *value * alpha,
                (true, true) => *value / alpha,
                (true, false) => 0.0,
            };
        }
    }
}

/// Applies a libblur operation to a picture: on the bytes themselves when it is
/// 8-bit, otherwise on `f32` samples as stored. libblur wants alpha
/// premultiplied, and the pictures here are straight, so `premultiplied` weighs
/// the colour by it and back. `offset` is added to every sample afterwards.
fn through(
    raster: &Raster,
    premultiplied: bool,
    offset: f32,
    bytes: impl Fn(&BlurImage<u8>, &mut BlurImageMut<u8>) -> std::result::Result<(), BlurError>,
    floats: impl Fn(&BlurImage<f32>, &mut BlurImageMut<f32>) -> std::result::Result<(), BlurError>,
) -> Result<Raster> {
    let size = (raster.width, raster.height);
    let channels = raster.channels;
    let weighed = premultiplied && channels.is_multiple_of(2);
    if raster.bit_depth == 8 && offset == 0.0 && !weighed {
        let data = lanes(&raster.data, size, channels, &bytes)?;
        return Ok(raster_with(
            size.0,
            size.1,
            channels,
            8,
            raster.sample(),
            data,
        ));
    }
    let count = raster.data.len() / sample_bytes(raster.bit_depth);
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| ImgSeqError::new("image does not fit in memory"))?;
    load_into(&raster.data, raster.bit_depth, raster.sample(), &mut values);
    let top = top(raster.sample(), raster.bit_depth);
    if weighed {
        weigh(&mut values, channels, top, false);
    }
    let mut out = lanes(&values, size, channels, &floats)?;
    drop(values);
    if weighed {
        weigh(&mut out, channels, top, true);
    }
    for value in &mut out {
        *value += offset;
    }
    let mut data = reserve(out.len() * sample_bytes(raster.bit_depth))?;
    store_into(
        raster.bit_depth,
        raster.sample(),
        out.into_iter(),
        &mut data,
    );
    Ok(raster_with(
        size.0,
        size.1,
        channels,
        raster.bit_depth,
        raster.sample(),
        data,
    ))
}

/// Every channel convolved with `kernel` (`width` x `height`, odd both ways,
/// already divided by its scale), as `ImageFilter.Kernel` does: alpha too.
pub fn convolve(
    raster: &Raster,
    kernel: &[f32],
    (width, height): (usize, usize),
    offset: f32,
    edge: EdgeMode,
    threads: usize,
) -> Result<Raster> {
    let shape = KernelShape::new(width, height);
    let (edges, constant, policy) = (EdgeMode2D::new(edge), Scalar::default(), policy(threads));
    through(
        raster,
        false,
        offset,
        |src, dst| filter_2d::<u8, f32>(src, dst, kernel, shape, edges, constant, policy),
        |src, dst| filter_2d::<f32, f32>(src, dst, kernel, shape, edges, constant, policy),
    )
}

/// The widest blur: a radius, or a sigma, in pixels.
pub const MAX_BLUR: f32 = 1000.0;

#[derive(Clone, Copy)]
pub enum Blur {
    Gaussian,
    Box,
    Stack,
}

pub fn blur_method(name: &str) -> Option<Blur> {
    Some(match name {
        "gaussian" => Blur::Gaussian,
        "box" => Blur::Box,
        "stack" => Blur::Stack,
        _ => return None,
    })
}

/// Blurs the colour weighed by alpha, so what is clear does not bleed in. The
/// edge is repeated outwards, as for `median`. `radius` is the sigma of the
/// Gaussian, and for the others the half-width of the window, rounded.
pub fn blur(raster: &Raster, radius: f32, method: Blur, threads: usize) -> Result<Raster> {
    let window = radius.round() as u32;
    if radius == 0.0 || (window == 0 && !matches!(method, Blur::Gaussian)) {
        return Ok(raster.clone());
    }
    let policy = policy(threads);
    match method {
        Blur::Gaussian => {
            let sigma = f64::from(radius);
            let params = GaussianBlurParams {
                x_kernel: 0,
                x_sigma: sigma,
                y_kernel: 0,
                y_sigma: sigma,
            };
            let edges = EdgeMode2D::new(EdgeMode::Clamp);
            through(
                raster,
                true,
                0.0,
                |src, dst| gaussian_blur(src, dst, params, edges, policy, ConvolutionMode::Exact),
                |src, dst| {
                    let mode = IeeeBinaryConvolutionMode::Normal;
                    gaussian_blur_f32(src, dst, params, edges, policy, mode)
                },
            )
        }
        Blur::Box => {
            let params = BoxBlurParameters::new(2 * window + 1);
            // shortcut: libblur 0.24.3's box blur is wrong along the seams
            // between its threads (up to 15 levels, doubled on flat pictures);
            // one thread takes 13 ms for 12 MP. Recheck when libblur is bumped.
            let policy = ThreadingPolicy::Single;
            through(
                raster,
                true,
                0.0,
                |src, dst| box_blur(src, dst, params, policy),
                |src, dst| box_blur_f32(src, dst, params, policy),
            )
        }
        Blur::Stack => {
            let around = AnisotropicRadius::new(window);
            // Stack blur works in place, on a copy of the source.
            through(
                raster,
                true,
                0.0,
                |src, dst| {
                    dst.data.borrow_mut().copy_from_slice(src.data.as_ref());
                    stack_blur(dst, around, policy)
                },
                |src, dst| {
                    dst.data.borrow_mut().copy_from_slice(src.data.as_ref());
                    stack_blur_f32(dst, around, policy)
                },
            )
        }
    }
}

/// Red, green, blue and alpha. Three channel pictures leave alpha at zero.
pub type Colour = [u8; 4];

fn distance(a: Colour, b: [i32; 4]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&a, b)| (i32::from(a) - b) * (i32::from(a) - b))
        .sum()
}

/// The nearest palette entry, the first of equals.
fn nearest(palette: &[Colour], colour: [i32; 4]) -> u8 {
    let mut best = (i32::MAX, 0);
    for (index, &entry) in palette.iter().enumerate() {
        let far = distance(entry, colour);
        if far < best.0 {
            best = (far, index);
        }
    }
    best.1 as u8
}

/// Remembers what each colour maps to, to the precision given.
struct Matcher<'a> {
    palette: &'a [Colour],
    /// Low bits ignored before matching. Pillow ignores two for RGB.
    coarse: u8,
    /// Direct 64×64×64 cache for opaque `coarse == 2` RGB keys (sentinel `u16::MAX`).
    flat: Option<Vec<u16>>,
    seen: HashMap<[u8; 4], u8>,
}

impl Matcher<'_> {
    fn index(&mut self, colour: [i32; 4]) -> u8 {
        let mask = !0u8 << self.coarse.min(7);
        let key = colour.map(|v| v as u8 & mask);
        if key[3] == 252
            && let Some(flat) = self.flat.as_mut()
        {
            let slot =
                (usize::from(key[0]) << 10) | (usize::from(key[1]) << 4) | usize::from(key[2] >> 2);
            let cached = flat[slot];
            if cached != u16::MAX {
                return cached as u8;
            }
            let found = nearest(self.palette, key.map(i32::from));
            flat[slot] = u16::from(found);
            return found;
        }
        let palette = self.palette;
        *self
            .seen
            .entry(key)
            .or_insert_with(|| nearest(palette, key.map(i32::from)))
    }
}

/// The index of every pixel in `palette`, with or without Floyd-Steinberg
/// dithering. With `coarse` at 2 and three channels this is Pillow's mapping,
/// pixel for pixel.
pub fn map(
    pixels: &[Colour],
    width: usize,
    palette: &[Colour],
    dither: bool,
    coarse: u8,
) -> Vec<u8> {
    let mut matcher = Matcher {
        palette,
        coarse,
        // Only allocate the 512 KB table when the image is large enough to pay for it.
        flat: (coarse == 2 && pixels.len() >= 16_384).then(|| vec![u16::MAX; 64 * 64 * 64]),
        seen: HashMap::new(),
    };
    if !dither {
        return pixels
            .iter()
            .map(|&pixel| matcher.index(pixel.map(i32::from)))
            .collect();
    }
    let mut out = Vec::with_capacity(pixels.len());
    // One slot per column holding the error for the row below, and one over.
    let mut errors = vec![[0i32; 4]; width + 1];
    for line in pixels.chunks_exact(width.max(1)) {
        // `right` is carried to the next pixel; `below` and `before` build up
        // the sums for the row under this one.
        let mut right = [0i32; 4];
        let mut below = [0i32; 4];
        let mut before = [0i32; 4];
        let mut last = [0i32; 4];
        for (x, &pixel) in line.iter().enumerate() {
            let wanted: [i32; 4] = std::array::from_fn(|c| {
                (i32::from(pixel[c]) + (right[c] + errors[x + 1][c]) / 16).clamp(0, 255)
            });
            let index = matcher.index(wanted);
            out.push(index);
            let got = palette[usize::from(index)];
            for c in 0..4 {
                let error = wanted[c] - i32::from(got[c]);
                errors[x][c] = 3 * error + below[c];
                below[c] = 5 * error + before[c];
                before[c] = error;
                right[c] = 7 * error;
                last[c] = error;
            }
        }
        // Pillow ends a row by writing the blue sums into all three channels;
        // matching it pixel for pixel means doing the same.
        errors[width] = [below[2], before[2], last[2], 0];
    }
    out
}

/// A palette of at most `count` colours for `pixels`, by median cut. A picture
/// with that many colours or fewer gets exactly its own.
pub fn palette_of(pixels: &[Colour], count: usize) -> Vec<Colour> {
    let mut seen: HashMap<Colour, u64> = HashMap::new();
    for &pixel in pixels {
        *seen.entry(pixel).or_insert(0) += 1;
    }
    let mut colours: Vec<(Colour, u64)> = seen.into_iter().collect();
    colours.sort_unstable();
    if colours.len() <= count {
        return colours.into_iter().map(|(colour, _)| colour).collect();
    }
    let widest = |range: &[(Colour, u64)]| {
        (0..4)
            .map(|channel| {
                let values = || range.iter().map(|(colour, _)| colour[channel]);
                let spread = values().max().unwrap_or(0) - values().min().unwrap_or(0);
                (spread, channel)
            })
            .max()
            .unwrap_or((0, 0))
    };
    let mut boxes = vec![(0, colours.len())];
    while boxes.len() < count {
        // Cut where the most pixels are spread the furthest.
        let Some((at, channel)) = boxes
            .iter()
            .enumerate()
            .filter(|(_, (start, end))| end - start > 1)
            .map(|(at, &(start, end))| {
                let range = &colours[start..end];
                let (spread, channel) = widest(range);
                let pixels: u64 = range.iter().map(|(_, n)| n).sum();
                (u64::from(spread) * pixels, at, channel)
            })
            .max()
            .map(|(_, at, channel)| (at, channel))
        else {
            break;
        };
        let (start, end) = boxes[at];
        let range = &mut colours[start..end];
        range.sort_unstable_by_key(|(colour, _)| (colour[channel], *colour));
        let half: u64 = range.iter().map(|(_, n)| n).sum::<u64>() / 2;
        let mut passed = 0;
        let cut = range
            .iter()
            .position(|(_, n)| {
                passed += n;
                passed > half
            })
            .unwrap_or(0)
            .clamp(1, range.len() - 1);
        boxes[at] = (start, start + cut);
        boxes.push((start + cut, end));
    }
    let mut palette: Vec<Colour> = boxes
        .into_iter()
        .map(|(start, end)| {
            let range = &colours[start..end];
            let pixels: u64 = range.iter().map(|(_, n)| n).sum();
            std::array::from_fn(|channel| {
                let sum: u64 = range
                    .iter()
                    .map(|(colour, n)| u64::from(colour[channel]) * n)
                    .sum();
                ((sum + pixels / 2) / pixels) as u8
            })
        })
        .collect();
    palette.sort_unstable();
    palette
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_network_finds_the_median() {
        // Every ordering of zeros and ones covers every ordering of anything.
        for bits in 0..512u32 {
            let v: [f32; 9] = std::array::from_fn(|n| (bits >> n & 1) as f32);
            let expected = f32::from(u8::from(bits.count_ones() >= 5));
            assert!(
                (middle_of_nine(v) - expected).abs() < f32::EPSILON,
                "{bits}"
            );
        }
    }

    #[test]
    fn few_colours_are_kept_exactly() {
        let pixels = [[9, 9, 9, 0], [1, 2, 3, 0], [9, 9, 9, 0]];
        let palette = palette_of(&pixels, 4);
        assert_eq!(palette, [[1, 2, 3, 0], [9, 9, 9, 0]]);
        assert_eq!(map(&pixels, 3, &palette, true, 0), [1, 0, 1]);
    }

    #[test]
    fn median_cut_stays_inside_the_count() {
        let pixels: Vec<Colour> = (0..=255).map(|v| [v, v, v, 0]).collect();
        let palette = palette_of(&pixels, 4);
        assert_eq!(palette.len(), 4);
        assert!(palette.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
