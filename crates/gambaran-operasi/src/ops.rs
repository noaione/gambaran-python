//! Cutting, combining and measuring interleaved rasters.

use gambaran_dasar::{
    error::{ImgSeqError, Result},
    pixel::SampleType,
    raster::Raster,
};

use crate::convert::{load_into, raster_with, reserve, sample_bytes, store_into, white};

fn pixel_bytes(raster: &Raster) -> usize {
    raster.channels * sample_bytes(raster.bit_depth)
}

/// The value full intensity has at a depth.
pub fn opaque(depth: u8) -> f32 {
    if depth == 32 { 1.0 } else { white(depth) }
}

fn zeroed(
    width: u32,
    height: u32,
    channels: usize,
    depth: u8,
    sample: SampleType,
) -> Result<Raster> {
    let length = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(channels * sample_bytes(depth));
    let mut data = reserve(length)?;
    data.resize(length, 0);
    Ok(raster_with(width, height, channels, depth, sample, data))
}

/// A raster of one repeated pixel, given as one value per channel.
pub fn filled(
    width: u32,
    height: u32,
    depth: u8,
    sample: SampleType,
    pixel: &[f32],
) -> Result<Raster> {
    let mut bytes = Vec::new();
    store_into(depth, sample, pixel.iter().copied(), &mut bytes);
    if bytes.is_empty() {
        return Err(ImgSeqError::new("a pixel has no channels"));
    }
    let mut raster = zeroed(width, height, pixel.len(), depth, sample)?;
    for out in raster.data.chunks_exact_mut(bytes.len()) {
        out.copy_from_slice(&bytes);
    }
    Ok(raster)
}

/// The `width` x `height` pixels from `(x, y)`, which have to be inside.
pub fn crop(raster: &Raster, x: u32, y: u32, width: u32, height: u32) -> Result<Raster> {
    let pixel = pixel_bytes(raster);
    let row = raster.width as usize * pixel;
    let (left, wide) = (x as usize * pixel, width as usize * pixel);
    let mut data = reserve(wide * height as usize)?;
    for line in raster
        .data
        .chunks_exact(row)
        .skip(y as usize)
        .take(height as usize)
    {
        data.extend_from_slice(&line[left..left + wide]);
    }
    Ok(raster_with(
        width,
        height,
        raster.channels,
        raster.bit_depth,
        raster.sample(),
        data,
    ))
}

/// Replaces every sample by its entry in its channel's table. A channel without
/// a table is kept, which needs `depth` to be the raster's own.
pub fn lut(
    raster: &Raster,
    tables: &[Option<Vec<f32>>],
    depth: u8,
    sample: SampleType,
) -> Result<Raster> {
    let channels = raster.channels;
    let mut out = zeroed(raster.width, raster.height, channels, depth, sample)?;
    let (from, to) = (sample_bytes(raster.bit_depth), sample_bytes(depth));
    for (channel, table) in tables.iter().enumerate().take(channels) {
        let entries: Vec<u8> = match table {
            Some(table) => {
                let mut bytes = Vec::new();
                store_into(depth, sample, table.iter().copied(), &mut bytes);
                bytes
            }
            None => Vec::new(),
        };
        let top = match table.as_ref() {
            Some(table) if table.is_empty() => {
                return Err(ImgSeqError::new("a lookup table is empty"));
            }
            Some(table) => table.len() - 1,
            None if depth != raster.bit_depth => {
                return Err(ImgSeqError::new(
                    "keeping a channel needs the same bit depth",
                ));
            }
            None => 0,
        };
        for (target, source) in out
            .data
            .chunks_exact_mut(channels * to)
            .zip(raster.data.chunks_exact(channels * from))
        {
            let sample = &source[channel * from..][..from];
            let target = &mut target[channel * to..][..to];
            if table.is_none() {
                target.copy_from_slice(sample);
                continue;
            }
            let value = match *sample {
                [low] => usize::from(low),
                [a, b] => usize::from(u16::from_ne_bytes([a, b])),
                _ => return Err(ImgSeqError::new("float samples cannot index a table")),
            };
            target.copy_from_slice(&entries[value.min(top) * to..][..to]);
        }
    }
    Ok(out)
}

/// How often each value occurs, for each channel in turn.
pub fn histogram(raster: &Raster) -> Result<Vec<u64>> {
    if raster.float {
        return Err(ImgSeqError::new("float samples have no histogram"));
    }
    if raster.sample() != SampleType::Integer || raster.bit_depth > 16 {
        return Err(ImgSeqError::new(
            "signed and 32-bit integer samples have no histogram",
        ));
    }
    if raster.channels == 0 {
        return Err(ImgSeqError::new("an image has no channels"));
    }
    let bins = 1usize << raster.bit_depth;
    let mut counts = vec![0u64; bins * raster.channels];
    let mut count = |index: usize, value: usize| {
        counts[(index % raster.channels) * bins + value.min(bins - 1)] += 1;
    };
    if raster.bit_depth <= 8 {
        for (index, &value) in raster.data.iter().enumerate() {
            count(index, usize::from(value));
        }
    } else {
        for (index, value) in raster.data.as_chunks::<2>().0.iter().enumerate() {
            count(index, usize::from(u16::from_ne_bytes(*value)));
        }
    }
    Ok(counts)
}

/// The lowest and highest value of each channel. NaN is not counted.
pub fn extrema(raster: &Raster) -> Vec<(f32, f32)> {
    let mut found = vec![(f32::INFINITY, f32::NEG_INFINITY); raster.channels];
    let mut values = Vec::new();
    let row = raster.width as usize * pixel_bytes(raster);
    for line in raster.data.chunks_exact(row.max(1)) {
        values.clear();
        load_into(line, raster.bit_depth, raster.sample(), &mut values);
        for pixel in values.chunks_exact(raster.channels) {
            for (range, &value) in found.iter_mut().zip(pixel) {
                range.0 = range.0.min(value);
                range.1 = range.1.max(value);
            }
        }
    }
    found
}

/// One channel as a picture of its own.
pub fn extract(raster: &Raster, channel: usize) -> Result<Raster> {
    if raster.channels == 0 || channel >= raster.channels {
        return Err(ImgSeqError::new("channel index out of range"));
    }
    let bytes = sample_bytes(raster.bit_depth);
    let mut data = reserve(raster.data.len() / raster.channels)?;
    for pixel in raster.data.chunks_exact(pixel_bytes(raster)) {
        data.extend_from_slice(&pixel[channel * bytes..][..bytes]);
    }
    Ok(raster_with(
        raster.width,
        raster.height,
        1,
        raster.bit_depth,
        raster.sample(),
        data,
    ))
}

/// Interleaves single channel rasters of one size and depth.
pub fn merge(planes: &[Raster]) -> Result<Raster> {
    let Some(first) = planes.first() else {
        return Err(ImgSeqError::new("there is nothing to merge"));
    };
    let bytes = sample_bytes(first.bit_depth);
    let mut out = zeroed(
        first.width,
        first.height,
        planes.len(),
        first.bit_depth,
        first.sample(),
    )?;
    for (channel, plane) in planes.iter().enumerate() {
        for (pixel, sample) in out
            .data
            .chunks_exact_mut(planes.len() * bytes)
            .zip(plane.data.chunks_exact(bytes))
        {
            pixel[channel * bytes..][..bytes].copy_from_slice(sample);
        }
    }
    Ok(out)
}

/// Puts `from` onto `onto` at `(x, y)`, cutting off what falls outside. Both
/// have one layout. `mask`, the size of `from`, says how much of each pixel
/// replaces what is there, from 0 to full intensity.
pub fn paste(onto: &mut Raster, from: &Raster, x: i64, y: i64, mask: Option<&Raster>) {
    let pixel = pixel_bytes(onto);
    let left = x.max(0);
    let top = y.max(0);
    let right = (x + i64::from(from.width)).min(i64::from(onto.width));
    let bottom = (y + i64::from(from.height)).min(i64::from(onto.height));
    if left >= right || top >= bottom {
        return;
    }
    let wide = (right - left) as usize;
    let depth = onto.bit_depth;
    let sample = onto.sample();
    let (mut under, mut over, mut cover, mut out) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for line in top..bottom {
        let at = (line as usize * onto.width as usize + left as usize) * pixel;
        let start = (line - y) as usize * from.width as usize + (left - x) as usize;
        let source = &from.data[start * pixel..][..wide * pixel];
        let target = &mut onto.data[at..][..wide * pixel];
        let Some(mask) = mask else {
            target.copy_from_slice(source);
            continue;
        };
        let bytes = sample_bytes(mask.bit_depth);
        under.clear();
        over.clear();
        cover.clear();
        load_into(target, depth, sample, &mut under);
        load_into(source, depth, sample, &mut over);
        load_into(
            &mask.data[start * bytes..][..wide * bytes],
            mask.bit_depth,
            SampleType::Integer,
            &mut cover,
        );
        let full = opaque(mask.bit_depth);
        let channels = onto.channels;
        for (index, (value, &new)) in under.iter_mut().zip(&over).enumerate() {
            let share = (cover[index / channels] / full).clamp(0.0, 1.0);
            *value += (new - *value) * share;
        }
        out.clear();
        store_into(depth, sample, under.iter().copied(), &mut out);
        target.copy_from_slice(&out);
    }
}

/// Lays an image with alpha over one colour, and drops the alpha.
pub fn flatten(raster: &Raster, background: &[f32]) -> Result<Raster> {
    let channels = raster.channels;
    if channels == 0 {
        return Err(ImgSeqError::new("an image has no channels"));
    }
    let colour = channels - 1;
    let depth = raster.bit_depth;
    let sample = raster.sample();
    let bytes = sample_bytes(depth);
    let full = opaque(depth);
    let inv_full = 1.0 / full;
    let pixels = raster.width as usize * raster.height as usize;
    let mut data = reserve(pixels * colour * bytes)?;
    const CHUNK_PIXELS: usize = 4096;
    let chunk_bytes = CHUNK_PIXELS * channels * bytes;
    let mut values = Vec::with_capacity(CHUNK_PIXELS.min(pixels) * channels);
    let mut out = Vec::with_capacity(CHUNK_PIXELS.min(pixels) * colour);
    for chunk in raster.data.chunks(chunk_bytes) {
        values.clear();
        load_into(chunk, depth, sample, &mut values);
        out.clear();
        for pixel in values.chunks_exact(channels) {
            let share = (pixel[colour] * inv_full).clamp(0.0, 1.0);
            for (&value, &under) in pixel[..colour].iter().zip(background) {
                out.push(under + (value - under) * share);
            }
        }
        store_into(depth, sample, out.iter().copied(), &mut data);
    }
    Ok(raster_with(
        raster.width,
        raster.height,
        colour,
        depth,
        sample,
        data,
    ))
}

/// How [`embed`] fills what the picture does not reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extend {
    /// One colour.
    Background,
    /// The nearest edge pixel.
    Copy,
    /// The picture again.
    Repeat,
    /// The picture reflected, edge pixels included.
    Mirror,
}

/// Where a position `at`, outside `0..length`, reads from.
fn inside(at: i64, length: i64, extend: Extend) -> Option<usize> {
    if length <= 0 {
        return None;
    }
    if (0..length).contains(&at) {
        return Some(at as usize);
    }
    let found = match extend {
        Extend::Background => return None,
        Extend::Copy => at.clamp(0, length - 1),
        Extend::Repeat => at.rem_euclid(length),
        Extend::Mirror => {
            let at = at.rem_euclid(2 * length);
            at.min(2 * length - 1 - at)
        }
    };
    Some(found as usize)
}

/// Places a raster at `(x, y)` on a canvas of `width` x `height`.
pub fn embed(
    raster: &Raster,
    x: i64,
    y: i64,
    width: u32,
    height: u32,
    extend: Extend,
    background: &[f32],
) -> Result<Raster> {
    let pixel = pixel_bytes(raster);
    let mut out = filled(width, height, raster.bit_depth, raster.sample(), background)?;
    let (wide, tall) = (i64::from(raster.width), i64::from(raster.height));
    let columns: Vec<Option<usize>> = (0..i64::from(width))
        .map(|column| inside(column - x, wide, extend))
        .collect();
    for (line, target) in out
        .data
        .chunks_exact_mut(width as usize * pixel)
        .enumerate()
    {
        let Some(row) = inside(line as i64 - y, tall, extend) else {
            continue;
        };
        let source = &raster.data[row * wide as usize * pixel..][..wide as usize * pixel];
        for (to, from) in target.chunks_exact_mut(pixel).zip(&columns) {
            if let Some(from) = from {
                to.copy_from_slice(&source[from * pixel..][..pixel]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::raster_of;

    #[test]
    fn embed_extends_past_the_edges() {
        let row = raster_of(3, 1, 1, 8, vec![1, 2, 3]);
        let line = |extend| embed(&row, 4, 0, 11, 1, extend, &[9.0]).unwrap().data;
        assert_eq!(line(Extend::Background), [9, 9, 9, 9, 1, 2, 3, 9, 9, 9, 9]);
        assert_eq!(line(Extend::Copy), [1, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3]);
        assert_eq!(line(Extend::Repeat), [3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1]);
        assert_eq!(line(Extend::Mirror), [3, 3, 2, 1, 1, 2, 3, 3, 2, 1, 1]);
    }

    #[test]
    fn paste_cuts_off_what_falls_outside() {
        let mut canvas = raster_of(3, 2, 1, 8, vec![0; 6]);
        let patch = raster_of(2, 2, 1, 8, vec![1, 2, 3, 4]);
        paste(&mut canvas, &patch, -1, 1, None);
        paste(&mut canvas, &patch, 5, 5, None);
        assert_eq!(canvas.data, [0, 0, 0, 2, 0, 0]);
    }
}
