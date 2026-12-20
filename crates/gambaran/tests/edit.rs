//! Images made in memory and the operations on them, checked against reference
//! calculations.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gambaran::core::color::Cicp;
use gambaran::core::decoder::Source;
use gambaran::core::pixel::SampleType;
use gambaran::core::raster::Raster;
use gambaran::edit::{
    ChannelSelector, Colour, EditError, LutInput, Samples, from_samples, join, merge, new_image,
};
use gambaran::{
    Image, OpenOptions,
    convert::{Space, Target},
    icc, open,
    profile::Profile,
    tone,
};

fn one() -> NonZeroUsize {
    NonZeroUsize::new(1).expect("one thread")
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn open_fixture(name: &str) -> Image {
    open(
        Source::from_path(fixture(name)),
        OpenOptions {
            threads: one(),
            ..OpenOptions::default()
        },
    )
    .expect("the fixture opens")
}

fn open_bytes(data: Vec<u8>) -> Image {
    open(
        Source::from_bytes(data),
        OpenOptions {
            threads: one(),
            ..OpenOptions::default()
        },
    )
    .expect("the bytes open")
}

#[derive(Debug, PartialEq)]
struct Described {
    mode: &'static str,
    size: (u32, u32),
    bit_depth: u8,
    subsampling: Option<&'static str>,
    cicp: Option<Cicp>,
    icc: Option<Vec<u8>>,
    exif: Option<Vec<u8>>,
    dpi: Option<(f64, f64)>,
}

fn described(image: &Image) -> Described {
    Described {
        mode: image.mode(),
        size: image.size(),
        bit_depth: image.bit_depth(),
        subsampling: image.subsampling(),
        cicp: image.cicp().expect("cicp"),
        icc: image.icc_profile().map(|bytes| bytes.to_vec()),
        exif: image.exif(),
        dpi: image.dpi(),
    }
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

fn noise_f32(shape: &[usize]) -> Vec<f32> {
    noise_u8(shape).into_iter().map(f32::from).collect()
}

fn from_u8(data: Vec<u8>, shape: Vec<usize>) -> Image {
    from_samples(Samples::U8(data), shape, None, None, None, None, one()).expect("valid array")
}

fn from_u8_mode(data: Vec<u8>, shape: Vec<usize>, mode: Option<&str>) -> Image {
    from_samples(Samples::U8(data), shape, mode, None, None, None, one()).expect("valid array")
}

fn from_u16(data: Vec<u16>, shape: Vec<usize>, bit_depth: Option<u8>) -> Image {
    from_samples(
        Samples::U16(data),
        shape,
        None,
        bit_depth,
        None,
        None,
        one(),
    )
    .expect("valid array")
}

fn from_i16(data: Vec<i16>, shape: Vec<usize>) -> Image {
    from_samples(Samples::I16(data), shape, None, None, None, None, one()).expect("valid array")
}

fn from_u32(data: Vec<u32>, shape: Vec<usize>) -> Image {
    from_samples(Samples::U32(data), shape, None, None, None, None, one()).expect("valid array")
}

fn from_i32(data: Vec<i32>, shape: Vec<usize>) -> Image {
    from_samples(Samples::I32(data), shape, None, None, None, None, one()).expect("valid array")
}

fn from_f32(data: Vec<f32>, shape: Vec<usize>) -> Image {
    from_samples(Samples::F32(data), shape, None, None, None, None, one()).expect("valid array")
}

fn handles(image: &Image) -> (Vec<Arc<Raster>>, Option<Arc<Raster>>) {
    let (_, planes, palette) = image.plane_handles().expect("pixels");
    (planes, palette)
}

fn raster_u8(raster: &Raster) -> Vec<u8> {
    assert!(raster.sample() == SampleType::Integer && raster.bit_depth == 8);
    raster.data.clone()
}

fn raster_u16(raster: &Raster) -> Vec<u16> {
    assert!(raster.sample() == SampleType::Integer && (9..=16).contains(&raster.bit_depth));
    raster
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| u16::from_ne_bytes(*bytes))
        .collect()
}

fn raster_i16(raster: &Raster) -> Vec<i16> {
    assert!(raster.sample() == SampleType::Signed && (9..=16).contains(&raster.bit_depth));
    raster
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| i16::from_ne_bytes(*bytes))
        .collect()
}

fn raster_u32(raster: &Raster) -> Vec<u32> {
    assert!(raster.sample() == SampleType::Integer && raster.bit_depth == 32);
    raster
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_ne_bytes(*bytes))
        .collect()
}

fn raster_i32(raster: &Raster) -> Vec<i32> {
    assert!(raster.sample() == SampleType::Signed && raster.bit_depth == 32);
    raster
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| i32::from_ne_bytes(*bytes))
        .collect()
}

fn raster_f32(raster: &Raster) -> Vec<f32> {
    assert!(raster.sample() == SampleType::Float && raster.bit_depth == 32);
    raster
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_ne_bytes(*bytes))
        .collect()
}

fn pixels_u8(image: &Image) -> Vec<u8> {
    let (planes, _) = handles(image);
    assert_eq!(planes.len(), 1);
    raster_u8(&planes[0])
}

fn pixels_u16(image: &Image) -> Vec<u16> {
    let (planes, _) = handles(image);
    assert_eq!(planes.len(), 1);
    raster_u16(&planes[0])
}

fn pixels_i16(image: &Image) -> Vec<i16> {
    let (planes, _) = handles(image);
    assert_eq!(planes.len(), 1);
    raster_i16(&planes[0])
}

fn pixels_u32(image: &Image) -> Vec<u32> {
    let (planes, _) = handles(image);
    assert_eq!(planes.len(), 1);
    raster_u32(&planes[0])
}

fn pixels_i32(image: &Image) -> Vec<i32> {
    let (planes, _) = handles(image);
    assert_eq!(planes.len(), 1);
    raster_i32(&planes[0])
}

fn pixels_f32(image: &Image) -> Vec<f32> {
    let (planes, _) = handles(image);
    assert_eq!(planes.len(), 1);
    raster_f32(&planes[0])
}

fn palette_bytes(image: &Image) -> Vec<u8> {
    let (_, palette) = handles(image);
    raster_u8(&palette.expect("palette"))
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

fn expect_type<T>(result: Result<T, EditError>, needle: &str) {
    match result {
        Err(EditError::Type(message)) => {
            assert!(
                message.contains(needle),
                "expected {needle:?} in {message:?}"
            );
        }
        Err(other) => panic!("expected Type containing {needle:?}, got {other:?}"),
        Ok(_) => panic!("expected Type containing {needle:?}, got Ok"),
    }
}

fn expect_index<T>(result: Result<T, EditError>) {
    match result {
        Err(EditError::Index(_)) => {}
        Err(other) => panic!("expected Index error, got {other:?}"),
        Ok(_) => panic!("expected Index error, got Ok"),
    }
}

fn expect_decode<T>(result: Result<T, EditError>, needle: &str) {
    match result {
        Err(EditError::Decode(error)) => {
            let message = error.to_string();
            assert!(
                message.contains(needle),
                "expected {needle:?} in {message:?}"
            );
        }
        Err(other) => panic!("expected Decode containing {needle:?}, got {other:?}"),
        Ok(_) => panic!("expected Decode containing {needle:?}, got Ok"),
    }
}

fn expect_message<T, E: std::fmt::Display>(result: Result<T, E>, needle: &str) {
    match result {
        Err(error) => {
            let message = error.to_string();
            assert!(
                message.contains(needle),
                "expected {needle:?} in {message:?}"
            );
        }
        Ok(_) => panic!("expected an error containing {needle:?}"),
    }
}

fn target_space(space: Space, alpha: bool) -> Target {
    Target {
        space: Some(space),
        alpha: Some(alpha),
        ..Target::default()
    }
}

fn target_mode(mode: &str) -> Target {
    match mode {
        "L" => Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Integer),
            ..Target::default()
        },
        "LA" => Target {
            space: Some(Space::Gray),
            alpha: Some(true),
            ..Target::default()
        },
        "F" => Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Float),
            depth: Some(32),
            ..Target::default()
        },
        "I;16" => Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Integer),
            depth: Some(16),
            ..Target::default()
        },
        "I;16S" => Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Signed),
            depth: Some(16),
            ..Target::default()
        },
        "I;32" => Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Integer),
            depth: Some(32),
            ..Target::default()
        },
        "I;32S" => Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Signed),
            depth: Some(32),
            ..Target::default()
        },
        "RGB" => target_space(Space::Rgb, false),
        "RGBA" => target_space(Space::Rgb, true),
        "CMYK" => target_space(Space::Cmyk, false),
        "CMYKA" => target_space(Space::Cmyk, true),
        "LAB" => target_space(Space::Lab, false),
        "LABA" => target_space(Space::Lab, true),
        "XYZ" => target_space(Space::Xyz, false),
        "XYZA" => target_space(Space::Xyz, true),
        "YUV" => Target {
            space: Some(Space::Yuv),
            alpha: Some(false),
            sample: Some(SampleType::Integer),
            ..Target::default()
        },
        "YUVA" => Target {
            space: Some(Space::Yuv),
            alpha: Some(true),
            sample: Some(SampleType::Integer),
            ..Target::default()
        },
        other => panic!("unknown mode {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn crop_vec<T: Copy>(
    data: &[T],
    width: usize,
    _height: usize,
    channels: usize,
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
) -> Vec<T> {
    let mut out = Vec::new();
    for y in top..bottom {
        for x in left..right {
            let start = (y * width + x) * channels;
            out.extend_from_slice(&data[start..start + channels]);
        }
    }
    out
}

fn rot90_vec<T: Copy>(
    data: &[T],
    width: usize,
    height: usize,
    channels: usize,
    turns: i32,
) -> (usize, usize, Vec<T>) {
    let k = turns.rem_euclid(4);
    if k == 0 {
        return (width, height, data.to_vec());
    }
    let (new_width, new_height) = if k == 2 {
        (width, height)
    } else {
        (height, width)
    };
    let mut out = vec![data[0]; width * height * channels];
    for y in 0..new_height {
        for x in 0..new_width {
            let (oy, ox) = match k {
                1 => (x, width - 1 - y),
                2 => (height - 1 - y, width - 1 - x),
                _ => (height - 1 - x, y),
            };
            let source = (oy * width + ox) * channels;
            let target = (y * new_width + x) * channels;
            out[target..target + channels].copy_from_slice(&data[source..source + channels]);
        }
    }
    (new_width, new_height, out)
}

fn flip_horizontal<T: Copy>(data: &[T], width: usize, height: usize, channels: usize) -> Vec<T> {
    let mut out = vec![data[0]; data.len()];
    for y in 0..height {
        for x in 0..width {
            let source = (y * width + (width - 1 - x)) * channels;
            let target = (y * width + x) * channels;
            out[target..target + channels].copy_from_slice(&data[source..source + channels]);
        }
    }
    out
}

fn flip_vertical<T: Copy>(data: &[T], width: usize, height: usize, channels: usize) -> Vec<T> {
    let mut out = vec![data[0]; data.len()];
    let row = width * channels;
    for y in 0..height {
        let source = (height - 1 - y) * row;
        let target = y * row;
        out[target..target + row].copy_from_slice(&data[source..source + row]);
    }
    out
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
        other => panic!("unknown padding mode {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn pad<T: Copy>(
    data: &[T],
    width: usize,
    height: usize,
    channels: usize,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    mode: &str,
    zero: T,
) -> Vec<T> {
    let (new_width, new_height) = (width + left + right, height + top + bottom);
    let mut out = vec![zero; new_width * new_height * channels];
    for y in 0..new_height {
        for x in 0..new_width {
            let source_y = y as i64 - top as i64;
            let source_x = x as i64 - left as i64;
            let Some(oy) = edge_index(source_y, height, mode) else {
                continue;
            };
            let Some(ox) = edge_index(source_x, width, mode) else {
                continue;
            };
            let source = (oy * width + ox) * channels;
            let target = (y * new_width + x) * channels;
            out[target..target + channels].copy_from_slice(&data[source..source + channels]);
        }
    }
    out
}

fn histogram_u8(data: &[u8], channels: usize) -> Vec<u64> {
    let mut counts = vec![0u64; 256 * channels];
    for (index, &value) in data.iter().enumerate() {
        counts[(index % channels) * 256 + usize::from(value)] += 1;
    }
    counts
}

fn extrema_u8(data: &[u8], channels: usize) -> Vec<(f32, f32)> {
    (0..channels)
        .map(|channel| {
            let mut low = 255u8;
            let mut high = 0u8;
            for pixel in data.chunks_exact(channels) {
                low = low.min(pixel[channel]);
                high = high.max(pixel[channel]);
            }
            (f32::from(low), f32::from(high))
        })
        .collect()
}

fn sample_bytes(depth: u8) -> usize {
    usize::from(depth).div_ceil(8)
}

fn reversed_plane_args(raster: &Raster) -> (Samples, Vec<usize>) {
    let row_bytes = raster.width as usize * raster.channels * sample_bytes(raster.bit_depth);
    let mut data = Vec::with_capacity(raster.data.len());
    for line in raster.data.chunks_exact(row_bytes).rev() {
        data.extend_from_slice(line);
    }
    let samples = match (raster.sample(), raster.bit_depth) {
        (SampleType::Float, 32) => Samples::F32(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect(),
        ),
        (SampleType::Signed, 16) => Samples::I16(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_ne_bytes(*b))
                .collect(),
        ),
        (SampleType::Signed, 32) => Samples::I32(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_ne_bytes(*b))
                .collect(),
        ),
        (SampleType::Integer, 8) => Samples::U8(data),
        (SampleType::Integer, depth) if depth <= 16 => Samples::U16(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_ne_bytes(*b))
                .collect(),
        ),
        (SampleType::Integer, 32) => Samples::U32(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_ne_bytes(*b))
                .collect(),
        ),
        other => panic!("unsupported plane type {other:?}"),
    };
    let shape = if raster.channels == 1 {
        vec![raster.height as usize, raster.width as usize]
    } else {
        vec![
            raster.height as usize,
            raster.width as usize,
            raster.channels,
        ]
    };
    (samples, shape)
}

fn same_plane_args(raster: &Raster) -> (Samples, Vec<usize>) {
    let samples = match (raster.sample(), raster.bit_depth) {
        (SampleType::Float, 32) => Samples::F32(raster_f32(raster)),
        (SampleType::Signed, 16) => Samples::I16(raster_i16(raster)),
        (SampleType::Signed, 32) => Samples::I32(raster_i32(raster)),
        (SampleType::Integer, 8) => Samples::U8(raster_u8(raster)),
        (SampleType::Integer, depth) if depth <= 16 => Samples::U16(raster_u16(raster)),
        (SampleType::Integer, 32) => Samples::U32(raster_u32(raster)),
        other => panic!("unsupported plane type {other:?}"),
    };
    let shape = if raster.channels == 1 {
        vec![raster.height as usize, raster.width as usize]
    } else {
        vec![
            raster.height as usize,
            raster.width as usize,
            raster.channels,
        ]
    };
    (samples, shape)
}

fn reversed_rows_bytes(raster: &Raster) -> Vec<u8> {
    let row_bytes = raster.width as usize * raster.channels * sample_bytes(raster.bit_depth);
    let mut out = Vec::with_capacity(raster.data.len());
    for line in raster.data.chunks_exact(row_bytes).rev() {
        out.extend_from_slice(line);
    }
    out
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut checked = Vec::with_capacity(4 + data.len());
    checked.extend_from_slice(kind);
    checked.extend_from_slice(data);
    out.extend_from_slice(&checked);
    out.extend_from_slice(&crc32(&checked).to_be_bytes());
    out
}

fn palette_png(bits: u8, width: u32, height: u32) -> Vec<u8> {
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[bits, 3, 0, 0, 0]);
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    let entries = 1usize << bits;
    let mut plte = Vec::with_capacity(entries * 3);
    for entry in 0..entries {
        let value = entry as u8;
        plte.extend_from_slice(&[value, value, value]);
    }
    png.extend_from_slice(&png_chunk(b"PLTE", &plte));
    let packed = (width as usize * usize::from(bits)).div_ceil(8);
    let mut raw = Vec::new();
    for _ in 0..height {
        raw.push(0);
        raw.extend(std::iter::repeat_n(0u8, packed));
    }
    let mut zlib = vec![0x78, 0x01];
    let length = raw.len() as u16;
    zlib.push(0x01);
    zlib.extend_from_slice(&length.to_le_bytes());
    zlib.extend_from_slice(&(!length).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    png.extend_from_slice(&png_chunk(b"IDAT", &zlib));
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    png
}

fn quantize_palette_matches(
    pixels: &[u8],
    width: usize,
    palette: &[[u8; 4]],
    dither: bool,
) -> Vec<u8> {
    let key_of = |colour: [i32; 4]| -> [i32; 4] { colour.map(|v| i32::from((v as u8) & 0xFC)) };
    let nearest = |colour: [i32; 4]| -> u8 {
        let key = key_of(colour);
        let mut best = (i32::MAX, 0u8);
        for (index, entry) in palette.iter().enumerate() {
            let far: i32 = (0..4)
                .map(|channel| {
                    let delta = i32::from(entry[channel]) - key[channel];
                    delta * delta
                })
                .sum();
            if far < best.0 {
                best = (far, index as u8);
            }
        }
        best.1
    };
    if !dither {
        return pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|pixel| {
                nearest([
                    i32::from(pixel[0]),
                    i32::from(pixel[1]),
                    i32::from(pixel[2]),
                    0,
                ])
            })
            .collect();
    }
    let mut out = Vec::with_capacity(pixels.len() / 3);
    let mut errors = vec![[0i32; 4]; width + 1];
    for line in pixels.chunks_exact(width * 3) {
        let (mut right, mut below, mut before, mut last) =
            ([0i32; 4], [0i32; 4], [0i32; 4], [0i32; 4]);
        for x in 0..width {
            let pixel = [
                i32::from(line[x * 3]),
                i32::from(line[x * 3 + 1]),
                i32::from(line[x * 3 + 2]),
                0,
            ];
            let wanted: [i32; 4] = std::array::from_fn(|channel| {
                (pixel[channel] + (right[channel] + errors[x + 1][channel]) / 16).clamp(0, 255)
            });
            let index = nearest(wanted);
            out.push(index);
            let got = palette[usize::from(index)];
            for channel in 0..4 {
                let error = wanted[channel] - i32::from(got[channel]);
                errors[x][channel] = 3 * error + below[channel];
                below[channel] = 5 * error + before[channel];
                before[channel] = error;
                right[channel] = 7 * error;
                last[channel] = error;
            }
        }
        errors[width] = [below[2], before[2], last[2], 0];
    }
    out
}

#[test]
fn from_array_roundtrips_every_shape_and_depth() {
    let shapes: [(&[usize], &str); 4] = [
        (&[5, 7], "L"),
        (&[5, 7, 2], "LA"),
        (&[5, 7, 3], "RGB"),
        (&[5, 7, 4], "RGBA"),
    ];
    for (shape, mode) in shapes {
        for depth in [8u8, 16, 32] {
            let image = match depth {
                8 => from_u8(noise_u8(shape), shape.to_vec()),
                16 => from_samples(
                    Samples::U16(noise_u16(shape, 256)),
                    shape.to_vec(),
                    None,
                    None,
                    None,
                    None,
                    one(),
                )
                .expect("valid array"),
                _ => from_f32(noise_f32(shape), shape.to_vec()),
            };
            let expected = if mode == "L" && depth > 8 {
                if depth == 32 { "F" } else { "I;16" }
            } else {
                mode
            };
            assert_eq!(
                (image.mode(), image.bit_depth(), image.size()),
                (expected, depth, (7, 5))
            );
            let values = match depth {
                8 => pixels_u8(&image)
                    .into_iter()
                    .map(u32::from)
                    .collect::<Vec<_>>(),
                16 => pixels_u16(&image)
                    .into_iter()
                    .map(u32::from)
                    .collect::<Vec<_>>(),
                _ => pixels_f32(&image)
                    .into_iter()
                    .map(|v| v as u32)
                    .collect::<Vec<_>>(),
            };
            let expected_values: Vec<u32> = match depth {
                8 => noise_u8(shape).into_iter().map(u32::from).collect(),
                16 => noise_u16(shape, 256).into_iter().map(u32::from).collect(),
                _ => noise_f32(shape).into_iter().map(|v| v as u32).collect(),
            };
            assert_eq!(values, expected_values);
            assert_eq!(
                (
                    image.n_frames(),
                    image.is_animated(),
                    image.exif(),
                    image.dpi(),
                    image.orientation()
                ),
                (1, false, None, None, 1)
            );
        }
    }
}

#[test]
fn from_array_takes_strided_views_and_copies() {
    let width = 10usize;
    let original = noise_u8(&[8, width, 3]);
    let mut view = Vec::new();
    for y in (0..8).step_by(2) {
        for x in (0..width).rev() {
            let start = (y * width + x) * 3;
            view.extend_from_slice(&original[start..start + 3]);
        }
    }
    let image = from_u8(view.clone(), vec![4, width, 3]);
    assert_eq!(pixels_u8(&image), view);
    let mut changed = original;
    changed.fill(0);
    assert!(pixels_u8(&image).iter().any(|&v| v != 0));
    assert_eq!(changed.len(), 8 * width * 3);
}

#[test]
fn from_array_other_modes() {
    let inks = noise_u8(&[4, 6, 4]);
    let cmyk = from_u8_mode(inks, vec![4, 6, 4], Some("CMYK"));
    assert_eq!(cmyk.mode(), "CMYK");

    let deep = from_u16(noise_u16(&[4, 6], 1024), vec![4, 6], Some(10));
    assert_eq!(deep.bit_depth(), 10);

    let palette_flat: Vec<u8> = vec![255, 0, 0, 0, 255, 0, 0, 0, 255];
    let indices = noise_u8_top(&[4, 6], 3);
    let image = from_samples(
        Samples::U8(indices.clone()),
        vec![4, 6],
        Some("P"),
        None,
        Some((Samples::U8(palette_flat.clone()), vec![3, 3])),
        None,
        one(),
    )
    .expect("palette image");
    assert_eq!(image.mode(), "P");
    assert_eq!(pixels_u8(&image), indices);
    assert!(handles(&image).1.is_some());
    assert_eq!(palette_bytes(&image), palette_flat);
    let rgb = image.convert(target_space(Space::Rgb, false)).expect("rgb");
    let expected: Vec<u8> = indices
        .iter()
        .flat_map(|&index| {
            let at = usize::from(index) * 3;
            palette_flat[at..at + 3].to_vec()
        })
        .collect();
    assert_eq!(pixels_u8(&rgb), expected);
}

#[test]
fn from_array_refuses() {
    let bad_channel = from_samples(
        Samples::U8(noise_u8(&[4, 4, 3])),
        vec![4, 4, 3],
        Some("L"),
        None,
        None,
        None,
        one(),
    );
    expect_invalid(bad_channel, "channels");

    let shape = from_samples(
        Samples::U8(noise_u8(&[4])),
        vec![4],
        None,
        None,
        None,
        None,
        one(),
    );
    expect_invalid(shape, "height, width");

    let no_palette = from_samples(
        Samples::U8(noise_u8(&[4, 4])),
        vec![4, 4],
        Some("P"),
        None,
        None,
        None,
        one(),
    );
    expect_invalid(no_palette, "palette");

    let bad_palette = from_samples(
        Samples::U8(noise_u8(&[4, 4])),
        vec![4, 4],
        Some("P"),
        None,
        Some((Samples::U8(noise_u8(&[2, 3])), vec![2, 3])),
        None,
        one(),
    );
    expect_invalid(bad_palette, "every index");

    let too_wide = from_samples(
        Samples::U16(noise_u16(&[4, 4], 2000)),
        vec![4, 4],
        None,
        Some(10),
        None,
        None,
        one(),
    );
    expect_invalid(too_wide, "does not fit");

    let many_channels = from_samples(
        Samples::U8(noise_u8(&[4, 4, 5])),
        vec![4, 4, 5],
        None,
        None,
        None,
        None,
        one(),
    );
    expect_invalid(many_channels, "mode");

    let wrong_profile = from_samples(
        Samples::U8(noise_u8(&[4, 4])),
        vec![4, 4],
        None,
        None,
        None,
        Some(Profile::builtin("srgb").expect("srgb")),
        one(),
    );
    expect_invalid(wrong_profile, "another kind");
}

#[test]
fn new_creates_pixels_and_refuses_bad_colours() {
    let gray = new_image("L", (3, 2), Some(Colour::One(255.0)), 8, None, one()).expect("new");
    assert_eq!(pixels_u8(&gray), vec![255; 6]);

    let rgb = new_image(
        "RGB",
        (1, 1),
        Some(Colour::Values(vec![1.0, 2.0, 3.0])),
        8,
        None,
        one(),
    )
    .expect("new");
    assert_eq!(pixels_u8(&rgb), vec![1, 2, 3]);

    let rgba = new_image("RGBA", (1, 1), None, 8, None, one()).expect("new");
    assert_eq!(pixels_u8(&rgba), vec![0, 0, 0, 255]);

    let rgba_values = new_image(
        "RGBA",
        (1, 1),
        Some(Colour::Values(vec![1.0, 2.0, 3.0, 4.0])),
        8,
        None,
        one(),
    )
    .expect("new");
    assert_eq!(pixels_u8(&rgba_values), vec![1, 2, 3, 4]);

    let float = new_image("F", (1, 1), Some(Colour::One(0.5)), 8, None, one()).expect("new");
    assert_eq!(float.bit_depth(), 32);

    let deep = new_image("L", (1, 1), Some(Colour::One(1000.0)), 10, None, one()).expect("new");
    assert_eq!(pixels_u16(&deep)[0], 1000);

    let bad = new_image(
        "RGB",
        (1, 1),
        Some(Colour::Values(vec![1.0, 2.0])),
        8,
        None,
        one(),
    );
    expect_invalid(bad, "colour");
}

#[test]
fn crop_takes_the_box_inside() {
    let array = noise_u8(&[7, 9, 3]);
    let image = from_u8(array.clone(), vec![7, 9, 3]);
    for (left, top, right, bottom) in [(0, 0, 9, 7), (1, 2, 8, 6), (8, 6, 9, 7)] {
        let cropped = image
            .crop((left as i64, top as i64, right as i64, bottom as i64))
            .expect("crop");
        let expected = crop_vec(
            &array,
            9,
            7,
            3,
            left as usize,
            top as usize,
            right as usize,
            bottom as usize,
        );
        assert_eq!(pixels_u8(&cropped), expected);
    }
}

#[test]
fn crop_stays_inside() {
    let image = from_u8(noise_u8(&[7, 9]), vec![7, 9]);
    for (left, top, right, bottom) in [(0, 0, 10, 7), (-1, 0, 4, 4), (3, 3, 3, 4)] {
        expect_invalid(image.crop((left, top, right, bottom)), "inside");
    }
}

#[test]
fn crop_keeps_yuv_and_palettes() {
    let rgb = from_u8(noise_u8(&[16, 32, 3]), vec![16, 32, 3]);
    let image = rgb
        .convert(Target {
            space: Some(Space::Yuv),
            alpha: Some(false),
            depth: Some(8),
            sub: Some((1, 1)),
            ..Target::default()
        })
        .expect("yuv");
    assert_eq!((image.mode(), image.subsampling()), ("YUV", Some("4:2:0")));
    let (source_planes, _) = handles(&image);
    let aligned = image.crop((2, 4, 12, 10)).expect("crop");
    assert_eq!(
        (aligned.subsampling(), aligned.size()),
        (Some("4:2:0"), (10, 6))
    );
    let (aligned_planes, _) = handles(&aligned);
    let y = raster_u8(&source_planes[0]);
    let u = raster_u8(&source_planes[1]);
    assert_eq!(
        raster_u8(&aligned_planes[0]),
        crop_vec(&y, 32, 16, 1, 2, 4, 12, 10)
    );
    assert_eq!(
        raster_u8(&aligned_planes[1]),
        crop_vec(&u, 16, 8, 1, 1, 2, 6, 5)
    );
    let odd = image.crop((1, 1, 8, 8)).expect("crop");
    assert_eq!((odd.subsampling(), odd.size()), (Some("4:4:4"), (7, 7)));
    let (odd_planes, _) = handles(&odd);
    assert_eq!((odd_planes[1].width, odd_planes[1].height), (7, 7));

    let indexed = from_samples(
        Samples::U8(noise_u8_top(&[4, 4], 2)),
        vec![4, 4],
        Some("P"),
        None,
        Some((Samples::U8(noise_u8(&[2, 3])), vec![2, 3])),
        None,
        one(),
    )
    .expect("palette");
    assert_eq!(indexed.crop((0, 0, 2, 2)).expect("crop").mode(), "P");
}

#[test]
fn rot_turns_clockwise() {
    let array = noise_u8(&[5, 8, 3]);
    let image = from_u8(array.clone(), vec![5, 8, 3]);
    for (angle, turns) in [(0, 0), (90, -1), (180, 2), (270, 1), (-90, 1)] {
        let (_, _, expected) = rot90_vec(&array, 8, 5, 3, turns);
        let turned = image.rot(angle).expect("rot");
        assert_eq!(pixels_u8(&turned), expected);
    }
}

#[test]
fn flip_mirrors() {
    let array = noise_u8(&[5, 8]);
    let image = from_u8(array.clone(), vec![5, 8]);
    assert_eq!(
        pixels_u8(&image.flip("horizontal").expect("flip")),
        flip_horizontal(&array, 8, 5, 1)
    );
    assert_eq!(
        pixels_u8(&image.flip("vertical").expect("flip")),
        flip_vertical(&array, 8, 5, 1)
    );
}

#[test]
fn rot_swaps_yuv_subsampling() {
    let rgb = from_u8(noise_u8(&[16, 32, 3]), vec![16, 32, 3]);
    let image = rgb
        .convert(Target {
            space: Some(Space::Yuv),
            alpha: Some(false),
            depth: Some(8),
            sub: Some((1, 0)),
            ..Target::default()
        })
        .expect("yuv");
    assert_eq!(image.subsampling(), Some("4:2:2"));
    let (planes, _) = handles(&image);
    let chroma = raster_u8(&planes[1]);
    let turned = image.rot(90).expect("rot");
    assert_eq!(
        (turned.size(), turned.subsampling()),
        ((16, 32), Some("4:4:0"))
    );
    let (turned_planes, _) = handles(&turned);
    let (_, _, expected) = rot90_vec(&chroma, 16, 16, 1, -1);
    assert_eq!(raster_u8(&turned_planes[1]), expected);
}

#[test]
fn lut_matches_tables() {
    let gray = noise_u8(&[9, 11]);
    let table: Vec<f32> = (0..256).map(|v| (255 - v) as f32).collect();
    let expected: Vec<u8> = gray.iter().map(|&v| 255 - v).collect();
    let image = from_u8(gray.clone(), vec![9, 11]);
    assert_eq!(
        pixels_u8(&image.lut(LutInput::List(table.clone())).expect("lut")),
        expected
    );
    let array: Vec<u8> = (0..256).map(|v| 255 - v as u8).collect();
    assert_eq!(
        pixels_u8(
            &image
                .lut(LutInput::Array(Samples::U8(array), vec![256]))
                .expect("lut")
        ),
        expected
    );

    let rgb = noise_u8(&[9, 11, 3]);
    let mut tables = Vec::new();
    tables.extend((0..256).map(|v| (255 - v) as f32));
    tables.extend((0..256).map(|v| v as f32));
    tables.extend((0..256).map(|v| (v / 2) as f32));
    let expected_rgb: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [255 - p[0], p[1], p[2] / 2])
        .collect();
    let rgb_image = from_u8(rgb, vec![9, 11, 3]);
    assert_eq!(
        pixels_u8(&rgb_image.lut(LutInput::List(tables.clone())).expect("lut")),
        expected_rgb
    );
    let mut woven = Vec::with_capacity(256 * 3);
    for entry in 0..256 {
        woven.push((255 - entry) as u8);
        woven.push(entry as u8);
        woven.push((entry / 2) as u8);
    }
    assert_eq!(
        pixels_u8(
            &rgb_image
                .lut(LutInput::Array(Samples::U8(woven), vec![256, 3]))
                .expect("lut")
        ),
        expected_rgb
    );
}

#[test]
fn lut_leaves_alpha_and_changes_depth() {
    let rgba = noise_u8(&[4, 4, 4]);
    let image = from_u8(rgba.clone(), vec![4, 4, 4]);
    let out = image
        .lut(LutInput::Array(Samples::U8(vec![0; 256]), vec![256]))
        .expect("lut");
    let out_pixels = pixels_u8(&out);
    for (pixel, source) in out_pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba.as_chunks::<4>().0.iter())
    {
        assert_eq!(pixel, &[0, 0, 0, source[3]]);
    }
    let table: Vec<u16> = (0..256u16).map(|v| v * 257).collect();
    let wide = image
        .lut(LutInput::Array(Samples::U16(table), vec![256]))
        .expect("lut");
    assert_eq!(wide.bit_depth(), 16);
    let expected_wide: Vec<u16> = rgba.iter().map(|&v| u16::from(v) * 257).collect();
    assert_eq!(pixels_u16(&wide), expected_wide);
    let light_table: Vec<f32> = (0..256).map(|v| v as f32 / 255.0).collect();
    let gray = noise_u8(&[4, 4]);
    let light = from_u8(gray.clone(), vec![4, 4])
        .lut(LutInput::Array(Samples::F32(light_table), vec![256]))
        .expect("lut");
    assert_eq!(light.mode(), "F");
    let expected_light: Vec<f32> = gray.iter().map(|&v| f32::from(v) / 255.0).collect();
    for (got, want) in pixels_f32(&light).iter().zip(expected_light) {
        assert!((got - want).abs() <= 1e-6);
    }
}

#[test]
fn lut_refuses() {
    let gray = from_u8(noise_u8(&[2, 2]), vec![2, 2]);
    expect_invalid(gray.lut(LutInput::List(vec![0.0; 100])), "256");
    let float = new_image("F", (2, 2), None, 8, None, one()).expect("new");
    expect_invalid(float.lut(LutInput::List(vec![0.0; 256])), "float");
}

#[test]
fn histogram_and_extrema_match_reference() {
    for shape in [vec![13, 17], vec![13, 17, 3], vec![13, 17, 4]] {
        let channels = shape.get(2).copied().unwrap_or(1);
        let array = noise_u8_top(&shape, 200);
        let image = from_u8(array.clone(), shape.clone());
        assert_eq!(
            image.histogram().expect("histogram"),
            histogram_u8(&array, channels)
        );
        let (_, found) = image.extrema().expect("extrema");
        assert_eq!(found, extrema_u8(&array, channels));
    }
}

#[test]
fn extrema_of_floats_and_deep_images() {
    let float = from_f32(vec![-1.5, 0.25, f32::NAN, 3.0], vec![2, 2]);
    let (sample, found) = float.extrema().expect("extrema");
    assert_eq!(sample, SampleType::Float);
    assert_eq!(found.len(), 1);
    assert!((found[0].0 - -1.5).abs() < 1e-6);
    assert!((found[0].1 - 3.0).abs() < 1e-6);

    let deep = from_u16(noise_u16(&[8, 8], 4096), vec![8, 8], Some(12));
    let histogram = deep.histogram().expect("histogram");
    assert_eq!(histogram.len(), 4096);
    assert_eq!(histogram.iter().sum::<u64>(), 64);
}

#[test]
fn channel_and_merge() {
    let array = noise_u8(&[6, 5, 4]);
    let image = from_u8(array.clone(), vec![6, 5, 4]);
    let selectors: [(ChannelSelector, usize); 6] = [
        (ChannelSelector::Name("R".into()), 0),
        (ChannelSelector::Name("G".into()), 1),
        (ChannelSelector::Name("B".into()), 2),
        (ChannelSelector::Name("A".into()), 3),
        (ChannelSelector::Index(-1), 3),
        (ChannelSelector::Index(2), 2),
    ];
    for (selector, index) in selectors {
        let channel = image.channel(selector).expect("channel");
        assert_eq!(channel.mode(), "L");
        let expected: Vec<u8> = array
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[index])
            .collect();
        assert_eq!(pixels_u8(&channel), expected);
    }
    let red = image.channel(ChannelSelector::Index(0)).expect("channel");
    let green = image.channel(ChannelSelector::Index(1)).expect("channel");
    let blue = image.channel(ChannelSelector::Index(2)).expect("channel");
    let merged = merge(&[&red, &green, &blue], "RGB").expect("merge");
    let expected: Vec<u8> = array
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    assert_eq!(pixels_u8(&merged), expected);

    expect_index(image.channel(ChannelSelector::Name("K".into())));
    expect_index(image.channel(ChannelSelector::Index(4)));

    let small = new_image("L", (1, 1), None, 8, None, one()).expect("new");
    expect_invalid(merge(&[&red, &green, &small], "RGB"), "one size");
}

#[test]
fn flatten_blends_alpha() {
    let rgba = noise_u8(&[6, 5, 4]);
    let image = from_u8(rgba.clone(), vec![6, 5, 4]);
    let out = image.flatten(None).expect("flatten");
    assert_eq!(out.mode(), "RGB");
    let got = pixels_u8(&out);
    for (pixel, source) in got
        .as_chunks::<3>()
        .0
        .iter()
        .zip(rgba.as_chunks::<4>().0.iter())
    {
        let cover = f64::from(source[3]) / 255.0;
        for channel in 0..3 {
            let expected = f64::from(source[channel]) * cover + 255.0 * (1.0 - cover);
            assert!((f64::from(pixel[channel]) - expected).abs() <= 0.51);
        }
    }
    let black = image.flatten(Some(Colour::One(0.0))).expect("flatten");
    let got = pixels_u8(&black);
    for (pixel, source) in got
        .as_chunks::<3>()
        .0
        .iter()
        .zip(rgba.as_chunks::<4>().0.iter())
    {
        let cover = f64::from(source[3]) / 255.0;
        for channel in 0..3 {
            let expected = f64::from(source[channel]) * cover;
            assert!((f64::from(pixel[channel]) - expected).abs() <= 0.51);
        }
    }
}

#[test]
fn drop_alpha_keeps_the_colour_channels() {
    let rgba = noise_u8(&[6, 5, 4]);
    let out = from_u8(rgba.clone(), vec![6, 5, 4])
        .drop_alpha()
        .expect("drop");
    assert_eq!((out.mode(), out.has_alpha()), ("RGB", false));
    let expected: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    assert_eq!(pixels_u8(&out), expected);

    let plain_array = noise_u8(&[4, 5, 3]);
    let plain = from_u8(plain_array.clone(), vec![4, 5, 3]);
    let unchanged = plain.drop_alpha().expect("drop");
    assert_eq!((unchanged.mode(), unchanged.has_alpha()), ("RGB", false));
    assert_eq!(pixels_u8(&unchanged), plain_array);
}

#[test]
fn drop_alpha_keeps_the_mode_and_depth() {
    let gray = from_u8(noise_u8(&[4, 5, 2]), vec![4, 5, 2])
        .drop_alpha()
        .expect("drop");
    assert_eq!((gray.mode(), gray.bit_depth()), ("L", 8));
    let soft = from_f32(noise_f32(&[4, 5, 2]), vec![4, 5, 2])
        .drop_alpha()
        .expect("drop");
    assert_eq!(
        (soft.mode(), soft.bit_depth(), soft.is_float()),
        ("F", 32, true)
    );

    let inks = from_u8(noise_u8(&[4, 5, 4]), vec![4, 5, 4])
        .convert(target_mode("CMYKA"))
        .expect("cmyka")
        .drop_alpha()
        .expect("drop");
    assert_eq!(inks.mode(), "CMYK");

    let yuv = from_u8(noise_u8(&[4, 6, 4]), vec![4, 6, 4])
        .convert(Target {
            space: Some(Space::Yuv),
            alpha: Some(true),
            sample: Some(SampleType::Integer),
            sub: Some((1, 0)),
            ..Target::default()
        })
        .expect("yuva");
    let dropped = yuv.drop_alpha().expect("drop");
    assert_eq!(
        (dropped.mode(), dropped.channels(), dropped.subsampling()),
        ("YUV", 3, Some("4:2:2"))
    );
}

#[test]
fn drop_alpha_keeps_a_palette_image() {
    let indices = noise_u8_top(&[4, 5], 2);
    let table: Vec<u8> = vec![255, 0, 0, 255, 0, 0, 255, 128];
    let image = from_samples(
        Samples::U8(indices.clone()),
        vec![4, 5],
        Some("P"),
        None,
        Some((Samples::U8(table), vec![2, 4])),
        None,
        one(),
    )
    .expect("palette");
    assert!(image.has_alpha());
    let dropped = image.drop_alpha().expect("drop");
    assert_eq!((dropped.mode(), dropped.has_alpha()), ("P", false));
    assert_eq!(pixels_u8(&dropped), indices);
    assert_eq!(palette_bytes(&dropped), vec![255, 0, 0, 0, 0, 255]);
}

#[allow(clippy::too_many_arguments)]
fn pillow_paste(
    base: &[u8],
    base_width: usize,
    base_height: usize,
    channels: usize,
    patch: &[u8],
    patch_width: usize,
    patch_height: usize,
    x: i64,
    y: i64,
    mask: Option<&[u8]>,
) -> Vec<u8> {
    let mut out = base.to_vec();
    for source_y in 0..patch_height as i64 {
        for source_x in 0..patch_width as i64 {
            let target_x = x + source_x;
            let target_y = y + source_y;
            if target_x < 0
                || target_y < 0
                || target_x >= base_width as i64
                || target_y >= base_height as i64
            {
                continue;
            }
            let target = (target_y as usize * base_width + target_x as usize) * channels;
            let source = (source_y as usize * patch_width + source_x as usize) * channels;
            match mask {
                None => {
                    out[target..target + channels]
                        .copy_from_slice(&patch[source..source + channels]);
                }
                Some(mask) => {
                    let coverage =
                        f64::from(mask[source_y as usize * patch_width + source_x as usize])
                            / 255.0;
                    for channel in 0..channels {
                        let under = f64::from(out[target + channel]);
                        let over = f64::from(patch[source + channel]);
                        out[target + channel] = (under + (over - under) * coverage)
                            .round()
                            .clamp(0.0, 255.0)
                            as u8;
                    }
                }
            }
        }
    }
    out
}

#[test]
fn paste_matches_reference() {
    let base = noise_u8(&[8, 10, 3]);
    let patch: Vec<u8> = noise_u8(&[4, 5, 3]).into_iter().map(|v| v / 2).collect();
    let mask: Vec<u8> = noise_u8(&[4, 5]).into_iter().map(|v| v / 3 * 2).collect();
    let base_image = from_u8(base.clone(), vec![8, 10, 3]);
    let patch_image = from_u8(patch.clone(), vec![4, 5, 3]);
    let mask_image = from_u8(mask.clone(), vec![4, 5]);
    for (x, y) in [(0, 0), (3, 2), (-2, -1), (8, 5), (40, 40)] {
        let ours = base_image.paste(&patch_image, (x, y), None).expect("paste");
        let expected = pillow_paste(&base, 10, 8, 3, &patch, 5, 4, x, y, None);
        assert_eq!(pixels_u8(&ours), expected, "plain paste at ({x}, {y})");

        let blended = base_image
            .paste(&patch_image, (x, y), Some(&mask_image))
            .expect("paste");
        let expected = pillow_paste(&base, 10, 8, 3, &patch, 5, 4, x, y, Some(&mask));
        for (got, want) in pixels_u8(&blended).iter().zip(expected) {
            assert!(
                (i32::from(*got) - i32::from(want)).abs() <= 1,
                "masked paste at ({x}, {y})"
            );
        }
    }
}

#[test]
fn paste_converts_and_uses_alpha_as_a_mask() {
    let mut overlay = vec![0u8; 2 * 2 * 4];
    overlay[0..4].copy_from_slice(&[255, 255, 255, 255]);
    overlay[4..8].copy_from_slice(&[255, 255, 255, 255]);
    let patch = from_u8(overlay, vec![2, 2, 4]);
    let out = new_image("L", (2, 2), Some(Colour::One(10.0)), 8, None, one())
        .expect("new")
        .paste(&patch, (0, 0), Some(&patch))
        .expect("paste");
    assert_eq!(pixels_u8(&out), vec![255, 255, 10, 10]);
    let small = new_image("L", (1, 1), None, 8, None, one()).expect("new");
    let base = new_image("L", (2, 2), None, 8, None, one()).expect("new");
    expect_invalid(
        base.paste(&patch, (0, 0), Some(&small)),
        "size of what is pasted",
    );
}

#[test]
fn join_lays_images_side_by_side_or_stacked() {
    let left = noise_u8(&[4, 3]);
    let right = noise_u8(&[6, 2, 3]);
    let left_image = from_u8(left.clone(), vec![4, 3]);
    let right_image = from_u8(right.clone(), vec![6, 2, 3]);
    let out = join(&[&left_image, &right_image], "horizontal", None).expect("join");
    assert_eq!((out.mode(), out.size()), ("RGB", (5, 6)));
    let pixels = pixels_u8(&out);
    let mut expected = vec![255u8; 5 * 6 * 3];
    for y in 0..4 {
        for x in 0..3 {
            let value = left[y * 3 + x];
            let at = (y * 5 + x) * 3;
            expected[at..at + 3].copy_from_slice(&[value, value, value]);
        }
    }
    for y in 0..6 {
        for x in 0..2 {
            let source = (y * 2 + x) * 3;
            let at = (y * 5 + x + 3) * 3;
            expected[at..at + 3].copy_from_slice(&right[source..source + 3]);
        }
    }
    assert_eq!(pixels, expected);

    let down = join(&[&left_image, &left_image], "vertical", None).expect("join");
    let mut stacked = left.clone();
    stacked.extend_from_slice(&left);
    assert_eq!(pixels_u8(&down), stacked);
}

#[test]
fn embed_matches_numpy_padding() {
    let array = noise_u8(&[5, 4, 3]);
    let image = from_u8(array.clone(), vec![5, 4, 3]);
    for (extend, mode) in [
        ("copy", "edge"),
        ("repeat", "wrap"),
        ("mirror", "symmetric"),
        ("black", "constant"),
    ] {
        let out = image
            .embed(6, 7, 19, 22, Some(extend), None)
            .expect("embed");
        let expected = pad(&array, 4, 5, 3, 7, 10, 6, 9, mode, 0u8);
        assert_eq!(pixels_u8(&out), expected, "extend {extend}");
    }
}

#[test]
fn embed_background_and_negative_offsets() {
    let array = noise_u8(&[5, 4]);
    let image = from_u8(array.clone(), vec![5, 4]);
    let out = image
        .embed(1, 1, 6, 7, None, Some(Colour::One(9.0)))
        .expect("embed");
    assert_eq!(
        pixels_u8(&out),
        pad(&array, 4, 5, 1, 1, 1, 1, 1, "constant", 9u8)
    );
    let shifted = image.embed(-1, -2, 3, 3, None, None).expect("embed");
    assert_eq!(pixels_u8(&shifted), crop_vec(&array, 4, 5, 1, 1, 2, 4, 5));
    expect_invalid(
        image.embed(0, 0, 4, 4, Some("mirror"), Some(Colour::One(1.0))),
        "background",
    );
}

#[test]
#[cfg(all(feature = "gif", feature = "png"))]
fn edits_keep_the_file_metadata() {
    let animation = open_fixture("animation.gif");
    assert!(animation.n_frames() > 1);
    assert_eq!(animation.crop((0, 0, 2, 2)).expect("crop").n_frames(), 1);

    let path = fixture("orientation-6.png");
    for upright in [true, false] {
        let image = open(
            Source::from_path(&path),
            OpenOptions {
                apply_orientation: upright,
                threads: one(),
                ..OpenOptions::default()
            },
        )
        .expect("opens");
        let turned = image.rot(90).expect("rot");
        let exif = turned.exif().expect("exif");
        let orientation = gambaran::core::exif::orientation_of(&exif).map(|o| o.to_exif());
        assert_eq!(orientation, Some(1));
    }
}

#[test]
fn made_images_work_like_opened_ones() {
    let image = from_samples(
        Samples::U8(noise_u8(&[16, 24, 3])),
        vec![16, 24, 3],
        None,
        None,
        None,
        Some(Profile::builtin("display-p3").expect("display-p3")),
        one(),
    )
    .expect("image");
    assert!(image.profile().expect("profile").is_some());
    let options = image.resize_options("lanczos3", false).expect("options");
    assert_eq!(
        image.resize((12, 8), options).expect("resize").size(),
        (12, 8)
    );
    assert_eq!(
        image
            .thumbnail((8, 8), options, false)
            .expect("thumb")
            .size(),
        (8, 5)
    );
    let srgb = Profile::builtin("srgb").expect("srgb");
    assert_eq!(
        image
            .icc_transform(&srgb, None, icc::Options::default())
            .expect("transform")
            .mode(),
        "RGB"
    );
    assert_eq!(
        image.convert(target_mode("L")).expect("convert").mode(),
        "L"
    );
    image.load().expect("load");
    assert!(image.frame(0).is_ok());
    let (planes, _) = handles(&image);
    assert_eq!(image.tobytes().expect("bytes"), planes[0].data);
}

fn median_reference_u8(
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    size: usize,
) -> Vec<u8> {
    let margin = (size / 2) as i64;
    let mut out = vec![0u8; data.len()];
    let mut window = Vec::with_capacity(size * size);
    for y in 0..height {
        for x in 0..width {
            for channel in 0..channels {
                window.clear();
                for dy in 0..size as i64 {
                    let yy = (y as i64 + dy - margin).clamp(0, height as i64 - 1) as usize;
                    for dx in 0..size as i64 {
                        let xx = (x as i64 + dx - margin).clamp(0, width as i64 - 1) as usize;
                        window.push(data[(yy * width + xx) * channels + channel]);
                    }
                }
                window.sort_unstable();
                out[(y * width + x) * channels + channel] = window[size * size / 2];
            }
        }
    }
    out
}

#[test]
fn median_matches_reference() {
    for shape in [vec![23, 31], vec![23, 31, 3], vec![23, 31, 4]] {
        let channels = shape.get(2).copied().unwrap_or(1);
        let array = noise_u8(&shape);
        let image = from_u8(array.clone(), shape.clone());
        assert_eq!(
            pixels_u8(&image.median(3).expect("median")),
            median_reference_u8(&array, 31, 23, channels, 3)
        );
        assert_eq!(
            pixels_u8(&image.median(5).expect("median")),
            median_reference_u8(&array, 31, 23, channels, 5)
        );
    }
}

#[test]
fn median_of_deep_images_and_bad_sizes() {
    let deep = noise_u16(&[9, 9], 65_536);
    let out = pixels_u16(
        &from_u16(deep.clone(), vec![9, 9], None)
            .median(3)
            .expect("median"),
    );
    let mut window: Vec<u16> = Vec::new();
    for y in 3..6 {
        for x in 3..6 {
            window.push(deep[y * 9 + x]);
        }
    }
    window.sort_unstable();
    assert_eq!(out[4 * 9 + 4], window[4]);
    expect_invalid(from_u16(deep, vec![9, 9], None).median(4), "odd");
}

#[test]
fn quantize_to_a_palette_matches_reference() {
    for entries in [2usize, 5, 16, 256] {
        for dither in [true, false] {
            for width in [1usize, 2, 61] {
                let array = noise_u8(&[40, width, 3]);
                let colours = noise_u8(&[entries, 3]);
                let palette: Vec<[u8; 4]> = colours
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| [c[0], c[1], c[2], 0])
                    .collect();
                let ours = from_u8(array.clone(), vec![40, width, 3])
                    .quantize(
                        Some((palette.clone(), 3)),
                        None,
                        dither.then_some("floyd-steinberg"),
                    )
                    .expect("quantize");
                assert_eq!(ours.mode(), "P");
                let expected = quantize_palette_matches(&array, width, &palette, dither);
                assert_eq!(
                    pixels_u8(&ours),
                    expected,
                    "entries {entries}, dither {dither}, width {width}"
                );
            }
        }
    }
}

#[test]
fn quantize_gray_levels() {
    let shades = [0u8, 64, 128, 192, 255];
    let palette: Vec<[u8; 4]> = shades.iter().map(|&v| [v, v, v, 0]).collect();
    let mut ramp = Vec::with_capacity(16 * 256);
    for _ in 0..16 {
        ramp.extend(0..=255u8);
    }
    let mut rgb = Vec::with_capacity(16 * 256 * 3);
    for _ in 0..16 {
        for value in 0..=255u8 {
            rgb.extend_from_slice(&[value, value, value]);
        }
    }
    for dither in [true, false] {
        let ours = from_u8(ramp.clone(), vec![16, 256])
            .quantize(
                Some((palette.clone(), 3)),
                None,
                dither.then_some("floyd-steinberg"),
            )
            .expect("quantize");
        let shown = pixels_u8(&ours.convert(target_mode("L")).expect("convert"));
        assert!(shown.iter().all(|value| shades.contains(value)));
        let expected = quantize_palette_matches(&rgb, 256, &palette, dither);
        assert_eq!(pixels_u8(&ours), expected, "dither {dither}");
        let mut total = 0.0f64;
        for column in 0..256 {
            let mean: f64 = (0..16)
                .map(|row| f64::from(shown[row * 256 + column]))
                .sum::<f64>()
                / 16.0;
            total += (mean - column as f64).abs();
        }
        let mean = total / 256.0;
        let limit = if dither { 6.0 } else { 20.0 };
        assert!(mean < limit, "mean error {mean} with dither {dither}");
    }
}

fn palette_entries(image: &Image) -> (Vec<[u8; 4]>, usize) {
    let (_, palette) = handles(image);
    let palette = palette.expect("palette");
    let wide = palette.width as usize;
    let channels = if wide == 4 { 4 } else { 3 };
    let entries = palette
        .data
        .chunks_exact(wide)
        .map(|row| [row[0], row[1], row[2], if wide == 4 { row[3] } else { 0 }])
        .collect();
    (entries, channels)
}

#[test]
fn quantize_picks_colours() {
    let array = vec![10, 20, 30, 200, 0, 0, 0, 200, 0, 10, 20, 30];
    let out = from_u8(array.clone(), vec![2, 2, 3])
        .quantize(None, Some(8), Some("floyd-steinberg"))
        .expect("quantize");
    let (_, palette) = handles(&out);
    let palette = palette.expect("palette");
    assert_eq!(palette.height, 3);
    let rgb = out.convert(target_mode("RGB")).expect("rgb");
    assert_eq!(pixels_u8(&rgb), array);

    let many = from_u8(noise_u8(&[64, 64, 3]), vec![64, 64, 3])
        .quantize(None, Some(16), Some("floyd-steinberg"))
        .expect("quantize");
    let (_, many_palette) = handles(&many);
    let many_palette = many_palette.expect("palette");
    assert_eq!(many_palette.height, 16);
    let (entries, channels) = palette_entries(&many);
    let again = from_u8(noise_u8(&[64, 64, 3]), vec![64, 64, 3])
        .quantize(Some((entries, channels)), None, None)
        .expect("quantize");
    let (_, again_palette) = handles(&again);
    assert_eq!(again_palette.expect("palette").data, many_palette.data);
}

#[test]
fn quantize_with_alpha_and_refusals() {
    let rgba = noise_u8(&[8, 8, 4]);
    let out = from_u8(rgba.clone(), vec![8, 8, 4])
        .quantize(None, Some(64), Some("floyd-steinberg"))
        .expect("quantize");
    assert!(out.has_alpha());
    assert_eq!(
        pixels_u8(&out.convert(target_mode("RGBA")).expect("rgba")),
        rgba
    );
    let greys: Vec<[u8; 4]> = vec![[0, 0, 0, 0], [255, 255, 255, 0]];
    expect_invalid(
        from_u8(rgba.clone(), vec![8, 8, 4]).quantize(
            Some((greys.clone(), 3)),
            None,
            Some("floyd-steinberg"),
        ),
        "flatten",
    );
    expect_invalid(
        from_u8(rgba, vec![8, 8, 4]).quantize(Some((greys, 3)), Some(2), None),
        "not both",
    );
    let deep = new_image("L", (2, 2), None, 16, None, one()).expect("new");
    expect_invalid(deep.quantize(None, Some(2), None), "8-bit");
    expect_invalid(
        new_image("L", (2, 2), None, 8, None, one())
            .expect("new")
            .quantize(Some((vec![[0, 0, 0, 0]], 2)), None, None),
        "1 to 256",
    );
    expect_invalid(
        new_image("L", (2, 2), None, 8, None, one())
            .expect("new")
            .quantize(Some((vec![[0, 0, 0, 0]; 257], 3)), None, None),
        "1 to 256",
    );
}

#[test]
#[cfg(feature = "png")]
fn palette_bit_depth_is_the_files() {
    for bits in [1u8, 2, 4, 8] {
        let opened = open_bytes(palette_png(bits, 8, 8));
        assert_eq!(opened.palette_bit_depth(), Some(bits));
        assert_eq!(
            opened.crop((0, 0, 4, 4)).expect("crop").palette_bit_depth(),
            Some(bits)
        );
        assert_eq!(
            opened
                .convert(target_mode("RGB"))
                .expect("rgb")
                .palette_bit_depth(),
            None
        );
    }
}

#[test]
fn gray_defaults_to_bt709_weights() {
    let array = noise_u8(&[8, 8, 3]);
    let out = from_u8(array.clone(), vec![8, 8, 3])
        .convert(target_mode("L"))
        .expect("convert");
    let got = pixels_u8(&out);
    for (pixel, source) in got.iter().zip(array.as_chunks::<3>().0.iter()) {
        let expected = f64::from(source[0]) * 0.2126
            + f64::from(source[1]) * 0.7152
            + f64::from(source[2]) * 0.0722;
        assert!((f64::from(*pixel) - expected).abs() <= 0.51);
    }
}

#[test]
fn convert_with_weights() {
    let array = noise_u8(&[8, 8, 3]);
    let out = from_u8(array.clone(), vec![8, 8, 3])
        .convert(Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Integer),
            weights: Some([0.2126, 0.7152, 0.0722]),
            ..Target::default()
        })
        .expect("convert");
    let got = pixels_u8(&out);
    for (pixel, source) in got.iter().zip(array.as_chunks::<3>().0.iter()) {
        let expected = f64::from(source[0]) * 0.2126
            + f64::from(source[1]) * 0.7152
            + f64::from(source[2]) * 0.0722;
        assert!((f64::from(*pixel) - expected).abs() <= 0.51);
    }
    let bad = from_u8(array, vec![8, 8, 3]).convert(Target {
        space: Some(Space::Rgb),
        weights: Some([1.0, 0.0, 0.0]),
        ..Target::default()
    });
    assert!(bad.err().expect("refused").to_string().contains("weights"));
}

#[test]
#[cfg(feature = "tiff")]
fn with_planes_changes_only_the_samples() {
    for name in [
        "tiff-ycbcr-420.tiff",
        "tiff-alpha-unassociated.tiff",
        "tiff-half.tiff",
    ] {
        let source = open_fixture(name);
        let (planes, _) = handles(&source);
        let expected: Vec<Vec<u8>> = planes.iter().map(|p| reversed_rows_bytes(p)).collect();
        let args: Vec<(Samples, Vec<usize>)> =
            planes.iter().map(|p| reversed_plane_args(p)).collect();
        let made = source.with_planes(args).expect("with_planes");
        assert_eq!(described(&made), described(&source), "{name}");
        let (made_planes, _) = handles(&made);
        assert_eq!(made_planes.len(), expected.len());
        for (got, want) in made_planes.iter().zip(&expected) {
            assert_eq!(&got.data, want, "{name}");
        }
    }
}

#[test]
#[cfg(all(feature = "png", feature = "bmp"))]
fn with_planes_keeps_metadata_and_palette() {
    for (name, exif, dpi, icc) in [
        ("orientation-6.png", true, false, false),
        ("bmp-depth24.bmp", false, true, false),
        ("icc-rgb8.png", false, false, true),
    ] {
        let source = open_fixture(name);
        assert_eq!(source.exif().is_some(), exif, "{name}");
        assert_eq!(source.dpi().is_some(), dpi, "{name}");
        assert_eq!(source.icc_profile().is_some(), icc, "{name}");
        let (planes, _) = handles(&source);
        let args: Vec<(Samples, Vec<usize>)> = planes.iter().map(|p| same_plane_args(p)).collect();
        let made = source.with_planes(args).expect("with_planes");
        assert_eq!(described(&made), described(&source), "{name}");
    }

    let indices = noise_u8_top(&[4, 5], 2);
    let indexed = from_samples(
        Samples::U8(indices.clone()),
        vec![4, 5],
        Some("P"),
        None,
        Some((Samples::U8(noise_u8(&[2, 3])), vec![2, 3])),
        None,
        one(),
    )
    .expect("palette");
    let inverted: Vec<u8> = indices.iter().map(|&v| 1 - v).collect();
    let made = indexed
        .with_planes(vec![(Samples::U8(inverted), vec![4, 5])])
        .expect("with_planes");
    assert_eq!(palette_bytes(&made), palette_bytes(&indexed));
    let past: Vec<u8> = vec![2; 4 * 5];
    expect_invalid(
        indexed.with_planes(vec![(Samples::U8(past), vec![4, 5])]),
        "palette",
    );
}

#[test]
#[cfg(feature = "tiff")]
fn with_palette_changes_only_the_colours() {
    let source = open_fixture("tiff-palette-1bit.tiff");
    let (_, palette) = handles(&source);
    let palette = palette.expect("palette");
    let colours: Vec<u8> = palette.data.iter().map(|&v| 255 - v).collect();
    let shape = vec![palette.height as usize, palette.width as usize];
    let made = source
        .with_palette((Samples::U8(colours.clone()), shape.clone()))
        .expect("with_palette");
    assert_eq!(described(&made), described(&source));
    assert_eq!(palette_bytes(&made), colours);
    assert_eq!(pixels_u8(&made), pixels_u8(&source));

    let mut wrong = colours.clone();
    wrong.resize((shape[0] + 1) * shape[1], 0);
    expect_invalid(
        source.with_palette((Samples::U8(wrong), vec![shape[0] + 1, shape[1]])),
        "shape",
    );
    let wide: Vec<u16> = colours.iter().map(|&v| u16::from(v)).collect();
    expect_type(source.with_palette((Samples::U16(wide), shape)), "uint8");
    let gray = new_image("L", (2, 2), None, 8, None, one()).expect("new");
    expect_invalid(
        gray.with_palette((
            Samples::U8(colours),
            vec![palette.height as usize, palette.width as usize],
        )),
        "palette",
    );
}

#[test]
fn lab_changes_depth_and_stays_lab() {
    for mode in ["LAB", "LABA"] {
        let channels = mode.len();
        let array = noise_u8(&[4, 5, channels]);
        let source = from_samples(
            Samples::U8(array.clone()),
            vec![4, 5, channels],
            Some(mode),
            None,
            None,
            None,
            one(),
        )
        .expect("lab");
        let wide = source
            .convert(Target {
                space: Some(Space::Lab),
                alpha: Some(mode == "LABA"),
                depth: Some(16),
                ..Target::default()
            })
            .expect("convert");
        assert_eq!((wide.mode(), wide.bit_depth()), (mode, 16));
        let expected: Vec<u16> = array.iter().map(|&v| u16::from(v) * 257).collect();
        assert_eq!(pixels_u16(&wide), expected);
        let narrow = wide
            .convert(Target {
                space: Some(Space::Lab),
                alpha: Some(mode == "LABA"),
                depth: Some(8),
                ..Target::default()
            })
            .expect("convert");
        assert_eq!(pixels_u8(&narrow), array);
    }
    let rgb = new_image("RGB", (2, 2), None, 8, None, one()).expect("new");
    expect_message(
        rgb.convert(Target {
            space: Some(Space::Lab),
            alpha: Some(false),
            ..Target::default()
        }),
        "icc_transform",
    );
}

#[test]
fn with_planes_refuses_what_does_not_fit() {
    let image = new_image("RGB", (5, 4), None, 10, None, one()).expect("new");
    let good = Samples::U16(vec![0u16; 4 * 5 * 3]);
    for planes in [
        Vec::new(),
        vec![(good.clone(), vec![4, 5, 3]), (good.clone(), vec![4, 5, 3])],
        vec![(good.clone(), vec![3, 5, 3])],
        vec![(Samples::U16(vec![1024u16; 4 * 5 * 3]), vec![4, 5, 3])],
    ] {
        expect_invalid(image.with_planes(planes), "");
    }
    expect_type(
        image.with_planes(vec![(Samples::U8(vec![0u8; 4 * 5 * 3]), vec![4, 5, 3])]),
        "does not fit",
    );
}

#[test]
fn integer_modes_keep_their_samples() {
    let cases: Vec<(&str, Vec<u8>, Vec<i64>, u8)> = vec![
        ("I;16", Vec::new(), vec![0, 1, 10, 65535], 16),
        ("I;16S", Vec::new(), vec![-32768, -5, 10, 32767], 16),
        (
            "I;32",
            Vec::new(),
            vec![0, 1, 4_000_000_000, 4_294_967_295],
            32,
        ),
        (
            "I;32S",
            Vec::new(),
            vec![-2_147_483_648, -5, 10, 2_147_483_647],
            32,
        ),
    ];
    for (mode, _, values, depth) in cases {
        let image = match mode {
            "I;16" => from_u16(values.iter().map(|&v| v as u16).collect(), vec![1, 4], None),
            "I;16S" => from_i16(values.iter().map(|&v| v as i16).collect(), vec![1, 4]),
            "I;32" => from_u32(values.iter().map(|&v| v as u32).collect(), vec![1, 4]),
            _ => from_i32(values.iter().map(|&v| v as i32).collect(), vec![1, 4]),
        };
        assert_eq!(
            (image.mode(), image.bit_depth(), image.is_float()),
            (mode, depth, false)
        );
        let got: Vec<i64> = match mode {
            "I;16" => pixels_u16(&image).into_iter().map(i64::from).collect(),
            "I;16S" => pixels_i16(&image).into_iter().map(i64::from).collect(),
            "I;32" => pixels_u32(&image).into_iter().map(i64::from).collect(),
            _ => pixels_i32(&image).into_iter().map(i64::from).collect(),
        };
        assert_eq!(got, values);
        let crop = image.crop((0, 0, 4, 1)).expect("crop");
        let options = image.resize_options("nearest", false).expect("options");
        let resized = image.resize((2, 1), options).expect("resize");
        let blurred = image.blur(0.5, "gaussian").expect("blur");
        for out in [crop, resized, blurred] {
            assert_eq!(out.mode(), mode);
            let kind = handles(&out).0[0].clone();
            assert_eq!(kind.bit_depth, depth);
            assert!(!kind.float && kind.signed == mode.ends_with('S'));
            match mode {
                "I;16" => assert_eq!(
                    pixels_u16(&out).len(),
                    out.width() as usize * out.height() as usize
                ),
                "I;16S" => assert_eq!(
                    pixels_i16(&out).len(),
                    out.width() as usize * out.height() as usize
                ),
                "I;32" => assert_eq!(
                    pixels_u32(&out).len(),
                    out.width() as usize * out.height() as usize
                ),
                _ => assert_eq!(
                    pixels_i32(&out).len(),
                    out.width() as usize * out.height() as usize
                ),
            }
        }
    }
}

#[test]
fn integer_modes_convert_between_widths() {
    let image = from_i16(vec![-5, 10], vec![1, 2]);
    let wide = image
        .convert(Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Signed),
            depth: Some(32),
            ..Target::default()
        })
        .expect("convert");
    assert_eq!((wide.mode(), wide.bit_depth()), ("I;32S", 32));
    assert_eq!(pixels_i32(&wide), vec![-327_680, 655_360]);
    let narrow = wide
        .convert(Target {
            space: Some(Space::Gray),
            alpha: Some(false),
            sample: Some(SampleType::Signed),
            depth: Some(16),
            ..Target::default()
        })
        .expect("convert");
    assert_eq!(pixels_i16(&narrow), vec![-5, 10]);
}

#[test]
fn signed_modes_refuse_what_has_no_counterpart() {
    let image = from_i16(vec![-5, 10], vec![1, 2]);
    expect_message(
        image.convert(Target {
            space: Some(Space::Gray),
            alpha: Some(true),
            ..Target::default()
        }),
        "alpha",
    );
    expect_invalid(image.lut(LutInput::List(vec![0.0; 65536])), "signed");
    expect_decode(image.histogram(), "histogram");
    let srgb = Profile::builtin("srgb").expect("srgb");
    expect_message(
        image.tonemap(
            &srgb,
            None,
            tone::Settings {
                method: "bt2408",
                space: "rgb",
                look: None,
                content_peak: 1000.0,
                display_peak: 203.0,
                exposure: 1.0,
            },
        ),
        "unsigned",
    );
    expect_message(
        image.icc_transform(&srgb, None, icc::Options::default()),
        "unsigned",
    );
}

#[test]
fn signed_extrema_and_plane_replacement() {
    let image = from_i16(vec![-5, 10, 20, -30], vec![2, 2]);
    let (sample, found) = image.extrema().expect("extrema");
    assert_eq!(sample, SampleType::Signed);
    assert_eq!(found, vec![(-30.0, 20.0)]);
    let replaced = image
        .with_planes(vec![(Samples::I16(vec![1, 2, 3, 4]), vec![2, 2])])
        .expect("with_planes");
    assert_eq!(replaced.mode(), "I;16S");
    assert_eq!(pixels_i16(&replaced), vec![1, 2, 3, 4]);

    let unsigned32 = from_u32(vec![1], vec![1, 1]);
    expect_invalid(
        unsigned32.lut(LutInput::List(vec![0.0; 65536])),
        "32-bit integer",
    );
}

#[test]
fn unsigned_32_bit_colour_keeps_its_samples() {
    for channels in [3usize, 4] {
        let count = 2 * 3 * channels;
        let array: Vec<u32> = (0..count)
            .map(|value| (value as u32).wrapping_mul(1_000_000_007))
            .collect();
        let image = from_u32(array.clone(), vec![2, 3, channels]);
        let mode = if channels == 3 { "RGB" } else { "RGBA" };
        assert_eq!(
            (image.mode(), image.bit_depth(), image.is_float()),
            (mode, 32, false)
        );
        assert_eq!(pixels_u32(&image), array);
        let options = image.resize_options("nearest", false).expect("options");
        let resized = image.resize((1, 1), options).expect("resize");
        assert_eq!(resized.mode(), mode);
        assert_eq!(pixels_u32(&resized).len(), channels);
    }
}
