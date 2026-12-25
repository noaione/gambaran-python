#![cfg(all(
    any(feature = "avif-dav1d", feature = "avif-rav1d"),
    feature = "avif-av2",
    feature = "bmp",
    feature = "dds",
    feature = "exr",
    feature = "farbfeld",
    feature = "gif",
    feature = "hdr",
    feature = "heif",
    feature = "icns",
    feature = "ico",
    feature = "jls",
    feature = "jp2",
    feature = "jpeg",
    feature = "jxl",
    feature = "jxr",
    feature = "pfm",
    feature = "png",
    feature = "pnm",
    feature = "qoi",
    feature = "tga",
    feature = "tiff",
    feature = "webp"
))]
use std::{
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::Arc,
};

use gambaran::{
    Image, OpenOptions, Transform,
    convert::{Space, Target, load_into},
    core::{
        decoder::Source,
        error::{ImgSeqError, Result},
        pixel::SampleType,
        raster::Raster,
        threads,
    },
    icc, open,
    profile::{CurveSpec, CurveView, Pair, Parts, PrimariesSpec, Profile, WhitePointSpec},
};
use moxcms::{DataColorSpace, InterpolationMethod, RenderingIntent};

const FIXTURE_DIR: &str = "../../tests/fixtures";

const REFUSED: &[&str] = &[
    "alpha-jp2-grayalpha-unlabelled.jp2",
    "animation-elst-skip.avif",
    "avif-broken-alpha.avif",
    "avif-no-picture.avif",
    "dib-not-a-dib.dib",
    "heic-yuv400p14.heic",
    "heic-yuv400p16.heic",
    "heic-yuv420p14.heic",
    "heic-yuv420p16.heic",
    "heic-yuv422p14.heic",
    "heic-yuv422p16.heic",
    "heic-yuv444p14.heic",
    "heic-yuv444p16.heic",
    "icc-srgb.icc",
    "lossless-gray12.jpg",
    "lossy-planes.bin",
    "lossy-rgb.bin",
    "pnm-ascii-comment.pgm",
    "tiff-ycbcr-lzw.tiff",
    "tiff-ycbcr-16bit.tiff",
    "yuv420p12.y4m",
    "yuv422p12.y4m",
];

const SOURCES: &[&str] = &[
    "alpha-la8.png",
    "png-palette8.png",
    "tiff-cmyk8.tiff",
    "tiff-cmyk16.tiff",
    "av2-yuv420p10.avif",
    "alpha-rgba8.heic",
    "tiff-gray32f-ramp.tiff",
    "animation.gif",
    "orientation-heic-rot-90.heic",
];

const MODES: &[&str] = &[
    "L", "LA", "F", "RGB", "RGBA", "CMYK", "CMYKA", "YUV", "YUVA",
];

const KERNELS: &[&str] = &[
    "bilinear",
    "nearest",
    "cubic",
    "mitchell-netravalli",
    "catmull-rom",
    "hermite",
    "bspline",
    "hann",
    "bicubic",
    "hamming",
    "hanning",
    "ewa-hanning",
    "blackman",
    "ewa-blackman",
    "welch",
    "quadric",
    "ewa-quadric",
    "gaussian",
    "sphinx",
    "bartlett",
    "robidoux",
    "ewa-robidoux",
    "robidoux-sharp",
    "ewa-robidoux-sharp",
    "spline16",
    "spline36",
    "spline64",
    "kaiser",
    "bartlett-hann",
    "box",
    "bohman",
    "lanczos2",
    "lanczos3",
    "lanczos4",
    "lanczos5",
    "lanczos6",
    "lanczos2-jinc",
    "lanczos3-jinc",
    "lanczos4-jinc",
    "lanczos5-jinc",
    "lanczos6-jinc",
    "ewa-lanczos3",
    "ginseng",
    "ewa-ginseng",
    "ewa-lanczos-sharp",
    "ewa-lanczos4-sharpest",
    "ewa-lanczos-soft",
    "haasn-soft",
    "lagrange2",
    "lagrange3",
    "ewa-mitchell-netravalli",
    "ewa-catmull-rom",
    "area",
    "linear",
    "mitchell",
];

const PROFILES: &[&str] = &[
    "srgb",
    "display-p3",
    "display-p3-pq",
    "dci-p3",
    "adobe-rgb",
    "prophoto",
    "bt2020",
    "bt2020-pq",
    "bt2020-hlg",
    "aces2065-1",
    "acescg",
    "lab",
    "gray",
];

const PRIMARIES: &[&str] = &[
    "srgb",
    "bt709",
    "bt470m",
    "bt470bg",
    "bt601",
    "smpte240",
    "film",
    "bt2020",
    "xyz",
    "smpte431",
    "dci-p3",
    "display-p3",
    "smpte432",
    "ebu3213",
    "adobe-rgb",
    "prophoto",
    "aces2065-1",
    "acescg",
];

const TRANSFERS: &[&str] = &[
    "bt709",
    "bt470m",
    "bt470bg",
    "bt601",
    "smpte240",
    "linear",
    "log100",
    "log100-sqrt10",
    "iec61966-2-4",
    "bt1361",
    "srgb",
    "bt2020-10",
    "bt2020-12",
    "pq",
    "smpte428",
    "hlg",
];

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_DIR)
}

fn fixture(name: &str) -> PathBuf {
    fixture_dir().join(name)
}

fn fixture_names() -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(fixture_dir())
        .expect("the fixture directory is readable")
        .map(|entry| {
            entry
                .expect("the fixture entry is readable")
                .file_name()
                .into_string()
                .expect("fixture names are UTF-8")
        })
        .collect();
    names.sort();
    names
}

fn one_thread() -> NonZeroUsize {
    NonZeroUsize::new(1).expect("one thread")
}

fn options(threads: NonZeroUsize) -> OpenOptions {
    OpenOptions {
        threads,
        ..OpenOptions::default()
    }
}

fn open_path(path: &Path) -> Result<Image> {
    open(Source::from_path(path), options(one_thread()))
}

fn open_fixture(name: &str) -> Result<Image> {
    open_path(&fixture(name))
}

fn open_fixture_with(name: &str, apply_orientation: bool) -> Result<Image> {
    open(
        Source::from_path(fixture(name)),
        OpenOptions {
            apply_orientation,
            threads: one_thread(),
            ..OpenOptions::default()
        },
    )
}

fn open_bytes(bytes: impl Into<Arc<[u8]>>) -> Result<Image> {
    open(Source::from_bytes(bytes), options(one_thread()))
}

fn open_fixture_bytes(name: &str) -> Image {
    open_fixture(name).unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn plane_arcs(image: &Image) -> Vec<Arc<Raster>> {
    image.plane_handles().expect("image planes").1
}

fn samples(raster: &Raster) -> Vec<f32> {
    let mut out = Vec::with_capacity(raster.data.len() / usize::from(raster.bit_depth).div_ceil(8));
    load_into(&raster.data, raster.bit_depth, raster.sample(), &mut out);
    out
}

fn image_samples(image: &Image) -> Vec<f32> {
    let planes = plane_arcs(image);
    samples(&planes[0])
}

fn u8_samples(image: &Image) -> Vec<u8> {
    image_samples(image)
        .into_iter()
        .map(|value| value.round().clamp(0.0, 255.0) as u8)
        .collect()
}

fn error_of<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(error) => error.to_string(),
    }
}

fn assert_err_contains<T>(result: Result<T>, needle: &str) {
    let message = error_of(result);
    assert!(
        message.contains(needle),
        "expected {needle:?} in {message:?}"
    );
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u8(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u8
    }

    fn fill(&mut self, out: &mut [u8]) {
        for byte in out {
            *byte = self.next_u8();
        }
    }
}

fn pnm_gray(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    assert_eq!(pixels.len(), (width * height) as usize);
    let mut data = format!("P5\n{width} {height}\n255\n").into_bytes();
    data.extend_from_slice(pixels);
    data
}

fn pnm_rgb(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    assert_eq!(pixels.len(), (width * height * 3) as usize);
    let mut data = format!("P6\n{width} {height}\n255\n").into_bytes();
    data.extend_from_slice(pixels);
    data
}

fn pam_rgba(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    assert_eq!(pixels.len(), (width * height * 4) as usize);
    let mut data = format!(
        "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
    )
    .into_bytes();
    data.extend_from_slice(pixels);
    data
}

fn image_of_rgb(width: u32, height: u32, pixels: &[u8]) -> Image {
    open_bytes(pnm_rgb(width, height, pixels)).expect("RGB PNM decodes")
}

fn image_of_gray(width: u32, height: u32, pixels: &[u8]) -> Image {
    open_bytes(pnm_gray(width, height, pixels)).expect("gray PNM decodes")
}

fn image_of_rgba(width: u32, height: u32, pixels: &[u8]) -> Image {
    open_bytes(pam_rgba(width, height, pixels)).expect("RGBA PAM decodes")
}

fn solid_rgb_image(width: u32, height: u32, colour: [u8; 3]) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for _ in 0..width * height {
        pixels.extend_from_slice(&colour);
    }
    image_of_rgb(width, height, &pixels)
}

fn rgb_image(width: u32, height: u32) -> Image {
    let mut rng = Rng::new(0);
    let mut pixels = vec![0u8; (width * height * 3) as usize];
    rng.fill(&mut pixels);
    image_of_rgb(width, height, &pixels)
}

#[derive(Default)]
struct ConvertSpec<'a> {
    mode: Option<&'a str>,
    bit_depth: Option<u8>,
    subsampling: Option<&'a str>,
    matrix: Option<&'a str>,
    full_range: Option<bool>,
    weights: Option<[f32; 3]>,
}

fn target_of(spec: &ConvertSpec<'_>) -> Result<Target> {
    let (space, alpha, sample, fixed) = match spec.mode {
        None => (None, None, None, None),
        Some("L") => (
            Some(Space::Gray),
            Some(false),
            Some(if spec.bit_depth == Some(32) {
                SampleType::Float
            } else {
                SampleType::Integer
            }),
            None,
        ),
        Some("LA") => (Some(Space::Gray), Some(true), None, None),
        Some("F") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Float),
            Some(32),
        ),
        Some("I;16") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Integer),
            Some(16),
        ),
        Some("I;16S") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Signed),
            Some(16),
        ),
        Some("I;32") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Integer),
            Some(32),
        ),
        Some("I;32S" | "I") => (
            Some(Space::Gray),
            Some(false),
            Some(SampleType::Signed),
            Some(32),
        ),
        Some("RGB") => (Some(Space::Rgb), Some(false), None, None),
        Some("RGBA") => (Some(Space::Rgb), Some(true), None, None),
        Some("CMYK") => (Some(Space::Cmyk), Some(false), None, None),
        Some("CMYKA") => (Some(Space::Cmyk), Some(true), None, None),
        Some("LAB") => (Some(Space::Lab), Some(false), None, None),
        Some("LABA") => (Some(Space::Lab), Some(true), None, None),
        Some("XYZ") => (Some(Space::Xyz), Some(false), None, None),
        Some("XYZA") => (Some(Space::Xyz), Some(true), None, None),
        Some("YUV") => (
            Some(Space::Yuv),
            Some(false),
            Some(SampleType::Integer),
            None,
        ),
        Some("YUVA") => (
            Some(Space::Yuv),
            Some(true),
            Some(SampleType::Integer),
            None,
        ),
        Some("P") => {
            return Err(ImgSeqError::new(
                "convert() cannot make a palette image: that needs a palette chosen first",
            ));
        }
        Some(other) => return Err(ImgSeqError::new(format!("unknown mode {other:?}"))),
    };
    if !matches!(spec.bit_depth, None | Some(8 | 10 | 12 | 16 | 32)) {
        return Err(ImgSeqError::new("bit_depth is 8, 10, 12, 16 or 32 (float)"));
    }
    let bit_depth = match (fixed, spec.bit_depth) {
        (Some(fixed), None) => Some(fixed),
        (Some(fixed), Some(given)) if fixed == given => Some(fixed),
        (Some(_), Some(_)) if spec.mode == Some("F") => {
            return Err(ImgSeqError::new("mode F is always 32-bit float"));
        }
        (Some(fixed), Some(_)) => {
            return Err(ImgSeqError::new(format!(
                "this mode is always {fixed} bits"
            )));
        }
        (None, depth) => depth,
    };
    if space == Some(Space::Yuv) {
        if !matches!(bit_depth, None | Some(8 | 10 | 12)) {
            return Err(ImgSeqError::new("YUV is 8, 10 or 12 bit"));
        }
    } else if spec.subsampling.is_some() || spec.matrix.is_some() || spec.full_range.is_some() {
        return Err(ImgSeqError::new(
            "subsampling, matrix and full_range are for YUV only",
        ));
    }
    let sub = match spec.subsampling {
        None => None,
        Some("4:2:0") => Some((1, 1)),
        Some("4:2:2") => Some((1, 0)),
        Some("4:4:4") => Some((0, 0)),
        Some(other) => return Err(ImgSeqError::new(format!("unknown subsampling {other:?}"))),
    };
    let matrix = match spec.matrix {
        None => None,
        Some("bt601") => Some(6),
        Some("bt709") => Some(1),
        Some("bt2020") => Some(9),
        Some(other) => return Err(ImgSeqError::new(format!("unknown matrix {other:?}"))),
    };
    Ok(Target {
        space,
        alpha,
        sample,
        depth: bit_depth,
        sub,
        matrix,
        full_range: spec.full_range,
        weights: None,
    })
}

fn convert_image(image: &Image, spec: ConvertSpec<'_>) -> Result<Image> {
    let mut target = target_of(&spec)?;
    if let Some([red, green, blue]) = spec.weights {
        if target.space != Some(Space::Gray)
            || ![red, green, blue].iter().all(|weight| weight.is_finite())
        {
            return Err(ImgSeqError::new(
                "weights are three numbers, for converting to \"L\", \"LA\" or \"F\"",
            ));
        }
        target.weights = Some([red, green, blue]);
    }
    image.convert(target)
}

fn resize_image(image: &Image, size: (u32, u32), kernel: &str, linear: bool) -> Result<Image> {
    let options = image.resize_options(kernel, linear)?;
    image.resize(size, options)
}

fn thumbnail_image(
    image: &Image,
    size: (u32, u32),
    kernel: &str,
    linear: bool,
    crop: bool,
) -> Result<Image> {
    let options = image.resize_options(kernel, linear)?;
    image.thumbnail(size, options, crop)
}

fn resize_scaled(
    image: &Image,
    size: Option<(u32, u32)>,
    scale: Option<(f64, f64)>,
    kernel: &str,
    linear: bool,
) -> Result<Image> {
    let to = match (size, scale) {
        (Some(size), None) => size,
        (None, Some((across, down))) => {
            if !(across > 0.0 && down > 0.0) {
                return Err(ImgSeqError::new("scale must be above zero"));
            }
            let side = |length: u32, by: f64| (f64::from(length) * by).round().max(1.0) as u32;
            (side(image.width(), across), side(image.height(), down))
        }
        _ => return Err(ImgSeqError::new("give either size or scale")),
    };
    resize_image(image, to, kernel, linear)
}

fn icc_options(
    intent: &str,
    interpolation: &str,
    black_point_compensation: bool,
    high_precision: bool,
    fixed_point: bool,
    use_cicp: bool,
    extended_range: bool,
) -> Result<icc::Options> {
    Ok(icc::Options {
        intent: intent_of(intent)?,
        interpolation: interpolation_of(interpolation)?,
        black_point_compensation,
        high_precision,
        fixed_point,
        use_cicp,
        extended_range,
    })
}

fn intent_of(name: &str) -> Result<RenderingIntent> {
    Ok(match name {
        "perceptual" => RenderingIntent::Perceptual,
        "relative" => RenderingIntent::RelativeColorimetric,
        "saturation" => RenderingIntent::Saturation,
        "absolute" => RenderingIntent::AbsoluteColorimetric,
        other => return Err(ImgSeqError::new(format!("unknown intent {other:?}"))),
    })
}

fn interpolation_of(name: &str) -> Result<InterpolationMethod> {
    Ok(match name {
        "linear" => InterpolationMethod::Linear,
        "tetrahedral" => InterpolationMethod::Tetrahedral,
        "pyramid" => InterpolationMethod::Pyramid,
        "prism" => InterpolationMethod::Prism,
        other => {
            return Err(ImgSeqError::new(format!("unknown interpolation {other:?}")));
        }
    })
}

fn icc_builtin(image: &Image, name: &str, options: icc::Options) -> Result<Image> {
    let target = Profile::builtin(name)?;
    image.icc_transform(&target, None, options)
}

fn system_profile(name: &str) -> Option<Profile> {
    let path = Path::new("/System/Library/ColorSync/Profiles").join(name);
    let bytes = fs::read(path).ok()?;
    Some(Profile::read(Arc::from(bytes)).expect("the system profile parses"))
}

fn top(sample: SampleType, depth: u8) -> f32 {
    match sample {
        SampleType::Float => 1.0,
        SampleType::Signed => (1u64 << (depth - 1)) as f32,
        SampleType::Integer if depth >= 32 => u32::MAX as f32,
        SampleType::Integer => ((1u32 << depth) - 1) as f32,
    }
}

struct PaletteData {
    entries: usize,
    channels: usize,
    bit_depth: u8,
    samples: Vec<f32>,
}

fn palette_data(image: &Image) -> Option<PaletteData> {
    let palette = image.palette().expect("palette reads")?;
    let channels = palette.width as usize;
    let entries = palette.height as usize;
    let table = samples(&palette);
    assert_eq!(table.len(), entries * channels);
    Some(PaletteData {
        entries,
        channels,
        bit_depth: palette.bit_depth,
        samples: table,
    })
}

fn scale_sample_to_8(value: f32, bit_depth: u8) -> u8 {
    if bit_depth == 8 {
        value.round().clamp(0.0, 255.0) as u8
    } else {
        let max = ((1u32 << bit_depth) - 1) as f32;
        (value * 255.0 / max).round().clamp(0.0, 255.0) as u8
    }
}

fn palette_lookup_rgb8(image: &Image, palette: &PaletteData) -> Vec<u8> {
    let indices = samples(&plane_arcs(image)[0]);
    let mut out = Vec::with_capacity(indices.len() * 3);
    for &value in &indices {
        let index = value.round() as usize;
        assert!(
            index < palette.entries,
            "palette index {index} out of range"
        );
        for channel in 0..3 {
            out.push(scale_sample_to_8(
                palette.samples[index * palette.channels + channel],
                palette.bit_depth,
            ));
        }
    }
    out
}

fn exif_orientation(exif: &[u8]) -> Option<u16> {
    if exif.len() < 8 {
        return None;
    }
    let little = match &exif[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |at: usize| -> Option<u16> {
        let bytes = [*exif.get(at)?, *exif.get(at + 1)?];
        Some(if little {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    };
    let read_u32 = |at: usize| -> Option<u32> {
        let bytes = [
            *exif.get(at)?,
            *exif.get(at + 1)?,
            *exif.get(at + 2)?,
            *exif.get(at + 3)?,
        ];
        Some(if little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    };
    let ifd = read_u32(4)? as usize;
    let count = read_u16(ifd)? as usize;
    for index in 0..count {
        let at = ifd + 2 + index * 12;
        if at + 12 > exif.len() {
            return None;
        }
        if read_u16(at)? == 0x0112 {
            return read_u16(at + 8);
        }
    }
    None
}

fn tiff_exif_with_orientation(orientation: u16) -> Vec<u8> {
    let mut exif = vec![
        b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    exif[18..20].copy_from_slice(&orientation.to_le_bytes());
    exif
}

fn webp_with_exif_orientation(webp: &[u8], orientation: u16) -> Vec<u8> {
    assert!(webp.starts_with(b"RIFF") && &webp[8..12] == b"WEBP");
    let mut out = webp.to_vec();
    let mut end = 12usize;
    while end + 8 <= out.len() {
        let size =
            u32::from_le_bytes([out[end + 4], out[end + 5], out[end + 6], out[end + 7]]) as usize;
        end += 8 + size + (size & 1);
    }
    out.truncate(end);
    let exif = tiff_exif_with_orientation(orientation);
    let mut chunk = Vec::new();
    chunk.extend_from_slice(b"EXIF");
    chunk.extend_from_slice(&(exif.len() as u32).to_le_bytes());
    chunk.extend_from_slice(&exif);
    if exif.len() % 2 == 1 {
        chunk.push(0);
    }
    out.extend_from_slice(&chunk);
    let riff_size = (out.len() - 8) as u32;
    out[4..8].copy_from_slice(&riff_size.to_le_bytes());
    if &out[12..16] == b"VP8X" {
        out[20] |= 0x08;
    }
    out
}

fn mean(values: &[f32]) -> f64 {
    values.iter().map(|&value| f64::from(value)).sum::<f64>() / values.len().max(1) as f64
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max)
}

fn approx(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} and {b} differ by more than {tolerance}"
    );
}

fn approx_pair(left: Pair, right: Pair, tolerance: f64) {
    approx(left.0, right.0, tolerance);
    approx(left.1, right.1, tolerance);
}

fn approx_primaries(left: [Pair; 3], right: [Pair; 3], tolerance: f64) {
    for index in 0..3 {
        approx_pair(left[index], right[index], tolerance);
    }
}

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

fn mat_vec(matrix: &M3, vector: &V3) -> V3 {
    [
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    ]
}

fn mat_inv(matrix: &M3) -> M3 {
    let det = matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
    let inv = 1.0 / det;
    [
        [
            (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]) * inv,
            (matrix[0][2] * matrix[2][1] - matrix[0][1] * matrix[2][2]) * inv,
            (matrix[0][1] * matrix[1][2] - matrix[0][2] * matrix[1][1]) * inv,
        ],
        [
            (matrix[1][2] * matrix[2][0] - matrix[1][0] * matrix[2][2]) * inv,
            (matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0]) * inv,
            (matrix[0][2] * matrix[1][0] - matrix[0][0] * matrix[1][2]) * inv,
        ],
        [
            (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]) * inv,
            (matrix[0][1] * matrix[2][0] - matrix[0][0] * matrix[2][1]) * inv,
            (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]) * inv,
        ],
    ]
}

fn xy_xyz((x, y): Pair) -> V3 {
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn rgb_to_xyz(primaries: [Pair; 3], white: Pair) -> M3 {
    let red = xy_xyz(primaries[0]);
    let green = xy_xyz(primaries[1]);
    let blue = xy_xyz(primaries[2]);
    let matrix: M3 = [
        [red[0], green[0], blue[0]],
        [red[1], green[1], blue[1]],
        [red[2], green[2], blue[2]],
    ];
    let target_white = xy_xyz(white);
    let scale = mat_vec(&mat_inv(&matrix), &target_white);
    [
        [red[0] * scale[0], green[0] * scale[1], blue[0] * scale[2]],
        [red[1] * scale[0], green[1] * scale[1], blue[1] * scale[2]],
        [red[2] * scale[0], green[2] * scale[1], blue[2] * scale[2]],
    ]
}

fn bradford(source: Pair, destination: Pair) -> M3 {
    const CONE: M3 = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let inverse = mat_inv(&CONE);
    let from = mat_vec(&CONE, &xy_xyz(source));
    let to = mat_vec(&CONE, &xy_xyz(destination));
    let scale = [to[0] / from[0], to[1] / from[1], to[2] / from[2]];
    let scaled: M3 = [
        [
            scale[0] * CONE[0][0],
            scale[0] * CONE[0][1],
            scale[0] * CONE[0][2],
        ],
        [
            scale[1] * CONE[1][0],
            scale[1] * CONE[1][1],
            scale[1] * CONE[1][2],
        ],
        [
            scale[2] * CONE[2][0],
            scale[2] * CONE[2][1],
            scale[2] * CONE[2][2],
        ],
    ];
    [
        [
            inverse[0][0] * scaled[0][0]
                + inverse[0][1] * scaled[1][0]
                + inverse[0][2] * scaled[2][0],
            inverse[0][0] * scaled[0][1]
                + inverse[0][1] * scaled[1][1]
                + inverse[0][2] * scaled[2][1],
            inverse[0][0] * scaled[0][2]
                + inverse[0][1] * scaled[1][2]
                + inverse[0][2] * scaled[2][2],
        ],
        [
            inverse[1][0] * scaled[0][0]
                + inverse[1][1] * scaled[1][0]
                + inverse[1][2] * scaled[2][0],
            inverse[1][0] * scaled[0][1]
                + inverse[1][1] * scaled[1][1]
                + inverse[1][2] * scaled[2][1],
            inverse[1][0] * scaled[0][2]
                + inverse[1][1] * scaled[1][2]
                + inverse[1][2] * scaled[2][2],
        ],
        [
            inverse[2][0] * scaled[0][0]
                + inverse[2][1] * scaled[1][0]
                + inverse[2][2] * scaled[2][0],
            inverse[2][0] * scaled[0][1]
                + inverse[2][1] * scaled[1][1]
                + inverse[2][2] * scaled[2][1],
            inverse[2][0] * scaled[0][2]
                + inverse[2][1] * scaled[1][2]
                + inverse[2][2] * scaled[2][2],
        ],
    ]
}

fn decode_srgb(value: f64) -> f64 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

#[derive(Clone)]
enum Curve {
    Gamma(f64),
    Srgb,
    Linear,
    Bt709,
    Terms(Vec<f64>),
    Table(Vec<f64>),
}

impl Curve {
    fn from_view(view: CurveView) -> Self {
        match view {
            CurveView::Gamma(gamma) => Self::Gamma(gamma),
            CurveView::Named("srgb") => Self::Srgb,
            CurveView::Named("linear") => Self::Linear,
            CurveView::Named("bt709") => Self::Bt709,
            CurveView::Named(other) => panic!("reference curve does not handle {other}"),
            CurveView::Terms(terms) => Self::Terms(terms),
            CurveView::Table(table) => Self::Table(table),
        }
    }

    fn decode(&self, value: f64) -> f64 {
        match self {
            Self::Gamma(gamma) => value.powf(*gamma),
            Self::Srgb => decode_srgb(value),
            Self::Linear => value,
            Self::Bt709 => {
                if value < 0.081 {
                    value / 4.5
                } else {
                    ((value + 0.099) / 1.099).powf(1.0 / 0.45)
                }
            }
            Self::Terms(terms) => match terms.len() {
                1 => value.powf(terms[0]),
                3 => {
                    let [g, a, b] = [terms[0], terms[1], terms[2]];
                    let threshold = -b / a;
                    if value >= threshold {
                        (a * value + b).powf(g)
                    } else {
                        0.0
                    }
                }
                4 => {
                    let [g, a, b, c] = [terms[0], terms[1], terms[2], terms[3]];
                    let threshold = -b / a;
                    if value >= threshold {
                        (a * value + b).powf(g) + c
                    } else {
                        c
                    }
                }
                5 => {
                    let [g, a, b, c, d] = [terms[0], terms[1], terms[2], terms[3], terms[4]];
                    if value >= d {
                        (a * value + b).powf(g)
                    } else {
                        c * value
                    }
                }
                7 => {
                    let [g, a, b, c, d, e, f] = [
                        terms[0], terms[1], terms[2], terms[3], terms[4], terms[5], terms[6],
                    ];
                    if value >= d {
                        (a * value + b).powf(g) + e
                    } else {
                        c * value + f
                    }
                }
                _ => value,
            },
            Self::Table(table) => {
                if table.len() <= 1 {
                    table.first().copied().unwrap_or(value)
                } else {
                    let position = value.clamp(0.0, 1.0) * (table.len() - 1) as f64;
                    let index = position as usize;
                    let fraction = position - index as f64;
                    if index + 1 >= table.len() {
                        table[table.len() - 1]
                    } else {
                        table[index] * (1.0 - fraction) + table[index + 1] * fraction
                    }
                }
            }
        }
    }

    fn encode(&self, value: f64) -> f64 {
        let wanted = value.clamp(0.0, 1.0);
        let mut low = 0.0;
        let mut high = 1.0;
        for _ in 0..40 {
            let middle = (low + high) / 2.0;
            if self.decode(middle) < wanted {
                low = middle;
            } else {
                high = middle;
            }
        }
        (low + high) / 2.0
    }
}

const SRGB_PRIMARIES: [Pair; 3] = [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)];
const SRGB_WHITE: Pair = (0.3127, 0.3290);
const D50_XY: Pair = (0.3457, 0.3585);

fn reference_transform_rgb(rgb: &[u8], target: &Profile) -> Vec<u8> {
    let destination_white = target.white_point().expect("target white");
    let adapt = bradford(SRGB_WHITE, destination_white);
    let source_matrix = rgb_to_xyz(SRGB_PRIMARIES, SRGB_WHITE);
    let is_gray = target.color_space() == DataColorSpace::Gray;
    let (inverse, curves): (Option<M3>, Vec<Curve>) = if is_gray {
        let curve = Curve::from_view(target.transfer().expect("gray curve"));
        (None, vec![curve])
    } else {
        let primaries = target.primaries().expect("RGB primaries");
        let matrix = rgb_to_xyz(primaries, destination_white);
        let curves = target
            .transfers()
            .map(|views| views.into_iter().map(Curve::from_view).collect())
            .unwrap_or_else(|| {
                let curve = Curve::from_view(target.transfer().expect("shared curve"));
                vec![curve.clone(), curve.clone(), curve]
            });
        (Some(mat_inv(&matrix)), curves)
    };
    let gray_adapt = bradford(SRGB_WHITE, D50_XY);
    let mut out = Vec::with_capacity(rgb.len() / 3 * if is_gray { 1 } else { 3 });
    for pixel in rgb.as_chunks::<3>().0 {
        let linear: V3 = [
            decode_srgb(f64::from(pixel[0]) / 255.0),
            decode_srgb(f64::from(pixel[1]) / 255.0),
            decode_srgb(f64::from(pixel[2]) / 255.0),
        ];
        let xyz = mat_vec(&source_matrix, &linear);
        if is_gray {
            let d50 = mat_vec(&gray_adapt, &xyz);
            let encoded = curves[0].encode(d50[1].clamp(0.0, 1.0));
            out.push((encoded * 255.0).round().clamp(0.0, 255.0) as u8);
        } else {
            let adapted = mat_vec(&adapt, &xyz);
            let converted = mat_vec(&inverse.expect("RGB inverse"), &adapted);
            for channel in 0..3 {
                let encoded = curves[channel].encode(converted[channel].clamp(0.0, 1.0));
                out.push((encoded * 255.0).round().clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

fn reference_max_diff(source: &Image, target: &Profile) -> i32 {
    let out = source
        .icc_transform(target, None, icc::Options::default())
        .expect("reference transform runs");
    let actual = u8_samples(&out);
    let expected = reference_transform_rgb(&u8_samples(source), target);
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(&expected)
        .map(|(left, right)| (i32::from(*left) - i32::from(*right)).abs())
        .max()
        .unwrap_or(0)
}

#[derive(Clone, Copy)]
enum ReferenceKernel {
    Nearest,
    Linear,
    Cubic,
    Lanczos,
}

fn reference_filter(kernel: ReferenceKernel, x: f64) -> f64 {
    let x = x.abs();
    match kernel {
        ReferenceKernel::Nearest => 0.0,
        ReferenceKernel::Linear => {
            if x < 1.0 {
                1.0 - x
            } else {
                0.0
            }
        }
        ReferenceKernel::Cubic => {
            const A: f64 = -0.5;
            if x < 1.0 {
                (A + 2.0) * x * x * x - (A + 3.0) * x * x + 1.0
            } else if x < 2.0 {
                A * x * x * x - 5.0 * A * x * x + 8.0 * A * x - 4.0 * A
            } else {
                0.0
            }
        }
        ReferenceKernel::Lanczos => {
            if x == 0.0 {
                1.0
            } else if x < 3.0 {
                let px = std::f64::consts::PI * x;
                (px.sin() / px) * ((px / 3.0).sin() / (px / 3.0))
            } else {
                0.0
            }
        }
    }
}

fn reference_support(kernel: ReferenceKernel) -> f64 {
    match kernel {
        ReferenceKernel::Nearest => 0.0,
        ReferenceKernel::Linear => 1.0,
        ReferenceKernel::Cubic => 2.0,
        ReferenceKernel::Lanczos => 3.0,
    }
}

fn reference_axis_weights(
    from: usize,
    to: usize,
    kernel: ReferenceKernel,
) -> Vec<Vec<(usize, f64)>> {
    let scale = from as f64 / to as f64;
    let filter_scale = scale.max(1.0);
    let support = reference_support(kernel) * filter_scale;
    (0..to)
        .map(|out| {
            if matches!(kernel, ReferenceKernel::Nearest) {
                let index = (((out as f64 + 0.5) * scale).floor() as usize).min(from - 1);
                return vec![(index, 1.0)];
            }
            let center = (out as f64 + 0.5) * scale;
            let mut left = (center - support + 0.5).floor() as i64;
            if left < 0 {
                left = 0;
            }
            let mut right = (center + support + 0.5).ceil() as i64;
            if right > from as i64 {
                right = from as i64;
            }
            let mut weights = Vec::new();
            let mut sum = 0.0;
            for index in left..right {
                let weight = reference_filter(kernel, (index as f64 + 0.5 - center) / filter_scale);
                if weight != 0.0 {
                    weights.push((index as usize, weight));
                    sum += weight;
                }
            }
            for (_, weight) in &mut weights {
                *weight /= sum;
            }
            weights
        })
        .collect()
}

fn reference_resample_rgb(
    width: usize,
    height: usize,
    pixels: &[u8],
    to: (usize, usize),
    kernel: ReferenceKernel,
) -> Vec<u8> {
    let wide = reference_axis_weights(width, to.0, kernel);
    let tall = reference_axis_weights(height, to.1, kernel);
    if matches!(kernel, ReferenceKernel::Nearest) {
        let mut out = Vec::with_capacity(to.0 * to.1 * 3);
        for row in tall.iter().take(to.1) {
            let sy = row[0].0;
            for column in wide.iter().take(to.0) {
                let sx = column[0].0;
                let at = (sy * width + sx) * 3;
                out.extend_from_slice(&pixels[at..at + 3]);
            }
        }
        return out;
    }
    let mut middle = vec![0u8; to.0 * height * 3];
    for y in 0..height {
        for x in 0..to.0 {
            for channel in 0..3 {
                let mut value = 0.0;
                for &(sx, weight) in &wide[x] {
                    value += f64::from(pixels[(y * width + sx) * 3 + channel]) * weight;
                }
                middle[(y * to.0 + x) * 3 + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let mut out = vec![0u8; to.0 * to.1 * 3];
    for y in 0..to.1 {
        for x in 0..to.0 {
            for channel in 0..3 {
                let mut value = 0.0;
                for &(sy, weight) in &tall[y] {
                    value += f64::from(middle[(sy * to.0 + x) * 3 + channel]) * weight;
                }
                out[(y * to.0 + x) * 3 + channel] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn pixels_of(path: &Path, threads: NonZeroUsize) -> std::result::Result<Vec<Vec<u8>>, String> {
    let image =
        open(Source::from_path(path), options(threads)).map_err(|error| error.to_string())?;
    let mut out = Vec::new();
    for index in 0..image.n_frames() {
        let frame = image.frame(index).map_err(|error| error.to_string())?;
        let planes = frame.plane_handles().map_err(|error| error.to_string())?.1;
        for plane in planes {
            out.push(plane.data.clone());
        }
    }
    Ok(out)
}

fn covered(length: usize, to: usize) -> Vec<Vec<f64>> {
    let edge = |index: usize| index as f64 * length as f64 / to as f64;
    (0..to)
        .map(|out| {
            let low = edge(out);
            let high = edge(out + 1);
            (0..length)
                .map(|source| {
                    let overlap = high.min((source + 1) as f64) - low.max(source as f64);
                    overlap.max(0.0) * to as f64 / length as f64
                })
                .collect()
        })
        .collect()
}

#[test]
fn test_every_fixture_decodes_as_its_header_says() {
    for name in fixture_names() {
        let path = fixture_dir().join(&name);
        if REFUSED.contains(&name.as_str()) {
            assert!(
                open_path(&path).and_then(|image| image.load()).is_err(),
                "{name} should be refused"
            );
            continue;
        }
        let image = open_path(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
        let (width, height) = image.size();
        let full = (height, width);
        let planes = plane_arcs(&image);
        if matches!(image.mode(), "YUV" | "YUVA") {
            let subsampling = image
                .subsampling()
                .unwrap_or_else(|| panic!("{name}: YUV without subsampling"));
            let (across, down) = match subsampling {
                "4:2:0" => (2, 2),
                "4:2:2" => (2, 1),
                "4:4:0" => (1, 2),
                "4:4:4" => (1, 1),
                other => panic!("{name}: unknown subsampling {other}"),
            };
            let chroma = (height / down, width / across);
            let expected_shapes: Vec<(u32, u32)> =
                [full, chroma, chroma, full][..image.channels()].to_vec();
            let actual_shapes: Vec<(u32, u32)> = planes
                .iter()
                .map(|plane| (plane.height, plane.width))
                .collect();
            assert_eq!(actual_shapes, expected_shapes, "{name}");
            let joined: Vec<u8> = planes
                .iter()
                .flat_map(|plane| plane.data.iter().copied())
                .collect();
            assert_eq!(joined, image.tobytes().expect("image bytes"), "{name}");
            assert_eq!(planes.len(), image.channels(), "{name}");
            assert!(planes.len() > 1, "{name}: YUV should be planar");
        } else {
            assert_eq!(planes.len(), 1, "{name}");
            let pixels = &planes[0];
            assert_eq!((pixels.height, pixels.width), full, "{name}");
            assert_eq!(pixels.channels, image.channels(), "{name}");
            assert_eq!(pixels.data, image.tobytes().expect("image bytes"), "{name}");
        }
        let converted = image
            .convert(Target::default())
            .unwrap_or_else(|error| panic!("{name}: convert: {error}"));
        assert!(
            matches!(
                converted.mode(),
                "L" | "LA" | "I;16" | "I;16S" | "I;32" | "I;32S" | "F" | "RGB" | "RGBA"
            ),
            "{name}: converted mode {}",
            converted.mode()
        );
        let converted_planes = plane_arcs(&converted);
        assert_eq!(converted_planes.len(), 1, "{name}");
        let converted_plane = &converted_planes[0];
        assert_eq!(
            (converted_plane.height, converted_plane.width),
            full,
            "{name}"
        );
        assert_eq!(converted_plane.channels, converted.channels(), "{name}");
        assert_eq!(
            converted_plane.data,
            converted.tobytes().expect("converted bytes"),
            "{name}"
        );
        if image.mode() == "P" {
            let palette = image
                .palette()
                .expect("palette reads")
                .unwrap_or_else(|| panic!("{name}: missing palette"));
            let palette_channels = palette.width as usize;
            let entries = palette.height as usize;
            let palette_samples = samples(&palette);
            let palette_max = top(palette.sample(), palette.bit_depth);
            let indices = samples(&planes[0]);
            let converted_samples = samples(converted_plane);
            let converted_max = top(converted_plane.sample(), converted_plane.bit_depth);
            let channels = palette_channels.min(converted_plane.channels);
            for (pixel_index, &index_value) in indices.iter().enumerate() {
                let index = index_value.round() as usize;
                assert!(
                    index < entries,
                    "{name}: palette index {index} >= {entries}"
                );
                if palette_channels == 4 && palette_samples[index * 4 + 3] <= 0.0 {
                    continue;
                }
                for channel in 0..channels {
                    let palette_value = palette_samples[index * palette_channels + channel];
                    let expected = palette_value / palette_max * converted_max;
                    let actual =
                        converted_samples[pixel_index * converted_plane.channels + channel];
                    assert!(
                        (expected - actual).abs() <= 1.0,
                        "{name}: palette pixel {pixel_index} channel {channel}: {expected} vs {actual}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_palette_matches_pillow() {
    for (format, name) in [
        ("png", "png-palette8.png"),
        ("gif", "gif-still.gif"),
        ("bmp", "bmp-depth8.bmp"),
        ("tiff", "tiff-palette.tiff"),
        ("tga", "tga-mapped8.tga"),
    ] {
        let image = open_fixture(name).unwrap_or_else(|error| panic!("{format}: {error}"));
        assert_eq!(image.mode(), "P", "{format}");
        let palette = palette_data(&image).unwrap_or_else(|| panic!("{format}: no palette"));
        let expected_image = convert_image(
            &image,
            ConvertSpec {
                mode: Some("RGB"),
                bit_depth: Some(8),
                ..ConvertSpec::default()
            },
        )
        .expect("converts to RGB");
        let expected = u8_samples(&expected_image);
        let looked_up = palette_lookup_rgb8(&image, &palette);
        assert_eq!(looked_up, expected, "{format}");
    }
}

#[test]
fn test_arithmetic_jpeg_matches_huffman() {
    let reference = open_fixture_bytes("jpeg-arith-reference.jpg");
    for name in ["jpeg-arith.jpg", "jpeg-arith-progressive.jpg"] {
        let image = open_fixture_bytes(name);
        assert_eq!(
            (image.mode(), image.size()),
            (reference.mode(), reference.size()),
            "{name}"
        );
        assert_eq!(
            plane_arcs(&image)[0].data,
            plane_arcs(&reference)[0].data,
            "{name}"
        );
    }
}

#[test]
fn test_cmyk_stays_cmyk() {
    for (kind, name) in [("jpeg", "cmyk-jhm17-420.jpg"), ("tiff", "tiff-cmyk8.tiff")] {
        let image = open_fixture_bytes(name);
        assert_eq!((image.mode(), image.channels()), ("CMYK", 4), "{kind}");
        assert_eq!(
            image
                .convert(Target::default())
                .expect("RGB conversion")
                .mode(),
            "RGB",
            "{kind}"
        );
        if kind == "tiff" {
            let planar = open_fixture_bytes("tiff-cmyk8-planar.tiff");
            assert_eq!(
                plane_arcs(&image)[0].data,
                plane_arcs(&planar)[0].data,
                "planar and packed TIFF agree"
            );
            let values = image_samples(&image);
            assert_eq!(
                &values[..16],
                &[
                    0.0, 0.0, 0.0, 0.0, 255.0, 255.0, 255.0, 0.0, 0.0, 0.0, 0.0, 255.0, 128.0, 0.0,
                    0.0, 0.0
                ]
            );
        } else {
            let values = image_samples(&image);
            assert_eq!(&values[..4], &[200.0, 0.0, 0.0, 0.0]);
        }
    }
}

#[test]
fn test_cmyk_with_only_black_at_full_size() {
    let image = open_fixture_bytes("cmyk-jhm17-420.jpg");
    assert_eq!((image.mode(), image.channels()), ("CMYK", 4));
    assert_eq!(image.size(), (64, 48));
    let values = image_samples(&image);
    let pixel = |x: usize, y: usize| -> [f32; 4] {
        let at = (y * 64 + x) * 4;
        [values[at], values[at + 1], values[at + 2], values[at + 3]]
    };
    assert_eq!(pixel(0, 0), [200.0, 0.0, 0.0, 0.0]);
    assert_eq!(pixel(31, 0), [150.0, 50.0, 0.0, 0.0]);
    assert_eq!(pixel(32, 0), [50.0, 150.0, 0.0, 0.0]);
    assert_eq!(pixel(63, 0), [0.0, 200.0, 0.0, 0.0]);
    assert_eq!(pixel(0, 23), [150.0, 0.0, 50.0, 0.0]);
    assert_eq!(pixel(0, 24), [50.0, 0.0, 150.0, 0.0]);
    assert_eq!(pixel(0, 47), [0.0, 0.0, 200.0, 0.0]);
    assert_eq!(pixel(32, 47), [0.0, 0.0, 50.0, 200.0]);
    assert_eq!(pixel(63, 47), [0.0, 0.0, 0.0, 200.0]);
    assert_eq!(
        image
            .convert(Target::default())
            .expect("RGB conversion")
            .mode(),
        "RGB"
    );
}

#[test]
fn test_area_is_the_exact_average() {
    let width = 96usize;
    let height = 64usize;
    let mut rng = Rng::new(0);
    let mut pixels = vec![0u8; width * height];
    rng.fill(&mut pixels);
    let image = image_of_gray(width as u32, height as u32, &pixels);
    let gray: Vec<f64> = pixels.iter().map(|&value| f64::from(value)).collect();
    for &size in &[(48u32, 32u32), (37, 29), (96, 5), (7, 64), (150, 100)] {
        let (out_width, out_height) = (size.0 as usize, size.1 as usize);
        let wide = covered(width, out_width);
        let tall = covered(height, out_height);
        let mut horizontal = vec![0.0; out_height * width];
        for y in 0..out_height {
            for sx in 0..width {
                let mut value = 0.0;
                for sy in 0..height {
                    value += tall[y][sy] * gray[sy * width + sx];
                }
                horizontal[y * width + sx] = value;
            }
        }
        let mut exact = vec![0.0; out_height * out_width];
        for y in 0..out_height {
            for x in 0..out_width {
                let mut value = 0.0;
                for sx in 0..width {
                    value += horizontal[y * width + sx] * wide[x][sx];
                }
                exact[y * out_width + x] = value;
            }
        }
        for (depth, scale) in [(8u8, 1.0_f64), (16, 257.0), (32, 1.0 / 255.0)] {
            let converted = convert_image(
                &image,
                ConvertSpec {
                    bit_depth: Some(depth),
                    ..ConvertSpec::default()
                },
            )
            .expect("depth conversion");
            let resized = resize_image(&converted, size, "area", false).expect("area resize");
            let values = image_samples(&resized);
            assert_eq!(values.len(), out_height * out_width);
            let tolerance = if depth == 8 { 0.55 } else { 0.51 };
            for (index, &value) in values.iter().enumerate() {
                let got = f64::from(value) / scale;
                let difference = (got - exact[index]).abs();
                assert!(
                    difference <= tolerance,
                    "size {size:?} depth {depth}: {got} vs {} (diff {difference})",
                    exact[index]
                );
            }
        }
    }
}

#[test]
fn test_area_does_not_bleed_colour_from_transparent_pixels() {
    let pixels = [
        200u8, 100, 50, 255, 200, 100, 50, 255, 0, 255, 0, 0, 0, 255, 0, 0,
    ];
    let image = image_of_rgba(2, 2, &pixels);
    let resized = resize_image(&image, (1, 1), "area", false).expect("area resize");
    let values = image_samples(&resized);
    assert_eq!(
        values.iter().map(|&v| v.round() as i32).collect::<Vec<_>>(),
        vec![200, 100, 50, 128]
    );
}

#[test]
fn test_odd_sized_yuv_is_upsampled() {
    for (name, size, expected_subsampling, expected_chroma) in [
        ("lossy.webp", (16u32, 16u32), "4:2:0", (8u32, 8u32)),
        ("lossy-1x1.webp", (1, 1), "4:4:4", (1, 1)),
    ] {
        let image = open_fixture_bytes(name);
        assert_eq!(image.mode(), "YUV", "{name}");
        assert_eq!(image.size(), size, "{name}");
        assert_eq!(image.subsampling(), Some(expected_subsampling), "{name}");
        let planes = plane_arcs(&image);
        assert_eq!(planes.len(), 3, "{name}");
        assert_eq!(
            (planes[1].height, planes[1].width),
            expected_chroma,
            "{name}"
        );
        assert_eq!(
            (planes[2].height, planes[2].width),
            expected_chroma,
            "{name}"
        );
    }
}

#[test]
fn test_chroma_site_follows_the_samples() {
    let image = open_fixture_bytes("lossy.webp");
    let unread = image.chroma_site();
    assert_eq!(unread, Some((0.5, 0.5)));
    assert_eq!(plane_arcs(&image).len(), 3);
    assert_eq!(image.chroma_site(), unread);
    let planar = convert_image(
        &image,
        ConvertSpec {
            mode: Some("YUV"),
            subsampling: Some("4:2:2"),
            ..ConvertSpec::default()
        },
    )
    .expect("4:2:2 conversion");
    assert_eq!(planar.chroma_site(), Some((0.5, 0.0)));
    let full = convert_image(
        &image,
        ConvertSpec {
            mode: Some("YUV"),
            subsampling: Some("4:4:4"),
            ..ConvertSpec::default()
        },
    )
    .expect("4:4:4 conversion");
    assert_eq!(full.chroma_site(), None);
    let rgb = convert_image(
        &image,
        ConvertSpec {
            mode: Some("RGB"),
            ..ConvertSpec::default()
        },
    )
    .expect("RGB conversion");
    assert_eq!(rgb.chroma_site(), None);
}

#[test]
fn test_exif_does_not_ask_for_a_second_rotation() {
    for (name, upright, stored) in [
        ("orientation-6.png", (3u32, 4u32), (4u32, 3u32)),
        ("orientation-6.webp", (12, 16), (16, 12)),
    ] {
        let upright_image = open_fixture_bytes(name);
        assert_eq!(
            (
                upright_image.size(),
                upright_image.orientation(),
                exif_orientation(&upright_image.exif().expect("exif")),
            ),
            (upright, 6, Some(1)),
            "{name}"
        );
        let stored_image = open_fixture_with(name, false).expect("orientation kept");
        assert_eq!(
            (
                stored_image.size(),
                exif_orientation(&stored_image.exif().expect("exif"))
            ),
            (stored, Some(6)),
            "{name}"
        );
    }
}

#[test]
fn test_float_output() {
    for name in [
        "alpha-la8.png",
        "av2-yuv420p10.avif",
        "tiff-gray32f-ramp.tiff",
    ] {
        let image = open_fixture_bytes(name);
        let plain = image
            .convert(Target::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let floated = image
            .convert(Target {
                depth: Some(32),
                ..Target::default()
            })
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let plane = &plane_arcs(&floated)[0];
        assert!(floated.is_float(), "{name}");
        assert_eq!(floated.bit_depth(), 32, "{name}");
        assert_eq!(plane.bit_depth, 32, "{name}");
        assert_eq!(plane.sample(), SampleType::Float, "{name}");
        let white = if plain.is_float() {
            1.0_f32
        } else {
            ((1u64 << plain.bit_depth()) - 1) as f32
        };
        let plain_samples = image_samples(&plain);
        let float_samples = image_samples(&floated);
        assert_eq!(plain_samples.len(), float_samples.len(), "{name}");
        let max = max_abs_diff(
            &float_samples,
            &plain_samples
                .iter()
                .map(|&value| value / white)
                .collect::<Vec<_>>(),
        );
        assert!(max <= 1e-5, "{name}: max {max}");
    }
}

#[test]
fn test_lossy_webp_stays_yuv_and_converts_to_the_right_colours() {
    let expected_cicp = gambaran::core::color::Cicp {
        primaries: 2,
        transfer: 2,
        matrix: 6,
        full_range: false,
    };
    let black = open_fixture_bytes("lossy-1x1.webp");
    assert_eq!(black.mode(), "YUV");
    assert_eq!(black.cicp().expect("cicp"), Some(expected_cicp));
    let black_y = samples(&plane_arcs(&black)[0]);
    assert_eq!(black_y, vec![16.0]);
    let black_rgb = black.convert(Target::default()).expect("RGB conversion");
    assert_eq!(black_rgb.mode(), "RGB");
    assert_eq!(image_samples(&black_rgb), vec![0.0, 0.0, 0.0]);

    let alpha = open_fixture_bytes("webp-icc-alpha.webp");
    assert_eq!(alpha.mode(), "YUVA");
    assert_eq!(alpha.cicp().expect("cicp"), Some(expected_cicp));
    let alpha_planes = plane_arcs(&alpha);
    assert_eq!(alpha_planes.len(), 4);
    let alpha_plane = samples(&alpha_planes[3]);
    assert_eq!((alpha_planes[3].height, alpha_planes[3].width), (16, 16));
    assert!(alpha_plane.iter().all(|&value| value == 128.0));
    let rgba = alpha.convert(Target::default()).expect("RGBA conversion");
    assert_eq!(rgba.mode(), "RGBA");
    let rgba_samples = image_samples(&rgba);
    assert_eq!(rgba_samples.len(), 16 * 16 * 4);
    assert!(
        rgba_samples
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| pixel[3] == 128.0)
    );
}

#[test]
fn test_every_mode_from_every_kind_of_source() {
    for name in SOURCES {
        let source = open_fixture_bytes(name);
        for mode in MODES {
            let image = convert_image(
                &source,
                ConvertSpec {
                    mode: Some(mode),
                    ..ConvertSpec::default()
                },
            )
            .unwrap_or_else(|error| panic!("{name} -> {mode}: {error}"));
            let expected = if *mode == "L" && matches!(source.bit_depth(), 10 | 12 | 16) {
                "I;16"
            } else {
                mode
            };
            assert_eq!(image.mode(), expected, "{name} -> {mode}");
            assert_eq!(image.size(), source.size(), "{name} -> {mode}");
            let full = (image.height(), image.width());
            let planes = plane_arcs(&image);
            if mode.starts_with("YUV") {
                assert_eq!(planes.len(), image.channels(), "{name} -> {mode}");
                for plane in &planes {
                    assert!(
                        plane.height <= full.0 && plane.width <= full.1,
                        "{name} -> {mode}"
                    );
                    assert_eq!(plane.channels, 1, "{name} -> {mode}");
                }
            } else {
                assert_eq!(planes.len(), 1, "{name} -> {mode}");
                let plane = &planes[0];
                assert_eq!((plane.height, plane.width), full, "{name} -> {mode}");
                assert_eq!(
                    plane.channels,
                    if image.channels() > 1 {
                        image.channels()
                    } else {
                        1
                    },
                    "{name} -> {mode}"
                );
            }
            let rgb = convert_image(
                &image,
                ConvertSpec {
                    mode: Some("RGB"),
                    ..ConvertSpec::default()
                },
            )
            .unwrap_or_else(|error| panic!("{name} -> {mode} -> RGB: {error}"));
            assert_eq!(rgb.size(), source.size(), "{name} -> {mode}");
        }
    }
}

#[test]
fn test_bit_depths() {
    let source = open_fixture_bytes("av2-yuv420p10.avif");
    for depth in [8u8, 10, 12, 16, 32] {
        let image = convert_image(
            &source,
            ConvertSpec {
                mode: Some("RGB"),
                bit_depth: Some(depth),
                ..ConvertSpec::default()
            },
        )
        .unwrap_or_else(|error| panic!("depth {depth}: {error}"));
        assert_eq!(image.bit_depth(), depth);
        let plane = &plane_arcs(&image)[0];
        let bytes_per_sample = if depth == 32 {
            4
        } else if depth > 8 {
            2
        } else {
            1
        };
        assert_eq!(
            plane.data.len(),
            (image.width() * image.height()) as usize * image.channels() * bytes_per_sample
        );
        if depth == 32 {
            assert!(image.is_float());
            assert_eq!(plane.sample(), SampleType::Float);
        } else {
            assert!(!image.is_float());
            assert_eq!(plane.sample(), SampleType::Integer);
        }
    }
}

#[test]
fn test_rgb_to_yuv_follows_the_equations() {
    let source = rgb_image(16, 8);
    let source_samples = image_samples(&source);
    for (matrix, kr, kb) in [("bt601", 0.299, 0.114), ("bt709", 0.2126, 0.0722)] {
        for full_range in [true, false] {
            let image = convert_image(
                &source,
                ConvertSpec {
                    mode: Some("YUV"),
                    matrix: Some(matrix),
                    full_range: Some(full_range),
                    ..ConvertSpec::default()
                },
            )
            .unwrap_or_else(|error| panic!("{matrix}/{full_range}: {error}"));
            let cicp = image
                .cicp()
                .expect("cicp reads")
                .unwrap_or_else(|| panic!("{matrix}: no cicp"));
            assert_eq!(image.subsampling(), Some("4:4:4"));
            assert_eq!(cicp.full_range, full_range);
            let planes = plane_arcs(&image);
            assert_eq!(planes.len(), 3);
            let plane_samples: Vec<Vec<f32>> = planes.iter().map(|plane| samples(plane)).collect();
            let scales = if full_range {
                [255.0, 255.0, 255.0]
            } else {
                [219.0, 224.0, 224.0]
            };
            let offsets = if full_range {
                [0.0, 128.0, 128.0]
            } else {
                [16.0, 128.0, 128.0]
            };
            for pixel in 0..16 * 8 {
                let red = f64::from(source_samples[pixel * 3]) / 255.0;
                let green = f64::from(source_samples[pixel * 3 + 1]) / 255.0;
                let blue = f64::from(source_samples[pixel * 3 + 2]) / 255.0;
                let luma = kr * red + (1.0 - kr - kb) * green + kb * blue;
                let channels = [
                    luma,
                    (blue - luma) / (2.0 - 2.0 * kb),
                    (red - luma) / (2.0 - 2.0 * kr),
                ];
                for plane in 0..3 {
                    let ideal =
                        (channels[plane] * scales[plane] + offsets[plane]).clamp(0.0, 255.0);
                    let actual = f64::from(plane_samples[plane][pixel]);
                    assert!(
                        (actual - ideal).abs() <= 1.5,
                        "{matrix}/{full_range} plane {plane} pixel {pixel}: {actual} vs {ideal}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_yuv_to_yuv_keeps_the_luma_and_changes_only_what_was_asked() {
    let source = convert_image(
        &rgb_image(16, 8),
        ConvertSpec {
            mode: Some("YUV"),
            subsampling: Some("4:2:0"),
            matrix: Some("bt709"),
            ..ConvertSpec::default()
        },
    )
    .expect("YUV conversion");
    assert_eq!(source.subsampling(), Some("4:2:0"));
    let deeper = convert_image(
        &source,
        ConvertSpec {
            mode: Some("YUV"),
            bit_depth: Some(10),
            ..ConvertSpec::default()
        },
    )
    .expect("10-bit conversion");
    let cicp = deeper.cicp().expect("cicp reads").expect("cicp");
    assert_eq!(deeper.subsampling(), Some("4:2:0"));
    assert_eq!(cicp.matrix, 1);
    assert_eq!(deeper.bit_depth(), 10);
    let source_y = samples(&plane_arcs(&source)[0]);
    let deep_y = samples(&plane_arcs(&deeper)[0]);
    assert_eq!(source_y.len(), deep_y.len());
    for (&value, &actual) in source_y.iter().zip(&deep_y) {
        let expected = (f64::from(value) * 1023.0 / 255.0).round() as f32;
        assert_eq!(actual, expected);
    }
    assert_eq!(source.chroma_site(), Some((0.5, 0.5)));
    assert_eq!(deeper.chroma_site(), Some((0.5, 0.5)));
    let wider = convert_image(
        &source,
        ConvertSpec {
            mode: Some("YUV"),
            subsampling: Some("4:4:4"),
            ..ConvertSpec::default()
        },
    )
    .expect("4:4:4 conversion");
    assert_eq!(samples(&plane_arcs(&wider)[0]), source_y);
    let shapes: Vec<(u32, u32)> = plane_arcs(&wider)
        .iter()
        .map(|plane| (plane.height, plane.width))
        .collect();
    assert_eq!(shapes, vec![(8, 16); 3]);
}

#[test]
fn test_odd_sizes_are_not_subsampled() {
    let image = convert_image(
        &rgb_image(15, 8),
        ConvertSpec {
            mode: Some("YUV"),
            subsampling: Some("4:2:0"),
            ..ConvertSpec::default()
        },
    )
    .expect("YUV conversion");
    assert_eq!(image.subsampling(), Some("4:4:4"));
    let shapes: Vec<(u32, u32)> = plane_arcs(&image)
        .iter()
        .map(|plane| (plane.height, plane.width))
        .collect();
    assert_eq!(shapes, vec![(8, 15); 3]);
}

#[test]
fn test_gray_and_cmyk_follow_pillow() {
    let source = rgb_image(16, 8);
    let source_samples = image_samples(&source);
    let weights = [0.299_f32, 0.587, 0.114];
    let gray = convert_image(
        &source,
        ConvertSpec {
            mode: Some("L"),
            weights: Some(weights),
            ..ConvertSpec::default()
        },
    )
    .expect("gray conversion");
    let gray_samples = image_samples(&gray);
    let floats = convert_image(
        &source,
        ConvertSpec {
            mode: Some("F"),
            weights: Some(weights),
            ..ConvertSpec::default()
        },
    )
    .expect("float gray conversion");
    let float_samples = image_samples(&floats);
    let cmyk = convert_image(
        &source,
        ConvertSpec {
            mode: Some("CMYK"),
            ..ConvertSpec::default()
        },
    )
    .expect("CMYK conversion");
    let cmyk_samples = image_samples(&cmyk);
    for pixel in 0..16 * 8 {
        let red = f64::from(source_samples[pixel * 3]);
        let green = f64::from(source_samples[pixel * 3 + 1]);
        let blue = f64::from(source_samples[pixel * 3 + 2]);
        let luma = 0.299 * red + 0.587 * green + 0.114 * blue;
        let gray_reference = luma.round() as f32;
        assert!((gray_samples[pixel] - gray_reference).abs() <= 1.0);
        let float_reference = (0.299 * red + 0.587 * green + 0.114 * blue) as f32;
        assert!((float_samples[pixel] * 255.0 - float_reference).abs() <= 0.01);
        let at = pixel * 4;
        assert_eq!(cmyk_samples[at], 255.0 - source_samples[pixel * 3]);
        assert_eq!(cmyk_samples[at + 1], 255.0 - source_samples[pixel * 3 + 1]);
        assert_eq!(cmyk_samples[at + 2], 255.0 - source_samples[pixel * 3 + 2]);
        assert_eq!(cmyk_samples[at + 3], 0.0);
    }
}

#[test]
fn test_conversions_do_not_bring_colour_back() {
    let gray = convert_image(
        &rgb_image(16, 8),
        ConvertSpec {
            mode: Some("L"),
            ..ConvertSpec::default()
        },
    )
    .expect("gray conversion");
    let rgb = convert_image(
        &gray,
        ConvertSpec {
            mode: Some("RGB"),
            ..ConvertSpec::default()
        },
    )
    .expect("RGB conversion");
    for pixel in image_samples(&rgb).as_chunks::<3>().0 {
        assert_eq!(pixel[0], pixel[1]);
        assert_eq!(pixel[0], pixel[2]);
    }
}

#[test]
fn test_a_profile_is_dropped_when_it_stops_describing_the_pixels() {
    let source = open_fixture_bytes("webp-icc.webp");
    let source_profile = source.icc_profile();
    assert!(source_profile.is_some());
    let rgb = convert_image(
        &source,
        ConvertSpec {
            mode: Some("RGB"),
            ..ConvertSpec::default()
        },
    )
    .expect("RGB conversion");
    assert_eq!(rgb.icc_profile(), source_profile);
    let gray = convert_image(
        &source,
        ConvertSpec {
            mode: Some("L"),
            ..ConvertSpec::default()
        },
    )
    .expect("gray conversion");
    assert!(gray.icc_profile().is_none());
    let cmyk = convert_image(
        &source,
        ConvertSpec {
            mode: Some("CMYK"),
            ..ConvertSpec::default()
        },
    )
    .expect("CMYK conversion");
    assert!(cmyk.icc_profile().is_none());
}

#[test]
fn test_conversions_that_are_refused() {
    let source = rgb_image(16, 8);
    assert_err_contains(
        convert_image(
            &source,
            ConvertSpec {
                mode: Some("P"),
                ..ConvertSpec::default()
            },
        ),
        "palette",
    );
    assert_err_contains(
        convert_image(
            &source,
            ConvertSpec {
                mode: Some("HSV"),
                ..ConvertSpec::default()
            },
        ),
        "unknown mode",
    );
    assert_err_contains(
        convert_image(
            &source,
            ConvertSpec {
                mode: Some("RGB"),
                bit_depth: Some(9),
                ..ConvertSpec::default()
            },
        ),
        "bit_depth",
    );
    assert_err_contains(
        convert_image(
            &source,
            ConvertSpec {
                mode: Some("F"),
                bit_depth: Some(8),
                ..ConvertSpec::default()
            },
        ),
        "float",
    );
    assert_err_contains(
        convert_image(
            &source,
            ConvertSpec {
                mode: Some("YUV"),
                bit_depth: Some(16),
                ..ConvertSpec::default()
            },
        ),
        "8, 10 or 12",
    );
    assert!(
        source
            .convert(Target {
                space: Some(Space::Yuv),
                depth: Some(16),
                ..Target::default()
            })
            .is_err()
    );
    assert_err_contains(
        convert_image(
            &source,
            ConvertSpec {
                mode: Some("RGB"),
                matrix: Some("bt709"),
                ..ConvertSpec::default()
            },
        ),
        "YUV only",
    );
    assert_err_contains(
        convert_image(
            &source,
            ConvertSpec {
                mode: Some("YUV"),
                subsampling: Some("4:1:1"),
                ..ConvertSpec::default()
            },
        ),
        "subsampling",
    );
    assert_err_contains(
        convert_image(
            &source,
            ConvertSpec {
                mode: Some("YUV"),
                matrix: Some("bt1886"),
                ..ConvertSpec::default()
            },
        ),
        "matrix",
    );
}

#[test]
fn test_32_bit_bitmaps_keep_red_and_blue_apart() {
    let depth24 = open_fixture_bytes("bmp-depth24.bmp");
    let expected = image_samples(&depth24);
    assert_eq!(&expected[..3], &[0.0, 0.0, 255.0]);
    assert_eq!(&expected[12..15], &[28.0, 0.0, 0.0]);
    for name in ["bmp-rgb32.bmp", "bmp-rgb32-v5.bmp"] {
        let image = open_fixture_bytes(name);
        assert_eq!(image.mode(), "RGB", "{name}");
        assert_eq!(image.size(), depth24.size(), "{name}");
        assert_eq!(image_samples(&image), expected, "{name}");
    }
}

#[test]
fn test_16_bit_png_samples_are_native_endian() {
    let image = open_fixture_bytes("alpha-rgba16.png");
    assert_eq!((image.mode(), image.bit_depth()), ("RGBA", 16));
    let values = image_samples(&image);
    let expected = [
        1000.0, 2000.0, 3000.0, 100.0, 4000.0, 5000.0, 6000.0, 200.0, 7000.0, 8000.0, 9000.0,
        300.0, 10000.0, 11000.0, 12000.0, 400.0,
    ];
    assert_eq!(&values[..16], &expected);
    assert!(values.iter().all(|&value| (0.0..=65535.0).contains(&value)));
    assert!(values.iter().any(|&value| value > 255.0));
    let their = open_fixture_bytes("alpha-rgba16.ff");
    assert_eq!(image_samples(&their)[..16], expected);
}

#[test]
fn test_the_thread_count_does_not_change_the_pixels() {
    let one = one_thread();
    let eight = NonZeroUsize::new(8).expect("eight threads");
    let all = OpenOptions::default().threads;
    for name in fixture_names() {
        let path = fixture_dir().join(&name);
        let a = pixels_of(&path, one);
        let b = pixels_of(&path, eight);
        let c = pixels_of(&path, all);
        assert!(a == b, "{name}: one and eight threads differ");
        assert!(a == c, "{name}: one and all threads differ");
    }
}

#[test]
fn test_a_thread_count_out_of_range_is_refused() {
    assert!(NonZeroUsize::new(0).is_none());
    assert_eq!(threads::MAX, 256);
    let with_257 = NonZeroUsize::new(257).expect("257 is non-zero");
    let error = open(
        Source::from_path(fixture("alpha-rgba8.png")),
        options(with_257),
    )
    .err()
    .expect("257 threads is refused");
    assert!(error.to_string().contains("threads"), "{error}");
}

#[test]
fn test_every_kind_of_source_resizes() {
    let mut names: Vec<&str> = SOURCES.to_vec();
    names.push("cicp-rgb8.avif");
    names.push("webp-icc.webp");
    for name in names {
        let source = open_fixture_bytes(name);
        for linear in [false, true] {
            let image = resize_image(&source, (12, 10), "lanczos3", linear)
                .unwrap_or_else(|error| panic!("{name}/{linear}: {error}"));
            assert_eq!(image.size(), (12, 10), "{name}/{linear}");
            let expected_mode = if source.mode() == "P" {
                if source.channels() == 4 {
                    "RGBA"
                } else {
                    "RGB"
                }
            } else {
                source.mode()
            };
            assert_eq!(image.mode(), expected_mode, "{name}/{linear}");
            assert_eq!(image.bit_depth(), source.bit_depth(), "{name}/{linear}");
            assert_eq!(image.icc_profile(), source.icc_profile(), "{name}/{linear}");
            let plane = &plane_arcs(&image)[0];
            assert_eq!((plane.height, plane.width), (10, 12), "{name}/{linear}");
        }
    }
}

#[test]
fn test_a_flat_colour_stays_flat_in_every_layout() {
    let source = solid_rgb_image(8, 8, [200, 90, 40]);
    for mode in MODES {
        for bit_depth in [8u8, 10, 12, 16, 32] {
            if (*mode == "F" && bit_depth != 32) || (mode.starts_with("YUV") && bit_depth > 12) {
                continue;
            }
            for linear in [false, true] {
                let converted = convert_image(
                    &source,
                    ConvertSpec {
                        mode: Some(mode),
                        bit_depth: Some(bit_depth),
                        subsampling: mode.starts_with("YUV").then_some("4:2:0"),
                        ..ConvertSpec::default()
                    },
                )
                .unwrap_or_else(|error| panic!("{mode}/{bit_depth}: {error}"));
                let resized = resize_image(&converted, (4, 4), "lanczos3", linear)
                    .unwrap_or_else(|error| panic!("{mode}/{bit_depth}/{linear}: {error}"));
                assert_eq!(
                    resized.mode(),
                    converted.mode(),
                    "{mode}/{bit_depth}/{linear}"
                );
                assert_eq!(
                    resized.bit_depth(),
                    bit_depth,
                    "{mode}/{bit_depth}/{linear}"
                );
                assert_eq!(
                    resized.subsampling(),
                    converted.subsampling(),
                    "{mode}/{bit_depth}/{linear}"
                );
                let expected_image = convert_image(
                    &converted,
                    ConvertSpec {
                        mode: Some("RGB"),
                        bit_depth: Some(8),
                        ..ConvertSpec::default()
                    },
                )
                .expect("converts to RGB");
                let expected = image_samples(&expected_image);
                let expected_pixel = [expected[0], expected[1], expected[2]];
                let got_image = convert_image(
                    &resized,
                    ConvertSpec {
                        mode: Some("RGB"),
                        bit_depth: Some(8),
                        ..ConvertSpec::default()
                    },
                )
                .expect("converts to RGB");
                for pixel in image_samples(&got_image).as_chunks::<3>().0 {
                    for channel in 0..3 {
                        assert!(
                            (pixel[channel] - expected_pixel[channel]).abs() <= 2.0,
                            "{mode}/{bit_depth}/{linear}: {pixel:?} vs {expected_pixel:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_resizing_follows_pillow() {
    let mut rng = Rng::new(0);
    let mut coarse = vec![0u8; 15 * 10 * 3];
    rng.fill(&mut coarse);
    let smooth = reference_resample_rgb(15, 10, &coarse, (150, 100), ReferenceKernel::Cubic);
    let image = image_of_rgb(150, 100, &smooth);
    for (name, kernel) in [
        ("nearest", ReferenceKernel::Nearest),
        ("linear", ReferenceKernel::Linear),
        ("catmull-rom", ReferenceKernel::Cubic),
        ("lanczos3", ReferenceKernel::Lanczos),
    ] {
        let resized = resize_image(&image, (50, 33), name, false)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let actual = u8_samples(&resized);
        let expected = reference_resample_rgb(150, 100, &smooth, (50, 33), kernel);
        assert_eq!(actual.len(), expected.len());
        let mean = actual
            .iter()
            .zip(&expected)
            .map(|(left, right)| (f64::from(*left) - f64::from(*right)).abs())
            .sum::<f64>()
            / actual.len() as f64;
        assert!(mean < 0.5, "{name}: mean difference {mean}");
    }
}

#[test]
fn test_every_kernel_works_on_every_sample_type_and_channel_count() {
    let mut rng = Rng::new(0);
    let mut pixels = vec![0u8; 32 * 24 * 4];
    rng.fill(&mut pixels);
    let source = image_of_rgba(32, 24, &pixels);
    for mode in ["L", "LA", "RGB", "RGBA"] {
        for bit_depth in [8u8, 12, 32] {
            let converted = convert_image(
                &source,
                ConvertSpec {
                    mode: Some(mode),
                    bit_depth: Some(bit_depth),
                    ..ConvertSpec::default()
                },
            )
            .unwrap_or_else(|error| panic!("{mode}/{bit_depth}: {error}"));
            for kernel in KERNELS {
                for size in [(11u32, 7u32), (47, 39)] {
                    let out =
                        resize_image(&converted, size, kernel, false).unwrap_or_else(|error| {
                            panic!("{mode}/{bit_depth}/{kernel}/{size:?}: {error}")
                        });
                    assert_eq!(out.size(), size, "{mode}/{bit_depth}/{kernel}");
                    assert_eq!(out.mode(), converted.mode(), "{mode}/{bit_depth}/{kernel}");
                    assert_eq!(out.bit_depth(), bit_depth, "{mode}/{bit_depth}/{kernel}");
                    let values = samples(&plane_arcs(&out)[0]);
                    assert!(
                        values.iter().all(|value| value.is_finite()),
                        "{mode}/{bit_depth}/{kernel}/{size:?}: non-finite"
                    );
                    let max = values.iter().cloned().fold(f32::MIN, f32::max);
                    assert!(
                        max > 0.0,
                        "{mode}/{bit_depth}/{kernel}/{size:?}: zero output"
                    );
                }
            }
        }
    }
}

#[test]
fn test_transparent_colour_does_not_bleed() {
    let mut pixels = vec![0u8; 16 * 16 * 4];
    for y in 0..16 {
        for x in 0..16 {
            let at = (y * 16 + x) * 4;
            if x < 8 {
                pixels[at..at + 4].copy_from_slice(&[255, 0, 0, 255]);
            } else {
                pixels[at..at + 4].copy_from_slice(&[0, 255, 0, 0]);
            }
        }
    }
    let image = image_of_rgba(16, 16, &pixels);
    let resized = resize_image(&image, (5, 5), "lanczos3", false).expect("resize");
    let values = image_samples(&resized);
    let mut visible = false;
    for pixel in values.as_chunks::<4>().0 {
        if pixel[3] > 8.0 {
            visible = true;
            assert_eq!(pixel[1], 0.0, "transparent green bled into {pixel:?}");
        }
    }
    assert!(visible, "some output pixels should remain visible");
}

#[test]
fn test_scale_and_odd_yuv_sizes() {
    let source = rgb_image(16, 8);
    let half =
        resize_scaled(&source, None, Some((0.5, 0.5)), "lanczos3", false).expect("half resize");
    assert_eq!(half.size(), (8, 4));
    let stretched = resize_scaled(&source, None, Some((2.0, 0.5)), "lanczos3", false)
        .expect("stretched resize");
    assert_eq!(stretched.size(), (32, 4));
    let yuv = convert_image(
        &source,
        ConvertSpec {
            mode: Some("YUV"),
            subsampling: Some("4:2:0"),
            ..ConvertSpec::default()
        },
    )
    .expect("YUV conversion");
    let even = resize_image(&yuv, (8, 4), "lanczos3", false).expect("even resize");
    assert_eq!(even.subsampling(), Some("4:2:0"));
    let odd = resize_image(&yuv, (7, 4), "lanczos3", false).expect("odd resize");
    assert_eq!(odd.subsampling(), Some("4:4:4"));
}

#[test]
fn test_thumbnail_fits_crops_and_never_enlarges() {
    let source = rgb_image(40, 20);
    assert_eq!(
        thumbnail_image(&source, (10, 10), "lanczos3", false, false)
            .expect("thumbnail")
            .size(),
        (10, 5)
    );
    assert_eq!(
        thumbnail_image(&source, (10, 10), "lanczos3", false, true)
            .expect("cropped thumbnail")
            .size(),
        (10, 10)
    );
    assert_eq!(
        thumbnail_image(&source, (100, 100), "lanczos3", false, false)
            .expect("thumbnail")
            .size(),
        (40, 20)
    );
    let yuv = convert_image(
        &source,
        ConvertSpec {
            mode: Some("YUV"),
            ..ConvertSpec::default()
        },
    )
    .expect("YUV conversion");
    let small = thumbnail_image(&yuv, (10, 10), "lanczos3", false, false).expect("YUV thumbnail");
    assert_eq!(small.mode(), "RGB");
    assert!(small.icc_profile().is_none());
}

#[test]
fn test_thumbnail_moves_other_colour_spaces_to_srgb() {
    let source = solid_rgb_image(32, 32, [200, 90, 40]);
    let wide = icc_builtin(&source, "display-p3", icc::Options::default()).expect("P3");
    let small = thumbnail_image(&wide, (8, 8), "lanczos3", false, false).expect("thumbnail");
    assert!(small.icc_profile().is_some());
    assert_ne!(small.icc_profile(), wide.icc_profile());
    for pixel in image_samples(&small).as_chunks::<3>().0 {
        for (channel, expected) in [200.0_f32, 90.0, 40.0].into_iter().enumerate() {
            assert!(
                (pixel[channel] - expected).abs() <= 2.0,
                "pixel {pixel:?} expected [200, 90, 40]"
            );
        }
    }
}

#[test]
fn test_icc_transform_follows_lcms() {
    let source = rgb_image(64, 64);
    for name in [
        "display-p3",
        "adobe-rgb",
        "bt2020",
        "prophoto",
        "gray",
        "srgb",
    ] {
        let profile = Profile::builtin(name).expect("builtin profile");
        let out = source
            .icc_transform(&profile, None, icc::Options::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(out.icc_profile().is_some(), "{name}");
        assert_eq!(
            out.mode(),
            if name == "gray" { "L" } else { "RGB" },
            "{name}"
        );
        let difference = reference_max_diff(&source, &profile);
        assert!(difference <= 4, "{name}: max difference {difference}");
    }
}

#[test]
fn test_icc_transform_reads_the_embedded_profile_and_keeps_alpha() {
    let source = open_fixture_bytes("alpha-rgba8.png");
    let wide = icc_builtin(&source, "prophoto", icc::Options::default()).expect("prophoto");
    let back = icc_builtin(&wide, "srgb", icc::Options::default()).expect("sRGB");
    let alpha_of = |image: &Image| -> Vec<f32> {
        image_samples(image)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[3])
            .collect()
    };
    assert_eq!(alpha_of(&wide), alpha_of(&source));
    let source_values = image_samples(&source);
    let back_values = image_samples(&back);
    assert_eq!(source_values.len(), back_values.len());
    let mean = source_values
        .iter()
        .zip(&back_values)
        .map(|(left, right)| f64::from((left - right).abs()))
        .sum::<f64>()
        / source_values.len() as f64;
    assert!(mean < 2.0, "mean round-trip difference {mean}");
}

#[test]
fn test_colour_codes_are_used_when_there_is_no_profile() {
    let source = open_fixture_bytes("tiff-gray32f-ramp.tiff");
    let out = icc_builtin(&source, "srgb", icc::Options::default()).expect("sRGB");
    assert_eq!((out.mode(), out.bit_depth()), ("RGB", 32));
    let source_mean = mean(&image_samples(&source));
    let out_mean = mean(&image_samples(&out));
    assert!(
        out_mean > source_mean + 0.05,
        "{out_mean} not above {source_mean}"
    );
}

#[test]
fn test_converting_to_float_does_not_make_values_linear() {
    let source = rgb_image(16, 8);
    let wide = convert_image(
        &source,
        ConvertSpec {
            mode: Some("RGB"),
            bit_depth: Some(32),
            ..ConvertSpec::default()
        },
    )
    .expect("float conversion");
    let expected: Vec<f32> = image_samples(&source)
        .into_iter()
        .map(|value| value / 255.0)
        .collect();
    let mapped = icc_builtin(&wide, "srgb", icc::Options::default()).expect("sRGB");
    let mapped_values = image_samples(&mapped);
    assert_eq!(mapped_values.len(), expected.len());
    let max = mapped_values
        .iter()
        .zip(&expected)
        .map(|(left, right)| f64::from((left - right).abs()))
        .fold(0.0_f64, f64::max);
    assert!(max < 0.01, "max difference {max}");

    let plain: Vec<f32> =
        image_samples(&resize_image(&source, (8, 8), "lanczos3", true).expect("plain resize"))
            .into_iter()
            .map(|value| value / 255.0)
            .collect();
    let resized: Vec<f32> =
        image_samples(&resize_image(&wide, (8, 8), "lanczos3", true).expect("float resize"))
            .into_iter()
            .map(|value| value.clamp(0.0, 1.0))
            .collect();
    assert_eq!(plain.len(), resized.len());
    let max = plain
        .iter()
        .zip(&resized)
        .map(|(left, right)| f64::from((left - right).abs()))
        .fold(0.0_f64, f64::max);
    assert!(max < 0.01, "resize max difference {max}");
}

#[test]
fn test_operations_that_are_refused() {
    let source = rgb_image(16, 8);
    assert_err_contains(
        resize_scaled(&source, None, None, "lanczos3", false),
        "size or scale",
    );
    assert_err_contains(
        resize_scaled(&source, Some((4, 4)), Some((2.0, 2.0)), "lanczos3", false),
        "size or scale",
    );
    assert_err_contains(resize_image(&source, (0, 4), "lanczos3", false), "side");
    assert_err_contains(
        resize_scaled(&source, None, Some((-1.0, -1.0)), "lanczos3", false),
        "above zero",
    );
    assert_err_contains(
        resize_image(&source, (4, 4), "no-such-kernel", false),
        "kernel",
    );
    assert_err_contains(Profile::builtin("rec601"), "unknown profile");
    assert_err_contains(
        Profile::read(Arc::from(b"not a profile".to_vec())),
        "colour transform",
    );
    assert_err_contains(intent_of("vivid"), "intent");
}

#[test]
fn test_profiles_can_be_read() {
    let p3 = Profile::builtin("display-p3").expect("display-p3");
    assert_eq!(p3.color_space(), DataColorSpace::Rgb);
    assert_eq!(p3.transfer(), Some(CurveView::Named("srgb")));
    assert_eq!(p3.description().as_deref(), Some("Display P3"));
    let primaries = p3.primaries().expect("primaries");
    approx_primaries(primaries, [(0.68, 0.32), (0.265, 0.69), (0.15, 0.06)], 2e-4);
    approx_pair(p3.white_point().expect("white"), (0.3127, 0.329), 2e-4);
    let prophoto = Profile::builtin("prophoto").expect("prophoto");
    approx_pair(
        prophoto.white_point().expect("white"),
        (0.3457, 0.3585),
        2e-4,
    );
    let gray = Profile::builtin("gray").expect("gray");
    assert_eq!(gray.color_space(), DataColorSpace::Gray);
    let reloaded = Profile::read(Arc::from(p3.bytes().to_vec())).expect("reads back");
    approx_primaries(reloaded.primaries().expect("primaries"), primaries, 1e-6);
    assert_eq!(reloaded.bytes().as_ref(), p3.bytes().as_ref());
    let cloned = p3.clone();
    assert_eq!(cloned.bytes().as_ref(), p3.bytes().as_ref());
}

#[test]
fn test_a_profile_built_from_its_parts_follows_lcms() {
    let primaries = [(0.68, 0.32), (0.265, 0.69), (0.15, 0.06)];
    let srgb_terms: Vec<f32> = [2.4_f64, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045]
        .into_iter()
        .map(|value| value as f32)
        .collect();
    let transfers = [
        ("gamma 1.0", CurveSpec::Gamma(1.0)),
        ("gamma 2.2", CurveSpec::Gamma(2.2)),
        ("linear", CurveSpec::Name("linear".to_owned())),
        ("bt709", CurveSpec::Name("bt709".to_owned())),
        ("terms", CurveSpec::Table(srgb_terms)),
    ];
    for (label, transfer) in transfers {
        let profile = Profile::rgb(
            PrimariesSpec::Pairs(primaries),
            None,
            Some(transfer),
            None,
            Some("mine".to_owned()),
            None,
        )
        .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(profile.description().as_deref(), Some("mine"), "{label}");
        approx_primaries(profile.primaries().expect("primaries"), primaries, 2e-4);
        approx_pair(profile.white_point().expect("white"), (0.3127, 0.329), 2e-4);
        let difference = reference_max_diff(&rgb_image(64, 64), &profile);
        assert!(difference <= 4, "{label}: max difference {difference}");
    }
}

#[test]
fn test_replacing_a_part_changes_the_pixels() {
    let source = rgb_image(64, 64);
    let srgb = Profile::builtin("srgb").expect("sRGB");
    let flat = srgb
        .replace(Parts {
            transfer: Some(CurveSpec::Gamma(1.0)),
            ..Parts::default()
        })
        .expect("linear transfer");
    match flat.transfer() {
        Some(CurveView::Gamma(gamma)) => approx(gamma, 1.0, 1e-4),
        other => panic!("unexpected transfer {other:?}"),
    }
    approx_primaries(
        flat.primaries().expect("primaries"),
        srgb.primaries().expect("primaries"),
        1e-4,
    );
    let flat_output = source
        .icc_transform(&flat, None, icc::Options::default())
        .expect("flat transform");
    let source_mean = mean(&image_samples(&source));
    let flat_mean = mean(&image_samples(&flat_output));
    assert!(
        flat_mean < source_mean - 20.0,
        "{flat_mean} vs {source_mean}"
    );

    let wide = srgb
        .replace(Parts {
            primaries: Some(PrimariesSpec::Named("bt2020".to_owned())),
            ..Parts::default()
        })
        .expect("wide primaries");
    let bt2020 = Profile::builtin("bt2020").expect("bt2020");
    approx_primaries(
        wide.primaries().expect("wide primaries"),
        bt2020.primaries().expect("bt2020 primaries"),
        2e-4,
    );
    assert_eq!(wide.transfer(), srgb.transfer());

    let warm = srgb
        .replace(Parts {
            white_point: Some(WhitePointSpec::Named("d50".to_owned())),
            ..Parts::default()
        })
        .expect("warm white");
    approx_pair(warm.white_point().expect("white"), (0.3457, 0.3585), 2e-4);
    approx_primaries(
        warm.primaries().expect("warm primaries"),
        srgb.primaries().expect("primaries"),
        2e-4,
    );
    let difference = reference_max_diff(&source, &warm);
    assert!(difference <= 4, "warm max difference {difference}");

    let table_values: Vec<f32> = (0..256)
        .map(|value| {
            let normalized = f64::from(value) / 255.0;
            (normalized * normalized) as f32
        })
        .collect();
    let table = srgb
        .replace(Parts {
            transfer: Some(CurveSpec::Table(table_values)),
            ..Parts::default()
        })
        .expect("table transfer");
    match table.transfer() {
        Some(CurveView::Table(values)) => assert_eq!(values.len(), 256),
        other => panic!("unexpected table {other:?}"),
    }
    let difference = reference_max_diff(&source, &table);
    assert!(difference <= 4, "table max difference {difference}");
}

#[test]
fn test_gray_profiles_from_parts() {
    let profile =
        Profile::gray(Some(CurveSpec::Gamma(1.8)), None, None, None).expect("gray profile");
    assert_eq!(profile.color_space(), DataColorSpace::Gray);
    match profile.transfer() {
        Some(CurveView::Gamma(gamma)) => approx(gamma, 1.8, 1e-4),
        other => panic!("unexpected transfer {other:?}"),
    }
    assert!(profile.primaries().is_none());
    let out = rgb_image(16, 8)
        .icc_transform(&profile, None, icc::Options::default())
        .expect("gray transform");
    assert_eq!(out.mode(), "L");
    let default_gray = Profile::gray(None, None, None, None).expect("default gray");
    let difference = reference_max_diff(&rgb_image(64, 64), &default_gray);
    assert!(difference <= 4, "gray max difference {difference}");
}

#[test]
fn test_a_profile_can_be_assigned_without_converting() {
    let source = rgb_image(16, 8);
    let p3 = Profile::builtin("display-p3").expect("display-p3");
    let tagged = source.with_profile(Some(&p3)).expect("tagged");
    assert_eq!(plane_arcs(&tagged)[0].data, plane_arcs(&source)[0].data);
    assert_eq!(
        tagged
            .profile()
            .expect("profile reads")
            .expect("present")
            .description()
            .as_deref(),
        Some("Display P3")
    );
    let transformed = icc_builtin(&tagged, "srgb", icc::Options::default()).expect("transform");
    assert_ne!(
        plane_arcs(&transformed)[0].data,
        plane_arcs(&source)[0].data
    );
    let stripped = tagged.with_profile(None).expect("stripped");
    assert!(stripped.profile().expect("profile reads").is_none());
    let srgb = Profile::builtin("srgb").expect("sRGB");
    let palette = open_fixture_bytes("png-palette256.png")
        .with_profile(Some(&srgb))
        .expect("tagged palette");
    assert_eq!(palette.mode(), "P");
    palette.load().expect("loads");
    assert!(palette.icc_profile().is_some());
    let gray = Profile::builtin("gray").expect("gray");
    assert_err_contains(source.with_profile(Some(&gray)), "another kind");
}

#[test]
fn test_profiles_that_are_refused() {
    assert_err_contains(
        Profile::rgb(
            PrimariesSpec::Named("rec601".to_owned()),
            None,
            None,
            None,
            None,
            None,
        ),
        "primaries",
    );
    assert_err_contains(
        Profile::rgb(
            PrimariesSpec::Pairs([(2.0, 1.0), (0.3, 0.6), (0.15, 0.06)]),
            None,
            None,
            None,
            None,
            None,
        ),
        "chromaticity",
    );
    let srgb = Profile::builtin("srgb").expect("sRGB");
    assert_err_contains(
        srgb.replace(Parts {
            transfer: Some(CurveSpec::Gamma(-1.0)),
            ..Parts::default()
        }),
        "gamma",
    );
    assert_err_contains(
        srgb.replace(Parts {
            transfer: Some(CurveSpec::Table(vec![1.0, 2.0])),
            ..Parts::default()
        }),
        "parametric terms",
    );
    assert_err_contains(
        srgb.replace(Parts {
            white_point: Some(WhitePointSpec::Named("d55".to_owned())),
            ..Parts::default()
        }),
        "white point",
    );
    let gray = Profile::builtin("gray").expect("gray");
    assert_err_contains(
        gray.replace(Parts {
            primaries: Some(PrimariesSpec::Named("srgb".to_owned())),
            ..Parts::default()
        }),
        "no primaries",
    );
}

#[test]
fn test_every_built_in_profile_is_a_target_and_a_source() {
    let source = convert_image(
        &solid_rgb_image(4, 4, [200, 90, 40]),
        ConvertSpec {
            mode: Some("RGB"),
            bit_depth: Some(16),
            ..ConvertSpec::default()
        },
    )
    .expect("16-bit RGB");
    for name in PROFILES {
        let there = icc_builtin(&source, name, icc::Options::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(there.profile().expect("profile reads").is_some(), "{name}");
        assert!(
            matches!(there.mode(), "RGB" | "L" | "I;16" | "LAB"),
            "{name}: {}",
            there.mode()
        );
        let back = icc_builtin(&there, "srgb", icc::Options::default())
            .unwrap_or_else(|error| panic!("{name} -> srgb: {error}"));
        if *name != "gray" {
            let a = image_samples(&source);
            let b = image_samples(&back);
            assert_eq!(a.len(), b.len(), "{name}");
            let max = a
                .iter()
                .zip(&b)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f32, f32::max);
            assert!(max < 1500.0, "{name}: max difference {max}");
        }
    }
}

#[test]
fn test_every_named_primaries() {
    let source = rgb_image(16, 8);
    for name in PRIMARIES {
        let profile = Profile::rgb(
            PrimariesSpec::Named((*name).to_owned()),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(profile.primaries().is_some(), "{name}");
        assert!(profile.white_point().is_some(), "{name}");
        let out = source
            .icc_transform(&profile, None, icc::Options::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(out.mode(), "RGB", "{name}");
    }
}

#[test]
fn test_every_named_transfer() {
    let source = rgb_image(16, 8);
    for name in TRANSFERS {
        let profile = Profile::rgb(
            PrimariesSpec::Named("bt2020".to_owned()),
            None,
            Some(CurveSpec::Name((*name).to_owned())),
            None,
            None,
            None,
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let cicp = profile.cicp().unwrap_or_else(|| panic!("{name}: no cicp"));
        assert_eq!(cicp.0, 9, "{name}");
        let reloaded = Profile::read(Arc::from(profile.bytes().to_vec())).expect("reads back");
        assert_eq!(reloaded.cicp(), Some(cicp), "{name}");
        let from = Profile::from_cicp(cicp.0, cicp.1)
            .unwrap_or_else(|error| panic!("{name}: from_cicp: {error}"));
        approx_primaries(
            from.primaries().expect("from cicp primaries"),
            profile.primaries().expect("profile primaries"),
            2e-4,
        );
        let out = source
            .icc_transform(&profile, None, icc::Options::default())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(out.mode(), "RGB", "{name}");
    }
}

#[test]
fn test_colour_codes_stay_only_while_they_are_true() {
    let srgb = Profile::builtin("srgb").expect("sRGB");
    assert_eq!(srgb.cicp(), Some((1, 13)));
    let pq = srgb
        .replace(Parts {
            transfer: Some(CurveSpec::Name("pq".to_owned())),
            ..Parts::default()
        })
        .expect("PQ");
    assert_eq!(pq.cicp(), Some((1, 16)));
    let wide = srgb
        .replace(Parts {
            primaries: Some(PrimariesSpec::Named("bt2020".to_owned())),
            ..Parts::default()
        })
        .expect("wide");
    assert_eq!(wide.cicp(), Some((9, 13)));
    let gamma = srgb
        .replace(Parts {
            transfer: Some(CurveSpec::Gamma(2.2)),
            ..Parts::default()
        })
        .expect("gamma");
    assert_eq!(gamma.cicp(), None);
    let warm = srgb
        .replace(Parts {
            white_point: Some(WhitePointSpec::Named("d50".to_owned())),
            ..Parts::default()
        })
        .expect("warm");
    assert_eq!(warm.cicp(), None);
    let adobe = Profile::rgb(
        PrimariesSpec::Named("adobe-rgb".to_owned()),
        None,
        None,
        None,
        None,
        None,
    )
    .expect("adobe");
    assert_eq!(adobe.cicp(), None);
}

#[test]
fn test_each_channel_can_have_its_own_curve() {
    let profile = Profile::rgb(
        PrimariesSpec::Named("srgb".to_owned()),
        None,
        None,
        Some([
            CurveSpec::Gamma(1.0),
            CurveSpec::Name("srgb".to_owned()),
            CurveSpec::Gamma(2.4),
        ]),
        None,
        None,
    )
    .expect("per-channel profile");
    assert_eq!(
        profile.transfers(),
        Some([
            CurveView::Gamma(1.0),
            CurveView::Named("srgb"),
            CurveView::Gamma(2.4)
        ])
    );
    assert!(profile.transfer().is_none());
    let source = solid_rgb_image(2, 2, [128, 128, 128]);
    let out = source
        .icc_transform(&profile, None, icc::Options::default())
        .expect("transform");
    let first = &image_samples(&out)[..3];
    let red = first[0].round() as i32;
    let green = first[1].round() as i32;
    let blue = first[2].round() as i32;
    assert!(red < blue, "red {red}, blue {blue}");
    assert!((green - 128).abs() <= 1, "green {green}");
    let difference = reference_max_diff(&rgb_image(64, 64), &profile);
    assert!(difference <= 4, "max difference {difference}");
}

#[test]
fn test_a_transform_is_reused_and_matches_icc_transform() {
    let srgb = Profile::builtin("srgb").expect("sRGB");
    let p3 = Profile::builtin("display-p3").expect("display-p3");
    let options = icc::Options {
        intent: RenderingIntent::Perceptual,
        ..icc::Options::default()
    };
    let transform = Transform::new(srgb.clone(), p3.clone(), options).expect("transform");
    for depth in [8u8, 10, 12, 16, 32] {
        for size in [(16u32, 8u32), (5, 3)] {
            let source = convert_image(
                &rgb_image(size.0, size.1),
                ConvertSpec {
                    mode: Some("RGBA"),
                    bit_depth: Some(depth),
                    ..ConvertSpec::default()
                },
            )
            .expect("RGBA source");
            let out = transform.apply(&source).expect("applies");
            let expected = source
                .icc_transform(&p3, Some(&srgb), options)
                .expect("direct transform");
            assert_eq!(
                plane_arcs(&out)[0].data,
                plane_arcs(&expected)[0].data,
                "depth {depth} size {size:?}"
            );
            assert_eq!(
                out.icc_profile(),
                Some(Arc::clone(transform.target().bytes())),
                "depth {depth} size {size:?}"
            );
        }
    }
    assert_eq!(
        transform.source().description().as_deref(),
        Some("sRGB IEC61966-2.1")
    );
}

#[test]
fn test_a_transform_ignores_what_the_image_says() {
    let tagged = rgb_image(16, 8)
        .with_profile(Some(&Profile::builtin("display-p3").expect("display-p3")))
        .expect("tagged");
    let srgb = Profile::builtin("srgb").expect("sRGB");
    let identity = Transform::new(srgb.clone(), srgb.clone(), icc::Options::default())
        .expect("identity transform");
    let out = identity.apply(&tagged).expect("apply");
    let a = image_samples(&out);
    let b = image_samples(&tagged);
    assert_eq!(a.len(), b.len());
    let max = a
        .iter()
        .zip(&b)
        .map(|(left, right)| (left.round() as i32 - right.round() as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(max <= 1, "max difference {max}");
    let gray = Profile::builtin("gray").expect("gray");
    let transform = Transform::new(gray, srgb, icc::Options::default()).expect("transform");
    assert_err_contains(transform.apply(&tagged), "are not");
}

#[test]
fn test_every_option() {
    let source = rgb_image(16, 8);
    let srgb = Profile::builtin("srgb").expect("sRGB");
    let base = icc::Options::default();
    let flags = [
        (
            base.high_precision,
            base.fixed_point,
            base.use_cicp,
            base.extended_range,
        ),
        (true, false, false, true),
    ];
    for intent in ["perceptual", "relative", "saturation", "absolute"] {
        for interpolation in ["linear", "tetrahedral", "pyramid", "prism"] {
            for (high_precision, fixed_point, use_cicp, extended_range) in flags {
                let options = icc_options(
                    intent,
                    interpolation,
                    true,
                    high_precision,
                    fixed_point,
                    use_cicp,
                    extended_range,
                )
                .expect("options");
                let transform =
                    Transform::new(srgb.clone(), srgb.clone(), options).expect("transform");
                let out = transform.apply(&source).expect("apply");
                let a = image_samples(&out);
                let b = image_samples(&source);
                assert_eq!(a.len(), b.len());
                let max = a
                    .iter()
                    .zip(&b)
                    .map(|(left, right)| (left.round() as i32 - right.round() as i32).abs())
                    .max()
                    .unwrap_or(0);
                assert!(
                    max <= 2,
                    "{intent}/{interpolation}/{high_precision}/{fixed_point}/{use_cicp}/{extended_range}: {max}"
                );
            }
        }
    }
}

#[test]
fn test_lab_and_xyz_are_modes() {
    let source = image_of_rgba(2, 1, &[255, 255, 255, 9, 255, 0, 0, 200]);
    let lab = icc_builtin(&source, "lab", icc::Options::default()).expect("lab");
    assert_eq!(lab.mode(), "LABA");
    assert!(lab.has_alpha());
    let values = image_samples(&lab);
    let first: Vec<i32> = values[..4].iter().map(|&v| v.round() as i32).collect();
    assert_eq!(first, vec![255, 128, 128, 9]);
    let expected = [138.0_f32, 209.0, 198.0, 200.0];
    for channel in 0..3 {
        assert!(
            (values[4 + channel] - expected[channel]).abs() <= 2.0,
            "channel {channel}"
        );
    }
    assert_eq!(values[7], 200.0);
    assert_eq!(
        resize_image(&lab, (1, 1), "lanczos3", true)
            .expect("resize")
            .mode(),
        "LABA"
    );
    assert_eq!(
        thumbnail_image(&lab, (1, 1), "lanczos3", false, false)
            .expect("thumbnail")
            .mode(),
        "RGBA"
    );
    assert_err_contains(
        convert_image(
            &lab,
            ConvertSpec {
                mode: Some("RGB"),
                ..ConvertSpec::default()
            },
        ),
        "icc_transform",
    );
    let stripped = lab.with_profile(None).expect("stripped");
    assert_err_contains(
        icc_builtin(&stripped, "srgb", icc::Options::default()),
        "input_profile",
    );
}

#[test]
fn test_xyz_round_trip() {
    let Some(xyz) = system_profile("Generic XYZ Profile.icc") else {
        return;
    };
    let source = convert_image(
        &rgb_image(64, 64),
        ConvertSpec {
            mode: Some("RGB"),
            bit_depth: Some(16),
            ..ConvertSpec::default()
        },
    )
    .expect("16-bit RGB");
    let there = source
        .icc_transform(&xyz, None, icc::Options::default())
        .expect("into XYZ");
    assert_eq!(there.mode(), "XYZ");
    let srgb = Profile::builtin("srgb").expect("sRGB");
    let back = there
        .icc_transform(&srgb, None, icc::Options::default())
        .expect("back to sRGB");
    let a = image_samples(&source);
    let b = image_samples(&back);
    assert_eq!(a.len(), b.len());
    let max = a
        .iter()
        .zip(&b)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    assert!(max < 300.0, "max difference {max}");
}

#[test]
fn test_black_point_compensation_follows_lcms() {
    let Some(cmyk) = system_profile("Generic CMYK Profile.icc") else {
        return;
    };
    let srgb = Profile::builtin("srgb").expect("sRGB");
    let mut ramp = Vec::with_capacity(256 * 3);
    for value in 0..=255u8 {
        ramp.extend_from_slice(&[value, value, value]);
    }
    let source = image_of_rgb(256, 1, &ramp);
    let source_samples = image_samples(&source);
    let mut ink_samples = Vec::new();
    for black_point_compensation in [false, true] {
        let options = icc::Options {
            black_point_compensation,
            ..icc::Options::default()
        };
        let inks = source
            .icc_transform(&cmyk, None, options)
            .expect("into CMYK");
        assert_eq!(inks.mode(), "CMYK");
        let back = inks
            .icc_transform(&srgb, None, options)
            .expect("back to sRGB");
        assert_eq!(back.mode(), "RGB");
        let back_samples = image_samples(&back);
        assert_eq!(source_samples.len(), back_samples.len());
        let max = source_samples
            .iter()
            .zip(&back_samples)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0_f32, f32::max);
        let limit = if black_point_compensation { 10.0 } else { 16.0 };
        assert!(
            max <= limit,
            "bpc {black_point_compensation}: max round-trip difference {max}"
        );
        ink_samples.push(image_samples(&inks));
    }
    assert_ne!(
        ink_samples[0], ink_samples[1],
        "black point compensation changed nothing"
    );
}

#[test]
fn test_pairs_moxcms_cannot_join_meet_in_the_middle() {
    let Some(cmyk) = system_profile("Generic CMYK Profile.icc") else {
        return;
    };
    let inks = rgb_image(16, 8)
        .icc_transform(&cmyk, None, icc::Options::default())
        .expect("into CMYK");
    let gray = Profile::builtin("gray").expect("gray");
    let lab = Profile::builtin("lab").expect("lab");
    for (target, expected_mode) in [(&gray, "L"), (&cmyk, "CMYK"), (&lab, "LAB")] {
        for black_point_compensation in [false, true] {
            let options = icc::Options {
                black_point_compensation,
                ..icc::Options::default()
            };
            let out = inks
                .icc_transform(target, None, options)
                .unwrap_or_else(|error| {
                    panic!("{expected_mode}/{black_point_compensation}: {error}")
                });
            assert_eq!(out.mode(), expected_mode);
        }
    }
    let source_gray = convert_image(
        &rgb_image(16, 8),
        ConvertSpec {
            mode: Some("L"),
            ..ConvertSpec::default()
        },
    )
    .expect("gray");
    let out = source_gray
        .icc_transform(&cmyk, None, icc::Options::default())
        .expect("gray into CMYK");
    assert_eq!(out.mode(), "CMYK");
}

#[test]
fn test_hasalpha() {
    let source = rgb_image(16, 8);
    assert!(!source.has_alpha());
    for mode in MODES {
        let converted = convert_image(
            &source,
            ConvertSpec {
                mode: Some(mode),
                ..ConvertSpec::default()
            },
        )
        .unwrap_or_else(|error| panic!("{mode}: {error}"));
        assert_eq!(converted.has_alpha(), mode.ends_with('A'), "{mode}");
    }
    assert!(open_fixture_bytes("alpha-rgba8.png").has_alpha());
}

#[test]
fn test_cmyk_without_a_profile_needs_one_named() {
    let source = open_fixture_bytes("tiff-cmyk8.tiff");
    assert_err_contains(
        icc_builtin(&source, "srgb", icc::Options::default()),
        "input_profile",
    );
}

#[test]
fn test_bytes_and_paths_give_the_same_pixels() {
    let path = fixture("avif-yuv420p.avif");
    let bytes = fs::read(&path).expect("fixture readable");
    let from_bytes = open_bytes(bytes).expect("bytes open");
    let from_path = open_path(&path).expect("path open");
    assert_eq!(
        from_bytes.tobytes().expect("bytes"),
        from_path.tobytes().expect("bytes")
    );
}

#[test]
fn test_high_bit_depth_is_16_bit_with_the_value_low() {
    let image = open_fixture_bytes("heic-yuv420p12.heic");
    assert_eq!((image.mode(), image.bit_depth()), ("YUV", 12));
    let plane = &plane_arcs(&image)[0];
    assert_eq!(plane.bit_depth, 12);
    assert_eq!(plane.sample(), SampleType::Integer);
    assert_eq!(plane.data.len(), (plane.width * plane.height) as usize * 2);
    let values = samples(plane);
    let max = values.iter().cloned().fold(f32::MIN, f32::max);
    assert!(max > 255.0 && max < 4096.0, "max sample {max}");
}

#[test]
fn test_animation_frames() {
    let image = open_fixture_bytes("animation.avif");
    assert!(image.is_animated());
    assert_eq!(
        image.convert(Target::default()).expect("convert").mode(),
        "RGBA"
    );
    let frames = image.n_frames();
    let durations: Vec<Option<f64>> = (0..frames)
        .map(|index| image.frame(index).expect("frame").duration())
        .collect();
    assert_eq!(durations.len(), 4);
    for (got, expected) in durations
        .into_iter()
        .map(|value| value.expect("duration"))
        .zip([0.08_f64, 0.17, 0.11, 0.24])
    {
        assert!((got - expected).abs() < 1e-6, "{got} vs {expected}");
    }
    let last = image
        .frame(frames - 1)
        .expect("last frame")
        .tobytes()
        .expect("bytes");
    assert_ne!(last, image.tobytes().expect("bytes"));
    assert_eq!(
        image
            .frame(0)
            .expect("first frame")
            .tobytes()
            .expect("bytes"),
        image.tobytes().expect("bytes")
    );
    assert_err_contains(image.frame(frames), "frame");
}

#[test]
fn test_orientation_can_be_left_alone() {
    assert_eq!(
        open_fixture_bytes("orientation-heic-rot-90.heic").size(),
        (3, 4)
    );
    assert_eq!(
        open_fixture_with("orientation-heic-rot-90.heic", false)
            .expect("stored orientation")
            .size(),
        (4, 3)
    );
}

#[test]
fn test_rotated_lossy_webp_keeps_its_alpha_plane() {
    let original = fs::read(fixture("webp-icc-alpha.webp")).expect("fixture readable");
    let rotated = webp_with_exif_orientation(&original, 6);
    let image = open_bytes(rotated).expect("webp opens");
    assert_eq!((image.mode(), image.size()), ("YUVA", (16, 16)));
    assert_eq!(image.orientation(), 6);
    assert_eq!(exif_orientation(&image.exif().expect("exif")), Some(1));
    let planes = plane_arcs(&image);
    assert_eq!(planes.len(), 4);
    let alpha = samples(&planes[3]);
    assert_eq!(alpha.len(), 16 * 16);
    assert!(alpha.iter().all(|&value| value == 128.0));
}

#[test]
fn test_errors() {
    assert!(open_path(&fixture("does-not-exist.png")).is_err());
    assert!(open_bytes(b"not an image at all".to_vec()).is_err());
}

#[test]
fn test_jpeg_density_from_the_jfif_header() {
    let original = fs::read(fixture("lossless-gray.jpg")).expect("fixture readable");
    assert_eq!(&original[2..4], &[0xff, 0xe0]);
    assert_eq!(&original[6..11], b"JFIF\0");
    for (unit, expected) in [(1u8, Some(300.0_f64)), (2, Some(300.0 * 2.54)), (0, None)] {
        let mut data = original.clone();
        data[13] = unit;
        data[14..16].copy_from_slice(&300u16.to_be_bytes());
        data[16..18].copy_from_slice(&300u16.to_be_bytes());
        let image = open_bytes(data).expect("jpeg probes");
        match expected {
            Some(dpi) => {
                let (across, down) = image.dpi().expect("dpi");
                assert!(
                    (across - dpi).abs() < 1e-6,
                    "unit {unit}: {across} vs {dpi}"
                );
                assert!((down - dpi).abs() < 1e-6, "unit {unit}: {down} vs {dpi}");
            }
            None => assert!(image.dpi().is_none(), "unit {unit}"),
        }
    }
}
