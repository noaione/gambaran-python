use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gambaran::convert::{Layout, Space};
use gambaran::core::decoder::Source;
use gambaran::core::raster::Raster;
use gambaran::{Image, OpenOptions, open};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn options() -> OpenOptions {
    OpenOptions {
        threads: NonZeroUsize::new(1).expect("one thread"),
        ..OpenOptions::default()
    }
}

fn single_plane(image: &Image) -> (Layout, Arc<Raster>) {
    let (layout, planes, _) = image.plane_handles().expect("the image decodes");
    assert_eq!(planes.len(), 1, "the image is one plane");
    (layout, Arc::clone(&planes[0]))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PngMode {
    Rgb,
    Gray,
    Palette,
}

impl PngMode {
    fn channels(self) -> usize {
        match self {
            Self::Rgb => 3,
            Self::Gray | Self::Palette => 1,
        }
    }

    fn color_type(self) -> u8 {
        match self {
            Self::Rgb => 2,
            Self::Gray => 0,
            Self::Palette => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Rgb => "RGB",
            Self::Gray => "L",
            Self::Palette => "P",
        }
    }
}

fn noise(length: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..length)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u8
        })
        .collect()
}

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut checked = Vec::with_capacity(4 + data.len());
    checked.extend_from_slice(kind);
    checked.extend_from_slice(data);
    out.extend_from_slice(&crc32(&checked).to_be_bytes());
    out
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    if data.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
    } else {
        let mut chunks = data.chunks(65_535).peekable();
        while let Some(part) = chunks.next() {
            let last = chunks.peek().is_none();
            out.push(u8::from(last));
            let length = part.len() as u16;
            out.extend_from_slice(&length.to_le_bytes());
            out.extend_from_slice(&(!length).to_le_bytes());
            out.extend_from_slice(part);
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn build_png(width: u32, height: u32, mode: PngMode, samples: &[u8]) -> Vec<u8> {
    let row_bytes = width as usize * mode.channels();
    assert_eq!(samples.len(), row_bytes * height as usize, "sample count");
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&samples[y * row_bytes..(y + 1) * row_bytes]);
    }
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.push(8);
    header.push(mode.color_type());
    header.extend_from_slice(&[0, 0, 0]);
    out.extend_from_slice(&chunk(b"IHDR", &header));
    if mode == PngMode::Palette {
        let mut table = Vec::with_capacity(256 * 3);
        for index in 0..256u32 {
            table.push(index as u8);
            table.push((index * 3) as u8);
            table.push((index * 7) as u8);
        }
        out.extend_from_slice(&chunk(b"PLTE", &table));
    }
    let idat = zlib_stored(&raw);
    out.extend_from_slice(&chunk(b"IDAT", &idat));
    out.extend_from_slice(&chunk(b"IEND", &[]));
    out
}

#[test]
#[cfg(feature = "png")]
fn truncated_png() {
    for mode in [PngMode::Rgb, PngMode::Gray, PngMode::Palette] {
        let (width, height) = (300u32, 400u32);
        let original = noise(width as usize * height as usize * mode.channels(), 1);
        let data = build_png(width, height, mode, &original);
        let cut = data[..data.len() / 2].to_vec();

        let error =
            open(Source::from_bytes(cut.clone()), options()).and_then(|image| image.tobytes());
        assert!(
            error.is_err(),
            "{mode:?}: a cut png decoded without an error"
        );

        let image = open(
            Source::from_bytes(cut),
            OpenOptions {
                allow_truncated: true,
                ..options()
            },
        )
        .unwrap_or_else(|error| panic!("{mode:?}: truncated png does not open: {error}"));
        assert_eq!(image.mode(), mode.name(), "{mode:?}: mode");
        let (layout, plane) = single_plane(&image);
        assert_eq!(layout.depth, 8, "{mode:?}: depth");
        if mode == PngMode::Palette {
            assert_eq!(layout.space, Space::Palette, "{mode:?}: space");
        }
        assert_eq!(
            (plane.width, plane.height, plane.channels),
            (width, height, mode.channels()),
            "{mode:?}: shape"
        );
        let row_bytes = width as usize * mode.channels();
        assert_eq!(
            plane.data.len(),
            row_bytes * height as usize,
            "{mode:?}: sample count"
        );
        assert_eq!(
            &plane.data[..row_bytes * 150],
            &original[..row_bytes * 150],
            "{mode:?}: surviving rows"
        );
        let tail = &plane.data[row_bytes * (height as usize - 100)..];
        assert!(
            tail.iter().all(|&sample| sample == 0),
            "{mode:?}: the missing tail is zero"
        );
    }
}

#[test]
#[cfg(feature = "png")]
fn max_pixels() {
    let data = build_png(30, 40, PngMode::Rgb, &noise(30 * 40 * 3, 2));
    let image = open(
        Source::from_bytes(data.clone()),
        OpenOptions {
            max_pixels: Some(1200),
            ..options()
        },
    )
    .expect("1200 pixels fit a 30x40 page");
    assert_eq!(image.size(), (30, 40));
    let Err(error) = open(
        Source::from_bytes(data),
        OpenOptions {
            max_pixels: Some(1199),
            ..options()
        },
    ) else {
        panic!("1199 pixels refuse a 30x40 page");
    };
    assert!(
        error.to_string().contains("max_pixels"),
        "unexpected error: {error}"
    );
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("gambaran-limits-{}-{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("a temporary directory is made");
        Self(path)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const RAW: &[&str] = &[
    "alpha-rgba16.ff",
    "pnm-p6.ppm",
    "pnm-p5-16.pgm",
    "bmp-depth24.bmp",
    "tga-rgb24.tga",
];

struct Rows {
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    data: Vec<u8>,
}

impl Rows {
    fn of(image: &Image) -> Self {
        let (_, plane) = single_plane(image);
        Self {
            width: plane.width as usize,
            height: plane.height as usize,
            channels: plane.channels,
            sample_bytes: usize::from(plane.bit_depth.div_ceil(8)),
            data: plane.data.clone(),
        }
    }

    fn row_bytes(&self) -> usize {
        self.width * self.channels * self.sample_bytes
    }

    fn row(&self, index: usize) -> &[u8] {
        let stride = self.row_bytes();
        &self.data[index * stride..(index + 1) * stride]
    }
}

#[test]
#[cfg(all(
    feature = "farbfeld",
    feature = "pnm",
    feature = "bmp",
    feature = "tga"
))]
fn truncated_raw() {
    for name in RAW {
        let data = std::fs::read(fixture(name)).expect("the fixture is read");
        let temp = TempDir::new(name);
        let whole_path = temp.join(name);
        let cut_path = temp.join(&format!("cut-{name}"));
        std::fs::write(&whole_path, &data).expect("the whole file is written");
        std::fs::write(&cut_path, &data[..data.len() * 2 / 3]).expect("the cut file is written");

        let whole_image = open(Source::from_path(&whole_path), options())
            .unwrap_or_else(|error| panic!("{name}: whole file: {error}"));
        let whole = Rows::of(&whole_image);

        let error = open(Source::from_path(&cut_path), options()).and_then(|image| image.tobytes());
        assert!(error.is_err(), "{name}: a cut raw file decoded");

        let out_image = open(
            Source::from_path(&cut_path),
            OpenOptions {
                allow_truncated: true,
                ..options()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: cut file: {error}"));
        let out = Rows::of(&out_image);
        assert_eq!(
            (
                out.width,
                out.height,
                out.channels,
                out.sample_bytes,
                out.data.len()
            ),
            (
                whole.width,
                whole.height,
                whole.channels,
                whole.sample_bytes,
                whole.data.len()
            ),
            "{name}: shape"
        );

        let kept: Vec<bool> = (0..out.height)
            .map(|row| out.row(row).iter().any(|&byte| byte != 0))
            .collect();
        let kept_count = kept.iter().filter(|&&kept| kept).count();
        assert!(
            kept_count > 0 && kept_count < out.height,
            "{name}: kept rows {kept_count} of {}",
            out.height
        );
        let same: Vec<bool> = (0..out.height)
            .map(|row| out.row(row) == whole.row(row))
            .collect();
        let same_kept = (0..out.height)
            .filter(|&row| kept[row] && same[row])
            .count();
        let different_kept = (0..out.height)
            .filter(|&row| kept[row] && !same[row])
            .count();
        assert!(
            same_kept >= kept_count.saturating_sub(1),
            "{name}: only {same_kept} of {kept_count} surviving rows match"
        );
        assert!(
            different_kept <= 1,
            "{name}: {different_kept} surviving rows differ"
        );
    }
}
