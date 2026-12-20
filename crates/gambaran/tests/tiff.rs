#![cfg(feature = "tiff")]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gambaran::convert::{Layout, Space};
use gambaran::core::decoder::Source;
use gambaran::core::pixel::SampleType;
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

fn open_fixture(name: &str) -> Image {
    open(Source::from_path(fixture(name)), options())
        .unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn single_plane(image: &Image) -> (Layout, Arc<Raster>) {
    let (layout, planes, _) = image.plane_handles().expect("the image decodes");
    assert_eq!(planes.len(), 1, "the image is one plane");
    (layout, Arc::clone(&planes[0]))
}

fn samples(name: &str, page: usize) -> (Layout, Arc<Raster>) {
    let image = open_fixture(&format!("tiff-plain-{name}.tiff"));
    let page = image
        .frame(page)
        .unwrap_or_else(|error| panic!("{name} page {page}: {error}"));
    single_plane(&page)
}

fn floats(raster: &Raster) -> Vec<f32> {
    let (words, rest) = raster.data.as_chunks::<4>();
    assert!(rest.is_empty(), "float samples are whole words");
    words.iter().map(|&word| f32::from_ne_bytes(word)).collect()
}

fn dtype_of(raster: &Raster) -> (bool, bool, u8) {
    (raster.float, raster.signed, raster.bit_depth)
}

fn assert_same_samples(got: &(Layout, Arc<Raster>), want: &(Layout, Arc<Raster>), context: &str) {
    assert_eq!(dtype_of(&got.1), dtype_of(&want.1), "{context}: dtype");
    assert_eq!(
        (got.1.width, got.1.height, got.1.channels),
        (want.1.width, want.1.height, want.1.channels),
        "{context}: shape"
    );
    if got.1.float {
        let left = floats(&got.1);
        let right = floats(&want.1);
        assert_eq!(left.len(), right.len(), "{context}: sample count");
        for (index, (a, b)) in left.iter().zip(&right).enumerate() {
            assert!(
                a == b || (a.is_nan() && b.is_nan()),
                "{context}: sample {index}: {a} != {b}"
            );
        }
    } else {
        assert_eq!(got.1.data, want.1.data, "{context}: samples");
    }
}

fn tiff_long(data: &[u8], tag: u16) -> Option<u32> {
    if data.len() < 8 || &data[..2] != b"II" {
        return None;
    }
    let ifd = u32::from_le_bytes(data[4..8].try_into().ok()?) as usize;
    let count = u16::from_le_bytes(data.get(ifd..ifd + 2)?.try_into().ok()?) as usize;
    (0..count).find_map(|index| {
        let at = ifd + 2 + index * 12;
        let entry = data.get(at..at + 12)?;
        let kind = u16::from_le_bytes(entry[0..2].try_into().ok()?);
        if kind != tag {
            return None;
        }
        Some(u32::from_le_bytes(entry[8..12].try_into().ok()?))
    })
}

#[test]
fn rewritten_pages_match_their_source() {
    let pairs = [
        ("gray-reversed", "gray"),
        ("gray-tiled-lzw", "gray"),
        ("gray-zstd", "gray"),
        ("rgb-tiled-lzma", "rgb"),
        ("rgb-planar-tiles", "rgb"),
        ("float-planar-tiles", "float"),
        ("bilevel-rle", "bilevel"),
        ("bilevel-g3", "bilevel"),
        ("bilevel-g3-2d", "bilevel"),
        ("bilevel-g4-reversed", "bilevel"),
    ];
    for (name, source) in pairs {
        let got = samples(name, 0);
        let want = samples(source, 0);
        assert_same_samples(&got, &want, &format!("{name} against {source}"));
    }
}

#[test]
fn a_later_page_is_rewritten_too() {
    let pages = open_fixture("tiff-plain-gray-pages.tiff");
    assert_eq!(pages.n_frames(), 2);
    let want = samples("gray", 0);
    for page in 0..2 {
        let got = samples("gray-pages", page);
        assert_same_samples(&got, &want, &format!("gray-pages page {page}"));
    }
}

#[test]
fn tiled_and_compressed_ycbcr() {
    let tiled = open_fixture("tiff-plain-ycbcr-tiled.tiff");
    let plain = open_fixture("tiff-ycbcr-420.tiff");
    let (_, tiled_planes, _) = tiled.plane_handles().expect("the tiled page decodes");
    let (_, plain_planes, _) = plain.plane_handles().expect("the plain page decodes");
    assert_eq!(tiled_planes.len(), plain_planes.len(), "plane count");
    assert_eq!(tiled_planes.len(), 3, "three colour planes");
    for (index, (got, want)) in tiled_planes.iter().zip(plain_planes.iter()).enumerate() {
        assert_eq!(
            (
                got.width,
                got.height,
                got.channels,
                got.bit_depth,
                got.float,
                got.signed
            ),
            (
                want.width,
                want.height,
                want.channels,
                want.bit_depth,
                want.float,
                want.signed
            ),
            "plane {index}: layout"
        );
        assert_eq!(got.data, want.data, "plane {index}: samples");
    }
}

#[test]
fn a_damaged_page_is_refused() {
    for name in ["gray-tiled-lzw", "gray-zstd", "bilevel-g3"] {
        let data = std::fs::read(fixture(&format!("tiff-plain-{name}.tiff")))
            .expect("the fixture is read");
        let directory =
            u32::from_le_bytes(data[4..8].try_into().expect("a directory offset")) as usize;
        assert!(
            (8..=data.len()).contains(&directory),
            "{name}: directory offset {directory} is outside the file"
        );
        let mut broken = data[..8].to_vec();
        broken.resize(directory, 0);
        broken.extend_from_slice(&data[directory..]);
        let result = open(Source::from_bytes(broken), options()).and_then(|image| image.load());
        assert!(
            result.is_err(),
            "{name}: a damaged page decoded without an error"
        );
    }
}

#[test]
fn a_zstandard_page() {
    let image = open_fixture("tiff-webp-unknown.tiff");
    let (layout, plane) = single_plane(&image);
    assert_eq!(layout.space, Space::Rgb);
    assert_eq!(plane.channels, 3);
    assert_eq!(&plane.data[..3], &[10, 20, 30]);
}

#[test]
fn alpha_comes_out_straight() {
    for name in ["associated", "unassociated"] {
        let file = fixture(&format!("tiff-alpha-{name}.tiff"));
        let bytes = std::fs::read(&file).expect("the fixture is read");
        let image = open(Source::from_path(&file), options()).expect("the page opens");
        assert_eq!(image.mode(), "RGBA", "{name}: mode");
        let (layout, plane) = single_plane(&image);
        assert_eq!(layout.space, Space::Rgb, "{name}: space");
        assert!(layout.alpha, "{name}: alpha");
        assert_eq!(layout.depth, 8, "{name}: depth");
        assert_eq!(
            (plane.width, plane.height, plane.channels),
            (43, 35, 4),
            "{name}: shape"
        );

        let offset = tiff_long(&bytes, 273).expect("strip offset") as usize;
        let count = tiff_long(&bytes, 279).expect("strip byte count") as usize;
        assert_eq!(count, 43 * 35 * 4, "{name}: strip length");
        let raw = &bytes[offset..offset + count];
        let expected: Vec<u8> = if name == "associated" {
            let mut out = Vec::with_capacity(raw.len());
            let (pixels, rest) = raw.as_chunks::<4>();
            assert!(rest.is_empty(), "{name}: whole pixels");
            for pixel in pixels {
                let alpha = u32::from(pixel[3]);
                for &value in &pixel[..3] {
                    let straight = (u32::from(value) * 255 + alpha / 2)
                        .checked_div(alpha)
                        .map_or(0, |value| value.min(255) as u8);
                    out.push(straight);
                }
                out.push(pixel[3]);
            }
            out
        } else {
            raw.to_vec()
        };
        assert_eq!(plane.data.len(), expected.len(), "{name}: sample count");
        let worst = plane
            .data
            .iter()
            .zip(&expected)
            .map(|(&got, &want)| got.abs_diff(want))
            .max()
            .unwrap_or(0);
        assert!(
            worst <= 1,
            "{name}: straight alpha is off by {worst} at worst"
        );
    }
}

#[test]
fn half_floats_are_widened() {
    let image = open_fixture("tiff-half.tiff");
    assert_eq!(image.mode(), "RGB");
    assert_eq!(image.bit_depth(), 32);
    assert!(image.is_float());
    let (_, got) = single_plane(&image);
    let full = open_fixture("tiff-plain-float.tiff");
    let (_, want) = single_plane(&full);
    let left = floats(&got);
    let right = floats(&want);
    assert_eq!(left.len(), right.len(), "sample count");
    for (index, (a, b)) in left.iter().zip(&right).enumerate() {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        let tolerance = 1e-3 + 1e-7 * b.abs();
        assert!(
            (a - b).abs() <= tolerance,
            "sample {index}: {a} and {b} differ by more than {tolerance}"
        );
    }
}

#[test]
fn signed_samples_open_as_a_signed_gray_mode() {
    let image = open_fixture("tiff-signed.tiff");
    assert_eq!(image.mode(), "I;16S");
    assert_eq!(image.bit_depth(), 16);
    let (layout, plane) = single_plane(&image);
    assert_eq!(layout.space, Space::Gray);
    assert!(!layout.alpha);
    assert_eq!(layout.sample, SampleType::Signed);
    assert_eq!(layout.depth, 16);
    assert_eq!(plane.channels, 1);
    assert!(plane.signed);
    assert!(!plane.float);
    assert_eq!(plane.bit_depth, 16);
    assert_eq!((plane.width, plane.height), (image.width(), image.height()));
    assert_eq!(
        plane.data.len(),
        image.width() as usize * image.height() as usize * 2
    );
}

#[derive(Clone, Copy)]
enum IntKind {
    I16,
    U32,
    I32,
}

const SIGNED16_FIRST: [i64; 8] = [-1000, -700, -400, -100, 200, 500, 800, 1100];
const GRAY32_FIRST: [i64; 8] = [
    0,
    500_000_000,
    1_000_000_000,
    1_500_000_000,
    2_000_000_000,
    2_500_000_000,
    3_000_000_000,
    3_500_000_000,
];
const GRAY32S_FIRST: [i64; 8] = [
    -1_000_000_000,
    -800_000_000,
    -600_000_000,
    -400_000_000,
    -200_000_000,
    0,
    200_000_000,
    400_000_000,
];

struct IntegerCase {
    name: &'static str,
    mode: &'static str,
    depth: u8,
    kind: IntKind,
    first: &'static [i64],
}

#[test]
fn integer_sample_pages() {
    let cases = [
        IntegerCase {
            name: "tiff-signed16-neg.tiff",
            mode: "I;16S",
            depth: 16,
            kind: IntKind::I16,
            first: &SIGNED16_FIRST,
        },
        IntegerCase {
            name: "tiff-gray32.tiff",
            mode: "I;32",
            depth: 32,
            kind: IntKind::U32,
            first: &GRAY32_FIRST,
        },
        IntegerCase {
            name: "tiff-gray32s.tiff",
            mode: "I;32S",
            depth: 32,
            kind: IntKind::I32,
            first: &GRAY32S_FIRST,
        },
    ];
    for case in cases {
        let image = open_fixture(case.name);
        assert_eq!(image.mode(), case.mode, "{}: mode", case.name);
        assert_eq!(image.bit_depth(), case.depth, "{}: depth", case.name);
        let (layout, plane) = single_plane(&image);
        assert_eq!(layout.depth, case.depth, "{}: layout depth", case.name);
        assert_eq!(plane.channels, 1, "{}: channels", case.name);
        let values: Vec<i64> = match case.kind {
            IntKind::I16 => {
                assert_eq!(layout.sample, SampleType::Signed, "{}", case.name);
                assert!(plane.signed, "{}", case.name);
                assert!(!plane.float, "{}", case.name);
                assert_eq!(plane.bit_depth, 16, "{}", case.name);
                let (words, rest) = plane.data.as_chunks::<2>();
                assert!(rest.is_empty(), "{}: whole samples", case.name);
                words
                    .iter()
                    .map(|&word| i64::from(i16::from_ne_bytes(word)))
                    .collect()
            }
            IntKind::U32 => {
                assert_eq!(layout.sample, SampleType::Integer, "{}", case.name);
                assert!(!plane.signed, "{}", case.name);
                assert!(!plane.float, "{}", case.name);
                assert_eq!(plane.bit_depth, 32, "{}", case.name);
                let (words, rest) = plane.data.as_chunks::<4>();
                assert!(rest.is_empty(), "{}: whole samples", case.name);
                words
                    .iter()
                    .map(|&word| i64::from(u32::from_ne_bytes(word)))
                    .collect()
            }
            IntKind::I32 => {
                assert_eq!(layout.sample, SampleType::Signed, "{}", case.name);
                assert!(plane.signed, "{}", case.name);
                assert!(!plane.float, "{}", case.name);
                assert_eq!(plane.bit_depth, 32, "{}", case.name);
                let (words, rest) = plane.data.as_chunks::<4>();
                assert!(rest.is_empty(), "{}: whole samples", case.name);
                words
                    .iter()
                    .map(|&word| i64::from(i32::from_ne_bytes(word)))
                    .collect()
            }
        };
        assert!(values.len() >= case.first.len(), "{}: rows", case.name);
        assert_eq!(
            &values[..case.first.len()],
            case.first,
            "{}: first row",
            case.name
        );
    }
}

#[test]
fn narrow_gray_keeps_its_depth() {
    for (name, depth, top) in [
        ("tiff-gray1.tiff", 1u8, 1u8),
        ("tiff-gray2.tiff", 2, 3),
        ("tiff-gray4.tiff", 4, 15),
    ] {
        let image = open_fixture(name);
        assert_eq!(image.mode(), "L", "{name}: mode");
        assert_eq!(image.bit_depth(), depth, "{name}: depth");
        assert!(!image.is_float(), "{name}: float");
        let (layout, plane) = single_plane(&image);
        assert_eq!(layout.sample, SampleType::Integer, "{name}: sample type");
        assert_eq!(plane.channels, 1, "{name}: channels");
        assert_eq!(plane.bit_depth, depth, "{name}: raster depth");
        assert_eq!(
            plane.data.len(),
            plane.width as usize * plane.height as usize,
            "{name}: sample count"
        );
        let max = *plane.data.iter().max().expect("the page has samples");
        assert_eq!(max, top, "{name}: maximum sample");
    }
}

#[test]
fn three_bit_palette_is_read_as_indices() {
    let image = open_fixture("tiff-palette-3bit.tiff");
    assert_eq!(image.mode(), "P");
    assert_eq!(image.bit_depth(), 8);
    let palette = image
        .palette()
        .expect("the palette decodes")
        .expect("a palette image has a table");
    assert_eq!((palette.width, palette.height, palette.channels), (3, 8, 1));
    assert_eq!(palette.data.len(), 8 * 3);
    assert_eq!(&palette.data[..3], &[0, 62, 125]);
    let (layout, plane) = single_plane(&image);
    assert_eq!(layout.space, Space::Palette);
    assert_eq!((plane.width, plane.height, plane.channels), (4, 2, 1));
    assert_eq!(plane.data, vec![0u8; 8]);
}

#[test]
fn gray_alpha_half_floats_are_widened_exactly() {
    let image = open_fixture("tiff-graya-half.tiff");
    assert_eq!(image.mode(), "LA");
    assert_eq!(image.bit_depth(), 32);
    assert!(image.is_float());
    let (layout, plane) = single_plane(&image);
    assert_eq!(layout.space, Space::Gray);
    assert!(layout.alpha);
    assert_eq!(layout.sample, SampleType::Float);
    assert_eq!((plane.width, plane.height, plane.channels), (4, 2, 2));
    let values = floats(&plane);
    assert_eq!(values.len(), 16);
    for (at, expected) in [(8, -0.25f32), (9, 0.25), (6, 2.0), (7, 0.5)] {
        assert!(
            (values[at] - expected).abs() <= 1e-6,
            "sample {at}: {} instead of {expected}",
            values[at]
        );
    }
}

#[test]
fn unsigned_32_bit_rgb_keeps_its_samples() {
    let image = open_fixture("tiff-rgb32.tiff");
    assert_eq!(image.mode(), "RGB");
    assert_eq!(image.bit_depth(), 32);
    assert!(!image.is_float());
    let (layout, plane) = single_plane(&image);
    assert_eq!(layout.space, Space::Rgb);
    assert_eq!(layout.sample, SampleType::Integer);
    assert!(!layout.alpha);
    assert_eq!((plane.width, plane.height, plane.channels), (4, 2, 3));
    assert!(!plane.float);
    assert!(!plane.signed);
    assert_eq!(plane.bit_depth, 32);
    let (words, rest) = plane.data.as_chunks::<4>();
    assert!(rest.is_empty(), "whole samples");
    let values: Vec<u32> = words.iter().map(|&word| u32::from_ne_bytes(word)).collect();
    assert_eq!(
        &values[..12],
        &[
            0,
            0,
            0,
            100_000_000,
            200_000_000,
            300_000_000,
            200_000_000,
            400_000_000,
            600_000_000,
            300_000_000,
            600_000_000,
            900_000_000
        ]
    );
}
