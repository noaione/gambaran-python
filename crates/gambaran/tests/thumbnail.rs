#![cfg(all(feature = "jpeg", feature = "jp2", feature = "webp"))]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use gambaran::convert::{Space, Target};
use gambaran::core::decoder::Source;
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

fn thumbnail(image: &Image, wanted: (u32, u32)) -> Image {
    let options = image
        .resize_options("lanczos3", false)
        .expect("lanczos3 is a known kernel");
    image
        .thumbnail(wanted, options, false)
        .expect("the thumbnail is made")
}

fn mean_abs_diff(left: &Image, right: &Image) -> f64 {
    let (_, left_planes, _) = left.plane_handles().expect("the left image decodes");
    let (_, right_planes, _) = right.plane_handles().expect("the right image decodes");
    assert_eq!(left_planes.len(), 1, "thumbnail is one plane");
    assert_eq!(right_planes.len(), 1, "reference is one plane");
    let (left, right) = (&left_planes[0], &right_planes[0]);
    assert!(
        !left.float && !right.float,
        "thumbnails are integer samples"
    );
    assert_eq!(
        (
            left.width,
            left.height,
            left.channels,
            left.bit_depth,
            left.signed
        ),
        (
            right.width,
            right.height,
            right.channels,
            right.bit_depth,
            right.signed
        ),
        "thumbnail layouts"
    );
    assert_eq!(left.data.len(), right.data.len(), "thumbnail lengths");
    let total: u64 = left
        .data
        .iter()
        .zip(&right.data)
        .map(|(&a, &b)| u64::from(a.abs_diff(b)))
        .sum();
    total as f64 / left.data.len() as f64
}

struct ReducedCase {
    label: &'static str,
    fixture: &'static str,
    wanted: &'static [(u32, u32)],
    tolerance: f64,
}

// Existing fixtures replace generated files. The small noisy jpeg fixtures
// differ more between scaled and full decoding than the smooth generated pages
// would, so their tolerance is wider.
const REDUCED_CASES: &[ReducedCase] = &[
    ReducedCase {
        label: "jpeg baseline",
        fixture: "gain.jpg",
        wanted: &[(4, 4), (8, 8), (16, 16)],
        tolerance: 2.0,
    },
    ReducedCase {
        label: "jpeg baseline odd",
        fixture: "jpeg-arith.jpg",
        wanted: &[(4, 4), (5, 5), (6, 6)],
        tolerance: 8.0,
    },
    ReducedCase {
        label: "jpeg progressive",
        fixture: "jpeg-arith-progressive.jpg",
        wanted: &[(4, 4), (5, 5), (6, 6)],
        tolerance: 8.0,
    },
    ReducedCase {
        label: "webp",
        fixture: "webp-icc.webp",
        wanted: &[(3, 3), (4, 4)],
        tolerance: 2.0,
    },
    ReducedCase {
        label: "webp lossless",
        fixture: "webp-icc-lossless.webp",
        wanted: &[(2, 2), (3, 3), (4, 4)],
        tolerance: 2.0,
    },
    ReducedCase {
        label: "jpeg2000",
        fixture: "alpha-jp2-grayalpha.jp2",
        wanted: &[(1, 1), (2, 2)],
        tolerance: 2.0,
    },
    ReducedCase {
        label: "jpeg2000 rgb",
        fixture: "alpha-jp2-rgb8.jp2",
        wanted: &[(2, 2)],
        tolerance: 2.0,
    },
];

#[test]
fn reduced_thumbnails_match_the_full_decode() {
    for case in REDUCED_CASES {
        for &wanted in case.wanted {
            let quick_image = open_fixture(case.fixture);
            let quick = thumbnail(&quick_image, wanted);

            let full = open_fixture(case.fixture);
            full.load().expect("the full decode succeeds");
            let slow = thumbnail(&full, wanted);

            assert_eq!(
                (quick.size(), quick.mode()),
                (slow.size(), slow.mode()),
                "{}: {wanted:?}",
                case.label
            );
            let difference = mean_abs_diff(&quick, &slow);
            assert!(
                difference < case.tolerance,
                "{}: {wanted:?} differs by {difference} on average",
                case.label
            );
        }
    }
}

fn with_orientation6(data: &[u8]) -> Vec<u8> {
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes());
    tiff.extend_from_slice(&1u16.to_le_bytes());
    tiff.extend_from_slice(&0x0112u16.to_le_bytes());
    tiff.extend_from_slice(&3u16.to_le_bytes());
    tiff.extend_from_slice(&1u32.to_le_bytes());
    tiff.extend_from_slice(&6u16.to_le_bytes());
    tiff.extend_from_slice(&[0, 0]);
    tiff.extend_from_slice(&0u32.to_le_bytes());
    let mut payload = b"Exif\0\0".to_vec();
    payload.extend_from_slice(&tiff);
    let mut out = Vec::with_capacity(data.len() + 4 + payload.len());
    out.extend_from_slice(&data[..2]);
    out.extend_from_slice(&[0xff, 0xe1]);
    out.extend_from_slice(&((2 + payload.len()) as u16).to_be_bytes());
    out.extend_from_slice(&payload);
    out.extend_from_slice(&data[2..]);
    out
}

struct UprightCase<'a> {
    name: &'static str,
    bytes: &'a [u8],
    stored: (u32, u32),
    oriented: (u32, u32),
}

#[test]
fn reduced_thumbnails_are_upright() {
    let jpeg =
        with_orientation6(&std::fs::read(fixture("cmyk-jhm17-420.jpg")).expect("jpeg fixture"));
    let webp = std::fs::read(fixture("orientation-6.webp")).expect("webp fixture");
    let cases = [
        UprightCase {
            name: "jpeg",
            bytes: &jpeg,
            stored: (64, 48),
            oriented: (48, 64),
        },
        UprightCase {
            name: "webp",
            bytes: &webp,
            stored: (16, 12),
            oriented: (12, 16),
        },
    ];
    for UprightCase {
        name,
        bytes,
        stored,
        oriented,
    } in cases
    {
        let image = open(Source::from_bytes(bytes.to_vec()), options())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(image.orientation(), 6, "{name}: orientation code");
        assert_eq!(image.size(), oriented, "{name}: oriented size");
        let quick = thumbnail(&image, (4, 4));
        assert_eq!(quick.size(), (3, 4), "{name}: thumbnail size");
        assert_eq!(quick.mode(), "RGB", "{name}: thumbnail mode");

        let full = open(Source::from_bytes(bytes.to_vec()), options())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        full.load().expect("the full decode succeeds");
        let slow = thumbnail(&full, (4, 4));
        assert_eq!(
            (slow.size(), slow.mode()),
            (quick.size(), quick.mode()),
            "{name}: reduced and full metadata"
        );
        let difference = mean_abs_diff(&quick, &slow);
        assert!(
            difference < 3.0,
            "{name}: reduced and full differ by {difference} on average"
        );

        let stored_image = open(
            Source::from_bytes(bytes.to_vec()),
            OpenOptions {
                apply_orientation: false,
                ..options()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: stored orientation: {error}"));
        assert_eq!(stored_image.size(), stored, "{name}: stored size");
        let rotated = stored_image
            .rot(90)
            .unwrap_or_else(|error| panic!("{name}: rotate: {error}"));
        let rgb = rotated
            .convert(Target {
                space: Some(Space::Rgb),
                ..Target::default()
            })
            .expect("the rotated image converts to RGB");
        let resize_options = rgb
            .resize_options("lanczos3", false)
            .expect("lanczos3 is a known kernel");
        let expected = rgb
            .resize((3, 4), resize_options)
            .expect("the rotated image resizes");
        assert_eq!(expected.size(), (3, 4), "{name}: expected size");
        let difference = mean_abs_diff(&quick, &expected);
        assert!(
            difference < 3.0,
            "{name}: thumbnail and rotated resize differ by {difference} on average"
        );
    }
}

struct ModeCase {
    fixture: &'static str,
    source_mode: &'static str,
    wanted: (u32, u32),
    size: (u32, u32),
    mode: &'static str,
}

// Existing fixtures stand in for the generated pages; the wanted sizes are
// scaled down to match their dimensions.
const MODE_CASES: &[ModeCase] = &[
    ModeCase {
        fixture: "lossless-gray.jpg",
        source_mode: "L",
        wanted: (4, 4),
        size: (4, 3),
        mode: "L",
    },
    ModeCase {
        fixture: "cmyk-jhm17-420.jpg",
        source_mode: "CMYK",
        wanted: (8, 8),
        size: (8, 6),
        mode: "RGB",
    },
];

#[test]
fn reduced_thumbnails_of_other_modes() {
    for case in MODE_CASES {
        let image = open_fixture(case.fixture);
        assert_eq!(
            image.mode(),
            case.source_mode,
            "{}: source mode",
            case.fixture
        );
        let out = thumbnail(&image, case.wanted);
        assert_eq!(
            (out.size(), out.mode()),
            (case.size, case.mode),
            "{}: thumbnail",
            case.fixture
        );
    }
}
