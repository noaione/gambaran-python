#![cfg(all(feature = "ico", feature = "icns"))]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gambaran::convert::Layout;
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

fn open_fixture(name: &str) -> Image {
    open(Source::from_path(fixture(name)), options())
        .unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn single_plane(image: &Image) -> (Layout, Arc<Raster>) {
    let (layout, planes, _) = image.plane_handles().expect("the image decodes");
    assert_eq!(planes.len(), 1, "the image is one plane");
    (layout, Arc::clone(&planes[0]))
}

struct IconCase {
    name: &'static str,
    mode: &'static str,
    depth: u8,
    shape: (usize, usize, usize),
    first: Option<&'static [u8]>,
}

const CASES: &[IconCase] = &[
    IconCase {
        name: "ico-dib24.ico",
        mode: "RGB",
        depth: 8,
        shape: (4, 4, 3),
        first: None,
    },
    IconCase {
        name: "ico-dib8.ico",
        mode: "RGB",
        depth: 8,
        shape: (4, 4, 3),
        first: None,
    },
    IconCase {
        name: "ico-png-rgb.ico",
        mode: "RGB",
        depth: 8,
        shape: (4, 4, 3),
        first: Some(&[10, 20, 30]),
    },
    IconCase {
        name: "icns-rgb.icns",
        mode: "RGB",
        depth: 8,
        shape: (16, 16, 3),
        first: Some(&[40, 50, 60]),
    },
    IconCase {
        name: "icns-jp2.icns",
        mode: "RGB",
        depth: 8,
        shape: (2, 3, 3),
        first: Some(&[1, 2, 3]),
    },
    IconCase {
        name: "ico-png.ico",
        mode: "RGBA",
        depth: 8,
        shape: (32, 32, 4),
        first: Some(&[1, 0, 255, 64]),
    },
];

#[test]
fn payload_modes_are_kept() {
    for case in CASES {
        let image = open_fixture(case.name);
        assert_eq!(
            (image.mode(), image.bit_depth()),
            (case.mode, case.depth),
            "{}: mode and depth",
            case.name
        );
        let (_, plane) = single_plane(&image);
        assert_eq!(
            (plane.height as usize, plane.width as usize, plane.channels),
            case.shape,
            "{}: shape",
            case.name
        );
        assert_eq!(
            plane.data.len(),
            plane.width as usize * plane.height as usize * plane.channels,
            "{}: sample count",
            case.name
        );
        if let Some(first) = case.first {
            assert_eq!(
                &plane.data[..first.len()],
                first,
                "{}: first pixel",
                case.name
            );
        }
    }
}
