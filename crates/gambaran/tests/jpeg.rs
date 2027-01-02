#![cfg(feature = "jpeg")]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gambaran::convert::Layout;
use gambaran::core::decoder::Source;
use gambaran::core::raster::Raster;
use gambaran::{Format, Image, OpenOptions, open};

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

#[test]
fn lossless_rgb_keeps_every_sample() {
    let image = open_fixture("lossless-rgb.jpg");
    assert_eq!((image.mode(), image.bit_depth()), ("RGB", 8));
    let (_, plane) = single_plane(&image);
    assert_eq!((plane.width, plane.height, plane.channels), (8, 6, 3));
    let mut expected = Vec::with_capacity(6 * 8 * 3);
    for y in 0..6u32 {
        for x in 0..8u32 {
            expected.push(((x * 31) % 256) as u8);
            expected.push(((y * 41) % 256) as u8);
            expected.push((((x + y) * 17) % 256) as u8);
        }
    }
    assert_eq!(plane.data, expected);
}

#[test]
fn lossless_gray_keeps_every_sample() {
    let image = open_fixture("lossless-gray.jpg");
    assert_eq!((image.mode(), image.bit_depth()), ("L", 8));
    let (_, plane) = single_plane(&image);
    assert_eq!((plane.width, plane.height, plane.channels), (8, 6, 1));
    let mut expected = Vec::with_capacity(6 * 8);
    for y in 0..6u32 {
        for x in 0..8u32 {
            expected.push(((x * 19 + y * 23) % 256) as u8);
        }
    }
    assert_eq!(plane.data, expected);
}

#[test]
fn lossless_twelve_bit_is_not_decoded() {
    let result = open(Source::from_path(fixture("lossless-gray12.jpg")), options())
        .and_then(|image| image.load());
    let Err(error) = result else {
        panic!("a twelve bit lossless jpeg decoded without an error");
    };
    assert!(
        error.to_string().contains("8-bit"),
        "unexpected error: {error}"
    );
}

#[test]
fn format_and_source_follow_edits() {
    let path = fixture("lossless-rgb.jpg");
    let image = open(Source::from_path(&path), options()).unwrap();
    assert_eq!(image.format(), Some(Format::Jpeg));
    assert!(matches!(image.source(), Some(Source::Path(found)) if found == &path));
    assert!(image.is_original());

    // Replacing the ICC profile keeps the origin metadata for lazy decoding,
    // but marks the image as no longer matching the original file bytes.
    let profile = gambaran::Profile::builtin("srgb").unwrap();
    let retagged = image.with_profile(Some(&profile)).unwrap();
    assert_eq!(retagged.format(), Some(Format::Jpeg));
    assert!(retagged.source().is_some());
    assert!(!retagged.is_original());

    // Derived images keep origin metadata internally, but mark themselves converted.
    let cropped = image.crop((0, 0, 4, 4)).unwrap();
    assert_eq!(cropped.format(), None);
    assert!(cropped.source().is_none());
    assert!(!cropped.is_original());

    // Opening from bytes preserves the byte source and detects the format from content.
    let bytes: Arc<[u8]> = std::fs::read(&path).unwrap().into();
    let from_bytes = open(
        Source::Bytes {
            name: Some(PathBuf::from("renamed.bin")),
            data: Arc::clone(&bytes),
        },
        options(),
    )
    .unwrap();
    assert_eq!(from_bytes.format(), Some(Format::Jpeg));
    assert!(matches!(
        from_bytes.source(),
        Some(Source::Bytes { data, .. }) if Arc::ptr_eq(data, &bytes)
    ));
    assert!(from_bytes.is_original());
}
