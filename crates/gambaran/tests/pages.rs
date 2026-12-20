#![cfg(all(feature = "tiff", feature = "heif"))]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gambaran::convert::{Layout, Space, Target};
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

fn open_bytes(data: Vec<u8>) -> Image {
    open(Source::from_bytes(data), options()).expect("the bytes open")
}

fn single_plane(image: &Image) -> (Layout, Arc<Raster>) {
    let (layout, planes, _) = image.plane_handles().expect("the image decodes");
    assert_eq!(planes.len(), 1, "the image is one plane");
    (layout, Arc::clone(&planes[0]))
}

fn rgba_target() -> Target {
    Target {
        space: Some(Space::Rgb),
        alpha: Some(true),
        ..Target::default()
    }
}

fn tiff_entry(tag: u16, kind: u16, count: u32, value: u32) -> [u8; 12] {
    let mut entry = [0u8; 12];
    entry[0..2].copy_from_slice(&tag.to_le_bytes());
    entry[2..4].copy_from_slice(&kind.to_le_bytes());
    entry[4..8].copy_from_slice(&count.to_le_bytes());
    if kind == 3 && count == 1 {
        entry[8..10].copy_from_slice(&(value as u16).to_le_bytes());
    } else {
        entry[8..12].copy_from_slice(&value.to_le_bytes());
    }
    entry
}

fn tiff_ifd(width: u32, height: u32, data: u32, next: u32) -> Vec<u8> {
    let entries = [
        tiff_entry(256, 4, 1, width),
        tiff_entry(257, 4, 1, height),
        tiff_entry(258, 3, 1, 8),
        tiff_entry(259, 3, 1, 1),
        tiff_entry(262, 3, 1, 1),
        tiff_entry(273, 4, 1, data),
        tiff_entry(277, 3, 1, 1),
        tiff_entry(278, 4, 1, height),
        tiff_entry(279, 4, 1, width * height),
        tiff_entry(284, 3, 1, 1),
    ];
    let mut out = Vec::with_capacity(2 + entries.len() * 12 + 4);
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for entry in entries {
        out.extend_from_slice(&entry);
    }
    out.extend_from_slice(&next.to_le_bytes());
    out
}

fn two_page_gray_tiff(sizes: [(u32, u32); 2]) -> Vec<u8> {
    let ifd0 = 8u32;
    let ifd_len = 2 + 10 * 12 + 4;
    let ifd1 = ifd0 + ifd_len as u32;
    let data0 = ifd1 + ifd_len as u32;
    let count0 = sizes[0].0 * sizes[0].1;
    let data1 = data0 + count0;
    let count1 = sizes[1].0 * sizes[1].1;

    let mut out = Vec::with_capacity((data1 + count1) as usize);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd0.to_le_bytes());
    out.extend_from_slice(&tiff_ifd(sizes[0].0, sizes[0].1, data0, ifd1));
    out.extend_from_slice(&tiff_ifd(sizes[1].0, sizes[1].1, data1, 0));
    assert_eq!(out.len(), data0 as usize);
    out.extend(std::iter::repeat_n(7u8, count0 as usize));
    out.extend(std::iter::repeat_n(9u8, count1 as usize));
    out
}

#[test]
fn every_page_is_read_as_it_is_stored() {
    let image = open_fixture("tiff-pages.tiff");
    assert_eq!(image.n_frames(), 3);
    assert!(!image.is_animated());
    let expected = [("L", (8, 6)), ("RGB", (5, 7)), ("P", (12, 4))];
    for (index, &(expected_mode, expected_size)) in expected.iter().enumerate() {
        let page = image
            .frame(index)
            .unwrap_or_else(|error| panic!("page {index}: {error}"));
        assert_eq!(
            (page.mode(), page.size()),
            (expected_mode, expected_size),
            "page {index} metadata"
        );
        assert_eq!(page.n_frames(), 3, "page {index} frame count");
        assert!(page.duration().is_none(), "page {index} duration");
        let (layout, plane) = single_plane(&page);
        match index {
            0 => {
                assert_eq!(layout.space, Space::Gray);
                assert_eq!((plane.width, plane.height, plane.channels), (8, 6, 1));
                let samples: Vec<u8> = (0..48).map(|i| (i * 5) as u8).collect();
                assert_eq!(plane.data, samples, "page 0 samples");
            }
            1 => {
                assert_eq!(layout.space, Space::Rgb);
                assert_eq!((plane.width, plane.height, plane.channels), (5, 7, 3));
                let samples: Vec<u8> = (0..105).map(|i| (i * 2) as u8).collect();
                assert_eq!(plane.data, samples, "page 1 samples");
            }
            2 => {
                assert_eq!(layout.space, Space::Palette);
                assert_eq!((plane.width, plane.height, plane.channels), (12, 4, 1));
                assert_eq!(plane.data, vec![1u8; 48], "page 2 indices");
            }
            _ => unreachable!(),
        }
    }
    let back = image
        .frame(2)
        .expect("page 2")
        .frame(0)
        .expect("page 0 from page 2");
    assert_eq!(back.size(), image.size());
}

#[test]
fn pages_from_memory_and_out_of_range() {
    let bytes = std::fs::read(fixture("tiff-pages.tiff")).expect("the fixture is read");
    let image = open_bytes(bytes);
    assert_eq!(image.frame(1).expect("page 1").size(), (5, 7));
    let Err(error) = image.frame(3) else {
        panic!("page 3 is out of range");
    };
    assert!(
        error.to_string().contains("out of range"),
        "unexpected error: {error}"
    );
}

#[test]
fn the_pixel_limit_holds_for_later_pages() {
    let bytes = two_page_gray_tiff([(4, 4), (40, 40)]);
    let image = open(
        Source::from_bytes(bytes),
        OpenOptions {
            max_pixels: Some(100),
            ..options()
        },
    )
    .expect("the first page fits the limit");
    assert_eq!(image.n_frames(), 2);
    assert_eq!(image.size(), (4, 4));
    let Err(error) = image.frame(1) else {
        panic!("the second page is over the limit");
    };
    assert!(
        error.to_string().contains("max_pixels"),
        "unexpected error: {error}"
    );
}

#[test]
fn one_page_stays_a_still() {
    let image = open_fixture("tiff-rgb8.tiff");
    assert_eq!(image.n_frames(), 1);
    assert!(!image.is_animated());
    assert_eq!(image.frame(0).expect("page 0").size(), image.size());
}

#[test]
fn heic_sequence() {
    let image = open_fixture("animation.heic");
    assert_eq!(image.n_frames(), 4);
    assert!(image.is_animated());
    assert_eq!(image.mode(), "RGBA");
    let frames: Vec<Image> = (0..4)
        .map(|index| image.frame(index).expect("an animation frame"))
        .collect();
    for (index, frame) in frames.iter().enumerate() {
        let duration = frame.duration().expect("animated frame has a duration");
        assert!(
            (duration - 0.15).abs() < 1e-6,
            "frame {index}: duration {duration}"
        );
    }
    let first = frames[0].tobytes().expect("the first frame decodes");
    let third = frames[3].tobytes().expect("the fourth frame decodes");
    assert_ne!(first, third, "the sequence changes");
    let again = image
        .frame(0)
        .expect("frame 0 again")
        .tobytes()
        .expect("frame 0 decodes again");
    assert_eq!(first, again, "going back reads the same first frame");
}

#[test]
fn heic_frames_come_in_the_order_they_are_shown() {
    let image = open_fixture("animation-bframes.heic");
    assert_eq!(image.n_frames(), 12);
    assert_eq!(image.mode(), "YUVA");
    assert_eq!(image.size(), (96, 64));
    for index in (0..12).chain(std::iter::once(4)) {
        let frame = image
            .frame(index)
            .unwrap_or_else(|error| panic!("frame {index}: {error}"));
        let duration = frame.duration().expect("animated frame has a duration");
        assert!(
            (duration - 0.1).abs() < 1e-6,
            "frame {index}: duration {duration}"
        );
        let rgba = frame.convert(rgba_target()).expect("converts to RGBA");
        let (layout, plane) = single_plane(&rgba);
        assert_eq!(layout.space, Space::Rgb);
        assert!(layout.alpha);
        assert_eq!(plane.channels, 4, "frame {index}: channels");
        let row_y = 20 * 96 * 4;
        let first_yellow = (0..96).find(|&x| {
            let at = row_y + x * 4;
            plane.data[at] > 180 && plane.data[at + 2] < 100
        });
        let first = first_yellow.unwrap_or_else(|| panic!("frame {index} has no yellow band"));
        let expected = 4 + 6 * index;
        assert!(
            first.abs_diff(expected) <= 1,
            "frame {index}: yellow starts at {first}, expected {expected}"
        );
        let transparent = (0..96).filter(|&x| plane.data[x * 4 + 3] < 180).count();
        assert_eq!(
            transparent,
            (8 * index).min(96),
            "frame {index}: transparent pixels"
        );
    }
}

#[test]
fn a_damaged_heic_sequence_is_refused() {
    let mut data = std::fs::read(fixture("animation-bframes.heic")).expect("the fixture is read");
    let at = data
        .windows(4)
        .rposition(|window| window == b"mdat")
        .expect("the file holds samples")
        + 4;
    for byte in &mut data[at..] {
        *byte = 0;
    }
    let image = open_bytes(data);
    let mut failed = None;
    for index in 0..image.n_frames() {
        match image.frame(index).and_then(|frame| frame.load()) {
            Ok(()) => {}
            Err(error) => {
                failed = Some(error);
                break;
            }
        }
    }
    assert!(
        failed.is_some(),
        "a damaged sequence decoded every frame without error"
    );
}

#[derive(Clone, Copy)]
struct PaletteExpect {
    sums: [u64; 3],
    first: [u8; 3],
    row1_5: [u8; 3],
    middle: [u8; 3],
    last: [u8; 3],
}

const LZW: PaletteExpect = PaletteExpect {
    sums: [147_056, 192_296, 161_075],
    first: [136, 102, 234],
    row1_5: [149, 128, 51],
    middle: [0, 195, 49],
    last: [79, 14, 190],
};

const PREDICTOR: PaletteExpect = PaletteExpect {
    sums: [167_344, 184_835, 160_032],
    first: [7, 105, 199],
    row1_5: [90, 145, 177],
    middle: [110, 222, 79],
    last: [86, 150, 113],
};

const PACKBITS: PaletteExpect = PaletteExpect {
    sums: [58_565, 83_049, 257_422],
    first: [85, 111, 238],
    row1_5: [0, 9, 128],
    middle: [85, 111, 238],
    last: [85, 111, 238],
};

#[test]
fn compressed_and_tiled_palettes() {
    let cases: &[(&str, &[PaletteExpect])] = &[
        ("lzw", &[LZW]),
        ("predictor", &[PREDICTOR]),
        ("packbits", &[PACKBITS]),
        ("tiled", &[PREDICTOR]),
        ("pages", &[PREDICTOR, LZW, PACKBITS]),
    ];
    for (name, pages) in cases {
        let image = open_fixture(&format!("tiff-palette-{name}.tiff"));
        assert_eq!(image.n_frames(), pages.len(), "{name}: page count");
        for index in (0..image.n_frames()).rev() {
            let page = image
                .frame(index)
                .unwrap_or_else(|error| panic!("{name} page {index}: {error}"));
            assert_eq!(page.mode(), "P", "{name} page {index}: mode");
            let (_, raw) = single_plane(&page);
            let palette = page
                .palette()
                .expect("the palette decodes")
                .expect("a palette page has a table");
            assert_eq!(palette.width, 3, "{name} page {index}: table width");
            let rgb = page
                .convert(Target {
                    space: Some(Space::Rgb),
                    ..Target::default()
                })
                .expect("the palette expands to RGB");
            let (layout, plane) = single_plane(&rgb);
            assert_eq!(layout.space, Space::Rgb);
            assert_eq!(
                (plane.width, plane.height, plane.channels),
                (43, 33, 3),
                "{name} page {index}: size"
            );

            for (pixel, &sample) in raw.data.iter().enumerate() {
                let entry = usize::from(sample) * 3;
                assert!(
                    entry + 3 <= palette.data.len(),
                    "{name} page {index}: index {sample} has no table entry"
                );
                let at = pixel * 3;
                assert_eq!(
                    &plane.data[at..at + 3],
                    &palette.data[entry..entry + 3],
                    "{name} page {index}: pixel {pixel}"
                );
            }

            let expect = pages[index];
            let mut sums = [0u64; 3];
            let (pixels, rest) = plane.data.as_chunks::<3>();
            assert!(rest.is_empty(), "{name} page {index}: whole pixels");
            for pixel in pixels {
                sums[0] += u64::from(pixel[0]);
                sums[1] += u64::from(pixel[1]);
                sums[2] += u64::from(pixel[2]);
            }
            assert_eq!(sums, expect.sums, "{name} page {index}: sums");
            for ((x, y), want) in [
                ((0, 0), expect.first),
                ((1, 5), expect.row1_5),
                ((18, 11), expect.middle),
                ((42, 32), expect.last),
            ] {
                let at = (y * 43 + x) * 3;
                assert_eq!(
                    &plane.data[at..at + 3],
                    &want,
                    "{name} page {index}: pixel ({x}, {y})"
                );
            }
        }
    }
}
