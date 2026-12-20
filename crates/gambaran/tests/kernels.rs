//! The resampling kernels pic-scale lacks, checked against fixed outputs.

use std::num::NonZeroUsize;

use gambaran::Image;
use gambaran::core::pixel::SampleType;
use gambaran::edit::{Samples, from_samples};

const ROW: [u8; 8] = [10, 200, 30, 250, 60, 90, 140, 20];

const EXPECTED: &[(&str, [i32; 13], [i32; 5])] = &[
    (
        "sinc",
        [0, 121, 198, 62, 61, 230, 231, 32, 30, 161, 147, 52, 2],
        [72, 146, 129, 99, 78],
    ),
    (
        "sincfast",
        [0, 121, 198, 62, 61, 230, 231, 32, 30, 161, 147, 52, 2],
        [72, 146, 129, 99, 78],
    ),
    (
        "jinc",
        [15, 108, 144, 97, 106, 185, 174, 73, 59, 125, 127, 71, 22],
        [79, 136, 131, 99, 77],
    ),
    (
        "parzen",
        [0, 94, 200, 70, 70, 240, 175, 48, 67, 120, 142, 68, 8],
        [84, 127, 145, 93, 72],
    ),
    (
        "cosine",
        [0, 100, 200, 68, 69, 238, 185, 44, 56, 130, 143, 68, 5],
        [82, 135, 139, 92, 76],
    ),
    (
        "lanczossharp",
        [0, 97, 206, 66, 66, 244, 181, 43, 61, 126, 145, 67, 5],
        [83, 131, 143, 92, 74],
    ),
    (
        "mks2021",
        [0, 92, 200, 65, 65, 241, 176, 48, 68, 119, 142, 65, 8],
        [85, 125, 145, 93, 72],
    ),
];

fn one() -> NonZeroUsize {
    NonZeroUsize::new(1).expect("one thread")
}

fn from_u8(data: Vec<u8>, shape: Vec<usize>, mode: Option<&str>) -> Image {
    from_samples(Samples::U8(data), shape, mode, None, None, None, one()).expect("valid array")
}

fn pixels(image: &Image) -> Vec<u8> {
    let (_, planes, _) = image.plane_handles().expect("pixels");
    assert_eq!(planes.len(), 1);
    let raster = &planes[0];
    assert!(raster.sample() == SampleType::Integer && raster.bit_depth == 8);
    raster.data.clone()
}

#[test]
fn matches_fixed_resize_outputs() {
    let image = from_u8(ROW.to_vec(), vec![1, 8], None);
    for (name, wide, narrow) in EXPECTED {
        for (width, expected) in [(13usize, wide.as_slice()), (5usize, narrow.as_slice())] {
            let options = image.resize_options(name, false).expect("known kernel");
            let out = image.resize((width as u32, 1), options).expect("resizes");
            let got = pixels(&out);
            assert_eq!(got.len(), width, "{name} to {width}");
            for (index, (&value, &want)) in got.iter().zip(expected).enumerate() {
                assert!(
                    (i32::from(value) - want).abs() <= 1,
                    "{name} to {width}, at {index}: {value} != {want}"
                );
            }
        }
    }
}

#[test]
fn flat_stays_flat() {
    let flat: Vec<u8> = (0..9 * 12).flat_map(|_| [200u8, 100, 30]).collect();
    for (name, _, _) in EXPECTED {
        for (width, height) in [(17u32, 11u32), (4, 3)] {
            let image = from_u8(flat.clone(), vec![9, 12, 3], None);
            let options = image.resize_options(name, false).expect("known kernel");
            let out = image.resize((width, height), options).expect("resizes");
            for pixel in pixels(&out).as_chunks::<3>().0.iter() {
                assert_eq!(pixel, &[200, 100, 30], "{name} to {width}x{height}");
            }
        }
    }
}

#[test]
fn colour_under_transparency_does_not_bleed() {
    let mut rgba = vec![0u8; 8 * 8 * 4];
    for y in 0..8 {
        for x in 0..8 {
            let at = (y * 8 + x) * 4;
            if x < 4 {
                rgba[at..at + 4].copy_from_slice(&[255, 0, 0, 255]);
            } else {
                rgba[at..at + 4].copy_from_slice(&[0, 255, 0, 0]);
            }
        }
    }
    for name in ["sinc", "mks2021"] {
        let image = from_u8(rgba.clone(), vec![8, 8, 4], Some("RGBA"));
        let options = image.resize_options(name, false).expect("known kernel");
        let out = image.resize((16, 16), options).expect("resizes");
        let mut opaque = false;
        for pixel in pixels(&out).as_chunks::<4>().0.iter() {
            if pixel[3] > 200 {
                opaque = true;
                assert!(pixel[1] < 8, "{name} leaked green: {pixel:?}");
            }
        }
        assert!(opaque, "{name}");
    }
}

#[test]
fn names_are_still_the_same_set() {
    let image = from_u8(ROW.to_vec(), vec![1, 8], None);
    let error = image.resize_options("no-such-kernel", false).unwrap_err();
    assert!(error.to_string().contains("unknown kernel"));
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

fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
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

fn png_rgb(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let row_bytes = width as usize * 3;
    assert_eq!(pixels.len(), row_bytes * height as usize);
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&pixels[y * row_bytes..(y + 1) * row_bytes]);
    }
    let mut zlib = vec![0x78, 0x01];
    let mut chunks = raw.chunks(65_535).peekable();
    while let Some(part) = chunks.next() {
        let last = chunks.peek().is_none();
        zlib.push(u8::from(last));
        let length = part.len() as u16;
        zlib.extend_from_slice(&length.to_le_bytes());
        zlib.extend_from_slice(&(!length).to_le_bytes());
        zlib.extend_from_slice(part);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    out.extend_from_slice(&png_chunk(b"IHDR", &header));
    out.extend_from_slice(&png_chunk(b"IDAT", &zlib));
    out.extend_from_slice(&png_chunk(b"IEND", &[]));
    out
}

#[test]
#[cfg(feature = "png")]
fn whole_picture_against_imagemagick() {
    use std::process::Command;

    use gambaran::convert::{Space, Target};
    use gambaran::core::decoder::Source;
    use gambaran::{OpenOptions, open};

    if !Command::new("magick")
        .arg("-version")
        .output()
        .is_ok_and(|output| output.status.success())
    {
        return;
    }
    let (width, height) = (83u32, 61u32);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut samples = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height {
        for x in 0..width {
            let plane = [
                (f64::from(x) / 7.0).sin() * 60.0 + 128.0,
                (f64::from(y) / 5.0).cos() * 60.0 + 128.0,
                (((x / 9) % 2) * 200 + 20) as f64,
            ];
            for value in plane {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let noise = ((state >> 33) as f64 / f64::from(1u32 << 31) - 0.5) * 12.0;
                samples.push((value + noise).clamp(0.0, 255.0).round() as u8);
            }
        }
    }
    let dir = std::env::temp_dir().join(format!("gambaran-kernels-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let source = dir.join("in.png");
    std::fs::write(&source, png_rgb(width, height, &samples)).expect("write png");
    let options = || OpenOptions {
        threads: one(),
        ..OpenOptions::default()
    };
    let image = open(Source::from_path(&source), options()).expect("source image");
    let rgb = Target {
        space: Some(Space::Rgb),
        ..Target::default()
    };
    for (name, _, _) in EXPECTED {
        let filter = if *name == "mks2021" {
            "MagicKernelSharp2021"
        } else {
            name
        };
        for (target_width, target_height) in [(166u32, 122u32), (41, 30), (20, 90)] {
            let target = dir.join("out.png");
            let output = Command::new("magick")
                .arg(&source)
                .arg("-filter")
                .arg(filter)
                .arg("-resize")
                .arg(format!("{target_width}x{target_height}!"))
                .arg(&target)
                .output()
                .expect("run ImageMagick");
            assert!(
                output.status.success(),
                "{name} to {target_width}x{target_height}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let expected = open(Source::from_path(&target), options())
                .expect("ImageMagick output")
                .convert(rgb)
                .expect("RGB");
            let resized = image
                .resize(
                    (target_width, target_height),
                    image.resize_options(name, false).expect("kernel"),
                )
                .expect("resize");
            let got = pixels(&resized);
            let want = pixels(&expected);
            assert_eq!(
                got.len(),
                want.len(),
                "{name} to {target_width}x{target_height}"
            );
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| i32::from(*a).abs_diff(i32::from(*b)))
                .max()
                .unwrap_or(0);
            assert!(
                worst <= 1,
                "{name} to {target_width}x{target_height}: worst difference {worst}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}
