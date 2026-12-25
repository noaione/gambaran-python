#![cfg(all(
    feature = "jpeg",
    any(feature = "avif-dav1d", feature = "avif-rav1d"),
    feature = "heif",
    feature = "jxl"
))]
use std::{
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
};

use gambaran::{
    Image, OpenOptions, Profile,
    convert::{Space, Target},
    core::decoder::Source,
    core::error::Result,
    edit::new_image,
    open, tone,
};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn one_thread() -> NonZeroUsize {
    NonZeroUsize::new(1).expect("one thread")
}

fn options() -> OpenOptions {
    OpenOptions {
        threads: one_thread(),
        ..OpenOptions::default()
    }
}

fn open_fixture(name: &str) -> Image {
    open(Source::from_path(fixture(name)), options()).expect("the fixture opens")
}

fn open_bytes(data: &[u8]) -> Result<Image> {
    open(Source::from_bytes(data.to_vec()), options())
}

fn to_f32_vec(image: &Image) -> Vec<f32> {
    image
        .tobytes()
        .expect("pixels")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_ne_bytes(*bytes))
        .collect()
}

fn to_u16(image: &Image) -> Vec<u16> {
    image
        .tobytes()
        .expect("pixels")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| u16::from_ne_bytes(*bytes))
        .collect()
}

fn row_f32(image: &Image, y: usize) -> Vec<f64> {
    let (width, height) = image.size();
    let (width, height) = (width as usize, height as usize);
    let values = to_f32_vec(image);
    let channels = values.len() / (width * height);
    (0..width)
        .map(|x| f64::from(values[(y * width + x) * channels]))
        .collect()
}

fn row_u8(image: &Image, y: usize) -> Vec<f64> {
    let (width, height) = image.size();
    let (width, height) = (width as usize, height as usize);
    let bytes = image.tobytes().expect("pixels");
    let channels = bytes.len() / (width * height);
    (0..width)
        .map(|x| f64::from(bytes[(y * width + x) * channels]) / 255.0)
        .collect()
}

fn close(actual: f64, expected: f64, atol: f64, rtol: f64) -> bool {
    (actual - expected).abs() <= atol + rtol * expected.abs()
}

fn ramp() -> Vec<f64> {
    (0..64).map(|index| index as f64 * 4.0 / 63.0).collect()
}

fn rgb(image: &Image) -> Image {
    image
        .convert(Target {
            space: Some(Space::Rgb),
            ..Target::default()
        })
        .expect("converts to RGB")
}

fn srgb_to_linear(coded: f64) -> f64 {
    if coded <= 0.040_45 {
        coded / 12.92
    } else {
        ((coded + 0.055) / 1.055).powf(2.4)
    }
}

#[test]
fn every_container_rebuilds_the_hdr_picture() {
    let ramp = ramp();
    for name in ["gain.jpg", "gain.avif", "gain.heic", "gain.jxl"] {
        let image = open_fixture(name);
        let gain = image.gain_map().expect("reads").expect("has a gain map");
        assert_eq!(gain.image.size(), (64, 64), "{name}");
        assert_eq!(gain.headroom_base, 0.0, "{name}");
        assert!(gain.headroom_alternate > 1.5, "{name}");

        let hdr = image.apply_gain_map(None).expect("applies");
        assert_eq!(
            (hdr.mode(), hdr.bit_depth(), hdr.size()),
            ("RGB", 32, (64, 64)),
            "{name}"
        );
        assert!(hdr.icc_profile().is_some(), "{name} carries a profile");
        let head = row_f32(&hdr, 8);
        for (index, &expected) in ramp[..56].iter().enumerate() {
            assert!(
                close(head[index], expected, 0.08, 1e-7),
                "{name} headroom row at {index}: got {} want {expected}",
                head[index]
            );
        }

        let sdr = row_f32(&image.apply_gain_map(Some(1.0)).expect("applies"), 8);
        let coded = row_u8(&rgb(&image), 8);
        for index in 0..64 {
            let expected = srgb_to_linear(coded[index]);
            assert!(
                close(sdr[index], expected, 0.005, 1e-7),
                "{name} SDR light at {index}: got {} want {expected}",
                sdr[index]
            );
        }

        let half = row_f32(&image.apply_gain_map(Some(2.0)).expect("applies"), 8);
        for index in 24..64 {
            assert!(
                half[index] > sdr[index],
                "{name} half gain at {index}: {} vs {}",
                half[index],
                sdr[index]
            );
            assert!(
                half[index] < head[index],
                "{name} half gain below headroom at {index}: {} vs {}",
                half[index],
                head[index]
            );
        }
    }
}

#[test]
fn maps_in_the_alternate_colours() {
    let cases: [(&str, [[f64; 3]; 3]); 2] = [
        (
            "gain-cicp.jxl",
            [
                [0.6274, 0.3293, 0.0433],
                [0.0691, 0.9195, 0.0114],
                [0.0164, 0.0880, 0.8956],
            ],
        ),
        (
            "gain-icc.jxl",
            [
                [0.8225, 0.1775, 0.0],
                [0.0332, 0.9668, 0.0],
                [0.0171, 0.0724, 0.9105],
            ],
        ),
    ];
    let own = to_f32_vec(
        &open_fixture("gain.jxl")
            .apply_gain_map(None)
            .expect("applies"),
    );
    for (name, from_srgb) in cases {
        let image = open_fixture(name);
        let found = image.gain_map().expect("reads").expect("has a gain map");
        assert!(!found.use_base_colour, "{name}");
        let moved = to_f32_vec(&image.apply_gain_map(None).expect("applies"));
        assert_eq!(own.len(), moved.len(), "{name}");
        for pixel in (0..moved.len()).step_by(3) {
            for (channel, row) in from_srgb.iter().enumerate() {
                let expected: f64 = (0..3).map(|k| f64::from(own[pixel + k]) * row[k]).sum();
                let got = f64::from(moved[pixel + channel]);
                assert!(
                    close(got, expected, 0.005, 1e-7),
                    "{name} pixel {} channel {channel}: got {got} want {expected}",
                    pixel / 3
                );
            }
        }
    }
}

#[test]
fn the_result_can_be_tone_mapped() {
    let hdr = open_fixture("gain.avif")
        .apply_gain_map(None)
        .expect("applies");
    let target = Profile::builtin("srgb").expect("sRGB");
    let out = hdr
        .tonemap(
            &target,
            None,
            tone::Settings {
                method: "bt2408",
                space: "rgb",
                look: None,
                content_peak: 4.0 * 203.0,
                display_peak: 203.0,
                exposure: 1.0,
            },
        )
        .expect("tonemaps");
    assert_eq!(out.mode(), "RGB");
    assert_eq!(out.bit_depth(), 16);
    let values = to_u16(&out);
    let width = out.size().0 as usize;
    let channels = values.len() / (width * out.size().1 as usize);
    let base = 8 * width * channels;
    for x in 1..width {
        let previous = i32::from(values[base + (x - 1) * channels]);
        let current = i32::from(values[base + x * channels]);
        assert!(
            current - previous >= -256,
            "row 8 fell by {} at {x}",
            previous - current
        );
    }
}

const DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const AC_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

fn huffman_codes(bits: &[u8; 16], values: &[u8]) -> [(u32, u8); 256] {
    let mut codes = [(0u32, 0u8); 256];
    let mut code = 0u32;
    let mut index = 0usize;
    for (offset, &count) in bits.iter().enumerate() {
        let length = offset as u8 + 1;
        for _ in 0..count {
            codes[values[index] as usize] = (code, length);
            code += 1;
            index += 1;
        }
        code <<= 1;
    }
    codes
}

struct Bits {
    out: Vec<u8>,
    value: u32,
    count: u8,
}

impl Bits {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            value: 0,
            count: 0,
        }
    }

    fn put(&mut self, value: u32, length: u8) {
        for shift in (0..length).rev() {
            self.value = (self.value << 1) | ((value >> shift) & 1);
            self.count += 1;
            if self.count == 8 {
                let byte = self.value as u8;
                self.out.push(byte);
                if byte == 0xff {
                    self.out.push(0x00);
                }
                self.value = 0;
                self.count = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.count > 0 {
            let pad = 8 - self.count;
            self.put((1u32 << pad) - 1, pad);
        }
        self.out
    }
}

fn magnitude(value: i32) -> (u32, u32) {
    if value == 0 {
        return (0, 0);
    }
    let magnitude = value.unsigned_abs();
    let category = 32 - magnitude.leading_zeros();
    let bits = if value > 0 {
        value as u32
    } else {
        (value + (1i32 << category) - 1) as u32
    };
    (category, bits)
}

fn write_block(
    writer: &mut Bits,
    dc: &[(u32, u8); 256],
    ac: &[(u32, u8); 256],
    sample: u8,
    previous: &mut i32,
) {
    let coefficient = (i32::from(sample) - 128) * 8;
    let difference = coefficient - *previous;
    *previous = coefficient;
    let (category, bits) = magnitude(difference);
    let (code, length) = dc[category as usize];
    writer.put(code, length);
    if category > 0 {
        writer.put(bits, category as u8);
    }
    let (eob, eob_length) = ac[0];
    writer.put(eob, eob_length);
}

fn dht(out: &mut Vec<u8>, class_id: u8, bits: &[u8; 16], values: &[u8]) {
    let length = (2 + 1 + 16 + values.len()) as u16;
    out.extend_from_slice(&[0xff, 0xc4]);
    out.extend_from_slice(&length.to_be_bytes());
    out.push(class_id);
    out.extend_from_slice(bits);
    out.extend_from_slice(values);
}

/// A baseline JPEG of constant 8x8 blocks, using the standard Huffman tables.
fn jpeg(width: u16, height: u16, components: &[Vec<u8>]) -> Vec<u8> {
    assert!(width.is_multiple_of(8) && height.is_multiple_of(8));
    assert!(!components.is_empty());
    for component in components {
        assert_eq!(component.len(), usize::from(width) * usize::from(height));
    }
    let count = components.len() as u8;
    let mut out = vec![0xff, 0xd8];
    // APP0 JFIF, so three components read as YCbCr.
    out.extend_from_slice(&[
        0xff, 0xe0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    // DQT with every coefficient one.
    out.extend_from_slice(&[0xff, 0xdb, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[1u8; 64]);
    // SOF0, 4:4:4.
    out.extend_from_slice(&[0xff, 0xc0]);
    out.extend_from_slice(&(8 + 3 * u16::from(count)).to_be_bytes());
    out.push(8);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(count);
    for id in 1..=count {
        out.extend_from_slice(&[id, 0x11, 0x00]);
    }
    dht(&mut out, 0x00, &DC_BITS, &DC_VALS);
    dht(&mut out, 0x10, &AC_BITS, &AC_VALS);
    // SOS, one interleaved scan.
    out.extend_from_slice(&[0xff, 0xda]);
    out.extend_from_slice(&(6 + 2 * u16::from(count)).to_be_bytes());
    out.push(count);
    for id in 1..=count {
        out.extend_from_slice(&[id, 0x00]);
    }
    out.extend_from_slice(&[0x00, 0x3f, 0x00]);

    let dc = huffman_codes(&DC_BITS, &DC_VALS);
    let ac = huffman_codes(&AC_BITS, &AC_VALS);
    let mut writer = Bits::new();
    let mut previous = vec![0i32; components.len()];
    let width = usize::from(width);
    for mcu_y in 0..usize::from(height) / 8 {
        for mcu_x in 0..width / 8 {
            for (index, component) in components.iter().enumerate() {
                let x = mcu_x * 8;
                let y = mcu_y * 8;
                let sample = component[y * width + x];
                for dy in 0..8 {
                    for dx in 0..8 {
                        debug_assert_eq!(component[(y + dy) * width + x + dx], sample);
                    }
                }
                write_block(&mut writer, &dc, &ac, sample, &mut previous[index]);
            }
        }
    }
    out.extend_from_slice(&writer.finish());
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

fn white_rgb_jpeg(width: u16, height: u16) -> Vec<u8> {
    let pixels = usize::from(width) * usize::from(height);
    jpeg(
        width,
        height,
        &[vec![255; pixels], vec![128; pixels], vec![128; pixels]],
    )
}

fn split_gray_jpeg(width: u16, height: u16) -> Vec<u8> {
    let width_usize = usize::from(width);
    let mut samples = vec![0u8; width_usize * usize::from(height)];
    for y in 0..usize::from(height) {
        for x in width_usize / 2..width_usize {
            samples[y * width_usize + x] = 255;
        }
    }
    jpeg(width, height, &[samples])
}

fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![0xff, marker];
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn with_exif_orientation(picture: &[u8]) -> Vec<u8> {
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"MM");
    tiff.extend_from_slice(&42u16.to_be_bytes());
    tiff.extend_from_slice(&8u32.to_be_bytes());
    tiff.extend_from_slice(&1u16.to_be_bytes());
    tiff.extend_from_slice(&0x0112u16.to_be_bytes());
    tiff.extend_from_slice(&3u16.to_be_bytes());
    tiff.extend_from_slice(&1u32.to_be_bytes());
    tiff.extend_from_slice(&[0x00, 0x06, 0x00, 0x00]);
    tiff.extend_from_slice(&0u32.to_be_bytes());
    let mut body = b"Exif\0\0".to_vec();
    body.extend_from_slice(&tiff);
    let packet = segment(0xe1, &body);
    // After SOI and the APP0 JFIF segment.
    let at = 2 + 18;
    let mut out = Vec::with_capacity(picture.len() + packet.len());
    out.extend_from_slice(&picture[..at]);
    out.extend_from_slice(&packet);
    out.extend_from_slice(&picture[at..]);
    out
}

fn mpf_segment(main_len: usize, map_len: usize, offset: usize) -> Vec<u8> {
    let mut body = b"MPF\0".to_vec();
    body.extend_from_slice(b"MM");
    body.extend_from_slice(&42u16.to_be_bytes());
    body.extend_from_slice(&8u32.to_be_bytes());
    body.extend_from_slice(&1u16.to_be_bytes());
    body.extend_from_slice(&0xb002u16.to_be_bytes());
    body.extend_from_slice(&7u16.to_be_bytes());
    body.extend_from_slice(&32u32.to_be_bytes());
    body.extend_from_slice(&26u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0x0003_0000u32.to_be_bytes());
    body.extend_from_slice(&(main_len as u32).to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&(map_len as u32).to_be_bytes());
    body.extend_from_slice(&(offset as u32).to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    segment(0xe2, &body)
}

fn ultra_hdr_xmp(base: &[u8], map: &[u8]) -> Vec<u8> {
    let xmp = concat!(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:Description hdrgm:Version="1.0" "#,
        r#"hdrgm:GainMapMax="2" hdrgm:OffsetSDR="0" hdrgm:OffsetHDR="0" "#,
        r#"hdrgm:HDRCapacityMax="2"/></x:xmpmeta>"#
    );
    let mut xmp_body = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    xmp_body.extend_from_slice(xmp.as_bytes());
    let packet = segment(0xe1, &xmp_body);
    let mut map_file = Vec::with_capacity(packet.len() + map.len());
    map_file.extend_from_slice(&map[..2]);
    map_file.extend_from_slice(&packet);
    map_file.extend_from_slice(&map[2..]);

    let index_len = mpf_segment(base.len(), map_file.len(), 0).len();
    let offset = base.len() + index_len - (2 + 8);
    let index = mpf_segment(base.len(), map_file.len(), offset);
    assert_eq!(index.len(), index_len);

    let mut out = Vec::with_capacity(base.len() + index.len() + map_file.len());
    out.extend_from_slice(&base[..2]);
    out.extend_from_slice(&index);
    out.extend_from_slice(&base[2..]);
    out.extend_from_slice(&map_file);
    out
}

#[test]
fn xmp_gain_map() {
    let base = white_rgb_jpeg(32, 16);
    let map = split_gray_jpeg(16, 8);
    let image = open_bytes(&ultra_hdr_xmp(&base, &map)).expect("opens");
    let found = image.gain_map().expect("reads").expect("has a gain map");
    assert_eq!(found.max, [2.0; 3]);
    assert_eq!(found.min, [0.0; 3]);
    assert_eq!(found.headroom_alternate, 2.0);
    let out = row_f32(&image.apply_gain_map(None).expect("applies"), 8);
    for (index, &value) in out[..12].iter().enumerate() {
        assert!(
            close(value, 1.0, 0.02, 1e-7),
            "left pixel {index}: got {value}"
        );
    }
    for (offset, &value) in out[out.len() - 12..].iter().enumerate() {
        assert!(
            close(value, 4.0, 0.08, 1e-7),
            "right pixel {}: got {value}",
            out.len() - 12 + offset
        );
    }
}

#[test]
fn the_map_turns_with_the_picture() {
    let base = with_exif_orientation(&white_rgb_jpeg(32, 16));
    let map = split_gray_jpeg(16, 8);
    let image = open_bytes(&ultra_hdr_xmp(&base, &map)).expect("opens");
    assert_eq!(image.size(), (16, 32));
    let found = image.gain_map().expect("reads").expect("has a gain map");
    assert_eq!(found.image.size(), (8, 16));
    let hdr = image.apply_gain_map(None).expect("applies");
    for y in 0..12 {
        for value in row_f32(&hdr, y) {
            assert!(close(value, 1.0, 0.02, 1e-7), "row {y}: got {value}");
        }
    }
    for y in 20..32 {
        for value in row_f32(&hdr, y) {
            assert!(close(value, 4.0, 0.08, 1e-7), "row {y}: got {value}");
        }
    }
}

#[test]
fn no_gain_map() {
    let image = open_bytes(&white_rgb_jpeg(32, 16)).expect("opens");
    assert!(image.gain_map().expect("reads").is_none());
    let made = new_image("RGB", (4, 4), None, 8, None, one_thread()).expect("makes an image");
    assert!(made.gain_map().expect("reads").is_none());
    let error = image
        .apply_gain_map(None)
        .err()
        .expect("no gain map")
        .to_string();
    assert!(error.contains("no gain map"), "{error}");
    let error = image
        .apply_gain_map(Some(0.5))
        .err()
        .expect("headroom below SDR")
        .to_string();
    assert!(error.contains("headroom"), "{error}");
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
}

#[test]
fn damaged_gain_maps_do_not_crash() {
    for name in ["gain.jpg", "gain.avif", "gain.heic", "gain.jxl"] {
        let data = std::fs::read(fixture(name)).expect("reads the fixture");
        let mut rng = Rng::new(data.len() as u64);
        for round in 0..150 {
            let mut damaged = data.clone();
            for _ in 0..4 {
                let at = 12 + rng.below(data.len() - 12);
                damaged[at] = rng.below(256) as u8;
            }
            let outcome = catch_unwind(AssertUnwindSafe(move || {
                if let Ok(image) = open_bytes(&damaged) {
                    let _ = image.apply_gain_map(None);
                }
            }));
            assert!(outcome.is_ok(), "{name} panicked at round {round}");
        }
    }
}
