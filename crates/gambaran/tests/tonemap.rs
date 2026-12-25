use std::{
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use gambaran::{
    Image, OpenOptions,
    convert::Target,
    core::decoder::Source,
    core::error::Result,
    edit::{Samples, from_samples, new_image},
    open,
    profile::Profile,
    tone,
};

const NITS: [f64; 10] = [
    0.0, 1.0, 10.0, 50.0, 100.0, 203.0, 400.0, 700.0, 1000.0, 4000.0,
];

const M1: f64 = 0.159_301_757_812_5;
const M2: f64 = 78.843_75;
const C1: f64 = 0.835_937_5;
const C2: f64 = 18.851_562_5;
const C3: f64 = 18.687_5;
const SDR_WHITE: f32 = 203.0;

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

fn open_bytes(data: &[u8]) -> Image {
    open(Source::from_bytes(data.to_vec()), options()).expect("the bytes open")
}

fn pq(nits: f64) -> f64 {
    let power = (nits / 10000.0).clamp(0.0, 1.0).powf(M1);
    ((C1 + C2 * power) / (1.0 + C3 * power)).powf(M2)
}

fn pq_nits(coded: f64) -> f64 {
    let power = coded.powf(1.0 / M2);
    ((power - C1).max(0.0) / (C2 - C3 * power)).powf(1.0 / M1) * 10000.0
}

fn srgb(light: f64) -> f64 {
    let curve = 1.055 * light.powf(1.0 / 2.4) - 0.055;
    let coded = if light <= 0.003_130_8 {
        light * 12.92
    } else {
        curve
    };
    (coded * 255.0).round_ties_even()
}

/// The EETF of ITU-R BT.2408 annex 5, with black at zero, as 8-bit sRGB.
fn bt2408(nits: f64, content: f64) -> f64 {
    let top = pq(content);
    let value = (pq(nits) / top).min(1.0);
    let peak = pq(f64::from(SDR_WHITE)) / top;
    let knee = 1.5 * peak - 0.5;
    let t = (value - knee) / (1.0 - knee);
    let spline = (2.0 * t.powi(3) - 3.0 * t.powi(2) + 1.0) * knee
        + (t.powi(3) - 2.0 * t.powi(2) + t) * (1.0 - knee)
        + (-2.0 * t.powi(3) + 3.0 * t.powi(2)) * peak;
    let mapped = if value < knee { value } else { spline };
    let light = pq_nits(mapped * top) / f64::from(SDR_WHITE);
    srgb(light.min(1.0))
}

fn close(actual: f64, expected: f64, atol: f64, rtol: f64) -> bool {
    (actual - expected).abs() <= atol + rtol * expected.abs()
}

fn map(
    image: &Image,
    target: &str,
    input: Option<&str>,
    method: &str,
    space: &str,
    look: Option<[[f32; 3]; 4]>,
    content_peak: Option<f32>,
) -> Result<Image> {
    let target = Profile::builtin(target).expect("target profile");
    let given = input.map(|name| Profile::builtin(name).expect("input profile"));
    let content_peak = content_peak
        .or_else(|| image.content_peak())
        .unwrap_or(1000.0);
    image.tonemap(
        &target,
        given.as_ref(),
        tone::Settings {
            method,
            space,
            look,
            content_peak,
            display_peak: SDR_WHITE,
            exposure: 1.0,
        },
    )
}

fn eight_bit(image: &Image) -> Vec<u8> {
    let converted = image
        .convert(Target {
            depth: Some(8),
            ..Target::default()
        })
        .expect("converts to 8 bits");
    converted.tobytes().expect("pixels")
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

fn gray_row(values: &[f64], depth: u8) -> Image {
    let top = ((1u32 << depth) - 1) as f64;
    let coded: Vec<u16> = values
        .iter()
        .map(|value| (value * top).round_ties_even() as u16)
        .collect();
    let mut flat = Vec::with_capacity(coded.len() * 3);
    for value in &coded {
        flat.extend_from_slice(&[*value, *value, *value]);
    }
    let samples = if depth == 8 {
        Samples::U8(flat.into_iter().map(|value| value as u8).collect())
    } else {
        Samples::U16(flat)
    };
    from_samples(
        samples,
        vec![1, values.len(), 3],
        None,
        Some(depth),
        None,
        None,
        one_thread(),
    )
    .expect("makes a gray row")
}

fn rgb_from_nits(nits: &[[f64; 3]]) -> Image {
    let mut samples = Vec::with_capacity(nits.len() * 3);
    for pixel in nits {
        for &value in pixel {
            samples.push((pq(value) * 65535.0).round_ties_even() as u16);
        }
    }
    from_samples(
        Samples::U16(samples),
        vec![1, nits.len(), 3],
        None,
        None,
        None,
        None,
        one_thread(),
    )
    .expect("makes an RGB image")
}

fn stored_pq_nits(depth: u8) -> Vec<f64> {
    let top = ((1u32 << depth) - 1) as f64;
    NITS.iter()
        .map(|&nits| pq_nits((pq(nits) * top).round_ties_even() / top))
        .collect()
}

#[test]
fn pq_matches_bt2408() {
    let pq_values: Vec<f64> = NITS.iter().map(|&nits| pq(nits)).collect();
    for depth in [8u8, 10, 12, 16] {
        for content in [1000.0f64, 4000.0] {
            let image = gray_row(&pq_values, depth);
            let out = map(
                &image,
                "srgb",
                Some("bt2020-pq"),
                "bt2408",
                "rgb",
                None,
                Some(content as f32),
            )
            .expect("tonemaps");
            assert_eq!(out.mode(), "RGB");
            assert_eq!(out.bit_depth(), depth);
            let result = eight_bit(&out);
            for index in 0..NITS.len() {
                let red = result[index * 3];
                let green = result[index * 3 + 1];
                let blue = result[index * 3 + 2];
                assert_eq!(red, green, "neutral gray stays neutral");
                assert_eq!(green, blue, "neutral gray stays neutral");
            }
            let stored = stored_pq_nits(depth);
            for (index, &stored_nits) in stored.iter().enumerate() {
                let want = bt2408(stored_nits, content);
                let got = f64::from(result[index * 3]);
                assert!(
                    (got - want).abs() <= 1.0,
                    "depth {depth} content {content}: index {index} got {got} want {want}"
                );
            }
        }
    }
}

#[test]
fn hlg_matches_bt2408() {
    let signal = [0.0f64, 0.25, 0.5, 0.75, 1.0];
    let nits: Vec<f64> = signal
        .iter()
        .map(|&value| {
            let scene = if value <= 0.5 {
                value * value / 3.0
            } else {
                (((value - 0.559_910_73) / 0.178_832_77).exp() + 0.284_668_92) / 12.0
            };
            1000.0 * scene.powf(1.2)
        })
        .collect();
    let image = gray_row(&signal, 16);
    let out = map(
        &image,
        "srgb",
        Some("bt2020-hlg"),
        "bt2408",
        "rgb",
        None,
        None,
    )
    .expect("tonemaps");
    let result = eight_bit(&out);
    for (index, expected) in nits.iter().enumerate() {
        let want = bt2408(*expected, 1000.0);
        let got = f64::from(result[index * 3]);
        assert!(
            (got - want).abs() <= 1.0,
            "signal {}: got {got} want {want}",
            signal[index]
        );
    }
}

#[test]
fn float_is_light_with_one_at_sdr_white() {
    let light = [0.0f32, 0.05, 0.5, 1.0, 4.0];
    let mut samples = Vec::with_capacity(light.len() * 3);
    for &value in &light {
        samples.extend_from_slice(&[value, value, value]);
    }
    let image = from_samples(
        Samples::F32(samples),
        vec![1, light.len(), 3],
        None,
        None,
        None,
        None,
        one_thread(),
    )
    .expect("makes a float image");
    let out = map(&image, "srgb", None, "bt2408", "rgb", None, Some(1000.0)).expect("tonemaps");
    assert_eq!(out.bit_depth(), 16);
    let result = eight_bit(&out);
    for (index, &value) in light.iter().enumerate() {
        let want = bt2408(f64::from(value * 203.0f32), 1000.0);
        let got = f64::from(result[index * 3]);
        assert!(
            (got - want).abs() <= 1.0,
            "value {value}: got {got} want {want}"
        );
    }
}

#[test]
fn wide_gamut_is_converted() {
    let samples: Vec<u16> = [pq(100.0), 0.0, 0.0]
        .iter()
        .map(|&value| (value * 65535.0).round_ties_even() as u16)
        .collect();
    let image = from_samples(
        Samples::U16(samples),
        vec![1, 1, 3],
        None,
        Some(16),
        None,
        None,
        one_thread(),
    )
    .expect("makes an image");
    let out = map(
        &image,
        "srgb",
        Some("bt2020-pq"),
        "clamp",
        "rgb",
        None,
        None,
    )
    .expect("tonemaps");
    let result = eight_bit(&out);
    let want = srgb(1.6605 * 100.0 / 203.0);
    assert!(
        (f64::from(result[0]) - want).abs() <= 1.0,
        "red got {} want {want}",
        result[0]
    );
    assert_eq!(&result[1..3], &[0, 0]);
}

#[test]
#[cfg(all(
    any(feature = "avif-dav1d", feature = "avif-rav1d"),
    feature = "heif",
    feature = "jxl"
))]
fn files_that_say_they_are_pq() {
    for name in ["pq.avif", "pq.heic", "pq.jxl"] {
        let image = open_fixture(name);
        let peak = image.content_peak().expect("states a peak");
        assert_eq!(
            peak,
            if name.ends_with("jxl") {
                10000.0
            } else {
                800.0
            },
            "{name}"
        );
        let out = map(&image, "srgb", None, "bt2408", "rgb", None, None).expect("tonemaps");
        let result = eight_bit(&out);
        let expected_nits = [10.0, 100.0, 203.0, 1000.0];
        for (index, &nits) in expected_nits.iter().enumerate() {
            let want = bt2408(nits, f64::from(peak));
            let x = 8 + index * 16;
            for channel in 0..3 {
                let got = f64::from(result[x * 3 + channel]);
                assert!(
                    (got - want).abs() <= 2.0,
                    "{name} patch {index} channel {channel}: got {got} want {want}"
                );
            }
        }
        assert!(out.icc_profile().is_some(), "{name} carries a profile");
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in bytes {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    let mut crc_input = Vec::with_capacity(4 + body.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(body);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

/// A zlib stream of one stored deflate block, which needs no compressor.
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01, 0x01];
    let length = data.len() as u16;
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(&(!length).to_le_bytes());
    out.extend_from_slice(data);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn pq_png(value: u8) -> Vec<u8> {
    let mut header = Vec::new();
    header.extend_from_slice(&4u32.to_be_bytes());
    header.extend_from_slice(&4u32.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut raw = Vec::new();
    for _ in 0..4 {
        raw.extend_from_slice(&[0]);
        for _ in 0..4 {
            raw.extend_from_slice(&[value, value, value]);
        }
    }
    let mut clli = Vec::new();
    clli.extend_from_slice(&(600u32 * 10_000).to_be_bytes());
    clli.extend_from_slice(&(100u32 * 10_000).to_be_bytes());
    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    out.extend_from_slice(&chunk(b"IHDR", &header));
    out.extend_from_slice(&chunk(b"cICP", &[9, 16, 0, 1]));
    out.extend_from_slice(&chunk(b"cLLI", &clli));
    out.extend_from_slice(&chunk(b"IDAT", &zlib_stored(&raw)));
    out.extend_from_slice(&chunk(b"IEND", &[]));
    out
}

#[test]
#[cfg(feature = "png")]
fn png_states_pq_and_its_light_level() {
    let value = (pq(100.0) * 255.0).round_ties_even() as u8;
    let image = open_bytes(&pq_png(value));
    assert_eq!(image.content_peak(), Some(600.0));
    let out = map(&image, "srgb", None, "bt2408", "rgb", None, None).expect("tonemaps");
    let result = eight_bit(&out);
    let want = bt2408(pq_nits(f64::from(value) / 255.0), 600.0);
    let got = f64::from(result[0]);
    assert!(
        (got - want).abs() <= 1.0,
        "got {got} want {want} from value {value}"
    );
}

#[test]
fn every_method_keeps_order() {
    let methods = [
        "reinhard",
        "reinhard-tuned",
        "reinhard-extended",
        "reinhard-jodie",
        "filmic",
        "filmic-spline",
        "aces",
        "agx",
        "agx-punchy",
        "agx-golden",
        "clamp",
    ];
    let coded: Vec<u16> = NITS
        .iter()
        .map(|&nits| (pq(nits) * 65535.0).round_ties_even() as u16)
        .collect();
    let mut samples = Vec::with_capacity(NITS.len() * 4);
    for &value in &coded {
        samples.extend_from_slice(&[value, value, value, value]);
    }
    let image = from_samples(
        Samples::U16(samples),
        vec![1, NITS.len(), 4],
        None,
        Some(16),
        None,
        None,
        one_thread(),
    )
    .expect("makes an RGBA image");
    for method in methods {
        let out =
            map(&image, "srgb", Some("bt2020-pq"), method, "rgb", None, None).expect("tonemaps");
        let values = to_u16(&out);
        for index in 0..NITS.len() {
            if index > 0 {
                let previous = i32::from(values[(index - 1) * 4]);
                let current = i32::from(values[index * 4]);
                assert!(
                    current >= previous,
                    "{method}: red fell from {previous} to {current} at {index}"
                );
            }
            assert_eq!(
                values[index * 4 + 3],
                coded[index],
                "{method}: alpha at {index}"
            );
        }
    }
}

#[test]
fn refusals() {
    let sdr = new_image("RGB", (2, 2), None, 8, None, one_thread()).expect("makes an image");
    let error = map(&sdr, "srgb", None, "bt2408", "rgb", None, None)
        .err()
        .expect("sRGB is not HDR")
        .to_string();
    assert!(error.contains("not PQ or HLG"), "{error}");

    let pq_values: Vec<f64> = NITS.iter().map(|&nits| pq(nits)).collect();
    let hdr = gray_row(&pq_values, 16);

    let error = map(&hdr, "srgb", Some("bt2020-pq"), "magic", "rgb", None, None)
        .err()
        .expect("unknown method")
        .to_string();
    assert!(error.contains("unknown"), "{error}");

    let error = map(
        &hdr,
        "srgb",
        Some("bt2020-pq"),
        "bt2408",
        "rgb",
        None,
        Some(0.0),
    )
    .err()
    .expect("content peak must be positive")
    .to_string();
    assert!(error.contains("positive"), "{error}");

    let error = map(&hdr, "gray", Some("bt2020-pq"), "bt2408", "rgb", None, None)
        .err()
        .expect("gray target")
        .to_string();
    assert!(error.contains("RGB"), "{error}");
}

#[test]
fn every_space_maps_gray_the_same() {
    let pq_values: Vec<f64> = NITS.iter().map(|&nits| pq(nits)).collect();
    for space in ["rgb", "yrg", "jzazbz"] {
        for depth in [8u8, 10, 16] {
            let image = gray_row(&pq_values, depth);
            let out = map(
                &image,
                "srgb",
                Some("bt2020-pq"),
                "bt2408",
                space,
                None,
                None,
            )
            .expect("tonemaps");
            assert_eq!(out.bit_depth(), depth, "{space} depth {depth}");
            let result = eight_bit(&out);
            let stored = stored_pq_nits(depth);
            let mut spread = 0i32;
            for index in 0..NITS.len() {
                let red = i32::from(result[index * 3]);
                let green = i32::from(result[index * 3 + 1]);
                let blue = i32::from(result[index * 3 + 2]);
                let high = red.max(green).max(blue);
                let low = red.min(green).min(blue);
                spread = spread.max(high - low);
                let want = bt2408(stored[index], 1000.0);
                let got = f64::from(result[index * 3 + 1]);
                assert!(
                    (got - want).abs() <= 1.0,
                    "{space} depth {depth} index {index}: got {got} want {want}"
                );
            }
            assert!(spread <= 1, "{space} depth {depth}: spread {spread}");
        }
    }
}

#[test]
fn spaces_treat_colour_differently() {
    let image = rgb_from_nits(&[[300.0, 60.0, 20.0]]);
    let light = |space: &str| -> [f64; 3] {
        let out = map(
            &image,
            "bt2020",
            Some("bt2020-pq"),
            "reinhard",
            space,
            None,
            None,
        )
        .expect("tonemaps");
        let values = to_u16(&out);
        let curve = |coded: f64| {
            if coded < 0.0812 {
                coded / 4.5
            } else {
                ((coded + 0.099) / 1.099).powf(1.0 / 0.45)
            }
        };
        [
            curve(f64::from(values[0]) / 65535.0),
            curve(f64::from(values[1]) / 65535.0),
            curve(f64::from(values[2]) / 65535.0),
        ]
    };
    let yrg = light("yrg");
    let ratios = [yrg[0] / yrg[0], yrg[1] / yrg[0], yrg[2] / yrg[0]];
    for (actual, desired) in ratios.into_iter().zip([1.0, 0.2, 1.0 / 15.0]) {
        assert!(
            close(actual, desired, 0.0, 0.02),
            "yrg ratio {actual} vs {desired}"
        );
    }
    let rgb = light("rgb");
    assert!(rgb[1] / rgb[0] > 0.25, "rgb ratios {}", rgb[1] / rgb[0]);
    let perceived = light("jzazbz");
    assert!(
        perceived[0] > perceived[1] && perceived[1] > perceived[2],
        "jzazbz order {perceived:?}"
    );
}

#[test]
fn custom_agx_look() {
    let image = rgb_from_nits(&[[300.0, 60.0, 20.0], [20.0, 90.0, 500.0]]);
    let mapped = |method: &str, look: Option<[[f32; 3]; 4]>| -> Vec<u16> {
        let out =
            map(&image, "srgb", Some("bt2020-pq"), method, "rgb", look, None).expect("tonemaps");
        to_u16(&out)
    };
    let plain: [[f32; 3]; 4] = [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
    ];
    let presets: [(&str, [[f32; 3]; 4]); 3] = [
        ("agx", plain),
        ("agx-punchy", [[1.0; 3], [1.0; 3], [1.4; 3], [0.0; 3]]),
        (
            "agx-golden",
            [
                [1.0, 0.9, 0.5],
                [0.8, 0.8, 0.8],
                [1.2, 1.2, 1.2],
                [0.0, 0.0, 0.0],
            ],
        ),
    ];
    for (method, look) in presets {
        assert_eq!(
            mapped("agx-custom", Some(look)),
            mapped(method, None),
            "preset {method}"
        );
    }
    let punchy = mapped("agx-punchy", None);
    let lifted = mapped(
        "agx-custom",
        Some([[1.0; 3], [1.0; 3], [1.0; 3], [0.2, 0.0, 0.0]]),
    );
    let base_agx = mapped("agx", None);
    for index in 0..lifted.len() / 3 {
        assert!(
            lifted[index * 3] > base_agx[index * 3],
            "offset lifts red at pixel {index}"
        );
    }
    let dim = mapped("agx-custom", Some([[0.5; 3], [1.0; 3], [1.0; 3], [0.0; 3]]));
    let plain_mapped = mapped("agx-custom", Some(plain));
    for (got, limit) in dim.iter().zip(&plain_mapped) {
        assert!(got <= limit, "slope dims {got} vs {limit}");
    }
    assert_ne!(dim, punchy);
}

#[test]
fn space_and_look_refusals() {
    let pq_values: Vec<f64> = NITS.iter().map(|&nits| pq(nits)).collect();
    let image = gray_row(&pq_values, 16);
    let refused = |space: &str, method: &str, look: Option<[[f32; 3]; 4]>| -> String {
        map(&image, "srgb", Some("bt2020-pq"), method, space, look, None)
            .err()
            .expect("refused")
            .to_string()
    };
    let error = refused("lab", "bt2408", None);
    assert!(error.contains("unknown space"), "{error}");
    let error = refused(
        "rgb",
        "bt2408",
        Some([[2.0; 3], [1.0; 3], [1.0; 3], [0.0; 3]]),
    );
    assert!(error.contains("look is for"), "{error}");
    let error = refused("rgb", "agx-custom", None);
    assert!(error.contains("needs a look"), "{error}");
    // A look is a fixed four-slot array, so an unknown key cannot be written.
}

#[test]
fn colours_match_an_independent_implementation() {
    let image = rgb_from_nits(&[
        [400.0, 40.0, 40.0],
        [40.0, 400.0, 40.0],
        [40.0, 40.0, 400.0],
        [900.0, 500.0, 100.0],
    ]);
    let cases: [(&str, [[u8; 3]; 4]); 2] = [
        (
            "yrg",
            [[255, 0, 65], [0, 246, 22], [49, 82, 255], [255, 166, 55]],
        ),
        (
            "jzazbz",
            [[255, 55, 79], [0, 255, 67], [54, 95, 255], [255, 188, 106]],
        ),
    ];
    for (space, expected) in cases {
        let out = map(
            &image,
            "srgb",
            Some("bt2020-pq"),
            "reinhard",
            space,
            None,
            None,
        )
        .expect("tonemaps");
        let result = eight_bit(&out);
        for (pixel, want) in expected.iter().enumerate() {
            for channel in 0..3 {
                let got = i32::from(result[pixel * 3 + channel]);
                let wanted = i32::from(want[channel]);
                assert!(
                    (got - wanted).abs() <= 1,
                    "{space} pixel {pixel} channel {channel}: got {got} want {wanted}"
                );
            }
        }
    }
}
