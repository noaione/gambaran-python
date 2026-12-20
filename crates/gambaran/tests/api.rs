use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use gambaran::core::decoder::Source;
use gambaran::{
    OpenOptions,
    convert::{Space, Target},
    open,
    profile::Profile,
    tone,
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

#[test]
#[cfg(all(feature = "png", feature = "hdr"))]
fn opens_converts_resizes_and_tonemaps() {
    let path = fixture("cicp-rgb8.png");
    let image = open(
        Source::from_path(&path),
        OpenOptions {
            threads: one_thread(),
            ..OpenOptions::default()
        },
    )
    .expect("the fixture opens");
    assert!(image.width() > 0 && image.height() > 0);

    let rgb = image
        .convert(Target {
            space: Some(Space::Rgb),
            ..Target::default()
        })
        .expect("converts to RGB");
    assert_eq!(rgb.layout().space, Space::Rgb);

    let options = rgb.resize_options("lanczos3", false).expect("known kernel");
    let smaller = rgb.resize((8, 8), options).expect("resizes");
    assert_eq!(smaller.size(), (8, 8));

    let hdr = open(
        Source::from_path(fixture("hdr-flat.hdr")),
        OpenOptions {
            threads: one_thread(),
            ..OpenOptions::default()
        },
    )
    .expect("the HDR fixture opens");
    let srgb = Profile::builtin("srgb").expect("sRGB profile");
    let mapped = hdr
        .tonemap(
            &srgb,
            None,
            tone::Settings {
                method: "bt2408",
                space: "rgb",
                look: None,
                content_peak: hdr.content_peak().unwrap_or(1000.0),
                display_peak: 203.0,
                exposure: 1.0,
            },
        )
        .expect("tonemaps");
    assert_eq!(mapped.layout().space, Space::Rgb);
}
