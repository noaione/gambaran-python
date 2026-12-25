#[cfg(all(feature = "avif-dav1d", feature = "avif-rav1d"))]
compile_error!("features `avif-dav1d` and `avif-rav1d` are mutually exclusive; enable only one");

pub mod animation;
pub mod decoder;
pub mod formats;
pub mod gainmap;
pub mod truncated;

pub use decoder::{decode, decode_reduced, probe, probe_segment, probe_segments};
pub use gambaran_dasar as core;

#[allow(unused_imports)]
pub(crate) use gambaran_dasar::{color, error, exif, layout, pixel};

#[cfg(test)]
pub(crate) fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate sits under crates/")
        .parent()
        .expect("crates sits under workspace root")
        .join("tests")
        .join("fixtures")
        .join(name)
}
