//! A picture cut short, read as far as it goes.
//!
//! Formats that store raw rows know their whole length from the header, so the
//! missing tail is made up as zeros and the ordinary readers do the rest. A coded
//! stream has no such length: PNG keeps what it decoded itself, and a JPEG's
//! decoder is lenient on its own.

#[cfg(feature = "bmp")]
use crate::formats::bmp;
#[cfg(feature = "farbfeld")]
use crate::formats::farbfeld;
#[cfg(feature = "pnm")]
use crate::formats::pnm;
#[cfg(feature = "tga")]
use crate::formats::tga;
use crate::{decoder::ImageInfo, error::Result};
#[cfg(any(
    feature = "bmp",
    feature = "farbfeld",
    feature = "pnm",
    feature = "tga"
))]
use crate::{decoder::Source, formats::identify::Format};

/// Replaces a source cut short with one padded with zeros up to the length its
/// header states. Anything else is left as it is.
///
/// # Errors
///
/// Returns [`ImgSeqError`](crate::error::ImgSeqError) when the file cannot be read.
pub fn pad(info: &mut ImageInfo) -> Result<()> {
    #[cfg(not(any(
        feature = "bmp",
        feature = "farbfeld",
        feature = "pnm",
        feature = "tga"
    )))]
    {
        let _ = info;
        Ok(())
    }
    #[cfg(any(
        feature = "bmp",
        feature = "farbfeld",
        feature = "pnm",
        feature = "tga"
    ))]
    {
        let length: fn(&[u8]) -> Option<usize> = match info.route {
            #[cfg(feature = "pnm")]
            Some(Format::Pnm) => pnm::full_length,
            #[cfg(feature = "farbfeld")]
            Some(Format::Farbfeld) => farbfeld::full_length,
            #[cfg(feature = "bmp")]
            Some(Format::Bmp) => bmp::full_length,
            #[cfg(feature = "tga")]
            Some(Format::Tga) => tga::full_length,
            _ => return Ok(()),
        };
        let data = info.source.read_all()?;
        let Some(full) = length(&data).filter(|&full| full > data.len()) else {
            return Ok(());
        };
        let mut padded = Vec::new();
        padded
            .try_reserve_exact(full)
            .map_err(|_| crate::error::ImgSeqError::new("image does not fit in memory"))?;
        padded.extend_from_slice(&data);
        padded.resize(full, 0);
        info.source = Source::Bytes {
            name: info.source.as_path().map(Into::into),
            data: padded.into(),
        };
        Ok(())
    }
}

#[cfg(all(
    test,
    all(
        feature = "bmp",
        feature = "farbfeld",
        feature = "pnm",
        feature = "tga"
    )
))]
mod tests {
    use super::pad;
    use crate::decoder::{ProbeOptions, Source, probe_source_with};

    const RAW: &[&str] = &[
        "alpha-rgba16.ff",
        "pnm-p4.pbm",
        "pnm-p5.pgm",
        "pnm-p5-16.pgm",
        "pnm-p6.ppm",
        "pnm-p7-rgba.pam",
        "pnm-p7-rgb16.pam",
        "bmp-depth1.bmp",
        "bmp-depth4.bmp",
        "bmp-depth8.bmp",
        "bmp-depth24.bmp",
        "bmp-rgb32.bmp",
        "bmp-topdown24.bmp",
        "tga-gray8.tga",
        "tga-rgb24.tga",
        "tga-rgb16.tga",
        "tga-mapped8.tga",
    ];

    /// The header's length is the file's own, and a cut file grows back to it with
    /// the bytes it kept left alone.
    #[test]
    #[cfg(all(
        feature = "bmp",
        feature = "farbfeld",
        feature = "pnm",
        feature = "tga"
    ))]
    fn a_cut_file_is_padded_to_its_stated_length() {
        for name in RAW {
            let whole = std::fs::read(crate::fixture(name)).expect("the fixture is read");
            let cut = whole[..whole.len() * 2 / 3].to_vec();
            let source = Source::from_bytes_named(*name, cut.clone());
            let mut info = probe_source_with(source, ProbeOptions::default())
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            pad(&mut info).expect("the pad is made");
            let padded = info.source.read_all().expect("the bytes are read");
            // A tga or bmp may carry a footer or slack past its pixels.
            assert!(
                padded.len() >= cut.len() && padded.len() <= whole.len(),
                "{name}"
            );
            assert_eq!(&padded[..cut.len()], &cut[..], "{name}");
            assert!(padded[cut.len()..].iter().all(|&byte| byte == 0), "{name}");
        }
    }

    #[test]
    #[cfg(all(
        feature = "bmp",
        feature = "farbfeld",
        feature = "pnm",
        feature = "tga"
    ))]
    fn a_whole_file_and_a_coded_one_are_left_alone() {
        let length = |name: &str, bytes: Vec<u8>| {
            let mut info = probe_source_with(
                Source::from_bytes_named(name, bytes),
                ProbeOptions::default(),
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            pad(&mut info).expect("the pad is made");
            info.source.read_all().expect("the bytes are read").len()
        };
        for name in RAW {
            let whole = std::fs::read(crate::fixture(name)).expect("the fixture is read");
            assert_eq!(length(name, whole.clone()), whole.len(), "{name}");
        }
        // Run-length coding and ASCII digits have no length to pad to.
        for name in ["tga-rgb24-rle.tga", "bmp-rle8.bmp", "pnm-p3.ppm"] {
            let whole = std::fs::read(crate::fixture(name)).expect("the fixture is read");
            let cut = whole[..whole.len() * 9 / 10].to_vec();
            assert_eq!(length(name, cut.clone()), cut.len(), "{name}");
        }
    }
}
