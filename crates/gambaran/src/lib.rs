//! Image API: lazy decoding, operations and colour management.

pub mod edit;
pub mod gain;
pub mod image;
pub mod profile;

pub use gambaran_dasar as core;
pub use gambaran_operasi::{convert, filter, icc, kernels, ops, resize, tone};

pub use edit::Samples;
pub use gain::GainMap;
pub use gambaran_dasar::decoder::Source;
pub use gambaran_dasar::identify::Format;
pub use image::{Image, OpenOptions, open};
pub use profile::{Profile, Transform};

use gambaran_dasar::error::{ImgSeqError, Result};
use gambaran_operasi::convert::Space;

/// Which kind of profile describes a layout.
#[must_use]
pub fn family(space: Space) -> Space {
    match space {
        Space::Gray => Space::Gray,
        Space::Cmyk | Space::Lab | Space::Xyz => space,
        _ => Space::Rgb,
    }
}

/// Whether a side is within the size this library accepts.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when either side is zero or too large.
pub fn check_size((width, height): (u32, u32)) -> Result<()> {
    let side = 1..=resize::MAX_SIDE;
    if side.contains(&width) && side.contains(&height) {
        Ok(())
    } else {
        Err(ImgSeqError::new(format!(
            "a side is 1 to {} pixels",
            resize::MAX_SIDE
        )))
    }
}
