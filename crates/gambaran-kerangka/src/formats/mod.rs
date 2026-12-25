//! Decoding paths that belong to one container or codec family.
//!
//! Every module here is compiled in only when its format's feature is enabled.
//! A feature may pull in the formats whose payloads it embeds: icons hold
//! bitmaps and pngs, icns holds pngs and jpeg 2000 stills, and heif shares the
//! avif container's box walk.
//!
//! A module exposes two entry points for [`decoder::decode`](crate::decoder::decode):
//!
//! - `handles(info)` — whether this module owns that image
//! - `decode(info)` — decode it into the planes, or the interleaved buffer, the
//!   frame writer expects, with the same timings and the same consistency checks
//!   as the `image` path
//!
//! A module that can describe a file from its own container without decoding it
//! also exposes `image_info` for the probe, which reads the open the router
//! already made rather than making one of its own, where
//! `route` is what [`identify::route`] named for the file -- a module the route
//! already names answers without reading the head -- and `output_format` for the
//! files it describes but leaves to the `image` path: [`heif`] answers both, and
//! [`avif`] answers them for a file the `image` decoder would have had to decode
//! whole before it could report a size.
//!
//! A module that only reads a container exposes neither, because the generic
//! path decodes those files: [`png`] answers what a png states about the colour
//! of its samples and decodes the still image itself with zune-png.

#[cfg(any(feature = "avif-dav1d", feature = "avif-rav1d", feature = "avif-av2"))]
pub mod avif;
#[cfg(feature = "bmp")]
pub mod bmp;
#[cfg(any(feature = "avif-dav1d", feature = "avif-rav1d", feature = "heif"))]
pub(crate) mod coded;
#[cfg(feature = "dds")]
pub mod dds;
#[cfg(feature = "exr")]
pub mod exr;
#[cfg(feature = "farbfeld")]
pub mod farbfeld;
#[cfg(feature = "gif")]
pub mod gif;
#[cfg(feature = "hdr")]
pub mod hdr;
#[cfg(feature = "heif")]
pub mod heif;
#[cfg(feature = "icns")]
pub mod icns;
#[cfg(feature = "ico")]
pub mod ico;
pub mod identify;
pub(crate) mod isobmff;
pub use isobmff::Crop;
#[cfg(feature = "jls")]
pub mod jls;
#[cfg(feature = "jp2")]
pub mod jp2;
#[cfg(feature = "jpeg")]
pub mod jpeg;
#[cfg(feature = "jxl")]
pub mod jxl;
#[cfg(feature = "jxr")]
pub mod jxr;
#[cfg(feature = "pfm")]
pub mod pfm;
#[cfg(feature = "png")]
pub mod png;
#[cfg(feature = "pnm")]
pub mod pnm;
#[cfg(feature = "qoi")]
pub mod qoi;
#[cfg(feature = "tga")]
pub mod tga;
#[cfg(feature = "tiff")]
pub mod tiff;
#[cfg(feature = "webp")]
pub mod webp;
#[cfg(all(not(feature = "webp"), feature = "tiff"))]
pub(crate) mod webp;
