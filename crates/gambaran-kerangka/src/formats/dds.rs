//! DirectDraw surfaces, read by this tree's own port of the `image` decoder.
//!
//! The port is [`image 0.25.10`'s `src/codecs/dds.rs` and `src/codecs/dxt.rs`][upstream],
//! kept because both candidate crates are rejected: `ddsfile` brings a
//! proc-macro into the build graph, and `bcdec_rs` changes samples and panics on
//! a truncated block.
//!
//! [upstream]: https://github.com/image-rs/image/blob/v0.25.10/src/codecs/dds.rs
//!
//! What this reader accepts is deliberately narrow, and the narrowness is the
//! rule rather than an omission:
//!
//! - **Only DXT1, DXT3 and DXT5, or their DX10 equivalents.** The four
//!   character code names the first three; `DX10` names them again by DXGI
//!   format number, where BC1 is 70 to 72, BC2 73 to 75 and BC3 76 to 78. A
//!   code or a number outside those is refused.
//! - **A surface that is not a whole number of four by four blocks is clipped.**
//!   The stored surface is the ceiling of that division, so the pixels hanging
//!   over the edge are decoded and dropped, which is the permissive extra
//!   `texconv` warns a Direct3D block compressed surface never is.
//! - **Mipmaps, other cube faces and other volume slices are ignored, not
//!   refused.** A header that states them is read, and only the first surface is
//!   decoded, which is what makes a cubemap or a mipped file usable at all.
//!
//! Three pieces of arithmetic are inherited, and the first is the one most
//! easily got wrong:
//!
//! - **A five or six bit channel widens by truncating division**, not by the
//!   round-to-nearest table the bitmap and targa readers share: five bits of `3`
//!   become `24` here and `25` there. See [`widen`].
//! - A DXT1 block has two modes, chosen by comparing its endpoints. Equal or
//!   descending endpoints mean three colours and a transparent black, where the
//!   other mode has four.
//! - A DXT5 alpha block has two modes too, chosen the same way, with eight
//!   interpolated levels or six and two constants.

use std::{io::Read, path::Path};

use crate::{
    decoder::{DecodeTimings, DecodedImage, ImageInfo, Pixels, Source, image_error},
    error::{ImgSeqError, Result},
    layout::{ColorType, Orientation, SourceColorType},
    pixel::{PixelFormat, Transform},
};

#[cfg(test)]
use crate::decoder::image_head;

/// The four bytes every file starts with.
const MAGIC: &[u8; 4] = b"DDS ";

/// The size the header must state, which is the whole of it.
const HEADER_SIZE: u32 = 124;

/// Where the pixel data begins: the magic, the header and the reserved tail.
const DATA_OFFSET: usize = 4 + HEADER_SIZE as usize;

/// Bytes of the extra header a `DX10` file carries before its data.
const DX10_SIZE: usize = 20;

/// The flag bits a reader requires and the ones it tolerates.
const REQUIRED_FLAGS: u32 = 0x1 | 0x2 | 0x4 | 0x1000;
const VALID_FLAGS: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20_000 | 0x8_0000 | 0x0080_0000;

/// The pixel format flag that says the four character code is meaningful.
const PIXEL_FORMAT_FOURCC: u32 = 0x4;

/// Which block compression a file uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    Dxt1,
    Dxt3,
    Dxt5,
}

impl Variant {
    /// The name a DXT-framed block carries, when this reader takes it.
    fn from_fourcc(fourcc: &[u8]) -> Option<Self> {
        match fourcc {
            b"DXT1" => Some(Self::Dxt1),
            b"DXT3" => Some(Self::Dxt3),
            b"DXT5" => Some(Self::Dxt5),
            _ => None,
        }
    }

    /// The variant a DXGI format number names, when this reader takes it.
    ///
    /// BC1 is the DXT1 family, BC2 the DXT3 one and BC3 the DXT5 one, and each
    /// is a triple of typeless, unorm and srgb.
    fn from_dxgi(format: u32) -> Option<Self> {
        match format {
            70..=72 => Some(Self::Dxt1),
            73..=75 => Some(Self::Dxt3),
            76..=78 => Some(Self::Dxt5),
            _ => None,
        }
    }

    /// The colour type the blocks decode to.
    const fn color_type(self) -> ColorType {
        match self {
            // A DXT1 block has no alpha of its own.
            Self::Dxt1 => ColorType::Rgb8,
            Self::Dxt3 | Self::Dxt5 => ColorType::Rgba8,
        }
    }

    /// Bytes one encoded block occupies.
    const fn encoded_bytes_per_block(self) -> usize {
        match self {
            Self::Dxt1 => 8,
            Self::Dxt3 | Self::Dxt5 => 16,
        }
    }
}

/// What one surface's header states.
#[derive(Debug)]
pub struct Header {
    pub width: u32,
    pub height: u32,
    variant: Variant,
    /// Where the blocks begin, which is past the DX10 header when there is one.
    data_offset: usize,
}

impl Header {
    /// The colour type a frame is written from.
    #[must_use]
    pub const fn color_type(&self) -> ColorType {
        self.variant.color_type()
    }

    /// The label property's value, which is the decoded layout here.
    #[must_use]
    pub const fn source(&self) -> SourceColorType {
        match self.variant {
            Variant::Dxt1 => SourceColorType::Rgb8,
            Variant::Dxt3 | Variant::Dxt5 => SourceColorType::Rgba8,
        }
    }

    /// The format a frame is written from, which is eight bits a channel.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        PixelFormat::Rgb8
    }
}

/// Whether this module reads `path`.
#[must_use]
pub fn owns(path: &Path) -> bool {
    // Content first: a file whose bytes say it is something else is that
    // something else however it is named, and the extension is the hint a
    // format with no signature of its own has to fall back on. See
    // [`identify::owns`](crate::formats::identify::owns).
    crate::formats::identify::owns(crate::formats::identify::Format::Dds, path)
}

/// Reads a little-endian `u32` at `offset`.
fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
    let bytes = data.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Parses the header of a surface.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file is not a surface, when a header field
/// is outside what the format allows, or when the variant or the size is one
/// this reader does not take.
pub fn header(data: &[u8]) -> Result<Header> {
    if data.get(..4) != Some(MAGIC) {
        return Err(ImgSeqError::new("not a DirectDraw surface: no magic"));
    }
    let size = u32_at(data, 4).ok_or_else(truncated)?;
    if size != HEADER_SIZE {
        return Err(ImgSeqError::new(format!(
            "the header states {size} bytes where the format fixes {HEADER_SIZE}"
        )));
    }
    let flags = u32_at(data, 8).ok_or_else(truncated)?;
    if flags & (REQUIRED_FLAGS | !VALID_FLAGS) != REQUIRED_FLAGS {
        return Err(ImgSeqError::new(format!(
            "the header flags 0x{flags:x} are not the ones a surface requires"
        )));
    }
    let height = u32_at(data, 12).ok_or_else(truncated)?;
    let width = u32_at(data, 16).ok_or_else(truncated)?;
    if width == 0 || height == 0 {
        return Err(ImgSeqError::new("the header states no pixels"));
    }

    // The pixel format: its own size, its flags, and the code that names the
    // compression. Everything after the code is for an uncompressed layout this
    // reader does not take.
    let format_size = u32_at(data, 76).ok_or_else(truncated)?;
    if format_size != 32 {
        return Err(ImgSeqError::new(format!(
            "the pixel format states {format_size} bytes where the format fixes 32"
        )));
    }
    let format_flags = u32_at(data, 80).ok_or_else(truncated)?;
    if format_flags & PIXEL_FORMAT_FOURCC == 0 {
        return Err(ImgSeqError::new(
            "only a compressed surface is supported, and this one states a mask layout",
        ));
    }
    let fourcc = data.get(84..88).ok_or_else(truncated)?;

    let (variant, data_offset) = if fourcc == b"DX10" {
        let dx10 = DATA_OFFSET;
        let dxgi = u32_at(data, dx10).ok_or_else(truncated)?;
        // The dimension and array size are validated rather than used: this
        // reader takes the first surface whatever shape the file promises. A
        // three dimensional texture with more than one slice is refused because
        // the slices cannot be expressed.
        let dimension = u32_at(data, dx10 + 4).ok_or_else(truncated)?;
        if !(2..=4).contains(&dimension) {
            return Err(ImgSeqError::new(format!(
                "the resource dimension {dimension} is not one the format defines"
            )));
        }
        let misc = u32_at(data, dx10 + 8).ok_or_else(truncated)?;
        if misc != 0 && misc != 0x4 {
            return Err(ImgSeqError::new(
                "the resource carries a flag the format does not define",
            ));
        }
        let array = u32_at(data, dx10 + 12).ok_or_else(truncated)?;
        if dimension == 4 && array != 1 {
            return Err(ImgSeqError::new(
                "a three dimensional surface must state one slice",
            ));
        }
        let variant = Variant::from_dxgi(dxgi).ok_or_else(|| {
            ImgSeqError::new(format!(
                "DXGI format {dxgi} is not one this reader implements"
            ))
        })?;
        (variant, DATA_OFFSET + DX10_SIZE)
    } else {
        let variant = Variant::from_fourcc(fourcc).ok_or_else(|| {
            ImgSeqError::new(format!(
                "the four character code {:?} is not one this reader implements",
                String::from_utf8_lossy(fourcc)
            ))
        })?;
        (variant, DATA_OFFSET)
    };

    // A surface that is not a whole number of blocks is stored as if it were:
    // the last block of a row and of a column is there in full, and the pixels
    // that hang over the edge are not part of the picture. [`blocks`] decodes
    // the ceiling of that division and writes only the pixels inside the
    // surface, so the size this reports is the size a decode produces.
    Ok(Header {
        width,
        height,
        variant,
        data_offset,
    })
}

fn truncated() -> ImgSeqError {
    ImgSeqError::new("the surface is truncated")
}

/// Widens a narrow channel to eight bits by truncating division.
///
/// This is *not* the round-to-nearest table the bitmap and targa readers share.
/// Five bits of `3` are `3 * 255 / 31`, which is `24`, where the other readers
/// give `25`. Keeping the two apart is the whole of what the plan means by
/// "image-rs's exact expansion".
const fn widen(value: u16, max: u16) -> u8 {
    (value * 0xFF / max) as u8
}

/// Exact five-bit to eight-bit truncating widening table (`v * 255 / 31`).
const EXPAND5: [u8; 32] = {
    let mut table = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        table[i] = widen(i as u16, 0x1F);
        i += 1;
    }
    table
};

/// Exact six-bit to eight-bit truncating widening table (`v * 255 / 63`).
const EXPAND6: [u8; 64] = {
    let mut table = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        table[i] = widen(i as u16, 0x3F);
        i += 1;
    }
    table
};

/// The three colours a five-six-five word stands for.
#[inline(always)]
const fn from_565(value: u16) -> [u8; 3] {
    [
        EXPAND5[((value >> 11) & 0x1F) as usize],
        EXPAND6[((value >> 5) & 0x3F) as usize],
        EXPAND5[(value & 0x1F) as usize],
    ]
}

/// The eight levels a DXT5 alpha block interpolates between.
///
/// The two endpoints choose the mode: descending ones interpolate six levels
/// between them, and equal or ascending ones interpolate four and spend the last
/// two entries on full transparency and full opacity.
#[inline(always)]
fn alpha_levels(alpha0: u8, alpha1: u8) -> [u8; 8] {
    let a0 = u32::from(alpha0);
    let a1 = u32::from(alpha1);
    if alpha0 > alpha1 {
        // `(x * 9363) >> 16 == x / 7` for every `x` in `0..=1785` (`7 * 255`).
        [
            alpha0,
            alpha1,
            (((6 * a0 + a1) * 9363) >> 16) as u8,
            (((5 * a0 + 2 * a1) * 9363) >> 16) as u8,
            (((4 * a0 + 3 * a1) * 9363) >> 16) as u8,
            (((3 * a0 + 4 * a1) * 9363) >> 16) as u8,
            (((2 * a0 + 5 * a1) * 9363) >> 16) as u8,
            (((a0 + 6 * a1) * 9363) >> 16) as u8,
        ]
    } else {
        // `(x * 13108) >> 16 == x / 5` for every `x` in `0..=1275` (`5 * 255`).
        [
            alpha0,
            alpha1,
            (((4 * a0 + a1) * 13108) >> 16) as u8,
            (((3 * a0 + 2 * a1) * 13108) >> 16) as u8,
            (((2 * a0 + 3 * a1) * 13108) >> 16) as u8,
            (((a0 + 4 * a1) * 13108) >> 16) as u8,
            0,
            0xFF,
        ]
    }
}

/// Builds the four-entry RGB palette for a DXT colour block.
#[inline(always)]
fn colour_palette(color0: u16, color1: u16, is_dxt1: bool) -> [[u8; 3]; 4] {
    let c0 = from_565(color0);
    let c1 = from_565(color1);
    // A DXT1 block with endpoints that do not ascend has three colours and a
    // transparent black; every other case has four.
    if color0 > color1 || !is_dxt1 {
        // `(x * 21846) >> 16 == x / 3` for every `x` in `0..=766`.
        let r0 = u32::from(c0[0]);
        let g0 = u32::from(c0[1]);
        let b0 = u32::from(c0[2]);
        let r1 = u32::from(c1[0]);
        let g1 = u32::from(c1[1]);
        let b1 = u32::from(c1[2]);
        let c2 = [
            (((2 * r0 + r1 + 1) * 21846) >> 16) as u8,
            (((2 * g0 + g1 + 1) * 21846) >> 16) as u8,
            (((2 * b0 + b1 + 1) * 21846) >> 16) as u8,
        ];
        let c3 = [
            (((r0 + 2 * r1 + 1) * 21846) >> 16) as u8,
            (((g0 + 2 * g1 + 1) * 21846) >> 16) as u8,
            (((b0 + 2 * b1 + 1) * 21846) >> 16) as u8,
        ];
        [c0, c1, c2, c3]
    } else {
        let c2 = [
            ((u16::from(c0[0]) + u16::from(c1[0]) + 1) >> 1) as u8,
            ((u16::from(c0[1]) + u16::from(c1[1]) + 1) >> 1) as u8,
            ((u16::from(c0[2]) + u16::from(c1[2]) + 1) >> 1) as u8,
        ];
        [c0, c1, c2, [0, 0, 0]]
    }
}

/// Decodes one partial DXT1 block into a clipped region (`rows` by `cols` pixels).
fn decode_dxt1_partial(
    source: &[u8],
    rows_out: [&mut [u8]; 4],
    x_offset: usize,
    rows: usize,
    cols: usize,
) {
    let color0 = u16::from_le_bytes([source[0], source[1]]);
    let color1 = u16::from_le_bytes([source[2], source[3]]);
    let palette = colour_palette(color0, color1, true);
    for (row, dst_row) in rows_out.into_iter().enumerate().take(rows) {
        let bits = source[4 + row];
        for col in 0..cols {
            let rgb = palette[((bits >> (col * 2)) & 3) as usize];
            let at = x_offset + col * 3;
            dst_row[at..at + 3].copy_from_slice(&rgb);
        }
    }
}

/// Decodes one partial DXT3 block into a clipped region (`rows` by `cols` pixels).
fn decode_dxt3_partial(
    source: &[u8],
    rows_out: [&mut [u8]; 4],
    x_offset: usize,
    rows: usize,
    cols: usize,
) {
    let alpha_bits = u64::from_le_bytes(source[..8].try_into().unwrap());
    let color0 = u16::from_le_bytes([source[8], source[9]]);
    let color1 = u16::from_le_bytes([source[10], source[11]]);
    let palette = colour_palette(color0, color1, false);
    for (row, dst_row) in rows_out.into_iter().enumerate().take(rows) {
        let bits = source[12 + row];
        for col in 0..cols {
            let idx = row * 4 + col;
            let rgb = palette[((bits >> (col * 2)) & 3) as usize];
            let alpha = (((alpha_bits >> (idx * 4)) & 0xF) as u8) * 0x11;
            let at = x_offset + col * 4;
            dst_row[at..at + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
        }
    }
}

/// Decodes one partial DXT5 block into a clipped region (`rows` by `cols` pixels).
fn decode_dxt5_partial(
    source: &[u8],
    rows_out: [&mut [u8]; 4],
    x_offset: usize,
    rows: usize,
    cols: usize,
) {
    let header_alpha = u64::from_le_bytes(source[..8].try_into().unwrap());
    let levels = alpha_levels(source[0], source[1]);
    let alpha_bits = header_alpha >> 16;
    let color0 = u16::from_le_bytes([source[8], source[9]]);
    let color1 = u16::from_le_bytes([source[10], source[11]]);
    let palette = colour_palette(color0, color1, false);
    for (row, dst_row) in rows_out.into_iter().enumerate().take(rows) {
        let bits = source[12 + row];
        for col in 0..cols {
            let idx = row * 4 + col;
            let rgb = palette[((bits >> (col * 2)) & 3) as usize];
            let alpha = levels[((alpha_bits >> (idx * 3)) & 7) as usize];
            let at = x_offset + col * 4;
            dst_row[at..at + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
        }
    }
}

/// Scalar row decoders, writing directly into the four output scanlines.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
mod scalar {
    use super::{alpha_levels, colour_palette};

    #[inline(always)]
    fn pack_rgb(c: [u8; 3]) -> u32 {
        u32::from(c[0]) | (u32::from(c[1]) << 8) | (u32::from(c[2]) << 16)
    }

    pub(super) fn dxt1_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        for (bx, block) in src.as_chunks::<8>().0.iter().take(full_cols).enumerate() {
            let color0 = u16::from_le_bytes([block[0], block[1]]);
            let color1 = u16::from_le_bytes([block[2], block[3]]);
            let pal = colour_palette(color0, color1, true);
            let p = [
                pack_rgb(pal[0]),
                pack_rgb(pal[1]),
                pack_rgb(pal[2]),
                pack_rgb(pal[3]),
            ];
            let x = bx * 12;
            let write_row = |dst: &mut [u8], bits: u8| {
                let bits = bits as usize;
                let c0 = u64::from(p[bits & 3]);
                let c1 = u64::from(p[(bits >> 2) & 3]);
                let c2 = p[(bits >> 4) & 3];
                let c3 = p[bits >> 6];
                let lo = c0 | (c1 << 24) | (u64::from(c2) << 48);
                let hi = (c2 >> 16) | (c3 << 8);
                dst[x..x + 8].copy_from_slice(&lo.to_le_bytes());
                dst[x + 8..x + 12].copy_from_slice(&hi.to_le_bytes());
            };
            write_row(r0, block[4]);
            write_row(r1, block[5]);
            write_row(r2, block[6]);
            write_row(r3, block[7]);
        }
    }

    pub(super) fn dxt3_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        for (bx, block) in src.as_chunks::<16>().0.iter().take(full_cols).enumerate() {
            let alpha_bits = u64::from_le_bytes(block[..8].try_into().unwrap());
            let color0 = u16::from_le_bytes([block[8], block[9]]);
            let color1 = u16::from_le_bytes([block[10], block[11]]);
            let pal = colour_palette(color0, color1, false);
            let p = [
                pack_rgb(pal[0]),
                pack_rgb(pal[1]),
                pack_rgb(pal[2]),
                pack_rgb(pal[3]),
            ];
            let x = bx * 16;
            let write_row = |dst: &mut [u8], bits: u8, a_row: u16| {
                let bits = bits as usize;
                let a0 = u32::from((a_row & 0xF) as u8 * 0x11) << 24;
                let a1 = u32::from(((a_row >> 4) & 0xF) as u8 * 0x11) << 24;
                let a2 = u32::from(((a_row >> 8) & 0xF) as u8 * 0x11) << 24;
                let a3 = u32::from(((a_row >> 12) & 0xF) as u8 * 0x11) << 24;
                let px0 = p[bits & 3] | a0;
                let px1 = p[(bits >> 2) & 3] | a1;
                let px2 = p[(bits >> 4) & 3] | a2;
                let px3 = p[bits >> 6] | a3;
                dst[x..x + 4].copy_from_slice(&px0.to_le_bytes());
                dst[x + 4..x + 8].copy_from_slice(&px1.to_le_bytes());
                dst[x + 8..x + 12].copy_from_slice(&px2.to_le_bytes());
                dst[x + 12..x + 16].copy_from_slice(&px3.to_le_bytes());
            };
            write_row(r0, block[12], alpha_bits as u16);
            write_row(r1, block[13], (alpha_bits >> 16) as u16);
            write_row(r2, block[14], (alpha_bits >> 32) as u16);
            write_row(r3, block[15], (alpha_bits >> 48) as u16);
        }
    }

    pub(super) fn dxt5_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        for (bx, block) in src.as_chunks::<16>().0.iter().take(full_cols).enumerate() {
            let header_alpha = u64::from_le_bytes(block[..8].try_into().unwrap());
            let levels = alpha_levels(block[0], block[1]);
            let alpha_bits = header_alpha >> 16;
            let color0 = u16::from_le_bytes([block[8], block[9]]);
            let color1 = u16::from_le_bytes([block[10], block[11]]);
            let pal = colour_palette(color0, color1, false);
            let p = [
                pack_rgb(pal[0]),
                pack_rgb(pal[1]),
                pack_rgb(pal[2]),
                pack_rgb(pal[3]),
            ];
            let x = bx * 16;
            let write_row = |dst: &mut [u8], bits: u8, a_row: u32| {
                let bits = bits as usize;
                let a0 = u32::from(levels[(a_row & 7) as usize]) << 24;
                let a1 = u32::from(levels[((a_row >> 3) & 7) as usize]) << 24;
                let a2 = u32::from(levels[((a_row >> 6) & 7) as usize]) << 24;
                let a3 = u32::from(levels[((a_row >> 9) & 7) as usize]) << 24;
                let px0 = p[bits & 3] | a0;
                let px1 = p[(bits >> 2) & 3] | a1;
                let px2 = p[(bits >> 4) & 3] | a2;
                let px3 = p[bits >> 6] | a3;
                dst[x..x + 4].copy_from_slice(&px0.to_le_bytes());
                dst[x + 4..x + 8].copy_from_slice(&px1.to_le_bytes());
                dst[x + 8..x + 12].copy_from_slice(&px2.to_le_bytes());
                dst[x + 12..x + 16].copy_from_slice(&px3.to_le_bytes());
            };
            write_row(r0, block[12], alpha_bits as u32);
            write_row(r1, block[13], (alpha_bits >> 12) as u32);
            write_row(r2, block[14], (alpha_bits >> 24) as u32);
            write_row(r3, block[15], (alpha_bits >> 36) as u32);
        }
    }
}

/// 64-byte aligned 256-entry 16-byte shuffle table for SIMD block expansion.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[repr(align(64))]
struct ShuffleTable([[u8; 16]; 256]);

/// Maps an 8-bit row of four 2-bit palette indices to twelve contiguous RGB
/// byte lanes from a `[R0,G0,B0,0, R1,G1,B1,0, R2,G2,B2,0, R3,G3,B3,0]` palette.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
static SHUFFLE_RGB: ShuffleTable = {
    let mut table = [[0u8; 16]; 256];
    let mut b = 0usize;
    while b < 256 {
        let i0 = ((b & 3) * 4) as u8;
        let i1 = (((b >> 2) & 3) * 4) as u8;
        let i2 = (((b >> 4) & 3) * 4) as u8;
        let i3 = (((b >> 6) & 3) * 4) as u8;
        table[b] = [
            i0,
            i0 + 1,
            i0 + 2,
            i1,
            i1 + 1,
            i1 + 2,
            i2,
            i2 + 1,
            i2 + 2,
            i3,
            i3 + 1,
            i3 + 2,
            0,
            0,
            0,
            0,
        ];
        b += 1;
    }
    ShuffleTable(table)
};

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{SHUFFLE_RGB, ShuffleTable};

    /// Row-0 RGBA shuffle mask for `vqtbl2q_u8({pal, alpha}, mask)`.
    /// Lanes `0..16` come from `pal`, and lanes `16..20` pick the first row's
    /// four alpha bytes from `alpha`. Rows 1..3 add 4, 8, and 12 to the alpha
    /// lanes.
    static SHUFFLE_RGBA: ShuffleTable = {
        let mut table = [[0u8; 16]; 256];
        let mut b = 0usize;
        while b < 256 {
            let i0 = ((b & 3) * 4) as u8;
            let i1 = (((b >> 2) & 3) * 4) as u8;
            let i2 = (((b >> 4) & 3) * 4) as u8;
            let i3 = (((b >> 6) & 3) * 4) as u8;
            table[b] = [
                i0,
                i0 + 1,
                i0 + 2,
                16,
                i1,
                i1 + 1,
                i1 + 2,
                17,
                i2,
                i2 + 1,
                i2 + 2,
                18,
                i3,
                i3 + 1,
                i3 + 2,
                19,
            ];
            b += 1;
        }
        ShuffleTable(table)
    };

    /// Constants for pure-NEON bit-exact RGB565 endpoint unpacking.
    struct EpConsts {
        shuf_lo: uint8x16_t,
        shuf_hi: uint8x16_t,
        shifts: int16x8_t,
        masks: uint16x8_t,
        mults: uint16x8_t,
        one: int16x8_t,
    }

    impl EpConsts {
        #[inline(always)]
        unsafe fn load() -> Self {
            // Replicate bytes `[0,1]` (color0) into lanes 0..3 and `[2,3]`
            // (color1) into lanes 4..7, zeroing lanes 3 and 7 via index 0xFF.
            const SHUF_LO: [u8; 16] = [0, 1, 0, 1, 0, 1, 255, 255, 2, 3, 2, 3, 2, 3, 255, 255];
            // Same layout when endpoints sit at `block[8..12]` (DXT3/DXT5).
            const SHUF_HI: [u8; 16] =
                [8, 9, 8, 9, 8, 9, 255, 255, 10, 11, 10, 11, 10, 11, 255, 255];
            const SHIFTS: [i16; 8] = [-8, -3, 3, 0, -8, -3, 3, 0];
            const MASKS: [u16; 8] = [0xF8, 0xFC, 0xF8, 0, 0xF8, 0xFC, 0xF8, 0];
            // Exact truncating widening from `[r<<3, g<<2, b<<3, 0]`:
            // `(r<<3) + (((r<<3) * 116) >> 12) == r * 255 / 31` for `0..=31`
            // `(g<<2) + (((g<<2) *  49) >> 12) == g * 255 / 63` for `0..=63`
            const MULTS: [u16; 8] = [116, 49, 116, 0, 116, 49, 116, 0];
            unsafe {
                Self {
                    shuf_lo: vld1q_u8(SHUF_LO.as_ptr()),
                    shuf_hi: vld1q_u8(SHUF_HI.as_ptr()),
                    shifts: vld1q_s16(SHIFTS.as_ptr()),
                    masks: vld1q_u16(MASKS.as_ptr()),
                    mults: vld1q_u16(MULTS.as_ptr()),
                    one: vdupq_n_s16(1),
                }
            }
        }
    }

    /// Unpacks two RGB565 endpoints from `block` using `shuf` directly into
    /// `[r0, g0, b0, 0, r1, g1, b1, 0]` as `int16x8_t`.
    #[inline(always)]
    unsafe fn unpack_endpoints_16(block: uint8x16_t, shuf: uint8x16_t, c: &EpConsts) -> int16x8_t {
        unsafe {
            let raw16 = vreinterpretq_u16_u8(vqtbl1q_u8(block, shuf));
            let hi = vandq_u16(vshlq_u16(raw16, c.shifts), c.masks);
            let frac = vshrq_n_u16::<12>(vmulq_u16(hi, c.mults));
            vreinterpretq_s16_u16(vaddq_u16(hi, frac))
        }
    }

    /// Builds a 4-color `[R,G,B,0]` palette from `block[8..12]` (DXT3/DXT5).
    #[inline(always)]
    unsafe fn palette_4color(block: uint8x16_t, c: &EpConsts) -> uint8x16_t {
        unsafe {
            let v_a = unpack_endpoints_16(block, c.shuf_hi, c);
            let v_b = vextq_s16::<4>(v_a, v_a);
            let sum = vaddq_s16(vaddq_s16(vshlq_n_s16::<1>(v_a), v_b), c.one);
            // `vqdmulhq_n_s16(sum, 10923)` computes `(2 * sum * 10923) >> 16 == sum / 3`
            // exactly for every `sum` in `0..=766`.
            let c01 = vmovn_u16(vreinterpretq_u16_s16(v_a));
            let c23 = vmovn_u16(vreinterpretq_u16_s16(vqdmulhq_n_s16(sum, 10923)));
            vcombine_u8(c01, c23)
        }
    }

    /// Builds a DXT1 palette branchlessly from `block[0..4]`.
    #[inline(always)]
    unsafe fn palette_dxt1(
        block: uint8x16_t,
        color0: u16,
        color1: u16,
        c: &EpConsts,
    ) -> uint8x16_t {
        unsafe {
            let v_a = unpack_endpoints_16(block, c.shuf_lo, c);
            let v_b = vextq_s16::<4>(v_a, v_a);
            let sum = vaddq_s16(vaddq_s16(vshlq_n_s16::<1>(v_a), v_b), c.one);
            let c01 = vmovn_u16(vreinterpretq_u16_s16(v_a));
            let c23_4 = vmovn_u16(vreinterpretq_u16_s16(vqdmulhq_n_s16(sum, 10923)));

            let c10 = vext_u8::<4>(c01, c01);
            let avg = vrhadd_u8(c01, c10);
            let c23_3 =
                vreinterpret_u8_u64(vand_u64(vreinterpret_u64_u8(avg), vcreate_u64(0xFFFF_FFFF)));

            let mask = vdup_n_u8(if color0 > color1 { 0xFF } else { 0 });
            let c23 = vbsl_u8(mask, c23_4, c23_3);
            vcombine_u8(c01, c23)
        }
    }

    /// Stores the first 12 bytes of `vec` to `dst`.
    #[inline(always)]
    unsafe fn store12(dst: *mut u8, vec: uint8x16_t) {
        unsafe {
            vst1_u8(dst, vget_low_u8(vec));
            dst.add(8)
                .cast::<u32>()
                .write_unaligned(vgetq_lane_u32::<2>(vreinterpretq_u32_u8(vec)));
        }
    }

    /// Writes four RGBA rows using `vqtbl2q_u8({pal, alpha}, mask)`.
    #[inline(always)]
    unsafe fn write_rgba_rows(
        pal: uint8x16_t,
        alpha: uint8x16_t,
        indices: u32,
        p0: *mut u8,
        p1: *mut u8,
        p2: *mut u8,
        p3: *mut u8,
    ) {
        unsafe {
            let table = uint8x16x2_t(pal, alpha);
            let off1 = vreinterpretq_u8_u32(vdupq_n_u32(0x0400_0000));
            let off2 = vreinterpretq_u8_u32(vdupq_n_u32(0x0800_0000));
            let off3 = vreinterpretq_u8_u32(vdupq_n_u32(0x0C00_0000));

            let b0 = (indices & 0xFF) as usize;
            let b1 = ((indices >> 8) & 0xFF) as usize;
            let b2 = ((indices >> 16) & 0xFF) as usize;
            let b3 = (indices >> 24) as usize;

            let m0 = vld1q_u8(SHUFFLE_RGBA.0.get_unchecked(b0).as_ptr());
            let m1 = vaddq_u8(vld1q_u8(SHUFFLE_RGBA.0.get_unchecked(b1).as_ptr()), off1);
            let m2 = vaddq_u8(vld1q_u8(SHUFFLE_RGBA.0.get_unchecked(b2).as_ptr()), off2);
            let m3 = vaddq_u8(vld1q_u8(SHUFFLE_RGBA.0.get_unchecked(b3).as_ptr()), off3);

            vst1q_u8(p0, vqtbl2q_u8(table, m0));
            vst1q_u8(p1, vqtbl2q_u8(table, m1));
            vst1q_u8(p2, vqtbl2q_u8(table, m2));
            vst1q_u8(p3, vqtbl2q_u8(table, m3));
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dxt1_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        debug_assert!(src.len() >= full_cols * 8);
        debug_assert!(r0.len() >= full_cols * 12);
        debug_assert!(r1.len() >= full_cols * 12);
        debug_assert!(r2.len() >= full_cols * 12);
        debug_assert!(r3.len() >= full_cols * 12);
        if full_cols == 0 {
            return;
        }
        let ep = unsafe { EpConsts::load() };
        let mut s = src.as_ptr();
        let mut p0 = r0.as_mut_ptr();
        let mut p1 = r1.as_mut_ptr();
        let mut p2 = r2.as_mut_ptr();
        let mut p3 = r3.as_mut_ptr();

        // For every interior block before the last full block, `p + 16` stays
        // within the row slice and the next block immediately overwrites the
        // four trailing bytes at `p + 12..p + 16`.
        for _ in 0..full_cols - 1 {
            unsafe {
                let raw8 = vld1_u8(s);
                let block = vcombine_u8(raw8, raw8);
                let raw = s.cast::<u64>().read_unaligned();
                let pal = palette_dxt1(block, raw as u16, (raw >> 16) as u16, &ep);

                let b0 = ((raw >> 32) & 0xFF) as usize;
                let b1 = ((raw >> 40) & 0xFF) as usize;
                let b2 = ((raw >> 48) & 0xFF) as usize;
                let b3 = (raw >> 56) as usize;

                let m0 = vld1q_u8(SHUFFLE_RGB.0.get_unchecked(b0).as_ptr());
                let m1 = vld1q_u8(SHUFFLE_RGB.0.get_unchecked(b1).as_ptr());
                let m2 = vld1q_u8(SHUFFLE_RGB.0.get_unchecked(b2).as_ptr());
                let m3 = vld1q_u8(SHUFFLE_RGB.0.get_unchecked(b3).as_ptr());

                vst1q_u8(p0, vqtbl1q_u8(pal, m0));
                vst1q_u8(p1, vqtbl1q_u8(pal, m1));
                vst1q_u8(p2, vqtbl1q_u8(pal, m2));
                vst1q_u8(p3, vqtbl1q_u8(pal, m3));

                s = s.add(8);
                p0 = p0.add(12);
                p1 = p1.add(12);
                p2 = p2.add(12);
                p3 = p3.add(12);
            }
        }

        // Last full block writes exact 12 bytes per row so it never overruns
        // the end of the row slice.
        unsafe {
            let raw8 = vld1_u8(s);
            let block = vcombine_u8(raw8, raw8);
            let raw = s.cast::<u64>().read_unaligned();
            let pal = palette_dxt1(block, raw as u16, (raw >> 16) as u16, &ep);

            let b0 = ((raw >> 32) & 0xFF) as usize;
            let b1 = ((raw >> 40) & 0xFF) as usize;
            let b2 = ((raw >> 48) & 0xFF) as usize;
            let b3 = (raw >> 56) as usize;

            store12(
                p0,
                vqtbl1q_u8(pal, vld1q_u8(SHUFFLE_RGB.0.get_unchecked(b0).as_ptr())),
            );
            store12(
                p1,
                vqtbl1q_u8(pal, vld1q_u8(SHUFFLE_RGB.0.get_unchecked(b1).as_ptr())),
            );
            store12(
                p2,
                vqtbl1q_u8(pal, vld1q_u8(SHUFFLE_RGB.0.get_unchecked(b2).as_ptr())),
            );
            store12(
                p3,
                vqtbl1q_u8(pal, vld1q_u8(SHUFFLE_RGB.0.get_unchecked(b3).as_ptr())),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dxt3_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        debug_assert!(src.len() >= full_cols * 16);
        debug_assert!(r0.len() >= full_cols * 16);
        debug_assert!(r1.len() >= full_cols * 16);
        debug_assert!(r2.len() >= full_cols * 16);
        debug_assert!(r3.len() >= full_cols * 16);
        let ep = unsafe { EpConsts::load() };
        let mask_0f = vdup_n_u8(0x0F);
        let mut s = src.as_ptr();
        let mut p0 = r0.as_mut_ptr();
        let mut p1 = r1.as_mut_ptr();
        let mut p2 = r2.as_mut_ptr();
        let mut p3 = r3.as_mut_ptr();

        for _ in 0..full_cols {
            unsafe {
                let block = vld1q_u8(s);
                let a_raw = vget_low_u8(block);
                let lo = vand_u8(a_raw, mask_0f);
                let hi = vshr_n_u8::<4>(a_raw);
                let zipped = vzip_u8(lo, hi);
                let nibbles = vcombine_u8(zipped.0, zipped.1);
                let alpha = vorrq_u8(vshlq_n_u8::<4>(nibbles), nibbles);

                let pal = palette_4color(block, &ep);
                let indices = s.add(12).cast::<u32>().read_unaligned();
                write_rgba_rows(pal, alpha, indices, p0, p1, p2, p3);

                s = s.add(16);
                p0 = p0.add(16);
                p1 = p1.add(16);
                p2 = p2.add(16);
                p3 = p3.add(16);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dxt5_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        debug_assert!(src.len() >= full_cols * 16);
        debug_assert!(r0.len() >= full_cols * 16);
        debug_assert!(r1.len() >= full_cols * 16);
        debug_assert!(r2.len() >= full_cols * 16);
        debug_assert!(r3.len() >= full_cols * 16);

        const W0_7_ARR: [i16; 8] = [7, 0, 6, 5, 4, 3, 2, 1];
        const W1_7_ARR: [i16; 8] = [0, 7, 1, 2, 3, 4, 5, 6];
        const W0_5_ARR: [i16; 8] = [5, 0, 4, 3, 2, 1, 0, 0];
        const W1_5_ARR: [i16; 8] = [0, 5, 1, 2, 3, 4, 0, 0];
        // Gather pairs of bytes from `block[2..8]` for the 16 3-bit indices.
        const ALPHA_SHUF_LO_ARR: [u8; 16] = [2, 3, 2, 3, 2, 3, 3, 4, 3, 4, 3, 4, 4, 5, 4, 5];
        const ALPHA_SHUF_HI_ARR: [u8; 16] = [5, 6, 5, 6, 5, 6, 6, 7, 6, 7, 6, 7, 7, 7, 7, 7];
        const ALPHA_SHIFTS_ARR: [i16; 8] = [0, -3, -6, -1, -4, -7, -2, -5];

        let ep = unsafe { EpConsts::load() };
        let (w0_7, w1_7, w0_5, w1_5, recip_7, recip_5, lane7_ff, shuf_lo, shuf_hi, shifts, mask7) = unsafe {
            (
                vld1q_s16(W0_7_ARR.as_ptr()),
                vld1q_s16(W1_7_ARR.as_ptr()),
                vld1q_s16(W0_5_ARR.as_ptr()),
                vld1q_s16(W1_5_ARR.as_ptr()),
                // `vqdmulhq_s16(s, 4682)` = `(2 * s * 4682) >> 16 == s / 7` for `0..=1785`.
                vdupq_n_s16(4682),
                // `vqdmulhq_s16(s, 6554)` = `(2 * s * 6554) >> 16 == s / 5` for `0..=1275`.
                vdupq_n_s16(6554),
                vcreate_u8(0xFF00_0000_0000_0000),
                vld1q_u8(ALPHA_SHUF_LO_ARR.as_ptr()),
                vld1q_u8(ALPHA_SHUF_HI_ARR.as_ptr()),
                vld1q_s16(ALPHA_SHIFTS_ARR.as_ptr()),
                vdupq_n_u8(7),
            )
        };

        let mut s = src.as_ptr();
        let mut p0 = r0.as_mut_ptr();
        let mut p1 = r1.as_mut_ptr();
        let mut p2 = r2.as_mut_ptr();
        let mut p3 = r3.as_mut_ptr();

        for _ in 0..full_cols {
            unsafe {
                let block = vld1q_u8(s);
                let a01_16 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(block)));
                let v_a0 = vdupq_laneq_s16::<0>(a01_16);
                let v_a1 = vdupq_laneq_s16::<1>(a01_16);

                // Compute all 8 alpha levels branchlessly in one 8-lane vector.
                let gt = vcgtq_s16(v_a0, v_a1);
                let w0 = vbslq_s16(gt, w0_7, w0_5);
                let w1 = vbslq_s16(gt, w1_7, w1_5);
                let recip = vbslq_s16(gt, recip_7, recip_5);
                let sum = vmlaq_laneq_s16::<1>(vmulq_laneq_s16::<0>(w0, a01_16), w1, a01_16);
                let levels = vmovn_u16(vreinterpretq_u16_s16(vqdmulhq_s16(sum, recip)));
                let levels = vorr_u8(levels, vbic_u8(lane7_ff, vmovn_u16(gt)));

                // Unpack all 16 3-bit alpha indices and look up their alpha bytes.
                let lo16 = vreinterpretq_u16_u8(vqtbl1q_u8(block, shuf_lo));
                let hi16 = vreinterpretq_u16_u8(vqtbl1q_u8(block, shuf_hi));
                let lo_idx = vshlq_u16(lo16, shifts);
                let hi_idx = vshlq_u16(hi16, shifts);
                let idx16 = vandq_u8(
                    vuzp1q_u8(vreinterpretq_u8_u16(lo_idx), vreinterpretq_u8_u16(hi_idx)),
                    mask7,
                );
                let alpha = vqtbl1q_u8(vcombine_u8(levels, levels), idx16);

                let pal = palette_4color(block, &ep);
                let indices = s.add(12).cast::<u32>().read_unaligned();
                write_rgba_rows(pal, alpha, indices, p0, p1, p2, p3);

                s = s.add(16);
                p0 = p0.add(16);
                p1 = p1.add(16);
                p2 = p2.add(16);
                p3 = p3.add(16);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod ssse3 {
    use std::arch::x86_64::*;

    use super::{SHUFFLE_RGB, ShuffleTable};

    /// Row RGBA shuffle mask for `_mm_shuffle_epi8(pal, mask)` with alpha lanes
    /// zeroed (`0x80`) so the alpha bytes can be OR'd directly in.
    static SHUFFLE_RGBA_ZERO_A: ShuffleTable = {
        let mut table = [[0u8; 16]; 256];
        let mut b = 0usize;
        while b < 256 {
            let i0 = ((b & 3) * 4) as u8;
            let i1 = (((b >> 2) & 3) * 4) as u8;
            let i2 = (((b >> 4) & 3) * 4) as u8;
            let i3 = (((b >> 6) & 3) * 4) as u8;
            table[b] = [
                i0,
                i0 + 1,
                i0 + 2,
                0x80,
                i1,
                i1 + 1,
                i1 + 2,
                0x80,
                i2,
                i2 + 1,
                i2 + 2,
                0x80,
                i3,
                i3 + 1,
                i3 + 2,
                0x80,
            ];
            b += 1;
        }
        ShuffleTable(table)
    };

    /// Constants for pure-SSSE3 bit-exact RGB565 endpoint unpacking.
    struct EpConsts {
        shuf_lo: __m128i,
        shuf_hi: __m128i,
        shift_mults: __m128i,
        masks: __m128i,
        widen_mults: __m128i,
        one: __m128i,
        recip3: __m128i,
        zero: __m128i,
    }

    impl EpConsts {
        #[inline]
        #[target_feature(enable = "ssse3")]
        unsafe fn load() -> Self {
            Self {
                // For little-endian `c = [b0, b1]`:
                // lane 0: `[0, b1]` = `b1 << 8`  -> `mulhi(_, 256)`  = `b1`      -> `& 0xF8` = `r << 3`
                // lane 1: `[b0, b1]` = `c`       -> `mulhi(_, 8192)` = `c >> 3`  -> `& 0xFC` = `g << 2`
                // lane 2: `[0, b0]` = `b0 << 8`  -> `mulhi(_, 2048)` = `b0 << 3` -> `& 0xF8` = `b << 3`
                // lane 3: `0`
                shuf_lo: _mm_setr_epi8(
                    -128, 1, 0, 1, -128, 0, -128, -128, -128, 3, 2, 3, -128, 2, -128, -128,
                ),
                shuf_hi: _mm_setr_epi8(
                    -128, 9, 8, 9, -128, 8, -128, -128, -128, 11, 10, 11, -128, 10, -128, -128,
                ),
                shift_mults: _mm_setr_epi16(256, 8192, 2048, 0, 256, 8192, 2048, 0),
                masks: _mm_setr_epi16(0xF8, 0xFC, 0xF8, 0, 0xF8, 0xFC, 0xF8, 0),
                // Exact truncating widening:
                // `(r<<3) + (((r<<3) * 116) >> 12) == r * 255 / 31` for `0..=31`
                // `(g<<2) + (((g<<2) *  49) >> 12) == g * 255 / 63` for `0..=63`
                widen_mults: _mm_setr_epi16(116, 49, 116, 0, 116, 49, 116, 0),
                one: _mm_set1_epi16(1),
                recip3: _mm_set1_epi16(21846),
                zero: _mm_setzero_si128(),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn unpack_endpoints_16(block: __m128i, shuf: __m128i, c: &EpConsts) -> __m128i {
        let raw16 = _mm_shuffle_epi8(block, shuf);
        let hi = _mm_and_si128(_mm_mulhi_epu16(raw16, c.shift_mults), c.masks);
        let frac = _mm_srli_epi16::<12>(_mm_mullo_epi16(hi, c.widen_mults));
        _mm_add_epi16(hi, frac)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn palette_4color(block: __m128i, c: &EpConsts) -> __m128i {
        let v_a = unsafe { unpack_endpoints_16(block, c.shuf_hi, c) };
        let v_b = _mm_shuffle_epi32::<0x4E>(v_a);
        let sum = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16::<1>(v_a), v_b), c.one);
        // `(sum * 21846) >> 16 == sum / 3` for `0..=766`.
        let c23_16 = _mm_mulhi_epu16(sum, c.recip3);
        _mm_packus_epi16(v_a, c23_16)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn palette_dxt1(block: __m128i, color0: u16, color1: u16, c: &EpConsts) -> __m128i {
        let v_a = unsafe { unpack_endpoints_16(block, c.shuf_lo, c) };
        let v_b = _mm_shuffle_epi32::<0x4E>(v_a);
        let sum = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16::<1>(v_a), v_b), c.one);
        let c01 = _mm_packus_epi16(v_a, c.zero);
        let c23_4 = _mm_packus_epi16(_mm_mulhi_epu16(sum, c.recip3), c.zero);

        let c10 = _mm_shuffle_epi32::<0x01>(c01);
        let avg = _mm_avg_epu8(c01, c10);
        let c23_3 = _mm_and_si128(avg, _mm_cvtsi32_si128(-1));

        let c23 = if color0 > color1 { c23_4 } else { c23_3 };
        _mm_unpacklo_epi64(c01, c23)
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn store12(dst: *mut u8, vec: __m128i) {
        unsafe {
            dst.cast::<i64>().write_unaligned(_mm_cvtsi128_si64(vec));
            dst.add(8)
                .cast::<i32>()
                .write_unaligned(_mm_cvtsi128_si32(_mm_srli_si128::<8>(vec)));
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3")]
    unsafe fn write_rgba_rows(
        pal: __m128i,
        alpha: __m128i,
        indices: u32,
        p0: *mut u8,
        p1: *mut u8,
        p2: *mut u8,
        p3: *mut u8,
    ) {
        unsafe {
            let a_m0 = _mm_setr_epi8(
                -128, -128, -128, 0, -128, -128, -128, 1, -128, -128, -128, 2, -128, -128, -128, 3,
            );
            let a_m1 = _mm_setr_epi8(
                -128, -128, -128, 4, -128, -128, -128, 5, -128, -128, -128, 6, -128, -128, -128, 7,
            );
            let a_m2 = _mm_setr_epi8(
                -128, -128, -128, 8, -128, -128, -128, 9, -128, -128, -128, 10, -128, -128, -128,
                11,
            );
            let a_m3 = _mm_setr_epi8(
                -128, -128, -128, 12, -128, -128, -128, 13, -128, -128, -128, 14, -128, -128, -128,
                15,
            );

            let b0 = (indices & 0xFF) as usize;
            let b1 = ((indices >> 8) & 0xFF) as usize;
            let b2 = ((indices >> 16) & 0xFF) as usize;
            let b3 = (indices >> 24) as usize;

            let m0 = _mm_load_si128(SHUFFLE_RGBA_ZERO_A.0.get_unchecked(b0).as_ptr().cast());
            let m1 = _mm_load_si128(SHUFFLE_RGBA_ZERO_A.0.get_unchecked(b1).as_ptr().cast());
            let m2 = _mm_load_si128(SHUFFLE_RGBA_ZERO_A.0.get_unchecked(b2).as_ptr().cast());
            let m3 = _mm_load_si128(SHUFFLE_RGBA_ZERO_A.0.get_unchecked(b3).as_ptr().cast());

            _mm_storeu_si128(
                p0.cast(),
                _mm_or_si128(_mm_shuffle_epi8(pal, m0), _mm_shuffle_epi8(alpha, a_m0)),
            );
            _mm_storeu_si128(
                p1.cast(),
                _mm_or_si128(_mm_shuffle_epi8(pal, m1), _mm_shuffle_epi8(alpha, a_m1)),
            );
            _mm_storeu_si128(
                p2.cast(),
                _mm_or_si128(_mm_shuffle_epi8(pal, m2), _mm_shuffle_epi8(alpha, a_m2)),
            );
            _mm_storeu_si128(
                p3.cast(),
                _mm_or_si128(_mm_shuffle_epi8(pal, m3), _mm_shuffle_epi8(alpha, a_m3)),
            );
        }
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn dxt1_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        debug_assert!(src.len() >= full_cols * 8);
        debug_assert!(r0.len() >= full_cols * 12);
        debug_assert!(r1.len() >= full_cols * 12);
        debug_assert!(r2.len() >= full_cols * 12);
        debug_assert!(r3.len() >= full_cols * 12);
        if full_cols == 0 {
            return;
        }
        let ep = unsafe { EpConsts::load() };
        let mut s = src.as_ptr();
        let mut p0 = r0.as_mut_ptr();
        let mut p1 = r1.as_mut_ptr();
        let mut p2 = r2.as_mut_ptr();
        let mut p3 = r3.as_mut_ptr();

        for _ in 0..full_cols - 1 {
            unsafe {
                let block = _mm_loadl_epi64(s.cast());
                let raw = s.cast::<u64>().read_unaligned();
                let pal = palette_dxt1(block, raw as u16, (raw >> 16) as u16, &ep);

                let b0 = ((raw >> 32) & 0xFF) as usize;
                let b1 = ((raw >> 40) & 0xFF) as usize;
                let b2 = ((raw >> 48) & 0xFF) as usize;
                let b3 = (raw >> 56) as usize;

                let m0 = _mm_load_si128(SHUFFLE_RGB.0.get_unchecked(b0).as_ptr().cast());
                let m1 = _mm_load_si128(SHUFFLE_RGB.0.get_unchecked(b1).as_ptr().cast());
                let m2 = _mm_load_si128(SHUFFLE_RGB.0.get_unchecked(b2).as_ptr().cast());
                let m3 = _mm_load_si128(SHUFFLE_RGB.0.get_unchecked(b3).as_ptr().cast());

                _mm_storeu_si128(p0.cast(), _mm_shuffle_epi8(pal, m0));
                _mm_storeu_si128(p1.cast(), _mm_shuffle_epi8(pal, m1));
                _mm_storeu_si128(p2.cast(), _mm_shuffle_epi8(pal, m2));
                _mm_storeu_si128(p3.cast(), _mm_shuffle_epi8(pal, m3));

                s = s.add(8);
                p0 = p0.add(12);
                p1 = p1.add(12);
                p2 = p2.add(12);
                p3 = p3.add(12);
            }
        }

        unsafe {
            let block = _mm_loadl_epi64(s.cast());
            let raw = s.cast::<u64>().read_unaligned();
            let pal = palette_dxt1(block, raw as u16, (raw >> 16) as u16, &ep);

            let b0 = ((raw >> 32) & 0xFF) as usize;
            let b1 = ((raw >> 40) & 0xFF) as usize;
            let b2 = ((raw >> 48) & 0xFF) as usize;
            let b3 = (raw >> 56) as usize;

            store12(
                p0,
                _mm_shuffle_epi8(
                    pal,
                    _mm_load_si128(SHUFFLE_RGB.0.get_unchecked(b0).as_ptr().cast()),
                ),
            );
            store12(
                p1,
                _mm_shuffle_epi8(
                    pal,
                    _mm_load_si128(SHUFFLE_RGB.0.get_unchecked(b1).as_ptr().cast()),
                ),
            );
            store12(
                p2,
                _mm_shuffle_epi8(
                    pal,
                    _mm_load_si128(SHUFFLE_RGB.0.get_unchecked(b2).as_ptr().cast()),
                ),
            );
            store12(
                p3,
                _mm_shuffle_epi8(
                    pal,
                    _mm_load_si128(SHUFFLE_RGB.0.get_unchecked(b3).as_ptr().cast()),
                ),
            );
        }
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn dxt3_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        debug_assert!(src.len() >= full_cols * 16);
        debug_assert!(r0.len() >= full_cols * 16);
        debug_assert!(r1.len() >= full_cols * 16);
        debug_assert!(r2.len() >= full_cols * 16);
        debug_assert!(r3.len() >= full_cols * 16);

        let ep = unsafe { EpConsts::load() };
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut s = src.as_ptr();
        let mut p0 = r0.as_mut_ptr();
        let mut p1 = r1.as_mut_ptr();
        let mut p2 = r2.as_mut_ptr();
        let mut p3 = r3.as_mut_ptr();

        for _ in 0..full_cols {
            unsafe {
                let block = _mm_loadu_si128(s.cast());
                let lo = _mm_and_si128(block, mask_0f);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(block), mask_0f);
                let nibbles = _mm_unpacklo_epi8(lo, hi);
                let alpha = _mm_or_si128(_mm_slli_epi16::<4>(nibbles), nibbles);

                let pal = palette_4color(block, &ep);
                let indices = s.add(12).cast::<u32>().read_unaligned();
                write_rgba_rows(pal, alpha, indices, p0, p1, p2, p3);

                s = s.add(16);
                p0 = p0.add(16);
                p1 = p1.add(16);
                p2 = p2.add(16);
                p3 = p3.add(16);
            }
        }
    }

    #[target_feature(enable = "ssse3")]
    pub(super) unsafe fn dxt5_row(
        src: &[u8],
        r0: &mut [u8],
        r1: &mut [u8],
        r2: &mut [u8],
        r3: &mut [u8],
        full_cols: usize,
    ) {
        debug_assert!(src.len() >= full_cols * 16);
        debug_assert!(r0.len() >= full_cols * 16);
        debug_assert!(r1.len() >= full_cols * 16);
        debug_assert!(r2.len() >= full_cols * 16);
        debug_assert!(r3.len() >= full_cols * 16);

        let ep = unsafe { EpConsts::load() };
        let w0_7 = _mm_setr_epi16(7, 0, 6, 5, 4, 3, 2, 1);
        let w1_7 = _mm_setr_epi16(0, 7, 1, 2, 3, 4, 5, 6);
        let w0_5 = _mm_setr_epi16(5, 0, 4, 3, 2, 1, 0, 0);
        let w1_5 = _mm_setr_epi16(0, 5, 1, 2, 3, 4, 0, 0);
        let recip_7 = _mm_set1_epi16(9363);
        let recip_5 = _mm_set1_epi16(13108);
        let lane7_ff = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0);
        let shuf_lo = _mm_setr_epi8(2, 3, 2, 3, 2, 3, 3, 4, 3, 4, 3, 4, 4, 5, 4, 5);
        let shuf_hi = _mm_setr_epi8(5, 6, 5, 6, 5, 6, 6, 7, 6, 7, 6, 7, 7, 7, 7, 7);
        // Multiplying each 16-bit pair by `1 << (13 - shift)` places its 3 bits
        // in bits 13..16; shifting right by 13 extracts the exact 3-bit index.
        let alpha_mults = _mm_setr_epi16(
            1 << 13,
            1 << 10,
            1 << 7,
            1 << 12,
            1 << 9,
            1 << 6,
            1 << 11,
            1 << 8,
        );

        let mut s = src.as_ptr();
        let mut p0 = r0.as_mut_ptr();
        let mut p1 = r1.as_mut_ptr();
        let mut p2 = r2.as_mut_ptr();
        let mut p3 = r3.as_mut_ptr();

        for _ in 0..full_cols {
            unsafe {
                let block = _mm_loadu_si128(s.cast());
                let a0 = *s;
                let a1 = *s.add(1);
                let v_a0 = _mm_set1_epi16(i16::from(a0));
                let v_a1 = _mm_set1_epi16(i16::from(a1));

                let levels = if a0 > a1 {
                    let sum =
                        _mm_add_epi16(_mm_mullo_epi16(v_a0, w0_7), _mm_mullo_epi16(v_a1, w1_7));
                    let lv16 = _mm_mulhi_epu16(sum, recip_7);
                    _mm_packus_epi16(lv16, lv16)
                } else {
                    let sum =
                        _mm_add_epi16(_mm_mullo_epi16(v_a0, w0_5), _mm_mullo_epi16(v_a1, w1_5));
                    let lv16 = _mm_mulhi_epu16(sum, recip_5);
                    _mm_or_si128(_mm_packus_epi16(lv16, lv16), lane7_ff)
                };

                let lo16 = _mm_srli_epi16::<13>(_mm_mullo_epi16(
                    _mm_shuffle_epi8(block, shuf_lo),
                    alpha_mults,
                ));
                let hi16 = _mm_srli_epi16::<13>(_mm_mullo_epi16(
                    _mm_shuffle_epi8(block, shuf_hi),
                    alpha_mults,
                ));
                let idx16 = _mm_packus_epi16(lo16, hi16);
                let alpha = _mm_shuffle_epi8(levels, idx16);

                let pal = palette_4color(block, &ep);
                let indices = s.add(12).cast::<u32>().read_unaligned();
                write_rgba_rows(pal, alpha, indices, p0, p1, p2, p3);

                s = s.add(16);
                p0 = p0.add(16);
                p1 = p1.add(16);
                p2 = p2.add(16);
                p3 = p3.add(16);
            }
        }
    }
}

/// Dispatches one full block-row (`4` scanlines) of `full_cols` complete 4x4 blocks.
#[inline(always)]
fn decode_full_cols(
    variant: Variant,
    src: &[u8],
    r0: &mut [u8],
    r1: &mut [u8],
    r2: &mut [u8],
    r3: &mut [u8],
    full_cols: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the AArch64 baseline ISA, and every slice's
        // length is checked by the caller.
        unsafe {
            match variant {
                Variant::Dxt1 => neon::dxt1_row(src, r0, r1, r2, r3, full_cols),
                Variant::Dxt3 => neon::dxt3_row(src, r0, r1, r2, r3, full_cols),
                Variant::Dxt5 => neon::dxt5_row(src, r0, r1, r2, r3, full_cols),
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("ssse3") {
        // SAFETY: SSSE3 support was just verified dynamically, and every
        // slice's length is checked by the caller.
        unsafe {
            match variant {
                Variant::Dxt1 => ssse3::dxt1_row(src, r0, r1, r2, r3, full_cols),
                Variant::Dxt3 => ssse3::dxt3_row(src, r0, r1, r2, r3, full_cols),
                Variant::Dxt5 => ssse3::dxt5_row(src, r0, r1, r2, r3, full_cols),
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    match variant {
        Variant::Dxt1 => scalar::dxt1_row(src, r0, r1, r2, r3, full_cols),
        Variant::Dxt3 => scalar::dxt3_row(src, r0, r1, r2, r3, full_cols),
        Variant::Dxt5 => scalar::dxt5_row(src, r0, r1, r2, r3, full_cols),
    }
}

/// Decodes a horizontal strip of complete block-rows (each `4` scanlines tall).
fn decode_full_rows(
    variant: Variant,
    body_strip: &[u8],
    out_strip: &mut [u8],
    width: usize,
    row_stride: usize,
    across: usize,
) {
    let per_block = variant.encoded_bytes_per_block();
    let channels = match variant {
        Variant::Dxt1 => 3,
        Variant::Dxt3 | Variant::Dxt5 => 4,
    };
    let full_cols = width / 4;
    let tail_cols = width % 4;
    let row_blocks_bytes = across * per_block;
    let strip_stride = row_stride * 4;

    for (block_row, out_rows) in body_strip
        .chunks_exact(row_blocks_bytes)
        .zip(out_strip.chunks_exact_mut(strip_stride))
    {
        let (r0, rest) = out_rows.split_at_mut(row_stride);
        let (r1, rest) = rest.split_at_mut(row_stride);
        let (r2, r3) = rest.split_at_mut(row_stride);

        if full_cols > 0 {
            decode_full_cols(variant, block_row, r0, r1, r2, r3, full_cols);
        }
        if tail_cols > 0 {
            let block = &block_row[full_cols * per_block..];
            let x_offset = full_cols * 4 * channels;
            match variant {
                Variant::Dxt1 => {
                    decode_dxt1_partial(block, [r0, r1, r2, r3], x_offset, 4, tail_cols)
                }
                Variant::Dxt3 => {
                    decode_dxt3_partial(block, [r0, r1, r2, r3], x_offset, 4, tail_cols)
                }
                Variant::Dxt5 => {
                    decode_dxt5_partial(block, [r0, r1, r2, r3], x_offset, 4, tail_cols)
                }
            }
        }
    }
}

/// Decodes the final partial block-row when `height` is not a multiple of four.
fn decode_tail_row(
    variant: Variant,
    block_row: &[u8],
    out_tail: &mut [u8],
    width: usize,
    row_stride: usize,
    rem_rows: usize,
) {
    let per_block = variant.encoded_bytes_per_block();
    let channels = match variant {
        Variant::Dxt1 => 3,
        Variant::Dxt3 | Variant::Dxt5 => 4,
    };
    let across = width.div_ceil(4);
    let mut dummy1 = [];
    let mut dummy2 = [];
    let mut dummy3 = [];
    let (r0, rest) = out_tail.split_at_mut(row_stride);
    let (r1, rest) = if rem_rows > 1 {
        rest.split_at_mut(row_stride)
    } else {
        (dummy1.as_mut_slice(), rest)
    };
    let (r2, _) = if rem_rows > 2 {
        rest.split_at_mut(row_stride)
    } else {
        (dummy2.as_mut_slice(), rest)
    };

    for bx in 0..across {
        let block = &block_row[bx * per_block..(bx + 1) * per_block];
        let cols = (width - bx * 4).min(4);
        let x_offset = bx * 4 * channels;
        let rows: [&mut [u8]; 4] = [r0, r1, r2, &mut dummy3];
        match variant {
            Variant::Dxt1 => decode_dxt1_partial(block, rows, x_offset, rem_rows, cols),
            Variant::Dxt3 => decode_dxt3_partial(block, rows, x_offset, rem_rows, cols),
            Variant::Dxt5 => decode_dxt5_partial(block, rows, x_offset, rem_rows, cols),
        }
    }
}

/// How many threads a decode uses when the surface is large enough to benefit.
fn decode_threads(full_block_rows: usize, pixels: usize) -> usize {
    // Below ~1 MP the SIMD single-threaded pass finishes in fractions of a
    // millisecond, so spawning scoped threads adds more overhead than it saves.
    const PARALLEL_MIN_PIXELS: usize = 1024 * 1024;
    if pixels < PARALLEL_MIN_PIXELS || full_block_rows < 32 {
        return 1;
    }
    let requested = gambaran_dasar::threads::requested().unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(1, |count| count.get().min(4))
    });
    requested.min(full_block_rows / 8).max(1)
}

/// How many encoded bytes the first surface requires.
fn needed_body_bytes(header: &Header) -> Result<usize> {
    let across = (header.width as usize).div_ceil(4);
    let down = (header.height as usize).div_ceil(4);
    across
        .checked_mul(down)
        .and_then(|count| count.checked_mul(header.variant.encoded_bytes_per_block()))
        .ok_or_else(|| ImgSeqError::new("the surface is too large"))
}

/// Decodes the validated surface body slice into `out`.
fn decode_surface_into(header: &Header, body: &[u8], out: &mut [u8]) {
    let width = header.width as usize;
    let height = header.height as usize;
    let channels = match header.variant {
        Variant::Dxt1 => 3,
        Variant::Dxt3 | Variant::Dxt5 => 4,
    };
    let row_stride = width * channels;
    let pixels = width * height;

    let across = width.div_ceil(4);
    let full_block_rows = height / 4;
    let rem_rows = height % 4;
    let row_blocks_bytes = across * header.variant.encoded_bytes_per_block();
    let full_out_bytes = full_block_rows * 4 * row_stride;
    let full_body_bytes = full_block_rows * row_blocks_bytes;

    let (out_full, out_tail) = out.split_at_mut(full_out_bytes);
    let (body_full, body_tail) = body.split_at(full_body_bytes);

    let threads = decode_threads(full_block_rows, pixels);
    if threads <= 1 {
        decode_full_rows(
            header.variant,
            body_full,
            out_full,
            width,
            row_stride,
            across,
        );
    } else {
        let rows_per_chunk = full_block_rows.div_ceil(threads);
        let body_chunk_bytes = rows_per_chunk * row_blocks_bytes;
        let out_chunk_bytes = rows_per_chunk * 4 * row_stride;
        let variant = header.variant;
        std::thread::scope(|scope| {
            let mut body_rest = body_full;
            let mut out_rest = out_full;
            while !body_rest.is_empty() {
                let b_take = body_chunk_bytes.min(body_rest.len());
                let o_take = out_chunk_bytes.min(out_rest.len());
                let (b_chunk, b_next) = body_rest.split_at(b_take);
                let (o_chunk, o_next) = out_rest.split_at_mut(o_take);
                body_rest = b_next;
                out_rest = o_next;
                if body_rest.is_empty() {
                    decode_full_rows(variant, b_chunk, o_chunk, width, row_stride, across);
                } else {
                    scope.spawn(move || {
                        decode_full_rows(variant, b_chunk, o_chunk, width, row_stride, across);
                    });
                }
            }
        });
    }

    if rem_rows > 0 {
        decode_tail_row(
            header.variant,
            body_tail,
            out_tail,
            width,
            row_stride,
            rem_rows,
        );
    }
}

/// Decodes the validated surface body slice into one interleaved buffer.
fn decode_surface(header: &Header, body: &[u8]) -> Result<Vec<u8>> {
    let width = header.width as usize;
    let height = header.height as usize;
    let channels = match header.variant {
        Variant::Dxt1 => 3,
        Variant::Dxt3 | Variant::Dxt5 => 4,
    };
    let row_stride = width
        .checked_mul(channels)
        .ok_or_else(|| ImgSeqError::new("the surface is too large"))?;
    let out_len = row_stride
        .checked_mul(height)
        .ok_or_else(|| ImgSeqError::new("the surface is too large"))?;

    let mut out = vec![0u8; out_len];
    decode_surface_into(header, body, &mut out);
    Ok(out)
}

/// Decodes every block of a surface into one interleaved buffer.
fn blocks(header: &Header, data: &[u8]) -> Result<Vec<u8>> {
    let needed = needed_body_bytes(header)?;
    let body = data
        .get(header.data_offset..header.data_offset + needed)
        .ok_or_else(|| {
            ImgSeqError::new(format!(
                "the file holds {} bytes of blocks where the header states {needed}",
                data.len().saturating_sub(header.data_offset)
            ))
        })?;
    decode_surface(header, body)
}

/// Reads up to `buf.len()` bytes from `reader`, returning how many arrived
/// before EOF.
fn read_up_to(reader: &mut impl Read, mut buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0;
    while !buf.is_empty() {
        match reader.read(buf) {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                buf = &mut buf[n..];
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(total)
}

/// What a surface states, when this module reads the file.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file is one of ours and cannot be read.
/// The path-taking form, which this module's own tests use. The probe asks
/// through [`image_info_headed`] with a head it already holds, so this is not
/// on the path a probe takes.
#[cfg(test)]
pub fn image_info(
    path: &Path,
    _apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
) -> Result<Option<ImageInfo>> {
    let data = image_head(path).map_err(|error| image_error("open", path, error))?;
    image_info_headed(
        &crate::decoder::Source::from_path(path),
        _apply_rotation,
        route,
        &data,
    )
}

/// [`image_info`] from a head the caller has already read.
///
/// A surface's four byte magic and its hundred and twenty eight byte header are
/// both inside the window.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file is one of ours and cannot be read.
pub fn image_info_headed(
    source: &crate::decoder::Source,
    _apply_rotation: bool,
    route: Option<crate::formats::identify::Format>,
    data: &[u8],
) -> Result<Option<ImageInfo>> {
    let label = source.label_path();
    if !crate::formats::identify::route_agrees_source(
        route,
        crate::formats::identify::Format::Dds,
        source,
    ) {
        return Ok(None);
    }
    // A `.dds` that does not start with the magic is not one however it is
    // named, so it is declined rather than refused and something else may read
    // it.
    if data.get(..4) != Some(MAGIC) {
        return Ok(None);
    }
    let header = header(data).map_err(|error| image_error("identify", label, error))?;
    Ok(Some(ImageInfo {
        extra: Default::default(),
        route: None,
        subimage: None,
        source: source.clone(),
        width: header.width,
        height: header.height,
        color_type: header.color_type(),
        original_color_type: header.source(),
        has_icc_profile: false,
        icc_profile: None,
        dpi: None,
        has_exif: false,
        exif: None,
        cicp: None,
        chroma_location: None,
        orientation: Orientation::NoTransforms,
        transform: Transform::IDENTITY,
        format: header.format(),
    }))
}

/// Decodes a surface into one interleaved buffer.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file cannot be read or is malformed.
#[inline(never)]
pub fn decode(info: &ImageInfo) -> Result<DecodedImage> {
    let label = info.label_path();
    let check_dimensions = |header: &Header| -> Result<()> {
        if (header.width, header.height) != (info.width, info.height) {
            return Err(ImgSeqError::new(format!(
                "image '{}' changed after probing (was {}x{}, now {}x{})",
                label.display(),
                info.width,
                info.height,
                header.width,
                header.height,
            )));
        }
        Ok(())
    };

    let (open, header, buffer, read) = match &info.source {
        Source::Bytes { data, .. } => {
            let header = header(data).map_err(|error| image_error("decode", label, error))?;
            check_dimensions(&header)?;
            let read_started = std::time::Instant::now();
            let buffer =
                blocks(&header, data).map_err(|error| image_error("decode", label, error))?;
            let read = read_started.elapsed();
            (std::time::Duration::ZERO, header, buffer, read)
        }
        Source::Path(path) => {
            // Read only the header and the first surface's blocks, skipping
            // mipmaps, extra cube faces and volume slices on disk.
            let open_started = std::time::Instant::now();
            let mut file =
                std::fs::File::open(path).map_err(|error| image_error("open", path, error))?;
            let mut head = [0u8; DATA_OFFSET + DX10_SIZE];
            let head_len = read_up_to(&mut file, &mut head)
                .map_err(|error| image_error("open", path, error))?;
            let header =
                header(&head[..head_len]).map_err(|error| image_error("decode", label, error))?;
            check_dimensions(&header)?;
            let needed =
                needed_body_bytes(&header).map_err(|error| image_error("decode", label, error))?;

            let mut body = vec![0u8; needed];
            let available_in_head = head_len.saturating_sub(header.data_offset);
            let copied = available_in_head.min(needed);
            if copied > 0 {
                body[..copied]
                    .copy_from_slice(&head[header.data_offset..header.data_offset + copied]);
            }
            let got = if copied < needed && head_len == head.len() {
                copied
                    + read_up_to(&mut file, &mut body[copied..])
                        .map_err(|error| image_error("open", path, error))?
            } else {
                copied
            };
            let open = open_started.elapsed();
            if got < needed {
                return Err(image_error(
                    "decode",
                    label,
                    ImgSeqError::new(format!(
                        "the file holds {got} bytes of blocks where the header states {needed}"
                    )),
                ));
            }
            let read_started = std::time::Instant::now();
            let buffer = decode_surface(&header, &body)
                .map_err(|error| image_error("decode", label, error))?;
            let read = read_started.elapsed();
            (open, header, buffer, read)
        }
    };

    Ok(DecodedImage {
        width: header.width,
        height: header.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Interleaved {
            color_type: header.color_type(),
            buffer,
        },
        timings: DecodeTimings {
            open,
            metadata: std::time::Duration::ZERO,
            buffer: std::time::Duration::ZERO,
            read,
        },
        cicp: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> std::path::PathBuf {
        crate::fixture(name)
    }

    /// The widening truncates, which is what separates this reader's arithmetic
    /// from the bitmap and targa ones. Five bits of three are the case that
    /// tells them apart: 24 here, 25 there.
    #[test]
    fn a_narrow_channel_widens_by_truncating_division() {
        assert_eq!(widen(3, 0x1F), 24);
        #[cfg(feature = "bmp")]
        assert_eq!(crate::formats::bmp::expand(3, 5), 25);
        assert_eq!(widen(0, 0x1F), 0);
        assert_eq!(widen(0x1F, 0x1F), 255);
        assert_eq!(widen(0x3F, 0x3F), 255);
        // The whole five bit range, which every DXT colour block walks.
        let table: Vec<u8> = (0..32).map(|v| widen(v, 0x1F)).collect();
        assert_eq!(
            table,
            vec![
                // Truncating, so 4 is 32 where the round-to-nearest table has 33, and
                // 12 is 98 where it has 99. This is the row that separates them.
                0, 8, 16, 24, 32, 41, 49, 57, 65, 74, 82, 90, 98, 106, 115, 123, 131, 139, 148, 156,
                164, 172, 180, 189, 197, 205, 213, 222, 230, 238, 246, 255,
            ]
        );
    }

    /// Every fixture, and the layout its header asks for. The three DX10 and
    /// ignored-bits files are the ones that pin the rule's two halves.
    #[test]
    fn the_fixtures_state_the_variants_the_plan_names() {
        for (name, width, height, color_type, source) in [
            (
                "alpha-dds.dds",
                4,
                4,
                ColorType::Rgba8,
                SourceColorType::Rgba8,
            ),
            (
                "dds-dxt1.dds",
                40,
                24,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            (
                "dds-dxt3.dds",
                40,
                24,
                ColorType::Rgba8,
                SourceColorType::Rgba8,
            ),
            (
                "dds-dxt5.dds",
                40,
                24,
                ColorType::Rgba8,
                SourceColorType::Rgba8,
            ),
            (
                "dds-dx10-bc1.dds",
                40,
                24,
                ColorType::Rgb8,
                SourceColorType::Rgb8,
            ),
            (
                "dds-dx10-bc3.dds",
                40,
                24,
                ColorType::Rgba8,
                SourceColorType::Rgba8,
            ),
            // A stated mipmap count and the cube map and volume bits change
            // nothing: the first surface is read and the rest is ignored.
            (
                "dds-dxt5-ignored.dds",
                40,
                24,
                ColorType::Rgba8,
                SourceColorType::Rgba8,
            ),
        ] {
            let info = image_info(&fixture(name), true, None)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .unwrap_or_else(|| panic!("{name} is taken over"));
            assert_eq!((info.width, info.height), (width, height), "{name}");
            assert_eq!(info.color_type, color_type, "{name}");
            assert_eq!(info.original_color_type, source, "{name}");
            assert_eq!(info.format, PixelFormat::Rgb8, "{name}");
        }
    }

    /// The two spellings of the same variant decode to the same picture, and a
    /// file that states mipmaps and the cube and volume bits decodes to it too.
    /// This is the rule's "ignored" half, and it is a comparison rather than an
    /// assertion about the header.
    #[test]
    fn the_dx10_spelling_and_the_ignored_bits_reach_the_same_picture() {
        let decode_fixture = |name: &str| {
            let info = image_info(&fixture(name), true, None)
                .expect("read")
                .expect("taken over");
            let decoded = decode(&info).unwrap_or_else(|error| panic!("{name}: {error}"));
            match decoded.pixels {
                Pixels::Interleaved { buffer, .. } => buffer,
                _ => panic!("a surface hands out one interleaved buffer"),
            }
        };
        assert_eq!(
            decode_fixture("dds-dxt1.dds"),
            decode_fixture("dds-dx10-bc1.dds"),
            "DXT1 and BC1 are the same variant"
        );
        let bc3 = decode_fixture("dds-dx10-bc3.dds");
        assert_eq!(decode_fixture("dds-dxt5.dds"), bc3, "DXT5 and BC3 agree");
        assert_eq!(
            decode_fixture("dds-dxt5-ignored.dds"),
            bc3,
            "a mipmap count and the cube and volume bits change nothing"
        );
    }

    /// A DXT1 block has no alpha, so its buffer is three bytes a pixel where the
    /// others are four. The rule is about the variant rather than the depth.
    #[test]
    fn a_dxt1_block_has_no_alpha_plane() {
        let info = image_info(&fixture("dds-dxt1.dds"), true, None)
            .expect("read")
            .expect("taken over");
        assert_eq!(crate::pixel::alpha_channel(info.color_type), None);
        let decoded = decode(&info).expect("decodes");
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("interleaved");
        };
        assert_eq!(buffer.len(), 40 * 24 * 3);
        // And a four channel one is four bytes a pixel.
        let info = image_info(&fixture("dds-dxt5.dds"), true, None)
            .expect("read")
            .expect("taken over");
        let decoded = decode(&info).expect("decodes");
        let Pixels::Interleaved { buffer, .. } = decoded.pixels else {
            panic!("interleaved");
        };
        assert_eq!(buffer.len(), 40 * 24 * 4);
    }

    /// A surface that is not a whole number of blocks is read, and the pixels
    /// that hang over its right or bottom edge are not part of the picture. The
    /// same blocks decoded as a wider, taller surface are the oracle: every
    /// pixel the narrow surface does hold has to be the pixel the wide one
    /// holds there. A reorder that wrote the hanging pixels into the next row
    /// instead would move them, which is what this catches.
    #[test]
    fn a_surface_that_is_not_a_whole_number_of_blocks_is_clipped() {
        let wide = std::fs::read(fixture("dds-dxt1.dds")).expect("the fixture is read");
        let wide_header = header(&wide).expect("the fixture's header");
        assert!(
            wide_header.width.is_multiple_of(4) && wide_header.height.is_multiple_of(4),
            "the fixture is aligned"
        );
        let wide_pixels = blocks(&wide_header, &wide).expect("the fixture decodes");

        // The same blocks, handed out as a surface that ends inside them.
        let width = wide_header.width - 3;
        let height = wide_header.height - 1;
        let mut narrow = wide.clone();
        narrow[12..16].copy_from_slice(&height.to_le_bytes());
        narrow[16..20].copy_from_slice(&width.to_le_bytes());
        let narrow_header = header(&narrow).expect("a surface ending inside a block is read");
        assert_eq!((narrow_header.width, narrow_header.height), (width, height));
        let narrow_pixels = blocks(&narrow_header, &narrow).expect("it decodes");

        let (wide_row, narrow_row) = (wide_header.width as usize * 3, width as usize * 3);
        for y in 0..height as usize {
            for x in 0..width as usize {
                let wide_at = y * wide_row + x * 3;
                let narrow_at = y * narrow_row + x * 3;
                assert_eq!(
                    narrow_pixels[narrow_at..narrow_at + 3],
                    wide_pixels[wide_at..wide_at + 3],
                    "pixel {x},{y}"
                );
            }
        }
        assert_eq!(
            narrow_pixels.len(),
            width as usize * height as usize * 3,
            "the picture is the surface's size"
        );
    }

    /// A variant this reader does not take is refused by name.
    #[test]
    fn an_unported_variant_is_refused_by_name() {
        // A four character code that is not one of the three.
        let mut code = std::fs::read(fixture("dds-dxt1.dds")).expect("the fixture is read");
        code[84..88].copy_from_slice(b"DX20");
        let error = header(&code).expect_err("an unknown code is refused");
        assert!(error.to_string().contains("DX20"), "{error}");

        assert!(!owns(Path::new("a.png")));
        assert!(owns(Path::new("a.dds")));
        assert!(owns(Path::new("a.DDS")));
        assert!(
            image_info(&fixture("cicp-rgb8.png"), true, None)
                .expect("a png is not ours")
                .is_none()
        );
    }

    /// The two DXT5 alpha modes are both reachable, and the one a block uses is
    /// decided by its endpoints rather than by the file.
    #[test]
    fn the_alpha_modes_interpolate_the_way_the_endpoints_ask() {
        // Descending endpoints: six levels between them, no constants.
        let descending = alpha_levels(200, 40);
        assert_eq!(descending[0], 200);
        assert_eq!(descending[1], 40);
        // ((8 - 7) * 200 + (7 - 1) * 40) / 7
        assert_eq!(descending[7], 62);
        assert_ne!(descending[7], 0xFF);
        // Ascending or equal: four levels and the two constants.
        let ascending = alpha_levels(40, 200);
        assert_eq!(ascending[6], 0);
        assert_eq!(ascending[7], 0xFF);
        assert_eq!(alpha_levels(100, 100)[7], 0xFF);
    }

    /// Reference implementation matching the original `image 0.25.10` port
    /// verbatim, used to verify bit-exact agreement of every optimized path.
    fn reference_blocks(header: &Header, data: &[u8]) -> Vec<u8> {
        let ref_from_565 = |value: u16| -> [u8; 3] {
            [
                widen((value >> 11) & 0x1F, 0x1F),
                widen((value >> 5) & 0x3F, 0x3F),
                widen(value & 0x1F, 0x1F),
            ]
        };
        let ref_alpha_levels = |alpha0: u8, alpha1: u8| -> [u8; 8] {
            let mut table = [alpha0, alpha1, 0, 0, 0, 0, 0, 0xFF];
            if alpha0 > alpha1 {
                for (index, slot) in table.iter_mut().enumerate().take(8).skip(2) {
                    let i = index as u16;
                    *slot = (((8 - i) * u16::from(alpha0) + (i - 1) * u16::from(alpha1)) / 7) as u8;
                }
            } else {
                for (index, slot) in table.iter_mut().enumerate().take(6).skip(2) {
                    let i = index as u16;
                    *slot = (((6 - i) * u16::from(alpha0) + (i - 1) * u16::from(alpha1)) / 5) as u8;
                }
            }
            table
        };
        let ref_colour_block = |source: &[u8], is_dxt1: bool| -> [[u8; 3]; 16] {
            let color0 = u16::from_le_bytes([source[0], source[1]]);
            let color1 = u16::from_le_bytes([source[2], source[3]]);
            let table = u32::from_le_bytes([source[4], source[5], source[6], source[7]]);
            let first = ref_from_565(color0);
            let second = ref_from_565(color1);
            let mut colours = [[0u8; 3]; 4];
            colours[0] = first;
            colours[1] = second;
            if color0 > color1 || !is_dxt1 {
                for ch in 0..3 {
                    colours[2][ch] =
                        ((u16::from(first[ch]) * 2 + u16::from(second[ch]) + 1) / 3) as u8;
                    colours[3][ch] =
                        ((u16::from(first[ch]) + u16::from(second[ch]) * 2 + 1) / 3) as u8;
                }
            } else {
                for ch in 0..3 {
                    colours[2][ch] =
                        (u16::from(first[ch]) + u16::from(second[ch])).div_ceil(2) as u8;
                }
            }
            let mut out = [[0u8; 3]; 16];
            for (index, pixel) in out.iter_mut().enumerate() {
                *pixel = colours[((table >> (index * 2)) & 3) as usize];
            }
            out
        };

        let width = header.width as usize;
        let height = header.height as usize;
        let channels = if header.variant == Variant::Dxt1 {
            3
        } else {
            4
        };
        let per_block = header.variant.encoded_bytes_per_block();
        let across = width.div_ceil(4);
        let down = height.div_ceil(4);
        let body = &data[header.data_offset..header.data_offset + across * down * per_block];
        let mut out = vec![0u8; width * height * channels];

        for by in 0..down {
            for bx in 0..across {
                let src = &body[(by * across + bx) * per_block..][..per_block];
                let rows = (height - by * 4).min(4);
                let cols = (width - bx * 4).min(4);
                match header.variant {
                    Variant::Dxt1 => {
                        let px = ref_colour_block(src, true);
                        for r in 0..rows {
                            for c in 0..cols {
                                let at = ((by * 4 + r) * width + bx * 4 + c) * 3;
                                out[at..at + 3].copy_from_slice(&px[r * 4 + c]);
                            }
                        }
                    }
                    Variant::Dxt3 => {
                        let mut packed = 0u64;
                        for (shift, byte) in src[..8].iter().enumerate() {
                            packed |= u64::from(*byte) << (shift * 8);
                        }
                        let px = ref_colour_block(&src[8..16], false);
                        for r in 0..rows {
                            for c in 0..cols {
                                let idx = r * 4 + c;
                                let alpha = (((packed >> (idx * 4)) & 0xF) as u8) * 0x11;
                                let at = ((by * 4 + r) * width + bx * 4 + c) * 4;
                                out[at..at + 4]
                                    .copy_from_slice(&[px[idx][0], px[idx][1], px[idx][2], alpha]);
                            }
                        }
                    }
                    Variant::Dxt5 => {
                        let mut packed = 0u64;
                        for (shift, byte) in src[2..8].iter().enumerate() {
                            packed |= u64::from(*byte) << (shift * 8);
                        }
                        let levels = ref_alpha_levels(src[0], src[1]);
                        let px = ref_colour_block(&src[8..16], false);
                        for r in 0..rows {
                            for c in 0..cols {
                                let idx = r * 4 + c;
                                let alpha = levels[((packed >> (idx * 3)) & 7) as usize];
                                let at = ((by * 4 + r) * width + bx * 4 + c) * 4;
                                out[at..at + 4]
                                    .copy_from_slice(&[px[idx][0], px[idx][1], px[idx][2], alpha]);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Every `(alpha0, alpha1)` pair in `0..=255` matches exact division in both
    /// the scalar and SIMD DXT5 alpha level calculations.
    #[test]
    fn every_dxt5_alpha_endpoint_pair_is_bit_exact() {
        // Pack all 65,536 (a0, a1) pairs into 256x256 blocks (1024x1024 image)
        // with every alpha index 0..=7 exercised twice per block.
        let width = 1024u32;
        let height = 1024u32;
        let hdr = Header {
            width,
            height,
            variant: Variant::Dxt5,
            data_offset: DATA_OFFSET,
        };
        let mut data = vec![0u8; DATA_OFFSET + 256 * 256 * 16];
        // 16 3-bit indices: 0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0
        let mut bits = 0u64;
        for (i, &idx) in [0u64, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0]
            .iter()
            .enumerate()
        {
            bits |= idx << (i * 3);
        }
        let bit_bytes = bits.to_le_bytes();
        for a0 in 0..=255u8 {
            for a1 in 0..=255u8 {
                let block_idx = usize::from(a0) * 256 + usize::from(a1);
                let slot = &mut data[DATA_OFFSET + block_idx * 16..][..16];
                slot[0] = a0;
                slot[1] = a1;
                slot[2..8].copy_from_slice(&bit_bytes[..6]);
                // Varying RGB565 endpoints too, covering every 5-bit/6-bit value.
                let c0 = ((u16::from(a0 & 0x1F)) << 11)
                    | ((u16::from(a0 & 0x3F)) << 5)
                    | u16::from(a1 & 0x1F);
                let c1 = ((u16::from(a1 & 0x1F)) << 11)
                    | ((u16::from(a1 & 0x3F)) << 5)
                    | u16::from(a0 & 0x1F);
                slot[8..10].copy_from_slice(&c0.to_le_bytes());
                slot[10..12].copy_from_slice(&c1.to_le_bytes());
                slot[12..16].copy_from_slice(&[0xE4, 0x1B, 0x4E, 0xB1]);
            }
        }
        let expected = reference_blocks(&hdr, &data);
        // Exercises both the SIMD kernel and the multi-threaded strip split.
        let actual_mt = blocks(&hdr, &data).expect("decodes");
        assert_eq!(actual_mt, expected, "DXT5 MT/SIMD matches reference");
        let actual_1t = gambaran_dasar::threads::with(std::num::NonZeroUsize::new(1), || {
            blocks(&hdr, &data).expect("decodes 1T")
        });
        assert_eq!(actual_1t, expected, "DXT5 1T/SIMD matches reference");
    }

    /// Optimized SIMD and scalar paths agree bit-for-bit with the reference
    /// decoder across all three variants and every alignment remainder.
    #[test]
    fn optimized_paths_match_reference_across_variants_and_sizes() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for variant in [Variant::Dxt1, Variant::Dxt3, Variant::Dxt5] {
            let channels = if variant == Variant::Dxt1 { 3 } else { 4 };
            let per_block = variant.encoded_bytes_per_block();
            for (width, height) in [
                (1u32, 1u32),
                (3, 5),
                (4, 4),
                (5, 3),
                (7, 7),
                (8, 8),
                (13, 17),
                (16, 12),
                (63, 35),
                (128, 64),
            ] {
                let hdr = Header {
                    width,
                    height,
                    variant,
                    data_offset: DATA_OFFSET,
                };
                let across = (width as usize).div_ceil(4);
                let down = (height as usize).div_ceil(4);
                let mut data = vec![0u8; DATA_OFFSET + across * down * per_block];
                for chunk in data[DATA_OFFSET..].as_chunks_mut::<8>().0 {
                    *chunk = next_u64().to_le_bytes();
                }
                // Force equal endpoints on block 0 to exercise DXT1 3-color & DXT5 a0==a1.
                if variant == Variant::Dxt1 {
                    let c = data[DATA_OFFSET..DATA_OFFSET + 2].to_vec();
                    data[DATA_OFFSET + 2..DATA_OFFSET + 4].copy_from_slice(&c);
                } else if variant == Variant::Dxt5 {
                    let a = data[DATA_OFFSET];
                    data[DATA_OFFSET + 1] = a;
                }

                let expected = reference_blocks(&hdr, &data);
                let actual = blocks(&hdr, &data).expect("decodes");
                assert_eq!(actual, expected, "{variant:?} {width}x{height} SIMD");

                // Also verify the scalar full-row kernel directly on full rows.
                let full_cols = width as usize / 4;
                if full_cols > 0 && height >= 4 {
                    let stride = width as usize * channels;
                    let mut r0 = vec![0u8; stride];
                    let mut r1 = vec![0u8; stride];
                    let mut r2 = vec![0u8; stride];
                    let mut r3 = vec![0u8; stride];
                    let row_src = &data[DATA_OFFSET..DATA_OFFSET + across * per_block];
                    match variant {
                        Variant::Dxt1 => {
                            scalar::dxt1_row(row_src, &mut r0, &mut r1, &mut r2, &mut r3, full_cols)
                        }
                        Variant::Dxt3 => {
                            scalar::dxt3_row(row_src, &mut r0, &mut r1, &mut r2, &mut r3, full_cols)
                        }
                        Variant::Dxt5 => {
                            scalar::dxt5_row(row_src, &mut r0, &mut r1, &mut r2, &mut r3, full_cols)
                        }
                    }
                    let check_bytes = full_cols * 4 * channels;
                    for (r, row) in [r0, r1, r2, r3].iter().enumerate() {
                        assert_eq!(
                            &row[..check_bytes],
                            &expected[r * stride..r * stride + check_bytes],
                            "{variant:?} {width}x{height} scalar row {r}"
                        );
                    }
                }
            }
        }
    }

    /// A truncated surface on disk reports the same shortfall as in memory, and
    /// extra bytes past the first surface do not alter the decoded pixels.
    #[test]
    fn disk_decode_handles_truncation_and_trailing_surfaces() {
        let mut raw = std::fs::read(fixture("dds-dxt1.dds")).expect("fixture reads");
        let info_mem = image_info_headed(
            &Source::from_bytes(raw.clone()),
            true,
            Some(crate::formats::identify::Format::Dds),
            &raw,
        )
        .expect("probe")
        .expect("claimed");
        let expected = match decode(&info_mem).expect("in-memory decode").pixels {
            Pixels::Interleaved { buffer, .. } => buffer,
            _ => panic!("interleaved"),
        };

        let dir = std::env::temp_dir().join(format!(
            "gambaran-dds-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");

        // Trailing data (simulating mipmaps / extra cube faces) is skipped.
        let padded_path = dir.join("padded.dds");
        let mut padded = raw.clone();
        padded.extend_from_slice(&[0xAA; 4096]);
        std::fs::write(&padded_path, &padded).expect("write padded");
        let info_padded = image_info(&padded_path, true, None)
            .expect("probe padded")
            .expect("claimed padded");
        let actual = match decode(&info_padded).expect("decode padded").pixels {
            Pixels::Interleaved { buffer, .. } => buffer,
            _ => panic!("interleaved"),
        };
        assert_eq!(actual, expected);

        // Truncated pixel data fails with the expected shortfall message.
        let trunc_path = dir.join("truncated.dds");
        raw.truncate(DATA_OFFSET + 16);
        std::fs::write(&trunc_path, &raw).expect("write truncated");
        let info_trunc = image_info(&trunc_path, true, None)
            .expect("probe truncated")
            .expect("claimed truncated");
        let err = decode(&info_trunc).expect_err("truncated must fail");
        assert!(
            err.to_string().contains("16 bytes of blocks"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
