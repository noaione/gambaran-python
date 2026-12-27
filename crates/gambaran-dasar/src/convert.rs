//! YUV to RGB conversion for the planes decoders hand out.

use std::borrow::Cow;

use yuv::{YuvPlanarImage, YuvRange, YuvStandardMatrix};

use crate::{
    color::{Cicp, UNSPECIFIED},
    error::{ImgSeqError, Result},
    pixel::{ColorFamily, PixelFormat},
    upsample::{resample, upsample_plane},
};

/// The range and matrix a colour description asks for.
///
/// # Errors
///
/// Returns [`ImgSeqError`] for a matrix with no conversion here.
///
///
/// A file that states nothing is read as full range BT.601, which is what HEIF
/// readers conventionally assume.
pub fn matrix_of(cicp: Option<Cicp>) -> Result<(YuvRange, YuvStandardMatrix)> {
    let Some(cicp) = cicp else {
        return Ok((YuvRange::Full, YuvStandardMatrix::Bt601));
    };
    let range = if cicp.full_range {
        YuvRange::Full
    } else {
        YuvRange::Limited
    };
    let matrix = match cicp.matrix {
        1 => YuvStandardMatrix::Bt709,
        4 => YuvStandardMatrix::Fcc,
        UNSPECIFIED | 5 | 6 => YuvStandardMatrix::Bt601,
        7 => YuvStandardMatrix::Smpte240,
        9 => YuvStandardMatrix::Bt2020,
        other => {
            return Err(ImgSeqError::new(format!(
                "matrix coefficients {other} cannot be converted to RGB"
            )));
        }
    };
    Ok((range, matrix))
}

/// Borrows `bytes` as native-endian `u16` samples when aligned, copying only otherwise.
#[must_use]
pub fn as_u16_cow(bytes: &[u8]) -> Cow<'_, [u16]> {
    // SAFETY: `u16` has no invalid bit patterns.
    let (prefix, aligned, suffix) = unsafe { bytes.align_to::<u16>() };
    if prefix.is_empty() && suffix.is_empty() {
        Cow::Borrowed(aligned)
    } else {
        Cow::Owned(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_ne_bytes(*b))
                .collect(),
        )
    }
}

/// Copies native-endian `u16` samples into a tightly packed byte buffer.
#[must_use]
pub fn u16_to_bytes(words: &[u16]) -> Vec<u8> {
    let byte_len = words.len() * 2;
    let mut out = Vec::with_capacity(byte_len);
    // SAFETY: `words` is valid for `byte_len` bytes and `out` has capacity `byte_len`.
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), out.as_mut_ptr(), byte_len);
        out.set_len(byte_len);
    }
    out
}

/// Converts three tightly packed YUV planes into interleaved RGB of the same
/// depth: bytes at 8 bits, native endian words above that.
///
/// # Errors
///
/// Returns [`ImgSeqError`] for a format that is not 8, 10 or 12 bit YUV, for
/// planes of the wrong size, or for a matrix with no conversion here.
pub fn yuv_to_rgb(
    planes: &[&[u8]],
    format: PixelFormat,
    width: u32,
    height: u32,
    cicp: Option<Cicp>,
    site: (f64, f64),
) -> Result<Vec<u8>> {
    let [y, u, v] = planes else {
        return Err(ImgSeqError::new("a YUV picture has three planes"));
    };
    if format.color_family() != ColorFamily::Yuv {
        return Err(ImgSeqError::new("the picture is not YUV"));
    }
    let (w, h) = (width as usize, height as usize);
    for (index, plane) in planes.iter().enumerate() {
        if plane.len() != format.plane_bytes(index, w, h) {
            return Err(ImgSeqError::new("a YUV plane has the wrong size"));
        }
    }

    // The identity matrix stores green, blue, red rather than a luma and two
    // chromas, so there is nothing to compute.
    if cicp.is_some_and(|cicp| cicp.matrix == 0) && format.sub_sampling() == (0, 0) {
        let bytes = format.bytes_per_sample();
        let cap = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .and_then(|n| n.checked_mul(bytes))
            .ok_or_else(|| ImgSeqError::new("image does not fit in memory"))?;
        let mut out = Vec::with_capacity(cap);
        for ((g, b), r) in y
            .chunks_exact(bytes)
            .zip(u.chunks_exact(bytes))
            .zip(v.chunks_exact(bytes))
        {
            out.extend_from_slice(r);
            out.extend_from_slice(g);
            out.extend_from_slice(b);
        }
        return Ok(out);
    }

    let (range, matrix) = matrix_of(cicp)?;
    let row = width
        .checked_mul(3)
        .ok_or_else(|| ImgSeqError::new("image row is too large"))?;
    let samples = (row as usize)
        .checked_mul(h)
        .ok_or_else(|| ImgSeqError::new("image is too large"))?;
    // Chroma goes to full size here rather than inside the converter, which
    // would repeat samples instead of filtering them. The native planes are not
    // touched by this.
    let bits = format.bits_per_sample() as u32;
    let from = format.plane_dimensions(1, w, h);
    let subsampled = from != (w, h);

    if format.bytes_per_sample() == 1 {
        let full = |plane: &[u8]| upsample_plane(plane, from, (w, h), bits, site);
        let (u, v) = if subsampled {
            (Cow::Owned(full(u)), Cow::Owned(full(v)))
        } else {
            (Cow::Borrowed(*u), Cow::Borrowed(*v))
        };
        let image = YuvPlanarImage {
            y_plane: y,
            y_stride: width,
            u_plane: &u,
            u_stride: width,
            v_plane: &v,
            v_stride: width,
            width,
            height,
        };
        let mut rgb = vec![0u8; samples];
        yuv::yuv444_to_rgb(&image, &mut rgb, row, range, matrix)
            .map_err(ImgSeqError::from_display)?;
        return Ok(rgb);
    }

    let full = |plane| {
        let plane = as_u16_cow(plane);
        if subsampled {
            Cow::Owned(resample(&plane, from, (w, h), bits, site))
        } else {
            plane
        }
    };
    let (y, u, v) = (as_u16_cow(y), full(u), full(v));
    let image = YuvPlanarImage {
        y_plane: &y,
        y_stride: width,
        u_plane: &u,
        u_stride: width,
        v_plane: &v,
        v_stride: width,
        width,
        height,
    };
    let convert = match bits {
        10 => yuv::i410_to_rgb10,
        12 => yuv::i412_to_rgb12,
        bits => {
            return Err(ImgSeqError::new(format!(
                "{bits} bit YUV cannot be converted to RGB"
            )));
        }
    };
    let mut rgb = vec![0u16; samples];
    convert(&image, &mut rgb, row, range, matrix).map_err(ImgSeqError::from_display)?;
    Ok(u16_to_bytes(&rgb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsampled_chroma_is_filtered_rather_than_repeated() {
        // Flat luma and a step in the red chroma of an even sized 4:2:0 picture.
        let y = [128u8; 16];
        let u = [128u8; 4];
        let v = [128u8, 128, 200, 200];
        let planes = [y.as_slice(), u.as_slice(), v.as_slice()];
        let rgb = yuv_to_rgb(&planes, PixelFormat::Yuv420P8, 8, 2, None, (0.0, 0.5)).unwrap();
        let red: Vec<u8> = rgb[..24].iter().step_by(3).copied().collect();
        // Repeating samples would make every pair of columns equal.
        assert!(red.chunks(2).any(|pair| pair[0] != pair[1]), "{red:?}");
    }

    #[test]
    fn neutral_chroma_converts_to_gray_at_every_depth() {
        let y = [200u8; 4];
        let uv = [128u8];
        let planes = [y.as_slice(), uv.as_slice(), uv.as_slice()];
        let rgb = yuv_to_rgb(&planes, PixelFormat::Yuv420P8, 2, 2, None, (0.0, 0.5)).unwrap();
        assert_eq!(rgb, [200u8; 12]);

        let plane = |value: u16| value.to_ne_bytes().repeat(4);
        let (p0, p1, p2) = (plane(600), plane(512), plane(512));
        let planes = [p0.as_slice(), p1.as_slice(), p2.as_slice()];
        let rgb = yuv_to_rgb(&planes, PixelFormat::Yuv444P10, 2, 2, None, (0.0, 0.5)).unwrap();
        // fixed point math is allowed to be one code off
        assert!(
            as_u16_cow(&rgb)
                .iter()
                .all(|sample| sample.abs_diff(600) <= 1)
        );
    }

    #[test]
    fn an_unknown_matrix_is_refused() {
        let z = [0u8; 1];
        let planes = [z.as_slice(), z.as_slice(), z.as_slice()];
        let cicp = Cicp {
            primaries: 1,
            transfer: 1,
            matrix: 14,
            full_range: true,
        };
        assert!(yuv_to_rgb(&planes, PixelFormat::Yuv444P8, 1, 1, Some(cicp), (0.0, 0.5)).is_err());
    }
}
