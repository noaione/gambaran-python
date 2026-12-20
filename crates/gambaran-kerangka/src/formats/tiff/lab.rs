//! CIE L*a*b* (photometric 8), ICC L*a*b* (9), and ITU L*a*b* (10) to sRGB.

/// D50 white point used by TIFF L*a*b*.
const WHITE: [f32; 3] = [0.964_22, 1.0, 0.825_21];

/// D50-adapted XYZ to linear sRGB matrix.
const XYZ_TO_RGB: [[f32; 3]; 3] = [
    [3.133_856, -1.616_866_7, -0.490_614_6],
    [-0.978_768_4, 1.916_141_5, 0.033_454],
    [0.071_945_3, -0.228_991_4, 1.405_242_7],
];

/// Converts interleaved native-endian 8-bit or 16-bit L*a*b* (3 or 4 samples
/// per pixel, optional alpha last) into sRGB in place.
pub(super) fn convert_in_place(buffer: &mut [u8], photometric: u16, samples: usize, bits: u16) {
    let size = usize::from(bits / 8);
    let max = if size == 1 { 255.0 } else { 65535.0 };
    for pixel in buffer.chunks_exact_mut(samples * size) {
        let [l, a, b] = if size == 1 {
            [
                u16::from(pixel[0]),
                u16::from(pixel[1]),
                u16::from(pixel[2]),
            ]
        } else {
            [
                u16::from_ne_bytes([pixel[0], pixel[1]]),
                u16::from_ne_bytes([pixel[2], pixel[3]]),
                u16::from_ne_bytes([pixel[4], pixel[5]]),
            ]
        };
        let lab = decode_lab(photometric, [l, a, b], size);
        let rgb = lab_to_srgb(lab);
        for (channel, value) in rgb.into_iter().enumerate() {
            let scaled = (value * max + 0.5).clamp(0.0, max) as u16;
            if size == 1 {
                pixel[channel] = scaled as u8;
            } else {
                pixel[channel * 2..channel * 2 + 2].copy_from_slice(&scaled.to_ne_bytes());
            }
        }
    }
}

#[inline]
fn decode_lab(photometric: u16, samples: [u16; 3], size: usize) -> [f32; 3] {
    let [_, a, b] = samples;
    let max = if size == 1 { 255.0 } else { 65535.0 };
    let [lf, af, bf] = samples.map(f32::from);
    match (photometric, size) {
        (8, 1) => [
            lf * 100.0 / max,
            f32::from(a as u8 as i8),
            f32::from(b as u8 as i8),
        ],
        (8, _) => [
            lf * 100.0 / max,
            f32::from(a as i16) / 256.0,
            f32::from(b as i16) / 256.0,
        ],
        (10, _) => [
            lf * 100.0 / max,
            af * 170.0 / max - 85.0,
            bf * 200.0 / max - 75.0,
        ],
        (_, 1) => [lf * 100.0 / max, af - 128.0, bf - 128.0],
        // ICC 16-bit L* uses 0xFF00 for 100.0.
        _ => [lf * 100.0 / 65280.0, af / 256.0 - 128.0, bf / 256.0 - 128.0],
    }
}

#[inline]
fn lab_to_srgb([l, a, b]: [f32; 3]) -> [f32; 3] {
    let y = (l + 16.0) / 116.0;
    let f = [y + a / 500.0, y, y - b / 200.0];
    let xyz = [0, 1, 2].map(|i| {
        let t = f[i];
        let v = if t > 6.0 / 29.0 {
            t * t * t
        } else {
            (t - 4.0 / 29.0) * (108.0 / 841.0)
        };
        v * WHITE[i]
    });
    XYZ_TO_RGB.map(|row| {
        let linear = (row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2]).clamp(0.0, 1.0);
        if linear <= 0.003_130_8 {
            linear * 12.92
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        }
    })
}

#[cfg(test)]
mod tests {
    use super::lab_to_srgb;

    #[test]
    fn converts_known_d50_lab_primaries() {
        for (lab, rgb) in [
            ([100.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([54.29, 80.81, 69.89], [1.0, 0.0, 0.0]),
            ([87.82, -79.29, 80.99], [0.0, 1.0, 0.0]),
            ([29.57, 68.30, -112.03], [0.0, 0.0, 1.0]),
        ] {
            let out = lab_to_srgb(lab);
            for (got, expected) in out.iter().zip(rgb) {
                assert!((got - expected).abs() < 0.01, "{lab:?} -> {out:?}");
            }
        }
    }
}
