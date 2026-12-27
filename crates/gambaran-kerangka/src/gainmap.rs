//! The gain map of a picture: a second, small picture saying how much brighter
//! (or darker) each pixel gets on another display, and the numbers to read it by.
//! ISO 21496-1 in JPEG, AVIF, HEIF and JPEG XL, and the XMP form of Ultra HDR.

use crate::formats::isobmff::{Meta, child_boxes, nclx_cicp};

/// Per channel values are red, green, blue; one channel maps repeat theirs.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// In stops (log2), as are the maximum and the headrooms.
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub gamma: [f32; 3],
    pub offset_base: [f32; 3],
    pub offset_alternate: [f32; 3],
    /// What display the picture itself, and the one the map leads to, are for.
    pub headroom_base: f32,
    pub headroom_alternate: f32,
    /// Whether the map applies in the picture's primaries or the alternate's.
    pub use_base_colour: bool,
}

#[derive(Debug)]
pub struct GainMap {
    pub params: Params,
    /// A file holding the map, in whatever format the picture is.
    pub image: Vec<u8>,
    /// Whether that file turns itself, or is stored as the picture is.
    pub upright: bool,
    /// The alternate rendition's colours, as ICC bytes or as primaries.
    pub alternate_icc: Option<Vec<u8>>,
    pub alternate_primaries: Option<u8>,
}

const JXL_CONTAINER: &[u8] = b"\0\0\0\x0cJXL \r\n\x87\n";
const ISO_JPEG: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
const XMP_JPEG: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// The gain map `data` carries, if it carries one.
#[must_use]
pub fn find(data: &[u8]) -> Option<GainMap> {
    if data.starts_with(&[0xff, 0xd8]) {
        jpeg(data)
    } else if data.starts_with(JXL_CONTAINER) {
        jxl(data)
    } else if data.get(4..8) == Some(b"ftyp") {
        bmff(data)
    } else {
        None
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*head)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take().map(u32::from_be_bytes)
    }
}

/// The binary metadata of ISO 21496-1.
fn iso(data: &[u8]) -> Option<Params> {
    let mut data = Reader(data);
    if u16::from_be_bytes(data.take()?) != 0 {
        return None;
    }
    data.take::<2>()?;
    let [flags] = data.take()?;
    let channels = if flags & 0x80 != 0 { 3 } else { 1 };
    // An older form states one denominator for everything.
    let common = (flags & 0x08 != 0).then(|| data.u32()).flatten();
    let mut fraction = |signed: bool| {
        let numerator = data.u32()?;
        let denominator = match common {
            Some(denominator) => denominator,
            None => data.u32()?,
        };
        let numerator = if signed {
            f64::from(numerator as i32)
        } else {
            f64::from(numerator)
        };
        (denominator != 0).then(|| (numerator / f64::from(denominator)) as f32)
    };
    let headroom_base = fraction(false)?;
    let headroom_alternate = fraction(false)?;
    let mut values = [[0.0; 3]; 5];
    for channel in 0..channels {
        for (value, signed) in values.iter_mut().zip([true, true, false, true, true]) {
            value[channel] = fraction(signed)?;
        }
    }
    if channels == 1 {
        for value in &mut values {
            *value = [value[0]; 3];
        }
    }
    let [min, max, gamma, offset_base, offset_alternate] = values;
    gamma.iter().all(|&g| g > 0.0).then_some(Params {
        min,
        max,
        gamma,
        offset_base,
        offset_alternate,
        headroom_base,
        headroom_alternate,
        use_base_colour: flags & 0x40 != 0,
    })
}

/// The values of one `hdrgm` property, written as an attribute or as an element
/// holding one value or a list of three.
fn property(xmp: &str, name: &str) -> Option<[f32; 3]> {
    let key = format!("hdrgm:{name}");
    let after = &xmp[xmp.find(&key)? + key.len()..];
    let values: Vec<&str> = if let Some(attribute) = after.trim_start().strip_prefix('=') {
        let quoted = attribute.trim_start();
        let quote = quoted.chars().next()?;
        if !matches!(quote, '"' | '\'') {
            return None;
        }
        vec![quoted[1..].split(quote).next()?]
    } else {
        let element = after.split(&format!("</{key}>")).next()?;
        if element.contains("<rdf:li>") {
            element
                .split("<rdf:li>")
                .skip(1)
                .filter_map(|item| item.split('<').next())
                .collect()
        } else {
            vec![element.trim_start_matches('>').split('<').next()?]
        }
    };
    let number = |text: &str| match text.trim() {
        "True" => Some(1.0),
        "False" => Some(0.0),
        other => other.parse::<f32>().ok().filter(|v| v.is_finite()),
    };
    match values[..] {
        [one] => number(one).map(|v| [v; 3]),
        [r, g, b] => Some([number(r)?, number(g)?, number(b)?]),
        _ => None,
    }
}

/// The XMP form, with the defaults the Ultra HDR specification gives.
fn xmp(packet: &str) -> Option<Params> {
    property(packet, "Version").or_else(|| packet.contains("hdrgm:Version").then_some([1.0; 3]))?;
    let or = |name: &str, fallback: f32| property(packet, name).unwrap_or([fallback; 3]);
    let capacity_min = or("HDRCapacityMin", 0.0)[0];
    let capacity_max = property(packet, "HDRCapacityMax")?[0];
    let hdr_base = or("BaseRenditionIsHDR", 0.0)[0] != 0.0;
    let (sdr, hdr) = (or("OffsetSDR", 1.0 / 64.0), or("OffsetHDR", 1.0 / 64.0));
    // The map is stated from SDR to HDR whichever the picture is.
    let (min, max) = (or("GainMapMin", 0.0), property(packet, "GainMapMax")?);
    let gamma = or("Gamma", 1.0);
    gamma.iter().all(|&g| g > 0.0).then_some(Params {
        min,
        max,
        gamma,
        offset_base: sdr,
        offset_alternate: hdr,
        headroom_base: if hdr_base { capacity_max } else { capacity_min },
        headroom_alternate: if hdr_base { capacity_min } else { capacity_max },
        use_base_colour: true,
    })
}

/// The marker segments of a JPEG before its first scan: marker, offset of the
/// body in `data`, and body.
fn segments(data: &[u8]) -> impl Iterator<Item = (u8, usize, &[u8])> {
    let mut at = 2;
    std::iter::from_fn(move || {
        while data.get(at..at + 2) == Some(&[0xff, 0xff]) {
            at += 1;
        }
        let &[0xff, marker] = data.get(at..at + 2)? else {
            return None;
        };
        if marker == 0xda {
            return None;
        }
        let length = usize::from(u16::from_be_bytes(
            data.get(at + 2..at + 4)?.try_into().ok()?,
        ));
        let body = data.get(at + 4..at + 2 + length)?;
        let start = at + 4;
        at += 2 + length;
        Some((marker, start, body))
    })
}

/// The pictures after the first that a JPEG's multi-picture index lists.
fn extra_pictures(data: &[u8]) -> Option<Vec<&[u8]>> {
    let (_, start, body) =
        segments(data).find(|(marker, _, body)| *marker == 0xe2 && body.starts_with(b"MPF\0"))?;
    // Offsets count from the TIFF header inside the segment.
    let header = start + 4;
    let tiff = body.get(4..)?;
    let little = tiff.starts_with(b"II");
    let u16_at = |at: usize| {
        let bytes = tiff.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    };
    let u32_at = |at: usize| {
        let bytes = tiff.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        } as usize)
    };
    let directory = u32_at(4)?;
    let (count, entries) = (0..usize::from(u16_at(directory)?)).find_map(|entry| {
        let at = directory.checked_add(2 + entry * 12)?;
        (u16_at(at)? == 0xb002).then(|| Some((u32_at(at + 4)? / 16, u32_at(at + 8)?)))?
    })?;
    Some(
        (1..count.min(16))
            .filter_map(|index| {
                let at = entries.checked_add(index * 16)?;
                let size = u32_at(at + 4)?;
                let start = header.checked_add(u32_at(at + 8)?)?;
                data.get(start..start.checked_add(size)?)
            })
            .collect(),
    )
}

fn jpeg(data: &[u8]) -> Option<GainMap> {
    extra_pictures(data)?.into_iter().find_map(|picture| {
        let mut binary = None;
        let mut packet = None;
        let mut alternate_icc = None;
        for (marker, _, body) in segments(picture) {
            if marker == 0xe2 && body.starts_with(ISO_JPEG) {
                binary = iso(&body[ISO_JPEG.len()..]);
            } else if marker == 0xe1 && body.starts_with(XMP_JPEG) {
                packet = std::str::from_utf8(&body[XMP_JPEG.len()..])
                    .ok()
                    .and_then(xmp);
            } else if marker == 0xe2 && body.starts_with(b"ICC_PROFILE\0\x01\x01") {
                alternate_icc = body.get(14..).map(<[u8]>::to_vec);
            }
        }
        Some(GainMap {
            params: binary.or(packet)?,
            image: picture.to_vec(),
            upright: false,
            alternate_icc,
            alternate_primaries: None,
        })
    })
}

fn jxl(data: &[u8]) -> Option<GainMap> {
    let body = child_boxes(data, 0)?
        .into_iter()
        .find_map(|(kind, _, body)| (kind == b"jhgm").then_some(body))?;
    if *body.first()? != 0 {
        return None;
    }
    let mut data = Reader(body.get(1..)?);
    let length = usize::from(u16::from_be_bytes(data.take()?));
    let params = iso(data.0.get(..length)?)?;
    data.0 = data.0.get(length..)?;
    let [colour_len] = data.take()?;
    let colour_len = usize::from(colour_len);
    let colour = data.0.get(..colour_len)?;
    data.0 = data.0.get(colour_len..)?;
    let profile = data.u32()? as usize;
    let icc = data.0.get(..profile)?;
    data.0 = data.0.get(profile..)?;
    let (alternate_icc, alternate_primaries) = alternate_colour(colour, icc);
    Some(GainMap {
        params,
        image: data.0.to_vec(),
        upright: false,
        alternate_icc,
        alternate_primaries,
    })
}

/// The alternate colour a `jhgm` payload names, decoded the way the frame
/// header's color encoding is.
#[cfg(feature = "jxl")]
fn alternate_colour(colour: &[u8], icc: &[u8]) -> (Option<Vec<u8>>, Option<u8>) {
    if colour.is_empty() && icc.is_empty() {
        return (None, None);
    }
    jxl::api::JxlColorProfile::from_raw_bytes(colour, icc).map_or((None, None), |profile| {
        crate::formats::jxl::profile_colours(&profile)
    })
}

#[cfg(not(feature = "jxl"))]
fn alternate_colour(colour: &[u8], _icc: &[u8]) -> (Option<Vec<u8>>, Option<u8>) {
    (None, jxl_primaries(colour))
}

/// The primaries a JPEG XL `ColorEncoding` bundle names, as their H.273 code.
/// `None` for custom ones, gray, or a bundle that defers to an ICC profile.
#[cfg(not(feature = "jxl"))]
fn jxl_primaries(bundle: &[u8]) -> Option<u8> {
    let mut at = 0;
    let mut bits = |count: usize| {
        let value = (0..count).try_fold(0u32, |value, n| {
            let byte = bundle.get((at + n) / 8)?;
            Some(value | u32::from(byte >> ((at + n) % 8) & 1) << n)
        })?;
        at += count;
        Some(value)
    };
    // All default is sRGB.
    if bits(1)? == 1 {
        return Some(1);
    }
    let wants_icc = bits(1)? == 1;
    macro_rules! name {
        () => {
            match bits(2)? {
                0 => 0,
                1 => 1,
                2 => 2 + bits(4)?,
                _ => 18 + bits(6)?,
            }
        };
    }
    if wants_icc || name!() != 0 {
        return None;
    }
    // A custom white point is two numbers of one of four widths.
    if name!() == 2 {
        for _ in 0..2 {
            let width = [19, 19, 20, 21][bits(2)? as usize];
            bits(width)?;
        }
    }
    match name!() {
        1 => Some(1),
        9 => Some(9),
        11 => Some(12),
        _ => None,
    }
}

fn be(data: &[u8], at: usize, size: usize) -> Option<u32> {
    data.get(at..at.checked_add(size)?)?
        .iter()
        .try_fold(0u32, |value, &byte| Some(value << 8 | u32::from(byte)))
}

/// The `tmap` item of a HEIF or AVIF file names the picture and its map.
fn bmff(data: &[u8]) -> Option<GainMap> {
    let meta = Meta::read_bytes(data)?;
    let (_, meta_range, meta_payload) = child_boxes(data, 0)?
        .into_iter()
        .find(|(kind, _, _)| *kind == b"meta")?;
    // `meta`, `iinf` and `iref` start with a version and flags.
    let children = child_boxes(meta_payload.get(4..)?, meta_range.start + 4)?;
    let child = |wanted: &[u8; 4]| children.iter().find(|(kind, _, _)| *kind == wanted);
    let info = child(b"iinf")?.2;
    let listed = info.get(if *info.first()? == 0 { 6 } else { 8 }..)?;
    let tone_map = child_boxes(listed, 0)?
        .into_iter()
        .find_map(|(_, _, entry)| {
            let version = *entry.first()?;
            let wide = if version >= 3 { 4 } else { 2 };
            (version >= 2 && entry.get(6 + wide..10 + wide)? == b"tmap")
                .then(|| be(entry, 4, wide))?
        })?;

    // The `dimg` reference from the tone map names the base picture and then
    // the map itself, which is the picture this decode turns into the primary.
    let map = meta
        .references
        .iter()
        .find(|(kind, from, _)| *kind == *b"dimg" && *from == tone_map)?
        .2
        .get(1)
        .copied()?;
    let payload = meta
        .item_ranges(tone_map, usize::MAX)
        .ok()?
        .into_iter()
        .try_fold(Vec::new(), |mut payload, range| {
            payload.extend_from_slice(data.get(range)?);
            Some(payload)
        })?;
    // A version byte, then the metadata.
    let params = iso(payload.get(1..)?)?;

    // The same file with the map as its picture is how the map is decoded.
    let wide = if *data.get(meta.pitm.start)? == 0 {
        2
    } else {
        4
    };
    let mut image = data.to_vec();
    image
        .get_mut(meta.pitm.start + 4..meta.pitm.start + 4 + wide)?
        .copy_from_slice(&map.to_be_bytes()[4 - wide..]);

    let (alternate_icc, alternate_primaries) = colour_of(&meta, tone_map);
    Some(GainMap {
        params,
        image,
        upright: true,
        alternate_icc,
        alternate_primaries,
    })
}

/// The `colr` properties of `item`: ICC bytes and the primaries code.
fn colour_of(meta: &Meta, item: u32) -> (Option<Vec<u8>>, Option<u8>) {
    let mut icc = None;
    let mut primaries = None;
    for property in meta.properties_of(item).unwrap_or_default() {
        if *property.kind != *b"colr" {
            continue;
        }
        match property.payload.get(..4) {
            Some(b"nclx") => primaries = nclx_cicp(property.payload).map(|cicp| cicp.primaries),
            Some(b"prof" | b"rICC") => icc = property.payload.get(4..).map(<[u8]>::to_vec),
            _ => {}
        }
    }
    (icc, primaries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xmp_values_as_attributes_and_lists() {
        let packet = r#"<rdf:Description hdrgm:Version="1.0" hdrgm:GainMapMax="2.5"
            hdrgm:HDRCapacityMax='3'><hdrgm:Gamma><rdf:Seq><rdf:li>1</rdf:li>
            <rdf:li>2</rdf:li><rdf:li>4</rdf:li></rdf:Seq></hdrgm:Gamma></rdf:Description>"#;
        let params = xmp(packet).expect("gain map parameters");
        assert_eq!((params.max, params.gamma), ([2.5; 3], [1.0, 2.0, 4.0]));
        assert_eq!(
            (params.min, params.offset_base),
            ([0.0; 3], [1.0 / 64.0; 3])
        );
        assert!((params.headroom_alternate - 3.0).abs() < f32::EPSILON);
        assert!(xmp("<rdf:Description/>").is_none());
    }

    #[test]
    fn short_metadata_is_refused() {
        for length in 0..20 {
            assert!(iso(&vec![0; length]).is_none());
        }
    }
}
