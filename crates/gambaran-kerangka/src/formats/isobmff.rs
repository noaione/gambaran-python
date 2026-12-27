//! ISO base media file format boxes, item metadata and transforms.
//!
//! AVIF and HEIF hold their pictures, properties and timelines in the same
//! container boxes, so the walks both readers use live here.

use std::{
    io::{Read, Seek},
    ops::Range,
};

use crate::{
    color::Cicp,
    decoder::InputReader,
    error::{ImgSeqError, Result},
    formats::identify::Format,
    layout::Orientation,
};

/// Size limit for the leading boxes of a container. The metadata of a real file
/// is orders of magnitude smaller, and a file past it is left to the decoder.
pub(crate) const HEADER_LIMIT: usize = 1024 * 1024;

/// `auxC` types that name the auxiliary item holding alpha: the one the avif
/// specification requires, and the older hevc type that heif writers used.
#[cfg_attr(
    not(any(feature = "avif-dav1d", feature = "avif-rav1d")),
    allow(dead_code)
)]
pub(crate) const ALPHA_AUX_TYPES: [&[u8]; 2] = [
    b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha",
    b"urn:mpeg:hevc:2015:auxid:1",
];

/// The clean aperture a track's samples or an item states, when they state one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Crop {
    pub width: u32,
    pub height: u32,
    pub x: u32,
    pub y: u32,
}

/// The orientation the container's own `irot` and `imir` properties describe.
///
/// `irot` states a rotation in units of 90 degrees anticlockwise and `imir` a
/// mirror whose axis exchanges the top and bottom (axis 0) or the left and right
/// (axis 1), and the two are applied to the stored image in that order: MIAF
/// (ISO/IEC 23000-22 section 7.3.6.7) fixes clean aperture, then rotation, then
/// mirror, so the mirror is taken in the already rotated frame. Every
/// combination of the two is one of the eight exif orientations, which is what
/// lets a container-only transform be reported through `ImgSeqOrientation`:
///
/// | `irot` | no `imir` | axis 0 | axis 1 |
/// | --- | --- | --- | --- |
/// | 0 | 1 | 4 | 2 |
/// | 1 (90 ccw) | 8 | 5 | 7 |
/// | 2 | 3 | 2 | 4 |
/// | 3 (270 ccw) | 6 | 7 | 5 |
///
/// A file that states neither is orientation 1, which is what an exif tag that
/// states nothing means too. A file that states both has two ways to write some
/// of the mirrored codes - `irot` 1 with axis 0 and `irot` 3 with axis 1 are both
/// orientation 5 - which is why this reads the pair and not either one.
pub(crate) fn orientation_of(properties: &[Property<'_>]) -> Orientation {
    let mut angle = 0u8;
    let mut mirror = None;
    for property in properties {
        let stated = property.payload.first().copied().unwrap_or(0);
        match property.kind {
            // Six reserved bits and the angle in the two below them.
            b"irot" => angle = stated & 0x03,
            // Seven reserved bits and the axis in the one below them.
            b"imir" => mirror = Some(stated & 0x01),
            _ => {}
        }
    }
    match (angle, mirror) {
        (0, None) => Orientation::NoTransforms,
        (1, None) => Orientation::Rotate270,
        (2, None) => Orientation::Rotate180,
        (3, None) => Orientation::Rotate90,
        // The two mirror-only cases, and the half turn, where the axes swap:
        // rotating half a turn and then exchanging the top and bottom leaves the
        // same picture as exchanging the left and right of the stored one.
        (0, Some(0)) | (2, Some(1)) => Orientation::FlipVertical,
        (0, Some(1)) | (2, Some(0)) => Orientation::FlipHorizontal,
        (1, Some(0)) | (3, Some(1)) => Orientation::Rotate90FlipH,
        (1, Some(1)) | (3, Some(0)) => Orientation::Rotate270FlipH,
        // The angle is masked to two bits and the axis to one, so no other pair
        // reaches here.
        _ => Orientation::NoTransforms,
    }
}

/// A property of an item, as one box of the property list.
pub(crate) struct Property<'a> {
    pub(crate) kind: &'a [u8; 4],
    pub(crate) payload: &'a [u8],
}

/// The item boxes of one avif.
///
/// One property of the item property list: the kind of its box, and the range
/// its payload occupies in the file.
pub(crate) type Listed = ([u8; 4], Range<usize>);

/// The property numbers of one item, as `ipma` associates them.
pub(crate) type Associations = Vec<(u32, Vec<u32>)>;

/// The references of a container, as `iref` states them: the kind of the
/// reference, the item it is from, and the items it is to.
pub(crate) type References = Vec<([u8; 4], u32, Vec<u32>)>;

/// Every range in here is an offset into the leading boxes buffer, which is a
/// prefix of the file, so the same range reads from either.
#[cfg_attr(
    not(any(feature = "avif-dav1d", feature = "avif-rav1d", feature = "heif")),
    allow(dead_code)
)]
pub(crate) struct Meta {
    /// The leading boxes this was read from.
    pub(crate) boxes: Vec<u8>,
    /// Length of the file those boxes came from, which is what an extent that is
    /// not written into `idat` has to stay inside.
    pub(crate) file_len: usize,
    /// The item property list, in the order it was written: its kind and the
    /// range of its payload.
    pub(crate) properties: Vec<Listed>,
    /// The property indices of every item, as `ipma` associates them.
    pub(crate) associations: Associations,
    /// The primary item, as `pitm` names it.
    pub(crate) primary: u32,
    /// The `pitm` payload, for a caller that rewrites the primary item.
    pub(crate) pitm: Range<usize>,
    /// The references of the container, as `iref` names them.
    pub(crate) references: References,
    /// The extents of every item, as `iloc` names them, with the construction
    /// method that says what their offsets are relative to.
    pub(crate) extents: Extents,
    /// The `idat` payload, which is where an extent of construction method one
    /// is read from.
    pub(crate) idat: Option<Range<usize>>,
    /// The item an `auxl` reference points at the primary item from.
    pub(crate) aux: Option<u32>,
    /// The tiles the primary item is a grid of, in the order `dimg` lists them.
    /// EMPTY for a file whose primary item is a coded picture itself.
    pub(crate) tiles: Vec<u32>,
    /// The tiles of the alpha item, when it is a grid itself.
    pub(crate) alpha_tiles: Vec<u32>,
    /// The properties of the auxiliary item, which have to name alpha.
    pub(crate) aux_properties: Vec<Listed>,
}

#[cfg_attr(
    not(any(feature = "avif-dav1d", feature = "avif-rav1d", feature = "heif")),
    allow(dead_code)
)]
impl Meta {
    /// Reads the item boxes of a file whose leading boxes are `boxes` and whose
    /// length is `file_len`.
    pub(crate) fn read(boxes: &[u8], file_len: usize) -> Option<Self> {
        let meta = child(boxes, b"meta", 0)?.1;
        let meta = meta.get(4..)?;
        let base = offset_of(boxes, meta)?;
        // The property list hangs under the item property container, which is
        // what the `ipco` payload holds, and the associations of every item are
        // the `ipma` box beside it.
        let iprp = child(meta, b"iprp", base)?.1;
        let iprp_base = offset_of(boxes, iprp)?;
        let ipco = child(iprp, b"ipco", iprp_base)?.1;
        let properties: Vec<Listed> = child_boxes(ipco, offset_of(boxes, ipco)?)?
            .into_iter()
            .map(|(kind, range, _)| (*kind, range))
            .collect();
        let idat = child(meta, b"idat", base).and_then(|(_, payload)| {
            let start = offset_of(boxes, payload)?;
            (start + payload.len() <= boxes.len()).then_some(start..start + payload.len())
        });
        let pitm = child(meta, b"pitm", base)?.1;
        let pitm_start = offset_of(boxes, pitm)?;
        let pitm = pitm_start..pitm_start + pitm.len();
        let primary = match boxes.get(pitm.start)? {
            0 => u32::from(u16::from_be_bytes(
                boxes.get(pitm.start + 4..pitm.start + 6)?.try_into().ok()?,
            )),
            _ => u32::from_be_bytes(boxes.get(pitm.start + 4..pitm.start + 8)?.try_into().ok()?),
        };
        let associations = read_ipma(child(iprp, b"ipma", iprp_base)?.1)?;
        let extents = read_iloc(child(meta, b"iloc", base)?.1)?;
        // `iref` is only written by a file that has something to reference, so a
        // file without it is a file without an alpha item and without tiles.
        let references = match child(meta, b"iref", base) {
            Some((_, payload)) => read_references(payload)?,
            None => Vec::new(),
        };
        let aux = references
            .iter()
            .find(|(kind, _, to)| *kind == *b"auxl" && to.contains(&primary))
            .map(|(_, from, _)| *from);
        // A tiled avif is one item that references the tiles it is made of, and
        // its own payload describes the tiling rather than holding a picture.
        // The reference order is the tile order: top left first, then across and
        // down, which is what places them.
        let tiles_of = |item: u32| {
            references
                .iter()
                .find(|(kind, from, _)| *kind == *b"dimg" && *from == item)
                .map(|(_, _, to)| to.clone())
                .unwrap_or_default()
        };
        let tiles = tiles_of(primary);
        let alpha_tiles = aux.map(tiles_of).unwrap_or_default();
        let aux_properties = match aux {
            Some(item) => associations
                .iter()
                .find(|(id, _)| *id == item)
                .map(|(_, indices)| {
                    indices
                        .iter()
                        .filter_map(|index| property(&properties, *index).cloned())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default(),
            None => Vec::new(),
        };
        Some(Self {
            boxes: boxes.to_vec(),
            file_len,
            properties,
            associations,
            primary,
            pitm,
            references,
            extents,
            idat,
            aux,
            tiles,
            alpha_tiles,
            aux_properties,
        })
    }

    /// The properties of the primary item.
    pub(crate) fn primary_properties(&self) -> Option<Vec<Property<'_>>> {
        self.properties_of(self.primary)
    }

    /// The properties of one item, in the order its association lists them.
    pub(crate) fn properties_of(&self, item: u32) -> Option<Vec<Property<'_>>> {
        let (_, indices) = self.associations.iter().find(|(id, _)| *id == item)?;
        Some(
            indices
                .iter()
                .filter_map(|index| property(&self.properties, *index))
                .map(|(kind, range)| Property {
                    kind,
                    payload: &self.boxes[range.clone()],
                })
                .collect(),
        )
    }

    /// Whether the primary item is a grid of tiles rather than a coded picture.
    pub(crate) fn is_grid(&self) -> bool {
        !self.tiles.is_empty()
    }

    /// Whether an auxiliary item that names alpha belongs to the primary item.
    pub(crate) fn has_alpha(&self) -> bool {
        self.aux.is_some()
            && self.aux_properties.iter().any(|(kind, range)| {
                *kind == *b"auxC"
                    && ALPHA_AUX_TYPES
                        .iter()
                        .any(|aux_type| find_bytes(&self.boxes[range.clone()], aux_type).is_some())
            })
    }

    /// Whether this module decodes the primary item of this container itself.
    ///
    /// An item split over several extents is read, because those extents are one
    /// payload split across the container. A grid is [`Self::tiled`]'s question:
    /// the probe and the decode ask it through the same call, so the two cannot
    /// disagree about whether this reader joins one. A construction method this
    /// reader does not follow is not eligible, and neither is a container whose
    /// item or alpha cannot be located: a range the file does not hold is one
    /// this reader cannot read either.
    pub(crate) fn native_eligible(&self) -> bool {
        self.primary_ranges(usize::MAX).is_ok() && self.alpha_ranges(usize::MAX).is_ok()
    }

    /// The extents of one item, and what their offsets are relative to.
    pub(crate) fn extents_of(&self, item: u32) -> Option<(u8, &[(usize, usize)])> {
        self.extents
            .iter()
            .find(|(id, _, _)| *id == item)
            .map(|(_, method, ranges)| (*method, ranges.as_slice()))
    }

    /// The byte ranges of the primary item's payload, up to `limit` of them.
    pub(crate) fn primary_ranges(&self, limit: usize) -> Result<Vec<Range<usize>>> {
        let (method, ranges) = self
            .extents_of(self.primary)
            .ok_or_else(|| ImgSeqError::new("the container does not locate its primary item"))?;
        self.data_ranges(method, ranges, limit)
    }

    /// The byte ranges of one tile's payload, up to `limit` of them.
    pub(crate) fn item_ranges(&self, tile: u32, limit: usize) -> Result<Vec<Range<usize>>> {
        let (method, ranges) = self
            .extents_of(tile)
            .ok_or_else(|| ImgSeqError::new("the container does not locate an item"))?;
        self.data_ranges(method, ranges, limit)
    }

    /// The byte ranges of the alpha item's payload, when the container holds one.
    pub(crate) fn alpha_ranges(&self, limit: usize) -> Result<Option<Vec<Range<usize>>>> {
        let Some(aux) = self.aux.filter(|_| self.has_alpha()) else {
            return Ok(None);
        };
        let (method, ranges) = self
            .extents_of(aux)
            .ok_or_else(|| ImgSeqError::new("the container does not locate its alpha item"))?;
        self.data_ranges(method, ranges, limit).map(Some)
    }

    /// The byte ranges an item's payload occupies, up to `limit` bytes of it.
    ///
    /// An extent of an item written into `idat` is an offset into that box, and
    /// every other one is an offset into the file. An item written as several
    /// extents is one payload split across the container, so every extent of it
    /// is handed out in the order `iloc` lists them and the caller joins them.
    ///
    /// Every range is checked against the container it is written in before it
    /// is handed out, because the caller allocates it: an offset the file does
    /// not reach and a length that overflows an address are both errors rather
    /// than a large allocation or a panic. `limit` caps the length for a caller
    /// that wants a prefix of the payload.
    pub(crate) fn data_ranges(
        &self,
        method: u8,
        ranges: &[(usize, usize)],
        limit: usize,
    ) -> Result<Vec<Range<usize>>> {
        if ranges.is_empty() {
            return Err(ImgSeqError::new("the container lists no data for an item"));
        }
        // What every extent's offset is relative to, and where that ends.
        let (base, container_end, container) = match method {
            0 => (0, self.file_len, "the file"),
            1 => {
                let idat = self
                    .idat
                    .as_ref()
                    .ok_or_else(|| ImgSeqError::new("the container has no idat box"))?;
                (idat.start, idat.end, "the item data box")
            }
            _ => {
                return Err(ImgSeqError::new(
                    "the item uses a construction method this reader does not read",
                ));
            }
        };
        // `limit` caps the *joined* payload rather than each extent, so an
        // item split over several also ends when the budget does.
        let mut remaining = limit;
        let mut out = Vec::with_capacity(ranges.len());
        for (offset, length) in ranges {
            if remaining == 0 {
                break;
            }
            let start = base.checked_add(*offset).ok_or_else(|| {
                ImgSeqError::new(format!("the item is past the end of {container}"))
            })?;
            let take = (*length).min(remaining);
            let end = start.checked_add(take).ok_or_else(|| {
                ImgSeqError::new(format!("the item is past the end of {container}"))
            })?;
            if end > container_end {
                return Err(ImgSeqError::new(format!(
                    "the item is {} bytes past the end of {container}",
                    end - container_end,
                )));
            }
            remaining -= take;
            out.push(start..end);
        }
        Ok(out)
    }
    /// The coding family the primary item (or its tiles) names.
    pub(crate) fn coding(&self) -> Option<Format> {
        primary_coding(self)
    }

    /// The orientation the container's own `irot` and `imir` properties describe.
    #[cfg_attr(not(feature = "heif"), allow(dead_code))]
    pub(crate) fn orientation(&self) -> Option<Orientation> {
        Some(orientation_of(&self.primary_properties()?))
    }

    /// Reads the leading boxes and the item metadata from the front of `file`.
    pub(crate) fn read_file(file: &mut InputReader) -> Option<Self> {
        file.rewind().ok()?;
        let file_len = file_length(file).ok()?;
        let boxes = leading_boxes(&mut *file)?;
        Self::read(&boxes, file_len)
    }

    /// Reads the item metadata from a whole file already in memory.
    pub(crate) fn read_bytes(data: &[u8]) -> Option<Self> {
        let boxes = leading_boxes(&mut std::io::Cursor::new(data))?;
        Self::read(&boxes, data.len())
    }
}

/// A box of `boxes` with the given kind, as its payload and the offset of that
/// payload in the file.
pub(crate) fn child<'a>(
    boxes: &'a [u8],
    kind: &[u8; 4],
    base: usize,
) -> Option<(&'a [u8; 4], &'a [u8])> {
    child_boxes(boxes, base)?
        .into_iter()
        .find(|(found, _, _)| **found == *kind)
        .map(|(kind, _, payload)| (kind, payload))
}

/// Offset of `inner` inside `outer`, which must be a slice of it.
pub(crate) fn offset_of(outer: &[u8], inner: &[u8]) -> Option<usize> {
    let start = (inner.as_ptr() as usize).checked_sub(outer.as_ptr() as usize)?;
    (start + inner.len() <= outer.len()).then_some(start)
}

/// One property of a property list, by the number `ipma` associates it by, which
/// counts the list from one.
pub(crate) fn property(properties: &[Listed], index: u32) -> Option<&Listed> {
    properties.get(usize::try_from(index).ok()?.checked_sub(1)?)
}

/// The properties each item is associated with, as `ipma` states them.
pub(crate) fn read_ipma(payload: &[u8]) -> Option<Associations> {
    let version = *payload.first()?;
    let wide = *payload.get(3)? & 1 != 0;
    let mut at = 4;
    let count = u32::from_be_bytes(payload.get(at..at + 4)?.try_into().ok()?);
    at += 4;
    let mut entries = Vec::new();
    for _ in 0..count {
        let item = if version < 1 {
            let item = u32::from(u16::from_be_bytes(
                payload.get(at..at + 2)?.try_into().ok()?,
            ));
            at += 2;
            item
        } else {
            let item = u32::from_be_bytes(payload.get(at..at + 4)?.try_into().ok()?);
            at += 4;
            item
        };
        let associations = usize::from(*payload.get(at)?);
        at += 1;
        let mut indices = Vec::with_capacity(associations);
        for _ in 0..associations {
            if wide {
                let association = u16::from_be_bytes(payload.get(at..at + 2)?.try_into().ok()?);
                at += 2;
                indices.push(u32::from(association & 0x7fff));
            } else {
                let association = u32::from(*payload.get(at)?);
                at += 1;
                indices.push(association & 0x7f);
            }
        }
        entries.push((item, indices));
    }
    Some(entries)
}

/// The item an `auxl` reference points at the primary item from, which is the
/// item that holds its alpha, and whether the primary item is a grid of tiles.
pub(crate) fn read_references(payload: &[u8]) -> Option<References> {
    let version = *payload.first()?;
    let body = payload.get(4..)?;
    let mut references = Vec::new();
    for (kind, _, reference) in child_boxes(body, 0)? {
        let (from, count, mut at) = if version == 0 {
            (
                u32::from(u16::from_be_bytes(reference.get(..2)?.try_into().ok()?)),
                usize::from(u16::from_be_bytes(reference.get(2..4)?.try_into().ok()?)),
                4,
            )
        } else {
            (
                u32::from_be_bytes(reference.get(..4)?.try_into().ok()?),
                usize::try_from(u32::from_be_bytes(reference.get(4..8)?.try_into().ok()?)).ok()?,
                8,
            )
        };
        let width = if version == 0 { 2 } else { 4 };
        if count
            .checked_mul(width)
            .is_none_or(|n| n > reference.len().saturating_sub(at))
        {
            return None;
        }
        let mut to = Vec::with_capacity(count);
        for _ in 0..count {
            let end = at + width;
            to.push(if version == 0 {
                u32::from(u16::from_be_bytes(reference.get(at..end)?.try_into().ok()?))
            } else {
                u32::from_be_bytes(reference.get(at..end)?.try_into().ok()?)
            });
            at = end;
        }
        references.push((*kind, from, to));
    }
    Some(references)
}

/// The colour description an `nclx` `colr` payload states.
///
/// The payload is the four byte type name, then the primaries, transfer and
/// matrix code points as big endian 16 bit numbers, then a flag byte whose top
/// bit says whether the samples use the full range. The other kinds of `colr`
/// payload hold an ICC profile, which states no codes at all.
pub(crate) fn nclx_cicp(payload: &[u8]) -> Option<Cicp> {
    const FULL_RANGE: u8 = 0x80;
    if payload.get(..4)? != b"nclx" {
        return None;
    }
    // Every code point fits in a byte, so one that does not is a file whose
    // colour this module does not state.
    let code = |at: usize| -> Option<u8> {
        let stored = u16::from_be_bytes(payload.get(at..at + 2)?.try_into().ok()?);
        u8::try_from(stored).ok()
    };
    Some(Cicp {
        primaries: code(4)?,
        transfer: code(6)?,
        matrix: code(8)?,
        full_range: (payload.get(10)? & FULL_RANGE) != 0,
    })
}

/// Offset of `needle` in `haystack`.
#[cfg_attr(
    not(any(feature = "avif-dav1d", feature = "avif-rav1d")),
    allow(dead_code)
)]
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// The leading boxes of a file, up to the media data box that holds the coded
/// image itself.
///
/// The boxes read here are a prefix of the file, which is what lets a range into
/// this buffer be read from the file as well. That is also why the walk stops at
/// the media data box: a file that puts its item metadata after its media data
/// is one whose boxes are not a prefix, and it is left to the decoder, which
/// reads the whole container, rather than described from a buffer whose offsets
/// would no longer be file offsets. `None` says that, and says that a box of the
/// prefix is malformed or larger than [`HEADER_LIMIT`].
pub(crate) fn leading_boxes(reader: &mut impl Read) -> Option<Vec<u8>> {
    let mut boxes = Vec::new();
    loop {
        let mut header = [0; 8];
        if reader.read_exact(&mut header).is_err() {
            break;
        }
        if &header[4..] == b"mdat" {
            break;
        }
        let start = boxes.len();
        boxes.extend_from_slice(&header);
        // A box whose size is one carries a sixty four bit size after its kind,
        // and that size counts the whole header, extended bytes included.
        let size = match u32::from_be_bytes(header[..4].try_into().ok()?) {
            1 => {
                let mut extended = [0; 8];
                reader.read_exact(&mut extended).ok()?;
                boxes.extend_from_slice(&extended);
                u64::from_be_bytes(extended)
            }
            size => u64::from(size),
        };
        // A size of zero runs to the end of the file, and a size below the
        // header it was read with is not a box at all.
        let header_len = boxes.len() - start;
        let payload = usize::try_from(size.checked_sub(header_len as u64)?).ok()?;
        let end = start.checked_add(header_len)?.checked_add(payload)?;
        if end > HEADER_LIMIT {
            return None;
        }
        boxes.resize(end, 0);
        reader.read_exact(&mut boxes[start + header_len..]).ok()?;
    }
    (!boxes.is_empty()).then_some(boxes)
}

/// Length of an open file, which is what an extent of an item is bounded by.
pub(crate) fn file_length(file: &mut InputReader) -> std::io::Result<usize> {
    usize::try_from(file.stream_len()?).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "the file is larger than this platform can address",
        )
    })
}

/// The coding family a set of item properties names: `av1C`/`av2C` is AVIF and
/// `hvcC` is HEIF.
fn coding_of(properties: &[Property<'_>]) -> Option<Format> {
    let has = |kind: &[u8; 4]| properties.iter().any(|property| property.kind == kind);
    if has(b"av2C") || has(b"av1C") {
        Some(Format::Avif)
    } else if has(b"hvcC") {
        Some(Format::Heif)
    } else {
        None
    }
}

/// The coding family of a container's primary item, from its own item
/// properties or those of the tiles when it is a grid.
///
/// A HEIF/AVIF container brand only says what the writer intended; the item
/// properties say which decoder can actually read the picture.
pub(crate) fn primary_coding(meta: &Meta) -> Option<Format> {
    meta.primary_properties()
        .and_then(|properties| coding_of(&properties))
        .or_else(|| {
            meta.tiles
                .iter()
                .chain(meta.alpha_tiles.iter())
                .find_map(|&item| meta.properties_of(item).and_then(|p| coding_of(&p)))
        })
}

/// The coding family a container's item metadata names, read from the front of
/// `file`.
pub(crate) fn container_coding(file: &mut InputReader) -> Option<Format> {
    Meta::read_file(file)?.coding()
}

/// One box of a container, as the walk over its payload finds them: the kind,
/// the range its payload occupies in the file, and that payload.
pub(crate) type ChildBox<'a> = (&'a [u8; 4], Range<usize>, &'a [u8]);

/// The extents of every item, as `iloc` states them: the item, its construction
/// method, and the offset and length of each of its extents.
pub(crate) type Extents = Vec<(u32, u8, Vec<(usize, usize)>)>;

/// The boxes one container payload holds, in order: its kind, the range its
/// payload occupies in the file, and that payload.
///
/// A box whose size is zero runs to the end of its container, and one whose size
/// is one carries a 64 bit size after its kind. A malformed box ends the walk,
/// which leaves its file to the decoder rather than guessing.
pub(crate) fn child_boxes(payload: &[u8], base: usize) -> Option<Vec<ChildBox<'_>>> {
    let mut boxes = Vec::new();
    let mut at = 0;
    while at + 8 <= payload.len() {
        let size = u64::from(u32::from_be_bytes(payload[at..at + 4].try_into().ok()?));
        let kind: &[u8; 4] = payload[at + 4..at + 8].try_into().ok()?;
        let (header, size) = if size == 1 {
            let extended = u64::from_be_bytes(payload.get(at + 8..at + 16)?.try_into().ok()?);
            (16, extended)
        } else if size == 0 {
            (8, u64::try_from(payload.len() - at).ok()?)
        } else {
            (8, size)
        };
        let size = usize::try_from(size).ok()?;
        if size < header || at.checked_add(size)? > payload.len() {
            return None;
        }
        // The kind of a box is the first four bytes of it, and a size that
        // counts the header is what the two offsets below skip.
        let start = base.checked_add(at)?;
        boxes.push((
            kind,
            start.checked_add(header)?..start.checked_add(size)?,
            &payload[at + header..at + size],
        ));
        at += size;
    }
    Some(boxes)
}

/// The extents of every item, as `iloc` states them.
pub(crate) fn read_iloc(payload: &[u8]) -> Option<Extents> {
    let version = *payload.first()?;
    let sizes = *payload.get(4)?;
    let offset_size = usize::from(sizes >> 4);
    let length_size = usize::from(sizes & 0x0f);
    let sizes = *payload.get(5)?;
    let base_offset_size = usize::from(sizes >> 4);
    let index_size = if version == 0 {
        0
    } else {
        usize::from(sizes & 0x0f)
    };
    let mut at = 6;
    let count = if version < 2 {
        let count = u32::from(u16::from_be_bytes(
            payload.get(at..at + 2)?.try_into().ok()?,
        ));
        at += 2;
        count
    } else {
        let count = u32::from_be_bytes(payload.get(at..at + 4)?.try_into().ok()?);
        at += 4;
        count
    };
    let mut items = Vec::new();
    for _ in 0..count {
        let item = if version < 2 {
            let item = u32::from(u16::from_be_bytes(
                payload.get(at..at + 2)?.try_into().ok()?,
            ));
            at += 2;
            item
        } else {
            let item = u32::from_be_bytes(payload.get(at..at + 4)?.try_into().ok()?);
            at += 4;
            item
        };
        let method = if version == 0 {
            0
        } else {
            let flags = u16::from_be_bytes(payload.get(at..at + 2)?.try_into().ok()?);
            at += 2;
            u8::try_from(flags & 0x0f).ok()?
        };
        // The data reference index, which is zero for a file that holds its own
        // media data, which is every file this module reads.
        at += 2;
        let base = read_sized(payload, &mut at, base_offset_size)?;
        let extents = u32::from(u16::from_be_bytes(
            payload.get(at..at + 2)?.try_into().ok()?,
        ));
        at += 2;
        let mut ranges = Vec::new();
        for _ in 0..extents {
            if index_size > 0 {
                read_sized(payload, &mut at, index_size)?;
            }
            let offset = read_sized(payload, &mut at, offset_size)?;
            let length = read_sized(payload, &mut at, length_size)?;
            // The base offset is stated once per item and added to every one of
            // its extents, so an item whose sum leaves the address space is a
            // container this walk does not describe.
            ranges.push((base.checked_add(offset)?, length));
        }
        items.push((item, method, ranges));
    }
    Some(items)
}

/// Reads a big endian number of `size` bytes, advancing `at`.
///
/// A size wider than an address is one no extent of this file could state, so
/// it ends the walk rather than shifting the value out of its own type.
pub(crate) fn read_sized(payload: &[u8], at: &mut usize, size: usize) -> Option<usize> {
    if size > size_of::<usize>() {
        return None;
    }
    let mut value = 0usize;
    for _ in 0..size {
        value = (value << 8) | usize::from(*payload.get(*at)?);
        *at += 1;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::color::Cicp;
    use crate::pixel::Transform;

    fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + payload.len());
        bytes.extend_from_slice(&u32::try_from(8 + payload.len()).unwrap().to_be_bytes());
        bytes.extend_from_slice(kind);
        bytes.extend_from_slice(payload);
        bytes
    }

    fn nclx(primaries: u8, transfer: u8, matrix: u8, full_range: bool) -> Vec<u8> {
        let mut payload = b"nclx".to_vec();
        for code in [primaries, transfer, matrix] {
            payload.extend_from_slice(&u16::from(code).to_be_bytes());
        }
        payload.push(if full_range { 0x80 } else { 0x00 });
        payload
    }

    #[test]
    fn a_colour_box_states_the_codes_it_holds() {
        assert_eq!(
            nclx_cicp(&nclx(1, 13, 6, true)),
            Some(Cicp {
                primaries: 1,
                transfer: 13,
                matrix: 6,
                full_range: true,
            })
        );
        assert_eq!(
            nclx_cicp(&nclx(9, 18, 0, false)),
            Some(Cicp {
                primaries: 9,
                transfer: 18,
                matrix: 0,
                full_range: false,
            })
        );
        // An opaque profile states no codes at all, and neither does a code
        // point that does not fit in a byte.
        assert_eq!(nclx_cicp(b"prof\0\0\0\0\0\0\0\0"), None);
        let mut wide = nclx(1, 13, 6, true);
        wide[8..10].copy_from_slice(&256u16.to_be_bytes());
        assert_eq!(nclx_cicp(&wide), None);
    }

    #[test]
    fn an_item_written_into_the_item_data_box_is_read_from_there() {
        // Version one of `iloc`, with a construction method, which is how a
        // writer that keeps its item data inside `meta` locates an item.
        let mut payload = vec![1, 0, 0, 0, 0x44, 0x40];
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&0u16.to_be_bytes());
        payload.extend_from_slice(&16u32.to_be_bytes());
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(&4u32.to_be_bytes());
        assert_eq!(read_iloc(&payload), Some(vec![(1, 1, vec![(16, 4)])]));
    }

    /// A box with a sixty four bit size, which is how a writer states one larger
    /// than four gigabytes and how the header of such a box is sixteen bytes.
    fn boxed_extended(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16 + payload.len());
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(kind);
        bytes.extend_from_slice(&u64::try_from(16 + payload.len()).unwrap().to_be_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    /// The size of a box with an extended header counts that whole header, so
    /// the bytes the walk reads are the bytes the file holds: a walk that sized
    /// the buffer by eight instead would drop the last eight bytes of the box
    /// and start the next one at the wrong offset.
    #[test]
    fn an_extended_size_box_is_read_with_its_own_header() {
        for payload in [vec![1; 4], vec![2; 24]] {
            let mut file = boxed(b"ftyp", b"avif\0\0\0\0");
            file.extend_from_slice(&boxed_extended(b"meta", &payload));
            file.extend_from_slice(&boxed(b"free", &[3; 8]));
            let boxes = leading_boxes(&mut Cursor::new(&file))
                .unwrap_or_else(|| panic!("the boxes are read: {} bytes", payload.len()));
            assert_eq!(boxes, file, "a {} byte payload", payload.len());
        }
    }

    /// A box that states a size it cannot have ends the walk, which leaves the
    /// file to the decoder rather than to a reader that guessed at it.
    #[test]
    fn a_box_that_is_not_a_box_ends_the_walk() {
        // A size of zero runs to the end of the file, which is the media data
        // box of every file this reads and never a box of the metadata.
        let mut zero = boxed(b"ftyp", b"avif\0\0\0\0");
        zero.extend_from_slice(&0u32.to_be_bytes());
        zero.extend_from_slice(b"meta");
        assert_eq!(leading_boxes(&mut Cursor::new(&zero)), None);

        // A size below the header it was read with.
        let mut short = boxed(b"ftyp", b"avif\0\0\0\0");
        short.extend_from_slice(&4u32.to_be_bytes());
        short.extend_from_slice(b"meta");
        assert_eq!(leading_boxes(&mut Cursor::new(&short)), None);

        // A box that states more than the file holds.
        let mut long = boxed(b"ftyp", b"avif\0\0\0\0");
        long.extend_from_slice(&64u32.to_be_bytes());
        long.extend_from_slice(b"meta");
        long.extend_from_slice(&[0; 4]);
        assert_eq!(leading_boxes(&mut Cursor::new(&long)), None);

        // An extended header the file stops inside.
        let mut partial = boxed(b"ftyp", b"avif\0\0\0\0");
        partial.extend_from_slice(&1u32.to_be_bytes());
        partial.extend_from_slice(b"meta");
        partial.extend_from_slice(&[0; 4]);
        assert_eq!(leading_boxes(&mut Cursor::new(&partial)), None);

        // A box whose metadata alone is past the limit this reads.
        let mut huge = boxed(b"ftyp", b"avif\0\0\0\0");
        huge.extend_from_slice(&u32::try_from(HEADER_LIMIT + 1).unwrap().to_be_bytes());
        huge.extend_from_slice(b"meta");
        assert_eq!(leading_boxes(&mut Cursor::new(&huge)), None);

        // Nothing at all, and a file with no whole box in it.
        assert_eq!(leading_boxes(&mut Cursor::new(Vec::new())), None);
        assert_eq!(leading_boxes(&mut Cursor::new(vec![0; 4])), None);
    }

    /// The walk stops at the media data box because the buffer it builds is a
    /// prefix of the file, which is what lets a range into that buffer be read
    /// from the file as well. A file that writes its item metadata after the
    /// media data is therefore one this walker cannot describe, and it is left
    /// to the decoder rather than described from offsets that mean something
    /// else.
    #[test]
    fn a_container_whose_metadata_follows_its_media_data_is_left_to_the_decoder() {
        let mut file = boxed(b"ftyp", b"avif\0\0\0\0");
        file.extend_from_slice(&boxed(b"mdat", &[0; 8]));
        file.extend_from_slice(&boxed(b"meta", &[0; 8]));
        let boxes = leading_boxes(&mut Cursor::new(&file)).expect("the leading boxes are read");
        assert_eq!(boxes.len(), 16, "the walk stopped at the media data box");
        assert!(Meta::read(&boxes, file.len()).is_none());
    }

    /// The width of an `iloc` field is stated by the box, and a width wider than
    /// an address is one no extent of this file could be written with.
    #[test]
    fn a_field_wider_than_an_address_is_not_read() {
        let mut at = 0;
        assert_eq!(read_sized(&[0; 16], &mut at, 16), None);
        assert_eq!(read_sized(&[0; 8], &mut at, 8), Some(0));
    }

    /// A base offset and an extent offset that together leave the address space
    /// are a container this walk does not describe rather than a panic.
    #[test]
    fn an_extent_that_leaves_the_address_space_is_not_read() {
        let mut payload = vec![0, 0, 0, 0, 0x88, 0x80];
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&0u16.to_be_bytes());
        payload.extend_from_slice(&u64::MAX.to_be_bytes());
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&u64::MAX.to_be_bytes());
        payload.extend_from_slice(&1u64.to_be_bytes());
        assert_eq!(read_iloc(&payload), None);
    }

    #[test]
    fn an_association_table_of_the_wide_shape_is_read() {
        // Version zero with the wide flag, whose association indices are
        // sixteen bit, and whose essential flag is the top bit.
        let payload = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0x81, 0x02];
        assert_eq!(read_ipma(&payload), Some(vec![(1, vec![258])]));
        // Version one, whose item ids are thirty two bit.
        let payload = [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 2, 3, 0x84];
        assert_eq!(read_ipma(&payload), Some(vec![(2, vec![3, 4])]));
    }

    /// The 4x3 grid the container-transform tests rearrange: one distinct sample
    /// per position, so a rotation, a mirror and a lost transpose are all
    /// visible.
    fn container_grid() -> Vec<Vec<u8>> {
        (0..3)
            .map(|row| (0..4).map(|column| (row * 4 + column + 1) as u8).collect())
            .collect()
    }

    /// A property list of the transform a container states.
    fn stated(angle: Option<u8>, mirror: Option<u8>) -> Vec<Property<'static>> {
        static IROT: [u8; 4] = *b"irot";
        static IMIR: [u8; 4] = *b"imir";
        static IROT_PAYLOADS: [u8; 4] = [0, 1, 2, 3];
        static IMIR_PAYLOADS: [u8; 2] = [0, 1];
        let mut properties = Vec::new();
        if let Some(angle) = angle {
            let at = usize::from(angle);
            properties.push(Property {
                kind: &IROT,
                payload: &IROT_PAYLOADS[at..=at],
            });
        }
        if let Some(axis) = mirror {
            let at = usize::from(axis);
            properties.push(Property {
                kind: &IMIR,
                payload: &IMIR_PAYLOADS[at..=at],
            });
        }
        properties
    }

    /// One quarter turn anticlockwise, as `irot` states it.
    fn rotated_ccw(grid: &[Vec<u8>]) -> Vec<Vec<u8>> {
        let (width, height) = (grid[0].len(), grid.len());
        (0..width)
            .map(|row| {
                (0..height)
                    .map(|column| grid[column][width - 1 - row])
                    .collect()
            })
            .collect()
    }

    /// The mirror `imir` states: axis 0 exchanges the top and bottom, axis 1 the
    /// left and right.
    fn mirrored(grid: &[Vec<u8>], axis: u8) -> Vec<Vec<u8>> {
        let (width, height) = (grid[0].len(), grid.len());
        if axis == 0 {
            (0..height)
                .map(|row| grid[height - 1 - row].clone())
                .collect()
        } else {
            (0..height)
                .map(|row| {
                    (0..width)
                        .map(|column| grid[row][width - 1 - column])
                        .collect()
                })
                .collect()
        }
    }

    /// A grid rearranged by the transform an exif code names.
    fn rearranged(orientation: Orientation, grid: &[Vec<u8>]) -> Vec<Vec<u8>> {
        let transform = Transform::from_orientation(orientation);
        let (width, height) = (grid[0].len(), grid.len());
        let (output_width, output_height) = transform.output_size(width, height);
        (0..output_height)
            .map(|row| {
                (0..output_width)
                    .map(|column| {
                        let (x, y) = transform.source_of(column, row, output_width, output_height);
                        grid[y][x]
                    })
                    .collect()
            })
            .collect()
    }

    /// The mapping from the container's two properties onto an exif code, checked
    /// against the operations the properties name rather than against the table
    /// itself: every combination of the four angles and the three mirror states
    /// has to rearrange a labelled grid exactly the way the code's transform
    /// does.
    #[test]
    fn every_container_transform_is_the_exif_orientation_it_maps_to() {
        let stored = container_grid();
        for angle in 0..4u8 {
            for mirror in [None, Some(0), Some(1)] {
                // MIAF (ISO/IEC 23000-22 section 7.3.6.7): clean aperture first,
                // then rotation, then mirror, so the mirror is taken in the
                // already rotated frame.
                let mut expected = stored.clone();
                for _ in 0..angle {
                    expected = rotated_ccw(&expected);
                }
                if let Some(axis) = mirror {
                    expected = mirrored(&expected, axis);
                }
                let orientation = orientation_of(&stated(Some(angle), mirror));
                assert_eq!(
                    rearranged(orientation, &stored),
                    expected,
                    "irot {angle} imir {mirror:?} mapped to {orientation:?}"
                );
            }
        }
    }

    #[test]
    fn a_container_that_states_no_transform_is_orientation_one() {
        assert_eq!(orientation_of(&[]), Orientation::NoTransforms);
        assert_eq!(
            orientation_of(&stated(Some(0), None)),
            Orientation::NoTransforms
        );
    }

    #[test]
    fn the_reserved_bits_of_a_transform_are_not_part_of_it() {
        // `irot` keeps six reserved bits above its angle and `imir` seven above
        // its axis, so a writer that sets them states the same transform.
        const IROT: [u8; 4] = *b"irot";
        const IMIR: [u8; 4] = *b"imir";
        static HIGH: [u8; 1] = [0xFD];
        static LOW: [u8; 1] = [0x01];
        let properties = vec![
            Property {
                kind: &IROT,
                payload: &HIGH,
            },
            Property {
                kind: &IMIR,
                payload: &HIGH,
            },
        ];
        assert_eq!(orientation_of(&properties), Orientation::Rotate270FlipH);
        let properties = vec![
            Property {
                kind: &IROT,
                payload: &LOW,
            },
            Property {
                kind: &IMIR,
                payload: &LOW,
            },
        ];
        assert_eq!(orientation_of(&properties), Orientation::Rotate270FlipH);
    }
}
