//! Boxes shared by the ISO base media containers and their gain maps.

use std::ops::Range;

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
