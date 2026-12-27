//! The GIF container and its LZW stream, read here rather than by a crate.
//!
//! A gif is a logical screen, a global colour table, a sequence of sub-rectangles
//! with optional local tables and transparency, and one LZW stream per
//! rectangle. The compositor in [`crate::animation::gif`] owns the drawing; this
//! module owns the bytes: header, extensions, image descriptors, sub-blocks,
//! interlacing and the LZW decode through `weezl`.
//!
//! The whole file is read at once. A gif is small, and the animation pass wants
//! to restart at frame zero without reopening the source, which a parsed
//! container answers for free.

use std::{
    io::{BufRead, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use crate::{
    decoder::image_error,
    error::{ImgSeqError, Result},
};

/// How the frame's rectangle is disposed of before the next frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DisposalMethod {
    /// The file states no rule, or a reserved one; treated as [`Keep`](Self::Keep).
    #[default]
    Any,
    Keep,
    Background,
    Previous,
}

/// What the Netscape application extension states about looping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Repeat {
    Infinite,
    Finite(u16),
}

/// One decoded sub-rectangle's metadata and LZW bytes.
pub(crate) struct FrameInfo {
    pub left: u16,
    pub top: u16,
    pub width: u16,
    pub height: u16,
    pub delay: u16,
    pub dispose: DisposalMethod,
    pub transparent: Option<u8>,
    pub interlaced: bool,
    /// The frame's own colour table, when it states one.
    pub palette: Option<Vec<u8>>,
    data: Vec<u8>,
    min_code_size: u8,
}

/// A parsed gif.
pub(crate) struct Reader {
    path: PathBuf,
    pub width: u16,
    pub height: u16,
    /// RGB triples from the logical screen descriptor, when it states one.
    pub global_palette: Option<Vec<u8>>,
    /// The `ICCRGBG1012` payload, when the file carries one.
    pub icc_profile: Option<Vec<u8>>,
    pub repeat: Repeat,
    pub frames: Vec<FrameInfo>,
}

impl Reader {
    /// Reads a whole gif from the front of `reader`.
    ///
    /// `action` names the caller in errors, which is `identify` for a probe and
    /// `decode` for a picture.
    pub(crate) fn read<R: Read + Seek>(reader: &mut R, path: &Path, action: &str) -> Result<Self> {
        Self::read_until(reader, path, action, false)
    }

    /// Reads only as far as the first picture, with its LZW bytes.
    pub(crate) fn read_first<R: Read + Seek>(
        reader: &mut R,
        path: &Path,
        action: &str,
    ) -> Result<Self> {
        Self::read_until(reader, path, action, true)
    }

    /// Reads the first picture's metadata and no pixel bytes.
    pub(crate) fn read_header<R: BufRead + Seek>(
        reader: &mut R,
        path: &Path,
        action: &str,
    ) -> Result<Self> {
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|error| image_error(action, path, error))?;
        let mut meta = MetaReader {
            reader,
            path,
            action,
        };
        Self::scan(&mut meta, true)
    }

    /// Reads every frame's metadata and no pixel bytes.
    pub(crate) fn read_timeline<R: BufRead + Seek>(
        reader: &mut R,
        path: &Path,
        action: &str,
    ) -> Result<Self> {
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|error| image_error(action, path, error))?;
        let mut meta = MetaReader {
            reader,
            path,
            action,
        };
        Self::scan(&mut meta, false)
    }

    fn read_until<R: Read + Seek>(
        reader: &mut R,
        path: &Path,
        action: &str,
        first_only: bool,
    ) -> Result<Self> {
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|error| image_error(action, path, error))?;
        let mut data = Vec::new();
        reader
            .read_to_end(&mut data)
            .map_err(|error| image_error(action, path, error))?;
        Self::parse(&data, path, action, first_only)
    }

    fn parse(data: &[u8], path: &Path, action: &str, first_only: bool) -> Result<Self> {
        let mut cursor = Cursor {
            data,
            at: 0,
            path,
            action,
        };
        let header = cursor.take(6, "the header")?;
        if header != b"GIF87a" && header != b"GIF89a" {
            return Err(cursor.error("the file is not a gif"));
        }
        let width = cursor.u16("the logical screen")?;
        let height = cursor.u16("the logical screen")?;
        let packed = cursor.byte("the logical screen")?;
        let _background = cursor.byte("the logical screen")?;
        let _aspect = cursor.byte("the logical screen")?;
        let global_palette = if packed & 0x80 != 0 {
            let entries = 1usize << ((packed & 0x07) + 1);
            Some(
                cursor
                    .take(entries * 3, "the global colour table")?
                    .to_vec(),
            )
        } else {
            None
        };
        let mut reader = Self {
            path: path.to_path_buf(),
            width,
            height,
            global_palette,
            icc_profile: None,
            // The `gif` crate's default: a finite zero, which the timeline reads
            // as one loop.
            repeat: Repeat::Finite(0),
            frames: Vec::new(),
        };
        let mut control: Option<Control> = None;
        while let Some(block) = cursor.next_byte()? {
            match block {
                0x3B => break,
                0x21 => match cursor.byte("an extension")? {
                    0xF9 => {
                        let length = cursor.byte("a graphic control extension")?;
                        if length != 4 {
                            return Err(
                                cursor.error("a graphic control extension is not four bytes")
                            );
                        }
                        let flags = cursor.byte("a graphic control extension")?;
                        let delay = cursor.u16("a graphic control extension")?;
                        let transparent = cursor.byte("a graphic control extension")?;
                        let terminator = cursor.byte("a graphic control extension")?;
                        if terminator != 0 {
                            return Err(
                                cursor.error("a graphic control extension is not terminated")
                            );
                        }
                        control = Some(Control {
                            delay,
                            dispose: match (flags >> 2) & 0x07 {
                                1 => DisposalMethod::Keep,
                                2 => DisposalMethod::Background,
                                3 => DisposalMethod::Previous,
                                _ => DisposalMethod::Any,
                            },
                            transparent: (flags & 1 != 0).then_some(transparent),
                        });
                    }
                    0xFF => {
                        let length = cursor.byte("an application extension")?;
                        let name = cursor.take(usize::from(length), "an application extension")?;
                        let mut blocks = Vec::new();
                        while let Some(block) = cursor.sub_block("an application extension")? {
                            blocks.push(block);
                        }
                        if name == b"ICCRGBG1012" {
                            let icc = reader.icc_profile.get_or_insert_with(Vec::new);
                            for block in blocks {
                                icc.extend_from_slice(block);
                            }
                        } else if name == b"NETSCAPE2.0" {
                            // The first sub-block is `[1, lo, hi]`; the rest are
                            // not the loop count.
                            if let Some([1, low, high]) = blocks.first().copied() {
                                let count = u16::from_le_bytes([*low, *high]);
                                reader.repeat = if count == 0 {
                                    Repeat::Infinite
                                } else {
                                    Repeat::Finite(count)
                                };
                            }
                        }
                    }
                    0xFE => cursor.skip_sub_blocks("a comment extension")?,
                    0x01 => {
                        let length = cursor.byte("a plain text extension")?;
                        cursor.take(usize::from(length), "a plain text extension")?;
                        cursor.skip_sub_blocks("a plain text extension")?;
                    }
                    _ => cursor.skip_sub_blocks("an extension")?,
                },
                0x2C => {
                    let left = cursor.u16("an image descriptor")?;
                    let top = cursor.u16("an image descriptor")?;
                    let width = cursor.u16("an image descriptor")?;
                    let height = cursor.u16("an image descriptor")?;
                    let packed = cursor.byte("an image descriptor")?;
                    let palette = if packed & 0x80 != 0 {
                        let entries = 1usize << ((packed & 0x07) + 1);
                        Some(cursor.take(entries * 3, "the local colour table")?.to_vec())
                    } else {
                        None
                    };
                    if palette.is_none() && reader.global_palette.is_none() {
                        return Err(cursor.error("a frame has no colour table"));
                    }
                    if width == 0 || height == 0 {
                        return Err(cursor.error("a frame states no pixels"));
                    }
                    let min_code_size = cursor.byte("an image")?;
                    if !(1..=11).contains(&min_code_size) {
                        return Err(cursor.error("an image states an impossible LZW code size"));
                    }
                    let data = {
                        let mut data = Vec::new();
                        while let Some(block) = cursor.sub_block("an image")? {
                            data.extend_from_slice(block);
                        }
                        data
                    };
                    let control = control.take().unwrap_or_default();
                    reader.frames.push(FrameInfo {
                        left,
                        top,
                        width,
                        height,
                        delay: control.delay,
                        dispose: control.dispose,
                        transparent: control.transparent,
                        interlaced: packed & 0x40 != 0,
                        palette,
                        data,
                        min_code_size,
                    });
                    if first_only {
                        break;
                    }
                }
                other => {
                    return Err(cursor.error(format!("unknown gif block 0x{other:02x}")));
                }
            }
        }
        if reader.frames.is_empty() {
            return Err(cursor.error("the gif holds no pictures"));
        }
        Ok(reader)
    }

    /// The same walk over a stream, for the two callers that want only the
    /// metadata. Image data is skipped with a seek rather than read into a
    /// buffer, so a probe does not pay for the pixels it will not decode.
    fn scan<R: BufRead + Seek>(meta: &mut MetaReader<'_, R>, first_only: bool) -> Result<Self> {
        let header = meta.take(6, "the header")?;
        if header != b"GIF87a" && header != b"GIF89a" {
            return Err(meta.error("the file is not a gif"));
        }
        let width = meta.u16("the logical screen")?;
        let height = meta.u16("the logical screen")?;
        let packed = meta.byte("the logical screen")?;
        let _background = meta.byte("the logical screen")?;
        let _aspect = meta.byte("the logical screen")?;
        let global_palette = if packed & 0x80 != 0 {
            let entries = 1usize << ((packed & 0x07) + 1);
            Some(meta.take(entries * 3, "the global colour table")?)
        } else {
            None
        };
        let mut reader = Self {
            path: meta.path.to_path_buf(),
            width,
            height,
            global_palette,
            icc_profile: None,
            repeat: Repeat::Finite(0),
            frames: Vec::new(),
        };
        let mut control: Option<Control> = None;
        while let Some(block) = meta.next_byte()? {
            match block {
                0x3B => break,
                0x21 => match meta.byte("an extension")? {
                    0xF9 => {
                        let length = meta.byte("a graphic control extension")?;
                        if length != 4 {
                            return Err(meta.error("a graphic control extension is not four bytes"));
                        }
                        let flags = meta.byte("a graphic control extension")?;
                        let delay = meta.u16("a graphic control extension")?;
                        let transparent = meta.byte("a graphic control extension")?;
                        let terminator = meta.byte("a graphic control extension")?;
                        if terminator != 0 {
                            return Err(meta.error("a graphic control extension is not terminated"));
                        }
                        control = Some(Control {
                            delay,
                            dispose: match (flags >> 2) & 0x07 {
                                1 => DisposalMethod::Keep,
                                2 => DisposalMethod::Background,
                                3 => DisposalMethod::Previous,
                                _ => DisposalMethod::Any,
                            },
                            transparent: (flags & 1 != 0).then_some(transparent),
                        });
                    }
                    0xFF => {
                        let length = meta.byte("an application extension")?;
                        let name = meta.take(usize::from(length), "an application extension")?;
                        if name == b"ICCRGBG1012" {
                            let icc = reader.icc_profile.get_or_insert_with(Vec::new);
                            while let Some(block) = meta.sub_block("an application extension")? {
                                icc.extend_from_slice(&block);
                            }
                        } else if name == b"NETSCAPE2.0" {
                            if let Some([1, low, high]) =
                                meta.sub_block("an application extension")?.as_deref()
                            {
                                let count = u16::from_le_bytes([*low, *high]);
                                reader.repeat = if count == 0 {
                                    Repeat::Infinite
                                } else {
                                    Repeat::Finite(count)
                                };
                            }
                            meta.skip_sub_blocks("an application extension")?;
                        } else {
                            meta.skip_sub_blocks("an application extension")?;
                        }
                    }
                    0xFE => meta.skip_sub_blocks("a comment extension")?,
                    0x01 => {
                        let length = meta.byte("a plain text extension")?;
                        meta.skip(usize::from(length), "a plain text extension")?;
                        meta.skip_sub_blocks("a plain text extension")?;
                    }
                    _ => meta.skip_sub_blocks("an extension")?,
                },
                0x2C => {
                    let left = meta.u16("an image descriptor")?;
                    let top = meta.u16("an image descriptor")?;
                    let width = meta.u16("an image descriptor")?;
                    let height = meta.u16("an image descriptor")?;
                    let packed = meta.byte("an image descriptor")?;
                    let palette = if packed & 0x80 != 0 {
                        let entries = 1usize << ((packed & 0x07) + 1);
                        Some(meta.take(entries * 3, "the local colour table")?)
                    } else {
                        None
                    };
                    if palette.is_none() && reader.global_palette.is_none() {
                        return Err(meta.error("a frame has no colour table"));
                    }
                    if width == 0 || height == 0 {
                        return Err(meta.error("a frame states no pixels"));
                    }
                    let min_code_size = meta.byte("an image")?;
                    if !(1..=11).contains(&min_code_size) {
                        return Err(meta.error("an image states an impossible LZW code size"));
                    }
                    let control = control.take().unwrap_or_default();
                    reader.frames.push(FrameInfo {
                        left,
                        top,
                        width,
                        height,
                        delay: control.delay,
                        dispose: control.dispose,
                        transparent: control.transparent,
                        interlaced: packed & 0x40 != 0,
                        palette,
                        data: Vec::new(),
                        min_code_size,
                    });
                    if first_only {
                        break;
                    }
                    meta.skip_sub_blocks("an image")?;
                }
                other => {
                    return Err(meta.error(format!("unknown gif block 0x{other:02x}")));
                }
            }
        }
        if reader.frames.is_empty() {
            return Err(meta.error("the gif holds no pictures"));
        }
        Ok(reader)
    }

    /// The frame's rectangle, without decoding a pixel of it.
    pub(crate) fn frame(&self, index: usize) -> Result<&FrameInfo> {
        self.frames.get(index).ok_or_else(|| {
            image_error(
                "decode",
                &self.path,
                format!("the gif holds no frame {index}"),
            )
        })
    }

    /// The frame's colour table, local first and global second.
    pub(crate) fn palette(&self, index: usize) -> Option<&[u8]> {
        self.frames
            .get(index)
            .and_then(|frame| frame.palette.as_deref())
            .or(self.global_palette.as_deref())
    }

    /// The frame's indices in row order, deinterlaced, into a reusable buffer.
    pub(crate) fn indices_into(
        &self,
        index: usize,
        out: &mut Vec<u8>,
        ordered: &mut Vec<u8>,
    ) -> Result<()> {
        let frame = self.frame(index)?;
        let width = usize::from(frame.width);
        let height = usize::from(frame.height);
        let pixels = width.checked_mul(height).ok_or_else(|| {
            image_error(
                "decode",
                &self.path,
                "a frame is larger than this platform can count",
            )
        })?;
        out.resize(pixels, 0);
        let mut decoder = weezl::decode::Decoder::new(weezl::BitOrder::Lsb, frame.min_code_size);
        let (mut read, mut written) = (0usize, 0usize);
        loop {
            let step = decoder.decode_bytes(&frame.data[read..], &mut out[written..]);
            read += step.consumed_in;
            written += step.consumed_out;
            match step
                .status
                .map_err(|error| image_error("decode", &self.path, error))?
            {
                weezl::LzwStatus::Done | weezl::LzwStatus::NoProgress => break,
                weezl::LzwStatus::Ok if step.consumed_in + step.consumed_out > 0 => {}
                weezl::LzwStatus::Ok => break,
            }
            if read >= frame.data.len() && written >= pixels {
                break;
            }
        }
        if written < pixels {
            return Err(image_error(
                "decode",
                &self.path,
                "a frame holds fewer samples than its rectangle",
            ));
        }
        if frame.interlaced {
            ordered.resize(pixels, 0);
            deinterlace_into(out, width, height, ordered);
            std::mem::swap(out, ordered);
        }
        Ok(())
    }

    /// The frame's indices in row order, deinterlaced.
    pub(crate) fn indices(&self, index: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut ordered = Vec::new();
        self.indices_into(index, &mut out, &mut ordered)?;
        Ok(out)
    }

    /// The frame expanded to the four-channel samples the compositor draws,
    /// into reusable buffers. `rgba` is cleared and refilled, so its capacity
    /// survives a frame.
    pub(crate) fn rgba_into(
        &self,
        index: usize,
        indices: &mut Vec<u8>,
        ordered: &mut Vec<u8>,
        rgba: &mut Vec<u8>,
    ) -> Result<()> {
        let frame = self.frame(index)?;
        let width = usize::from(frame.width);
        let height = usize::from(frame.height);
        let pixels = width.checked_mul(height).ok_or_else(|| {
            image_error(
                "decode",
                &self.path,
                "a frame is larger than this platform can count",
            )
        })?;
        let palette = self.palette(index).unwrap_or_default();
        let entries = palette.len() / 3;
        rgba.resize(pixels * 4, 0);
        if frame.interlaced {
            let mut lut = [[0u8; 4]; 256];
            for (slot, slot_index) in lut.iter_mut().zip(0u8..=255) {
                write_pixel(slot, palette, entries, frame.transparent, slot_index);
            }
            self.indices_into(index, indices, ordered)?;
            for (pixel, &index) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(indices.iter()) {
                *pixel = lut[usize::from(index)];
            }
            return Ok(());
        }

        // Map each chunk `weezl` produces instead of materialising the whole
        // index frame first. A chunk is large enough that the decode call is
        // not dominated by its own setup, and the map happens while the indices
        // are still hot.
        let mut lut = [[0u8; 4]; 256];
        for (slot, slot_index) in lut.iter_mut().zip(0u8..=255) {
            write_pixel(slot, palette, entries, frame.transparent, slot_index);
        }
        let mut decoder = weezl::decode::Decoder::new(weezl::BitOrder::Lsb, frame.min_code_size);
        let mut chunk = [0u8; 65_536];
        let (mut read, mut written) = (0usize, 0usize);
        loop {
            let room = (pixels - written).min(chunk.len());
            if room == 0 {
                break;
            }
            let step = decoder.decode_bytes(&frame.data[read..], &mut chunk[..room]);
            read += step.consumed_in;
            let produced = step.consumed_out;
            let (target, _) = rgba.as_chunks_mut::<4>();
            for (pixel, &index) in target[written..written + produced]
                .iter_mut()
                .zip(chunk[..produced].iter())
            {
                *pixel = lut[usize::from(index)];
            }
            written += produced;
            match step
                .status
                .map_err(|error| image_error("decode", &self.path, error))?
            {
                weezl::LzwStatus::Done | weezl::LzwStatus::NoProgress => break,
                weezl::LzwStatus::Ok if step.consumed_in + step.consumed_out > 0 => {}
                weezl::LzwStatus::Ok => break,
            }
            if read >= frame.data.len() && written >= pixels {
                break;
            }
        }
        if written < pixels {
            return Err(image_error(
                "decode",
                &self.path,
                "a frame holds fewer samples than its rectangle",
            ));
        }
        Ok(())
    }
}

#[inline]
fn write_pixel(
    pixel: &mut [u8; 4],
    palette: &[u8],
    entries: usize,
    transparent: Option<u8>,
    index: u8,
) {
    let index = usize::from(index);
    if index < entries {
        let at = index * 3;
        pixel[0] = palette[at];
        pixel[1] = palette[at + 1];
        pixel[2] = palette[at + 2];
        pixel[3] = if transparent == Some(index as u8) {
            0
        } else {
            255
        };
    } else {
        *pixel = [0; 4];
    }
}

/// Reorders the rows of an interlaced frame into picture order.
fn deinterlace_into(rows: &[u8], width: usize, height: usize, ordered: &mut [u8]) {
    let mut row = 0usize;
    for (start, step) in [(0usize, 8usize), (4, 8), (2, 4), (1, 2)] {
        let mut y = start;
        while y < height {
            ordered[y * width..(y + 1) * width].copy_from_slice(&rows[row * width..][..width]);
            row += 1;
            y += step;
        }
    }
}

#[cfg(test)]
fn deinterlace(rows: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut ordered = vec![0u8; rows.len()];
    deinterlace_into(rows, width, height, &mut ordered);
    ordered
}

/// A forward cursor over the file that can skip image data without buffering.
struct MetaReader<'a, R> {
    reader: R,
    path: &'a Path,
    action: &'a str,
}

impl<R: BufRead + Seek> MetaReader<'_, R> {
    fn error(&self, message: impl Into<String>) -> ImgSeqError {
        image_error(self.action, self.path, message.into())
    }

    fn next_byte(&mut self) -> Result<Option<u8>> {
        let buffer = self
            .reader
            .fill_buf()
            .map_err(|error| image_error(self.action, self.path, error))?;
        let Some(&byte) = buffer.first() else {
            return Ok(None);
        };
        self.reader.consume(1);
        Ok(Some(byte))
    }

    fn byte(&mut self, what: &str) -> Result<u8> {
        self.next_byte()?
            .ok_or_else(|| self.error(format!("the gif ends inside {what}")))
    }

    fn u16(&mut self, what: &str) -> Result<u16> {
        let bytes = self.take(2, what)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn take(&mut self, length: usize, what: &str) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(length);
        while bytes.len() < length {
            let buffer = self
                .reader
                .fill_buf()
                .map_err(|error| image_error(self.action, self.path, error))?;
            if buffer.is_empty() {
                return Err(self.error(format!("the gif ends inside {what}")));
            }
            let take = (length - bytes.len()).min(buffer.len());
            bytes.extend_from_slice(&buffer[..take]);
            self.reader.consume(take);
        }
        Ok(bytes)
    }

    fn skip(&mut self, mut length: usize, what: &str) -> Result<()> {
        while length > 0 {
            let buffer = self
                .reader
                .fill_buf()
                .map_err(|error| image_error(self.action, self.path, error))?;
            if buffer.is_empty() {
                return Err(self.error(format!("the gif ends inside {what}")));
            }
            let take = length.min(buffer.len());
            self.reader.consume(take);
            length -= take;
        }
        Ok(())
    }

    fn sub_block(&mut self, what: &str) -> Result<Option<Vec<u8>>> {
        let length = self.byte(what)?;
        if length == 0 {
            return Ok(None);
        }
        Ok(Some(self.take(usize::from(length), what)?))
    }

    fn skip_sub_blocks(&mut self, what: &str) -> Result<()> {
        // Walk as many complete length+data blocks as one buffer holds, so a
        // long image costs a handful of fills rather than one a sub-block.
        let mut remaining = 0usize;
        loop {
            let (consumed, terminated) = {
                let buffer = self
                    .reader
                    .fill_buf()
                    .map_err(|error| image_error(self.action, self.path, error))?;
                if buffer.is_empty() {
                    return Err(self.error(format!("the gif ends inside {what}")));
                }
                let mut at = 0usize;
                let mut terminated = false;
                while at < buffer.len() {
                    if remaining > 0 {
                        let take = remaining.min(buffer.len() - at);
                        at += take;
                        remaining -= take;
                        continue;
                    }
                    let length = usize::from(buffer[at]);
                    if length == 0 {
                        at += 1;
                        terminated = true;
                        break;
                    }
                    let total = 1 + length;
                    if total <= buffer.len() - at {
                        at += total;
                    } else {
                        remaining = total - (buffer.len() - at);
                        at = buffer.len();
                    }
                }
                (at, terminated)
            };
            self.reader.consume(consumed);
            if terminated {
                return Ok(());
            }
        }
    }
}

/// The two facts a graphic control extension states for the next image.
#[derive(Clone, Copy, Default)]
struct Control {
    delay: u16,
    dispose: DisposalMethod,
    transparent: Option<u8>,
}

/// A bounds-checked forward cursor over the file.
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
    path: &'a Path,
    action: &'a str,
}

impl<'a> Cursor<'a> {
    fn error(&self, message: impl Into<String>) -> ImgSeqError {
        image_error(self.action, self.path, message.into())
    }

    fn next_byte(&mut self) -> Result<Option<u8>> {
        let Some(byte) = self.data.get(self.at).copied() else {
            return Ok(None);
        };
        self.at += 1;
        Ok(Some(byte))
    }

    fn byte(&mut self, what: &str) -> Result<u8> {
        self.next_byte()?
            .ok_or_else(|| self.error(format!("the gif ends inside {what}")))
    }

    fn u16(&mut self, what: &str) -> Result<u16> {
        let bytes = self.take(2, what)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn take(&mut self, length: usize, what: &str) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(length)
            .ok_or_else(|| self.error(format!("the gif ends inside {what}")))?;
        let bytes = self
            .data
            .get(self.at..end)
            .ok_or_else(|| self.error(format!("the gif ends inside {what}")))?;
        self.at = end;
        Ok(bytes)
    }

    /// One length-prefixed sub-block, or `None` at the zero terminator.
    fn sub_block(&mut self, what: &str) -> Result<Option<&'a [u8]>> {
        let length = self.byte(what)?;
        if length == 0 {
            return Ok(None);
        }
        Ok(Some(self.take(usize::from(length), what)?))
    }

    fn skip_sub_blocks(&mut self, what: &str) -> Result<()> {
        while self.sub_block(what)?.is_some() {}
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_interlaced_frame_is_reordered() {
        // Four rows, written in the four-pass order 0, 2, 1, 3.
        assert_eq!(deinterlace(&[10, 20, 30, 40], 1, 4), [10, 30, 20, 40]);
        // Two columns, and the last pass is one row.
        assert_eq!(
            deinterlace(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 4),
            [1, 2, 5, 6, 3, 4, 7, 8]
        );
    }
}
