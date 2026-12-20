//! avif containers, read from their own boxes and decoded with dav1d.
//!
//! The `image` avif decoder decodes the whole picture and the alpha item beside
//! it when it is created, which is how it reports a size, so probing a file
//! through it costs a full decode that the frame request then repeats. Every
//! fact the probe records is in the container instead: `ispe` holds the size of
//! the primary item, `av1C` its bit depth, its chroma subsampling and whether it
//! is monochrome, `colr` whether an ICC profile is attached and what colour it
//! states, and `auxC` whether an auxiliary item holds alpha.
//!
//! `dav1d` hands the planes over as they are coded: YUV as YUV, a monochrome
//! picture as one gray plane and the identity matrix as R, G and B planes. A
//! subsampled picture whose size its subsampling does not divide is upsampled
//! to 4:4:4. Image sequences are in [`crate::animation::avif`].

use std::{
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
    sync::Arc,
    time::Instant,
};

use dav1d::{PixelLayout, PlanarImageComponent};

use crate::{
    color::{Cicp, UNSPECIFIED},
    decoder::{
        DecodeTimings, DecodedImage, Demand, ImageInfo, InputReader, Pixels, Source, image_error,
    },
    error::{ImgSeqError, Result},
    formats::{
        coded::{Coded, PlanarLayout, alpha_plane, arrange, coded_plane, yuv_format},
        isobmff::{
            Meta, Property, child_boxes, file_length, leading_boxes, nclx_cicp, orientation_of,
        },
    },
    layout::{ColorType, Orientation},
    pixel::{PixelFormat, Transform},
};

/// Bytes of the primary item payload read to find its sequence header.
const SEQUENCE_HEADER_LIMIT: usize = 4096;

/// The same, from an open of its own, which is what a caller that did not come
/// through a probe has.
#[cfg(test)]
pub fn image_info_at(path: &Path, apply_rotation: bool) -> Option<ImageInfo> {
    let source = Source::from_path(path);
    let mut reader = source.open_reader().ok()?;
    image_info(&source, apply_rotation, &mut reader)
}

/// What the container of an avif states about its image, when this module can
/// describe the file from it.
///
/// `None` means "let the `image` decoder describe this file": a container this
/// module will not walk, or one whose primary item is not the shape a probe can
/// describe. A file this answers with an r,g,b format is described but not
/// decoded here, and its format correction is read from the same boxes by
/// [`output_format`].
pub fn image_info(
    source: &Source,
    apply_rotation: bool,
    file: &mut InputReader,
) -> Option<ImageInfo> {
    // The container walk starts at the front of the file, whatever the caller
    // left the reader at.
    file.rewind().ok()?;
    let file_len = file_length(file).ok()?;
    let boxes = leading_boxes(&mut *file)?;
    let meta = Meta::read(&boxes, file_len)?;
    if !avif_coded(&boxes, &meta) {
        return None;
    }
    if let Some(properties) = meta.primary_properties()
        && properties.iter().any(|p| p.kind == b"av2C")
    {
        return super::av2::image_info(source, apply_rotation, file, orientation_of(&properties));
    }
    if !meta.native_eligible() {
        return None;
    }
    // A grid's own properties hold no coding record: what the picture is made of
    // is the tiles' `av1C`, and how big it is comes from the item's payload. Its
    // orientation and colour description stay the grid item's own, which is
    // where a writer puts them.
    let (header, width, height) = if meta.is_grid() {
        let descriptor =
            read_ranges(&mut *file, file_len as u64, &meta.primary_ranges(8).ok()?).ok()?;
        let mut tiled = meta.tiled(&meta.tiles, &descriptor)?;
        let grid = meta.primary_properties()?;
        let own = AvifHeader::colour(&grid);
        tiled.header.orientation = orientation_of(&grid);
        tiled.header.cicp = own.2.or(tiled.header.cicp);
        tiled.header.has_icc_profile |= own.0;
        tiled.header.icc_profile = own.1.or(tiled.header.icc_profile);
        (tiled.header, tiled.grid.width, tiled.grid.height)
    } else {
        let header = AvifHeader::read(&meta.primary_properties()?)?;
        let (width, height) = (header.width, header.height);
        (header, width, height)
    };
    if width == 0 || height == 0 {
        return None;
    }
    let has_alpha = meta.has_alpha();
    // here are the stored ones and the container's own transform is the plugin's
    // to apply; see [`container_orientation`].
    let orientation = header.orientation;
    let transform = if apply_rotation {
        Transform::from_orientation(orientation)
    } else {
        Transform::IDENTITY
    };

    // The colour the frames are tagged with is the one the `colr` box states,
    // and the sequence header of the coded image when the item has no box:
    // `avifenc` writes one, and a lot of other writers state the codes in the
    // bitstream alone. A grid's bitstream is that of its tiles.
    let cicp = header.cicp.or_else(|| {
        let ranges = match meta.tiles.first() {
            Some(tile) => meta.item_ranges(*tile, SEQUENCE_HEADER_LIMIT),
            None => meta.primary_ranges(SEQUENCE_HEADER_LIMIT),
        }
        .ok()?;
        let payload = read_ranges(&mut *file, file_len as u64, &ranges).ok()?;
        sequence_header_cicp(&payload)
    });
    let format = output_format(&header, cicp)?;
    let color_type = header.color_type(has_alpha);
    // `clli`: the brightest pixel, then the brightest average, in cd/m².
    let content_peak = meta.primary_properties().and_then(|properties| {
        let light = properties.iter().find(|p| p.kind == b"clli")?;
        let peak = u16::from_be_bytes(light.payload.get(..2)?.try_into().ok()?);
        (peak > 0).then_some(f32::from(peak))
    });
    Some(ImageInfo {
        extra: gambaran_dasar::decoder::Extra {
            content_peak,
            ..Default::default()
        },
        route: None,
        subimage: None,
        source: source.clone(),
        width,
        height,
        color_type,
        original_color_type: color_type.into(),
        has_icc_profile: header.has_icc_profile,
        icc_profile: header.icc_profile,
        dpi: None,
        has_exif: false,
        exif: None,
        cicp,
        chroma_location: crate::color::chroma_location(header.chroma_position),
        orientation,
        transform,
        format,
    })
}

/// Decodes one avif item into the planes of the format its probe recorded.
///
/// The alpha item is a coded item of its own, so a call that hands out no alpha
/// clip does not read it and does not create the decoder that would decode it;
/// see [`crate::decoder::Demand`]. That also means a colour-only read no longer
/// refuses a file whose alpha item is broken, which is the point rather than an
/// accident: the item is not part of what such a call hands out.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the container or a coded item cannot be read,
/// or no longer matches what the probe recorded.
#[inline(never)]
pub fn decode(info: &ImageInfo, demand: Demand) -> Result<DecodedImage> {
    let label = info.label_path();
    let open_started = Instant::now();
    let mut file = info.source.open_reader()?;
    let file_len =
        file_length(&mut file).map_err(|error| image_error("read the boxes of", label, error))?;
    let boxes = leading_boxes(&mut file)
        .ok_or_else(|| image_error("read the boxes of", label, "no leading boxes"))?;
    let open = open_started.elapsed();

    let metadata_started = Instant::now();
    let meta = Meta::read(&boxes, file_len)
        .ok_or_else(|| image_error("read the boxes of", label, "malformed item boxes"))?;
    if meta
        .primary_properties()
        .is_some_and(|p| p.iter().any(|p| p.kind == b"av2C"))
    {
        return super::av2::decode(info, demand);
    }
    if !avif_coded(&boxes, &meta) {
        return Err(image_error("decode", label, "the container is not an avif"));
    }
    let expects_alpha = crate::pixel::alpha_channel(info.color_type).is_some() && demand.alpha;
    let metadata = metadata_started.elapsed();

    let read_started = Instant::now();
    let colour = decode_picture(&meta, &mut file, meta.primary, &meta.tiles, info)?;
    let planes = arrange(colour, info)?;
    let alpha = if expects_alpha {
        let item = meta.aux.filter(|_| meta.has_alpha()).ok_or_else(|| {
            image_error("read the alpha item of", label, "the container holds none")
        })?;
        let picture = decode_picture(&meta, &mut file, item, &meta.alpha_tiles, info)?;
        Some(alpha_plane(picture, info)?)
    } else {
        None
    };

    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        format: info.format,
        transform: info.transform,
        pixels: Pixels::Planar { planes, alpha },
        cicp: None,
        timings: DecodeTimings {
            open,
            metadata,
            read: read_started.elapsed(),
            ..DecodeTimings::default()
        },
    })
}

/// Maps the decoder's layout onto the shared planar layout.
fn planar_layout(layout: PixelLayout) -> PlanarLayout {
    match layout {
        PixelLayout::I400 => PlanarLayout::I400,
        PixelLayout::I420 => PlanarLayout::I420,
        PixelLayout::I422 => PlanarLayout::I422,
        PixelLayout::I444 => PlanarLayout::I444,
    }
}

impl Coded {
    /// Copies `picture` in with its top left corner at `left`, `top`, clipping
    /// what passes the right or bottom edge.
    fn blit(&mut self, picture: &dav1d::Picture, left: usize, top: usize) -> Result<()> {
        if planar_layout(picture.pixel_layout()) != self.layout
            || picture.bits_per_component().map(|bits| bits.0) != Some(self.depth)
        {
            return Err(ImgSeqError::new(
                "a coded picture is not the layout or depth of its image",
            ));
        }
        let bytes = if self.depth > 8 { 2 } else { 1 };
        let (width, height) = (picture.width() as usize, picture.height() as usize);
        for (index, target) in self.planes.iter_mut().enumerate() {
            let component = [
                PlanarImageComponent::Y,
                PlanarImageComponent::U,
                PlanarImageComponent::V,
            ][index];
            let (plane_width, plane_height) =
                coded_plane(self.layout, index, self.width, self.height);
            let (source_width, source_height) = coded_plane(self.layout, index, width, height);
            // The corner in this plane's own samples.
            let (x, y) = coded_plane(self.layout, index, left, top);
            let rows = source_height.min(plane_height.saturating_sub(y));
            let row = source_width.min(plane_width.saturating_sub(x)) * bytes;
            let stride = picture.stride(component) as usize;
            let data = picture.plane(component);
            for line in 0..rows {
                let source = data
                    .as_ref()
                    .get(line * stride..line * stride + row)
                    .ok_or_else(|| ImgSeqError::new("a coded plane is shorter than its rows"))?;
                let to = ((y + line) * plane_width + x) * bytes;
                target[to..to + row].copy_from_slice(source);
            }
        }
        Ok(())
    }
}

/// A decoded picture as tightly packed planes.
pub(crate) fn coded_from(picture: &dav1d::Picture) -> Result<Coded> {
    let depth = picture
        .bits_per_component()
        .map(|bits| bits.0)
        .ok_or_else(|| ImgSeqError::new("the coded picture states no depth"))?;
    let mut coded = Coded::new(
        picture.width() as usize,
        picture.height() as usize,
        planar_layout(picture.pixel_layout()),
        depth,
    )?;
    coded.blit(picture, 0, 0)?;
    Ok(coded)
}

/// Decodes one image item, joining the tiles when it is a grid.
///
/// The tiles are placed in the order `dimg` lists them: left to right, then
/// down. A tile whose right or bottom edge passes the joined picture is clipped
/// to it.
fn decode_picture(
    meta: &Meta,
    file: &mut InputReader,
    item: u32,
    tiles: &[u32],
    info: &ImageInfo,
) -> Result<Coded> {
    let label = info.label_path();
    let mut read = |ranges: Vec<Range<usize>>| {
        read_ranges(file, meta.file_len as u64, &ranges)
            .map_err(|error| image_error("read", label, error))
    };
    let size = (info.width as usize, info.height as usize);
    if tiles.is_empty() {
        let coded = read(meta.item_ranges(item, usize::MAX)?)?;
        let picture = decode_item(&coded, info)?;
        if (picture.width() as usize, picture.height() as usize) != size {
            return Err(image_error(
                "decode",
                label,
                "the coded picture is not the size its container states",
            ));
        }
        return coded_from(&picture);
    }
    let descriptor = read(meta.item_ranges(item, 8)?)?;
    let tiled = meta
        .tiled(tiles, &descriptor)
        .ok_or_else(|| image_error("decode", label, "the grid is malformed"))?;
    if (tiled.grid.width as usize, tiled.grid.height as usize) != size {
        return Err(image_error(
            "decode",
            label,
            "the grid is not the size of its image",
        ));
    }
    let (tile_width, tile_height) = (tiled.header.width as usize, tiled.header.height as usize);
    let mut canvas = None;
    for (index, tile) in tiles.iter().enumerate() {
        let coded = read(meta.item_ranges(*tile, usize::MAX)?)?;
        let picture = decode_item(&coded, info)?;
        if (picture.width(), picture.height()) != (tiled.header.width, tiled.header.height) {
            return Err(image_error(
                "decode",
                label,
                format!("tile {index} is not the size the grid describes"),
            ));
        }
        if canvas.is_none() {
            canvas = Some(Coded::new(
                size.0,
                size.1,
                planar_layout(picture.pixel_layout()),
                tiled.header.depth.into(),
            )?);
        }
        let columns = tiled.grid.columns;
        if let Some(canvas) = canvas.as_mut() {
            canvas.blit(
                &picture,
                (index % columns) * tile_width,
                (index / columns) * tile_height,
            )?;
        }
    }
    canvas.ok_or_else(|| image_error("decode", label, "the grid has no tiles"))
}

/// Decodes one coded av1 item into its picture.
///
/// The decoder is asked for low-latency output, which is what makes the loop
/// below able to tell "no picture yet" from "no picture at all". dav1d's default
/// frame delay is `ceil(sqrt(n_threads))` frames, and with one item that is one
/// frame too many: the picture is decoded on a worker thread, so `get_picture`
/// answers `Again` until that thread finishes and an item that holds no frame
/// answers `Again` in exactly the same way. At a frame delay of one the decode is
/// synchronous — measured on every fixture and on the 6.8 MB sandbox pages, the
/// picture is ready on the first call — so an `Again` after the decoder has all
/// of the item is the file saying it has no picture. `n_threads` is left at its
/// default, so the tile threads that decode one page in parallel are unchanged.
fn decode_item(coded: &[u8], info: &ImageInfo) -> Result<dav1d::Picture> {
    let label = info.label_path();
    let mut decoder = new_decoder(label)?;
    take_picture(&mut decoder, coded, label)
}

/// A decoder that hands each picture over as soon as its data is in.
pub(crate) fn new_decoder(label: &Path) -> Result<dav1d::Decoder> {
    let mut settings = dav1d::Settings::new();
    settings.set_max_frame_delay(1);
    if let Some(threads) = gambaran_dasar::threads::requested() {
        settings.set_n_threads(threads as u32);
    }
    dav1d::Decoder::with_settings(&settings).map_err(|error| decode_error(label, error))
}

/// Whether the decoder has taken all of the input it was given.
///
/// Both calls that submit answer `Again` when the decoder kept what it could not
/// take yet, and `Ok` when it took all of it; the wrapper keeps the rest and
/// hands it back through [`ItemDecoder::submit_pending`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Submission {
    /// The decoder has all of the item.
    Complete,
    /// The decoder kept some of it and has to be drained before taking more.
    Pending,
}

/// The decoder calls the loop over one item makes, so the loop that decides an
/// item holds no picture can be tested without a coded item to decode.
pub(crate) trait ItemDecoder {
    /// What one decoded picture is.
    type Picture;

    /// Submits the item, reporting whether the decoder took all of it.
    fn submit(&mut self, coded: &[u8]) -> std::result::Result<Submission, dav1d::Error>;

    /// Takes the next decoded picture, or reports that none is ready.
    fn next_picture(&mut self) -> std::result::Result<Self::Picture, dav1d::Error>;

    /// Hands the decoder the input it kept, reporting whether it took it now.
    fn submit_pending(&mut self) -> std::result::Result<Submission, dav1d::Error>;
}

impl ItemDecoder for dav1d::Decoder {
    type Picture = dav1d::Picture;

    fn submit(&mut self, coded: &[u8]) -> std::result::Result<Submission, dav1d::Error> {
        Submission::of(self.send_data(coded.to_vec(), None, None, None))
    }

    fn next_picture(&mut self) -> std::result::Result<Self::Picture, dav1d::Error> {
        self.get_picture()
    }

    fn submit_pending(&mut self) -> std::result::Result<Submission, dav1d::Error> {
        Submission::of(self.send_pending_data())
    }
}

impl Submission {
    /// What a submission that answered `result` left behind.
    fn of(
        result: std::result::Result<(), dav1d::Error>,
    ) -> std::result::Result<Self, dav1d::Error> {
        match result {
            Ok(()) => Ok(Self::Complete),
            Err(dav1d::Error::Again) => Ok(Self::Pending),
            Err(error) => Err(error),
        }
    }
}

/// Decodes one coded item into its picture, ending when the decoder cannot
/// produce one.
///
/// dav1d moves input and pictures in two directions, and either one can be the
/// call that cannot make progress: submitting answers `Again` when the decoder's
/// input buffer is full and its output has to be drained first, and asking for a
/// picture answers `Again` when none is ready. An item that holds no frame — a
/// sequence header without one, or a payload that was truncated — leaves those
/// two answering each other forever, which is what this loop used to do:
/// `send_pending_data` answers `Ok` both when it handed the last of the input
/// over *and* when it had none to hand over, so an empty submission looked like
/// progress and the loop never ended. `submission` is what tells those two
/// apart, and with the synchronous decode [`decode_item`] asks for, an `Again`
/// once the decoder has all of the item is the file saying it holds no picture
/// rather than a state to wait out.
pub(crate) fn take_picture<D: ItemDecoder>(
    decoder: &mut D,
    coded: &[u8],
    path: &Path,
) -> Result<D::Picture> {
    let mut submission = decoder
        .submit(coded)
        .map_err(|error| decode_error(path, error))?;
    loop {
        match decoder.next_picture() {
            Ok(picture) => return Ok(picture),
            // The decoder has all of the item and has no picture to give.
            Err(dav1d::Error::Again) if submission == Submission::Complete => {
                return Err(image_error("decode", path, "the item holds no picture"));
            }
            Err(dav1d::Error::Again) => {
                submission = decoder
                    .submit_pending()
                    .map_err(|error| decode_error(path, error))?;
                if submission == Submission::Pending {
                    // The decoder refuses input while reporting that it has no
                    // output to drain, so neither direction can progress.
                    return Err(image_error(
                        "decode",
                        path,
                        "the decoder stopped making progress",
                    ));
                }
            }
            Err(error) => return Err(decode_error(path, error)),
        }
    }
}

/// The format the planes of an image are handed out as, or `None` when no
/// format describes them.
fn output_format(header: &AvifHeader, cicp: Option<Cicp>) -> Option<PixelFormat> {
    let identity = cicp.is_some_and(|cicp| cicp.matrix == 0);
    if header.monochrome || identity {
        // The identity matrix only means anything at full resolution.
        if !header.monochrome && header.chroma != 0 {
            return None;
        }
        let color_type = header.color_type(false);
        return Some(PixelFormat::from_color_type(color_type)?.at_depth(header.depth.into()));
    }
    yuv_format(header.chroma, header.depth)
}

/// What the item properties of the primary item state about it.
struct AvifHeader {
    width: u32,
    height: u32,
    /// Bits of one sample of the primary item.
    depth: u8,
    /// Whether the primary item is one sample per pixel.
    monochrome: bool,
    /// The subsampled layout of the primary item, as the two `av1C` flags name
    /// it: 0 is 4:4:4, 1 is 4:2:2 and 2 is 4:2:0.
    chroma: u8,
    /// The two bit chroma sample position of the primary item, which is stated
    /// for a subsampled picture and is zero for a picture that names none.
    chroma_position: u8,
    has_icc_profile: bool,
    icc_profile: Option<Arc<[u8]>>,
    /// The colour description a `colr` box of the primary item states, when it
    /// holds one.
    cicp: Option<Cicp>,
    /// The orientation the container's own `irot` and `imir` properties
    /// describe, which is the code `ImgSeqOrientation` carries.
    orientation: Orientation,
}

impl AvifHeader {
    /// Reads the properties of the primary item.
    fn read(properties: &[Property<'_>]) -> Option<Self> {
        let mut size = None;
        let mut depth = None;
        let mut monochrome = false;
        let mut subsampling = None;
        let mut chroma_position = 0;
        let mut has_icc_profile = false;
        let mut icc_profile = None;
        let mut cicp = None;
        for property in properties {
            match property.kind {
                b"ispe" => {
                    let width = u32::from_be_bytes(property.payload.get(4..8)?.try_into().ok()?);
                    let height = u32::from_be_bytes(property.payload.get(8..12)?.try_into().ok()?);
                    size = Some((width, height));
                }
                b"av1C" => {
                    let flags = *property.payload.get(2)?;
                    depth = Some(av1_bit_depth(flags));
                    monochrome = flags & MONO_CHROME != 0;
                    // The two subsampling flags are one bit each, and their sum
                    // is the layout this module names a format by: neither is
                    // 4:4:4, the horizontal one alone is 4:2:2, and both are
                    // 4:2:0.
                    subsampling = Some(((flags >> 3) & 1) + ((flags >> 2) & 1));
                    chroma_position = flags & 0x03;
                }
                b"colr" => {
                    let kind = property.payload.get(..4)?;
                    if matches!(kind, b"prof" | b"rICC") {
                        has_icc_profile = true;
                        if icc_profile.is_none() {
                            icc_profile = Some(Arc::from(property.payload.get(4..)?));
                        }
                    }
                    // A file may hold both an opaque profile and the codes, and
                    // the codes are what the frame properties are written from;
                    // an ICC profile on its own is `ImgSeqHasICC`.
                    if let Some(stated) = nclx_cicp(property.payload) {
                        cicp = Some(stated);
                    }
                }
                _ => {}
            }
        }
        let (width, height) = size?;
        Some(Self {
            width,
            height,
            depth: depth?,
            monochrome,
            chroma: subsampling?,
            chroma_position,
            has_icc_profile,
            icc_profile,
            cicp,
            orientation: orientation_of(properties),
        })
    }

    /// Color type the image is probed as; the alpha item beside it decides the
    /// last channel.
    const fn color_type(&self, has_alpha: bool) -> ColorType {
        match (self.monochrome, self.depth > 8, has_alpha) {
            (true, false, false) => ColorType::L8,
            (true, false, true) => ColorType::La8,
            (true, true, false) => ColorType::L16,
            (true, true, true) => ColorType::La16,
            (false, false, false) => ColorType::Rgb8,
            (false, false, true) => ColorType::Rgba8,
            (false, true, false) => ColorType::Rgb16,
            (false, true, true) => ColorType::Rgba16,
        }
    }

    /// The `colr` boxes of a grid item, which has no coding record of its own.
    fn colour(properties: &[Property<'_>]) -> (bool, Option<Arc<[u8]>>, Option<Cicp>) {
        let mut icc = None;
        let mut cicp = None;
        for property in properties.iter().filter(|p| p.kind == b"colr") {
            if matches!(property.payload.get(..4), Some(b"prof" | b"rICC")) {
                icc = icc.or_else(|| property.payload.get(4..).map(Arc::from));
            }
            cicp = nclx_cicp(property.payload).or(cicp);
        }
        (icc.is_some(), icc, cicp)
    }
}

/// The `av1C` flag that says the primary item holds one sample per pixel.
const MONO_CHROME: u8 = 0x10;

/// Bit depth the flags byte of an av1 coding record describes.
fn av1_bit_depth(flags: u8) -> u8 {
    const HIGH_BIT_DEPTH: u8 = 0x40;
    const TWELVE_BIT: u8 = 0x20;
    match (flags & HIGH_BIT_DEPTH, flags & TWELVE_BIT) {
        (0, _) => 8,
        (_, 0) => 10,
        _ => 12,
    }
}

/// The tiling a grid item's payload describes.
///
/// Eight bytes: a version and a set of flags, both zero, the row and column
/// counts minus one, and the joined picture's width and height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grid {
    columns: usize,
    rows: usize,
    width: u32,
    height: u32,
}

impl Grid {
    /// Reads the descriptor a grid item's payload holds.
    fn read(payload: &[u8]) -> Option<Self> {
        if payload.get(..2)? != [0, 0] {
            return None;
        }
        let columns = usize::from(*payload.get(3)?) + 1;
        let rows = usize::from(*payload.get(2)?) + 1;
        let width = u32::from(u16::from_be_bytes(payload.get(4..6)?.try_into().ok()?));
        let height = u32::from(u16::from_be_bytes(payload.get(6..8)?.try_into().ok()?));
        Some(Self {
            columns,
            rows,
            width,
            height,
        })
    }

    /// How many tiles the tiling names.
    const fn count(&self) -> usize {
        self.columns.saturating_mul(self.rows)
    }
}

/// A grid this reader can join itself: how it is tiled, and what the tiles'
/// own coding record states about the picture they make.
struct Tiled {
    grid: Grid,
    header: AvifHeader,
}

impl Meta {
    /// Checks a grid item against its tiles, from the payload that describes the
    /// tiling.
    ///
    /// Returns `None` for a grid this reader will not join: a tile it cannot
    /// locate or describe, a set whose coding records disagree about the size or
    /// the samples, a monochrome one -- the monochrome avif path is `libheif`'s --
    /// and a grid whose alpha is a second item, which would have to be a grid of
    /// its own.
    fn tiled(&self, tiles: &[u32], descriptor: &[u8]) -> Option<Tiled> {
        if tiles.is_empty() {
            return None;
        }
        let grid = Grid::read(descriptor)?;
        if grid.count() != tiles.len() {
            return None;
        }
        let mut header: Option<AvifHeader> = None;
        for tile in tiles {
            let tile_header = AvifHeader::read(&self.properties_of(*tile)?)?;
            match &header {
                None => header = Some(tile_header),
                Some(first) => {
                    if (first.width, first.height) != (tile_header.width, tile_header.height)
                        || first.chroma != tile_header.chroma
                        || first.depth != tile_header.depth
                        || first.monochrome != tile_header.monochrome
                    {
                        return None;
                    }
                }
            }
        }
        Some(Tiled {
            grid,
            header: header?,
        })
    }
}
/// Whether the leading boxes start with a file type that can hold av1 items.
///
/// A file that is not one of these is left to the `image` decoder, which sniffs
/// the format itself and may route it elsewhere: an `mif1` file under an `.avif`
/// name decodes through the heif hook, whose color type this module cannot
/// predict.
fn has_avif_brand(boxes: &[u8]) -> bool {
    const BRANDS: [&[u8]; 3] = [b"avif", b"avis", b"av02"];
    let Some((major, _, rest)) = child_boxes(boxes, 0).and_then(|boxes| boxes.into_iter().next())
    else {
        return false;
    };
    if *major != *b"ftyp" {
        return false;
    }
    let Some((brand, compatible)) = rest.split_at_checked(8) else {
        return false;
    };
    BRANDS.contains(&&brand[..4])
        || compatible
            .as_chunks::<4>()
            .0
            .iter()
            .any(|brand| BRANDS.contains(&brand.as_slice()))
}

/// Whether this is an avif: either its brand names one, or its primary item is
/// coded as AV1/AV2 even under a HEIF brand.
fn avif_coded(boxes: &[u8], meta: &Meta) -> bool {
    has_avif_brand(boxes)
        || crate::formats::isobmff::primary_coding(meta)
            == Some(crate::formats::identify::Format::Avif)
}

/// The colour description a set of item properties states, when one of them is a
/// `colr` box holding `nclx` codes.
///
/// The colour description the sequence header of a coded av1 item states.
///
/// Every avif that states its colour has to state it here, because this is where
/// the codes of the bitstream itself are written; the `colr` box is the
/// container's second telling of the same thing, and a lot of writers leave it
/// out. Only the fields up to `color_config()` are walked, because the sequence
/// header of a still image states nothing past it that this reads.
fn sequence_header_cicp(payload: &[u8]) -> Option<Cicp> {
    let header = sequence_header_payload(payload)?;
    let mut bits = Bits::new(header);
    let seq_profile = bits.bits(3)?;
    let _still_picture = bits.bit()?;
    let reduced = bits.bit()? == 1;
    if !reduced {
        let timing = bits.bit()? == 1;
        if timing {
            bits.skip(32 + 32)?;
            if bits.bit()? == 1 {
                bits.uvlc()?;
            }
        }
        // A sequence header that describes a decoder model keeps a layout this
        // reader does not walk, and its file states its colour in a `colr` box
        // instead. The flag is stated whether or not a timing record is, which
        // is why it is read outside the branch above.
        if bits.bit()? == 1 {
            return None;
        }
        let initial_display_delay = bits.bit()? == 1;
        let count = bits.bits(5)? + 1;
        for _ in 0..count {
            bits.skip(12)?;
            let level = bits.bits(5)?;
            if level > 7 {
                bits.skip(1)?;
            }
            if initial_display_delay && bits.bit()? == 1 {
                bits.skip(4)?;
            }
        }
    } else {
        // A reduced still picture header states one operating point and no tier.
        bits.skip(5)?;
    }
    let width_bits = bits.bits(4)? + 1;
    let height_bits = bits.bits(4)? + 1;
    bits.skip(width_bits + height_bits)?;
    let frame_ids = !reduced && bits.bit()? == 1;
    if frame_ids {
        bits.skip(4 + 3)?;
    }
    bits.skip(1 + 1 + 1)?;
    if !reduced {
        bits.skip(1 + 1 + 1 + 1)?;
        let order_hint = bits.bit()? == 1;
        if order_hint {
            bits.skip(1 + 1)?;
        }
        let chosen = bits.bit()? == 1;
        let screen_content_tools = if chosen { 2 } else { bits.bit()? };
        if screen_content_tools > 0 {
            let chosen = bits.bit()? == 1;
            if !chosen {
                bits.skip(1)?;
            }
        }
        if order_hint {
            bits.skip(3)?;
        }
    }
    bits.skip(1 + 1 + 1)?;

    // color_config(), up to the point every branch has stated its range.
    let high_bitdepth = bits.bit()? == 1;
    let _twelve_bit = seq_profile == 2 && high_bitdepth && bits.bit()? == 1;
    let monochrome = seq_profile != 1 && bits.bit()? == 1;
    let described = bits.bit()? == 1;
    let (primaries, transfer, matrix) = if described {
        (
            u8::try_from(bits.bits(8)?).ok()?,
            u8::try_from(bits.bits(8)?).ok()?,
            u8::try_from(bits.bits(8)?).ok()?,
        )
    } else {
        (UNSPECIFIED, UNSPECIFIED, UNSPECIFIED)
    };
    // The range of a monochrome item is stated here too, and it is the one the
    // frame properties are written from.
    let _monochrome = monochrome;
    let full_range = bits.bit()? == 1;
    Some(Cicp {
        primaries,
        transfer,
        matrix,
        full_range,
    })
}

/// The payload of the first sequence header of a coded av1 item.
///
/// The payload of a still image is a series of open bitstream units, and the
/// sequence header is the one that carries the colour description. A file whose
/// payload holds none states its colour in a `colr` box.
fn sequence_header_payload(payload: &[u8]) -> Option<&[u8]> {
    const SEQUENCE_HEADER: u8 = 1;
    let mut at = 0;
    while at < payload.len() {
        let header = *payload.get(at)?;
        let kind = (header >> 3) & 0x0f;
        let extension = header & 0x04 != 0;
        let has_size = header & 0x02 != 0;
        at += 1;
        if extension {
            at += 1;
        }
        let size = if has_size {
            let (size, consumed) = leb128(payload.get(at..)?)?;
            at += consumed;
            size
        } else {
            payload.len() - at
        };
        let body = payload.get(at..at.checked_add(size)?)?;
        if kind == SEQUENCE_HEADER {
            return Some(body);
        }
        at += size;
    }
    None
}

/// A little endian base 128 number, and how many bytes it took.
fn leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut value = 0usize;
    for (index, byte) in data.iter().enumerate() {
        value = (value << 7) | usize::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            return Some((value, index + 1));
        }
    }
    None
}

/// A reader over the bits of a sequence header, most significant bit first.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    /// One bit.
    fn bit(&mut self) -> Option<u32> {
        let byte = self.data.get(self.at / 8)?;
        let bit = u32::from(*byte >> (7 - self.at % 8)) & 1;
        self.at += 1;
        Some(bit)
    }

    /// `count` bits, as a number.
    fn bits(&mut self, count: u32) -> Option<u32> {
        let mut value = 0;
        for _ in 0..count {
            value = (value << 1) | self.bit()?;
        }
        Some(value)
    }

    /// Skips `count` bits.
    fn skip(&mut self, count: u32) -> Option<()> {
        self.at = self.at.checked_add(usize::try_from(count).ok()?)?;
        (self.at <= self.data.len() * 8).then_some(())
    }

    /// An unsigned variable length code, which av1 writes as a run of zeros, a
    /// one, and that many more bits.
    ///
    /// A run of thirty two zeros or more describes a value no thirty two bit
    /// number holds, so it ends the read rather than shifting past the type.
    fn uvlc(&mut self) -> Option<u32> {
        let mut leading = 0;
        while self.bit()? == 0 {
            leading += 1;
            if leading >= 32 {
                return None;
            }
        }
        if leading == 0 {
            return Some(0);
        }
        Some((1 << leading) - 1 + self.bits(leading)?)
    }
}

/// Reads several byte ranges of an open file and joins them.
///
/// An item written as several extents is one payload split across the
/// container, so joining it is a concatenation in the order `iloc` lists them.
/// Every range is checked against the file before it is read, exactly as a
/// single range is, and the total is checked before anything is allocated.
fn read_ranges(
    file: &mut (impl Read + Seek),
    length: u64,
    ranges: &[Range<usize>],
) -> std::io::Result<Vec<u8>> {
    let total = ranges
        .iter()
        .try_fold(0usize, |total, range| {
            total.checked_add(range.end - range.start)
        })
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "the item is larger than this platform can address",
            )
        })?;
    let mut out = Vec::with_capacity(total);
    for range in ranges {
        out.extend_from_slice(&read_range(&mut *file, length, range.clone())?);
    }
    Ok(out)
}

/// Reads one byte range of an open file.
///
/// The range is checked against the file before the buffer is allocated, so a
/// container that states a length the file does not hold is an error rather than
/// a large allocation.
fn read_range(
    file: &mut (impl Read + Seek),
    length: u64,
    range: Range<usize>,
) -> std::io::Result<Vec<u8>> {
    let end = u64::try_from(range.end).unwrap_or(u64::MAX);
    if end > length {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "the range {}..{} is past the end of the file",
                range.start, range.end
            ),
        ));
    }
    file.seek(SeekFrom::Start(
        u64::try_from(range.start).unwrap_or(u64::MAX),
    ))?;
    let mut buffer = vec![0; range.end.saturating_sub(range.start)];
    file.read_exact(&mut buffer)?;
    Ok(buffer)
}

/// Builds the error a dav1d call reports for one image.
fn decode_error(path: &Path, error: impl std::fmt::Display) -> ImgSeqError {
    image_error("decode", path, error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::isobmff::{
        ALPHA_AUX_TYPES, HEADER_LIMIT, read_iloc, read_ipma, read_sized,
    };

    #[test]
    fn a_grid_states_its_size_exactly_and_its_tile_counts_minus_one() {
        let grid = Grid::read(&[0, 0, 1, 2, 1, 0, 0, 200]).expect("a 16 bit grid");
        assert_eq!((grid.rows, grid.columns), (2, 3));
        assert_eq!((grid.width, grid.height), (256, 200));
    }

    #[test]
    fn grid_fixtures_are_the_size_of_their_source() {
        for name in ["avif-grid.avif", "avif-grid-colour.avif"] {
            let info = image_info_at(&crate::fixture(name), true).expect("the grid is described");
            assert_eq!((info.width, info.height), (256, 256), "{name}");
            decode(&info, Demand::ALL).unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }
    use std::collections::VecDeque;
    use std::io::Cursor;

    use crate::layout::SourceColorType;

    use crate::pixel::alpha_channel;

    fn info(path: &str, format: PixelFormat, color_type: ColorType) -> ImageInfo {
        ImageInfo {
            extra: Default::default(),
            route: None,
            subimage: None,
            source: Source::from_path(path),
            width: 64,
            height: 48,
            color_type,
            original_color_type: SourceColorType::Rgb8,
            has_icc_profile: false,
            icc_profile: None,
            dpi: None,
            has_exif: false,
            exif: None,
            cicp: None,
            chroma_location: None,
            orientation: Orientation::NoTransforms,
            transform: Transform::IDENTITY,
            format,
        }
    }

    /// The item boxes of a container this module wrote itself, whose extents are
    /// the eight bytes at offset zero of the buffer they were read from.
    fn walked(boxes: &[u8]) -> Option<Meta> {
        Meta::read(boxes, boxes.len())
    }

    /// A box whose contents are `payload`.
    fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + payload.len());
        bytes.extend_from_slice(&u32::try_from(8 + payload.len()).unwrap().to_be_bytes());
        bytes.extend_from_slice(kind);
        bytes.extend_from_slice(payload);
        bytes
    }

    fn ispe(width: u32, height: u32) -> Vec<u8> {
        let mut payload = vec![0; 4];
        payload.extend_from_slice(&width.to_be_bytes());
        payload.extend_from_slice(&height.to_be_bytes());
        payload
    }

    /// The coding record of an item whose `av1C` flags byte is `flags`.
    fn av1c(flags: u8) -> Vec<u8> {
        vec![0x81, 0x00, flags, 0]
    }

    /// An `nclx` colour box payload.
    fn nclx(primaries: u8, transfer: u8, matrix: u8, full_range: bool) -> Vec<u8> {
        let mut payload = b"nclx".to_vec();
        for code in [primaries, transfer, matrix] {
            payload.extend_from_slice(&u16::from(code).to_be_bytes());
        }
        payload.push(if full_range { 0x80 } else { 0x00 });
        payload
    }

    /// The properties every fixture in these tests states: a size, a coding
    /// record for 4:2:0 eight bit samples, and bt.601 full range codes.
    fn properties() -> Vec<(&'static [u8; 4], Vec<u8>)> {
        vec![
            (b"ispe", ispe(3, 2)),
            (b"av1C", av1c(0x0c)),
            (b"colr", nclx(1, 13, 6, true)),
        ]
    }

    /// A file type box with `major` as its major brand and `compatible` beside
    /// it.
    fn ftyp(major: &[u8; 4], compatible: &[&[u8; 4]]) -> Vec<u8> {
        let mut payload = major.to_vec();
        payload.extend_from_slice(&0u32.to_be_bytes());
        for brand in compatible {
            payload.extend_from_slice(*brand);
        }
        boxed(b"ftyp", &payload)
    }

    /// The leading boxes of an avif whose primary item is described by
    /// `properties`, with the references and the auxiliary item given.
    ///
    /// Every reference is a `(kind, from, to)` triple of an `iref` box, and
    /// `aux` is the type name of a second item's `auxC` when the container holds
    /// one.
    fn container(
        properties: &[(&[u8; 4], Vec<u8>)],
        references: &[(&[u8; 4], u16, u16)],
        aux: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut ipco = Vec::new();
        for (kind, payload) in properties {
            ipco.extend_from_slice(&boxed(kind, payload));
        }
        let mut ipma = vec![0; 4];
        ipma.extend_from_slice(&u32::from(if aux.is_some() { 2u16 } else { 1u16 }).to_be_bytes());
        ipma.extend_from_slice(&1u16.to_be_bytes());
        ipma.push(u8::try_from(properties.len()).unwrap());
        for index in 1..=properties.len() {
            ipma.push(u8::try_from(index).unwrap() | 0x80);
        }
        if let Some(aux) = aux {
            // The second item's own property, and its association.
            ipco.extend_from_slice(&boxed(b"auxC", aux));
            ipma.extend_from_slice(&2u16.to_be_bytes());
            ipma.push(1);
            ipma.push(u8::try_from(properties.len() + 1).unwrap() | 0x80);
        }
        // Every item is one extent of eight bytes at offset zero, except the one
        // a reference points at, which is not located at all.
        let items = if aux.is_some() { 2 } else { 1 };
        let mut iloc = vec![0, 0, 0, 0, 0x44, 0x40];
        iloc.extend_from_slice(&u16::try_from(items).unwrap().to_be_bytes());
        for item in 1..=items {
            iloc.extend_from_slice(&u16::try_from(item).unwrap().to_be_bytes());
            iloc.extend_from_slice(&0u16.to_be_bytes());
            iloc.extend_from_slice(&0u32.to_be_bytes());
            iloc.extend_from_slice(&1u16.to_be_bytes());
            iloc.extend_from_slice(&0u32.to_be_bytes());
            iloc.extend_from_slice(&8u32.to_be_bytes());
        }
        let mut meta = vec![0; 4];
        meta.extend_from_slice(&boxed(b"pitm", &[0, 0, 0, 0, 0, 1]));
        if !references.is_empty() {
            let mut body = vec![0; 4];
            for (kind, from, to) in references {
                let mut reference = Vec::new();
                reference.extend_from_slice(&from.to_be_bytes());
                reference.extend_from_slice(&1u16.to_be_bytes());
                reference.extend_from_slice(&to.to_be_bytes());
                body.extend_from_slice(&boxed(kind, &reference));
            }
            meta.extend_from_slice(&boxed(b"iref", &body));
        }
        meta.extend_from_slice(&boxed(
            b"iprp",
            &[boxed(b"ipco", &ipco), boxed(b"ipma", &ipma)].concat(),
        ));
        meta.extend_from_slice(&boxed(b"iloc", &iloc));
        // An item data box, which is what an extent of construction method one
        // is an offset into.
        meta.extend_from_slice(&boxed(b"idat", &[0xAB; 16]));
        let mut file = ftyp(b"avif", &[b"mif1", b"miaf"]);
        file.extend_from_slice(&boxed(b"meta", &meta));
        file
    }

    /// A writer of the bits of a sequence header.
    struct Header {
        bits: Vec<bool>,
    }

    impl Header {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }

        fn put(&mut self, value: u32, count: usize) -> &mut Self {
            for shift in (0..count).rev() {
                self.bits.push((value >> shift) & 1 == 1);
            }
            self
        }

        fn bytes(&self) -> Vec<u8> {
            let mut bytes = vec![0; self.bits.len().div_ceil(8)];
            for (index, bit) in self.bits.iter().enumerate() {
                if *bit {
                    bytes[index / 8] |= 0x80 >> (index % 8);
                }
            }
            bytes
        }
    }

    /// The bits up to `color_config()` of a still picture header of the reduced
    /// shape, three samples wide, two tall, with the ten bit colour codes
    /// `described` states.
    fn reduced_header(described: bool) -> Vec<u8> {
        let mut header = Header::new();
        header.put(0, 3); // seq_profile
        header.put(1, 1); // still_picture
        header.put(1, 1); // reduced_still_picture_header
        header.put(0, 5); // operating_points_cnt_minus_1
        header.put(3, 4).put(3, 4); // frame width and height bits
        header.put(2, 4).put(1, 4); // three wide, two tall
        header.put(0, 1).put(0, 1).put(0, 1); // superblock, filter intra, edge
        header.put(0, 1).put(1, 1).put(1, 1); // superres, cdef, restoration
        header.put(1, 1); // high_bitdepth
        header.put(0, 1); // monochrome
        header.put(u32::from(described), 1);
        if described {
            header.put(1, 8).put(13, 8).put(6, 8);
        }
        header.put(1, 1); // color_range
        header.bytes()
    }

    /// The bits up to `color_config()` of a header of the longer shape, with a
    /// timing record absent, one operating point, frame ids, an order hint and
    /// screen content tools, and limited range codes.
    fn longer_header() -> Vec<u8> {
        let mut header = Header::new();
        header.put(0, 3).put(1, 1).put(0, 1); // profile, still picture, not reduced
        header.put(0, 1); // timing_info_present_flag
        header.put(0, 1); // decoder_model_info_present_flag
        header.put(1, 1); // initial_display_delay_present_flag
        header.put(0, 5); // operating_points_cnt_minus_1
        header.put(0, 12); // operating_point_idc
        header.put(8, 5).put(0, 1); // seq_level_idx, which is past seven
        header.put(1, 1).put(2, 4); // initial display delay
        header.put(3, 4).put(3, 4);
        header.put(2, 4).put(1, 4); // three wide, two tall
        header.put(1, 1); // frame_id_numbers_present_flag
        header.put(0, 4).put(0, 3); // the two frame id lengths
        header.put(0, 1).put(0, 1).put(0, 1); // superblock, filter intra, edge
        header.put(0, 1).put(0, 1).put(0, 1).put(0, 1); // the four compound tools
        header.put(1, 1); // enable_order_hint
        header.put(0, 1).put(0, 1); // joint compound, ref frame mvs
        header.put(1, 1); // seq_choose_screen_content_tools
        header.put(0, 1); // seq_choose_integer_mv
        header.put(0, 1); // seq_force_integer_mv, which a chosen zero states too
        header.put(2, 3); // order_hint_bits_minus_1
        header.put(0, 1).put(1, 1).put(1, 1); // superres, cdef, restoration
        header.put(1, 1); // high_bitdepth
        header.put(0, 1); // monochrome
        header.put(1, 1); // color_description_present_flag
        header.put(1, 8).put(13, 8).put(6, 8);
        header.put(0, 1); // color_range
        header.bytes()
    }

    /// The payload of an item that starts with one sequence header box.
    fn with_sequence_header(header: &[u8]) -> Vec<u8> {
        let mut payload = vec![(1 << 3) | 0x02];
        payload.push(u8::try_from(header.len()).unwrap());
        payload.extend_from_slice(header);
        payload
    }

    /// Whether the tree routes a path to this module.
    ///
    /// `handles` was a second copy of that answer, one for the probe and one for
    /// the decode, and [`identify::route`] is what answers both now.
    fn claimed(path: &Path) -> bool {
        crate::formats::identify::route(path) == Some(crate::formats::identify::Format::Avif)
    }

    /// Every `.avif` is this module's, whatever the probe made of its samples:
    /// this module is the one that knows which library reads each container.
    #[test]
    fn an_avif_container_routes_to_this_module() {
        for path in ["a.avif", "a.AVIF", "a.AvIf"] {
            assert!(claimed(Path::new(path)), "{path}");
        }
        // Another container is not, and neither is a name that only looks like
        // one.
        assert!(!claimed(Path::new("a.heic")));
        assert!(!claimed(Path::new("a.png")));
        assert!(!claimed(Path::new("a.avifx")));
        assert!(!claimed(Path::new("d")));
    }

    #[test]
    fn the_subsampling_of_a_coding_record_maps_onto_a_format() {
        assert_eq!(yuv_format(2, 8), Some(PixelFormat::Yuv420P8));
        assert_eq!(yuv_format(1, 8), Some(PixelFormat::Yuv422P8));
        assert_eq!(yuv_format(0, 8), Some(PixelFormat::Yuv444P8));
        assert_eq!(yuv_format(2, 10), Some(PixelFormat::Yuv420P10));
        assert_eq!(yuv_format(1, 10), Some(PixelFormat::Yuv422P10));
        assert_eq!(yuv_format(0, 10), Some(PixelFormat::Yuv444P10));
        assert_eq!(yuv_format(0, 12), Some(PixelFormat::Yuv444P12));
        assert_eq!(yuv_format(2, 12), Some(PixelFormat::Yuv420P12));
        assert_eq!(yuv_format(1, 12), Some(PixelFormat::Yuv422P12));
        // A layout and a depth with no format of their own keep the decoder
        // that has one.
        assert_eq!(yuv_format(2, 16), None);
        assert_eq!(yuv_format(0, 16), None);
    }

    #[test]
    fn a_coding_record_states_its_depth() {
        assert_eq!(av1_bit_depth(0x0c), 8);
        assert_eq!(av1_bit_depth(0x4c), 10);
        assert_eq!(av1_bit_depth(0x6c), 12);
        // Samples are only twelve bit with the high bit depth flag, which is
        // what the specification requires of the second flag.
        assert_eq!(av1_bit_depth(0x2c), 8);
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
    fn a_sequence_header_states_the_colour_of_the_bitstream() {
        let payload = with_sequence_header(&reduced_header(true));
        assert_eq!(
            sequence_header_cicp(&payload),
            Some(Cicp {
                primaries: 1,
                transfer: 13,
                matrix: 6,
                full_range: true,
            })
        );
    }

    #[test]
    fn a_sequence_header_of_the_longer_shape_is_read_too() {
        let payload = with_sequence_header(&longer_header());
        assert_eq!(
            sequence_header_cicp(&payload),
            Some(Cicp {
                primaries: 1,
                transfer: 13,
                matrix: 6,
                full_range: false,
            })
        );
    }

    #[test]
    fn a_sequence_header_without_colour_codes_states_none() {
        let payload = with_sequence_header(&reduced_header(false));
        assert_eq!(
            sequence_header_cicp(&payload),
            Some(Cicp {
                primaries: UNSPECIFIED,
                transfer: UNSPECIFIED,
                matrix: UNSPECIFIED,
                full_range: true,
            })
        );
    }

    #[test]
    fn a_payload_without_a_sequence_header_states_nothing() {
        // A temporal delimiter and nothing else, which is what the payload of a
        // file that states its colour in a `colr` box looks like.
        assert_eq!(sequence_header_cicp(&[0x12, 0x00]), None);
        assert_eq!(sequence_header_cicp(&[]), None);
    }

    #[test]
    fn a_file_type_without_the_avif_brand_is_left_alone() {
        assert!(has_avif_brand(&container(&properties(), &[], None)));
        // The major brand may be another one, as long as the file lists an avif
        // brand among the compatible ones.
        let mut listed = ftyp(b"mif1", &[b"mif1", b"avif"]);
        listed.extend_from_slice(&boxed(b"meta", &[0; 4]));
        assert!(has_avif_brand(&listed));
        let mut heic = ftyp(b"heic", &[b"heic", b"mif1"]);
        heic.extend_from_slice(&boxed(b"meta", &[0; 4]));
        assert!(!has_avif_brand(&heic));
        assert!(!has_avif_brand(&boxed(b"mdat", &[0; 8])));
    }

    #[test]
    fn the_item_boxes_describe_the_primary_item() {
        let boxes = container(&properties(), &[], None);
        let meta = walked(&boxes).expect("the container is walked");
        assert_eq!(meta.primary, 1);
        assert!(!meta.has_alpha());
        assert!(!meta.is_grid());
        let properties = meta.primary_properties().expect("the item has properties");
        let header = AvifHeader::read(&properties).expect("the properties describe it");
        assert_eq!((header.width, header.height), (3, 2));
        assert_eq!(header.depth, 8);
        assert_eq!(header.chroma, 2);
        assert!(!header.monochrome);
        assert_eq!(
            header.cicp,
            Some(Cicp {
                primaries: 1,
                transfer: 13,
                matrix: 6,
                full_range: true,
            })
        );
        // The property list is associated from one, not from zero.
        assert_eq!(
            properties
                .iter()
                .map(|property| std::str::from_utf8(property.kind).unwrap())
                .collect::<Vec<_>>(),
            ["ispe", "av1C", "colr"]
        );
        assert_eq!(
            meta.primary_ranges(usize::MAX).expect("located"),
            std::iter::once(0..8).collect::<Vec<_>>()
        );
    }

    #[test]
    fn an_auxiliary_item_that_names_alpha_describes_its_own_data() {
        let boxes = container(&properties(), &[(b"auxl", 2, 1)], Some(ALPHA_AUX_TYPES[0]));
        let meta = walked(&boxes).expect("the container is walked");
        assert!(meta.has_alpha());
        assert_eq!(
            meta.alpha_ranges(usize::MAX).expect("located"),
            Some(std::iter::once(0..8).collect())
        );
    }

    #[test]
    fn an_auxiliary_item_that_does_not_name_alpha_is_not_one() {
        let boxes = container(
            &properties(),
            &[(b"auxl", 2, 1)],
            Some(b"urn:mpeg:mpegB:cicp:systems:auxiliary:depth\0"),
        );
        let meta = walked(&boxes).expect("the container is walked");
        assert!(!meta.has_alpha());
        assert_eq!(
            meta.alpha_ranges(usize::MAX).expect("nothing to locate"),
            None
        );
    }

    #[test]
    fn a_grid_of_tiles_is_not_the_picture_itself() {
        let boxes = container(&properties(), &[(b"dimg", 1, 2)], None);
        let meta = walked(&boxes).expect("the container is walked");
        assert!(meta.is_grid());
        assert_eq!(meta.tiles, [2], "the reference names the tile");
    }

    #[test]
    fn an_item_split_over_several_extents_is_read_as_the_join() {
        let boxes = container(&properties(), &[], None);
        let mut meta = walked(&boxes).expect("the container is walked");
        let (item, method, ranges) = meta.extents.pop().expect("one item");
        assert_eq!((item, method), (1, 0));
        // The same extent twice, which is what the join reads twice.
        meta.extents.push((1, 0, vec![ranges[0], ranges[0]]));
        let both = meta
            .primary_ranges(usize::MAX)
            .expect("the extents are located");
        assert_eq!(both, vec![ranges[0].0..ranges[0].0 + ranges[0].1; 2]);
        // And the budget bounds the joined payload, not each extent.
        let capped = meta.primary_ranges(4).expect("the extents are located");
        let total: usize = capped.iter().map(|range| range.end - range.start).sum();
        assert_eq!(total, 4, "the limit bounds the join");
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

    /// A run of thirty two zeros describes a value no thirty two bit number
    /// holds, and the shift that would build it is what this ends.
    #[test]
    fn a_variable_length_code_that_does_not_fit_is_not_read() {
        let mut bits = Bits::new(&[0, 0, 0, 0, 0x80]);
        assert_eq!(bits.uvlc(), None);
        // Thirty one zeros, the one that ends the run, and thirty one more
        // bits: the largest value the code can state.
        let mut bits = Bits::new(&[0, 0, 0, 0x01, 0xFF, 0xFF, 0xFF, 0xFE]);
        assert_eq!(bits.uvlc(), Some(u32::MAX - 1));
    }

    /// An extent the file does not reach is refused before it is handed out,
    /// because the caller allocates it: an offset the file does not have and a
    /// length that overflows an address are both errors rather than a large
    /// allocation or a panic.
    #[test]
    fn an_extent_past_the_end_of_the_file_is_refused() {
        let boxes = container(&properties(), &[], None);
        let mut meta = walked(&boxes).expect("the container is walked");
        meta.extents = vec![(1, 0, vec![(boxes.len() - 4, 8)])];
        let error = meta
            .primary_ranges(usize::MAX)
            .expect_err("the extent is past the end of the file");
        assert!(
            error.to_string().contains("past the end of the file"),
            "{error}"
        );

        meta.extents = vec![(1, 0, vec![(usize::MAX - 3, 8)])];
        let error = meta
            .primary_ranges(usize::MAX)
            .expect_err("the extent leaves the address space");
        assert!(
            error.to_string().contains("past the end of the file"),
            "{error}"
        );
    }

    /// An extent written into the item data box is an offset into that box, so
    /// it has to stay inside it rather than merely inside the file.
    #[test]
    fn an_extent_written_into_the_item_data_box_stays_inside_it() {
        let boxes = container(&properties(), &[], None);
        let mut meta = walked(&boxes).expect("the container is walked");
        let idat = meta.idat.clone().expect("the container holds one");
        meta.extents = vec![(1, 1, vec![(0, idat.len())])];
        assert_eq!(
            meta.primary_ranges(usize::MAX).expect("located"),
            vec![idat.clone()]
        );

        meta.extents = vec![(1, 1, vec![(0, idat.len() + 1)])];
        let error = meta
            .primary_ranges(usize::MAX)
            .expect_err("the extent leaves the item data box");
        assert!(
            error
                .to_string()
                .contains("past the end of the item data box"),
            "{error}"
        );

        // And a construction method one item in a container without the box it
        // is written into is not located at all.
        meta.idat = None;
        let error = meta
            .primary_ranges(usize::MAX)
            .expect_err("the container has no item data box");
        assert!(error.to_string().contains("no idat box"), "{error}");
    }

    /// The buffer a range is read into is allocated from the range, so the range
    /// is checked against the file before it is allocated rather than by the
    /// read that fills it.
    #[test]
    fn a_range_past_the_end_of_a_file_is_not_allocated() {
        let path = &crate::fixture("avif-yuv420p.avif");
        let mut file = Source::from_path(path)
            .open_reader()
            .expect("the fixture opens");
        let length = file_length(&mut file).expect("the fixture has a length");
        let error = read_range(&mut file, length as u64, 0..usize::MAX)
            .expect_err("the range is past the end");
        assert!(
            error.to_string().contains("past the end of the file"),
            "{error}"
        );
        assert_eq!(
            read_range(&mut file, length as u64, 0..4).expect("the file holds it"),
            b"\0\0\0\x20"
        );
        assert!(length > 4);
    }

    /// A container this reader cannot decode is not described as the yuv its
    /// samples are: a grid of tiles, an item in several extents and a
    /// A grid this reader cannot join and a construction method it does not
    /// follow are both not native, and a probe that promised a frame this module
    /// would refuse to produce would be describing a file it cannot read. An
    /// item in several extents is joined here, so it is native.
    #[test]
    fn a_container_this_reader_cannot_decode_is_not_native() {
        let grid = container(&properties(), &[(b"dimg", 1, 2)], None);
        let meta = walked(&grid).expect("the container is walked");
        assert!(meta.is_grid());
        assert!(
            meta.native_eligible(),
            "the grid item is located; joining one is `tiled`'s question"
        );
        // The tile this container implies has no properties of its own, so this
        // reader will not join the grid.
        assert!(meta.tiled(&meta.tiles, &[0, 0, 0, 0, 0, 0, 0, 0]).is_none());

        let boxes = container(&properties(), &[], None);
        let mut meta = walked(&boxes).expect("the container is walked");
        assert!(meta.native_eligible(), "one item in one extent");
        let (item, method, ranges) = meta.extents.pop().expect("one item");
        assert_eq!((item, method), (1, 0));

        // An item in two extents is joined here, so it is this reader's.
        meta.extents.push((1, 0, vec![ranges[0], ranges[0]]));
        assert!(meta.native_eligible(), "an item in two extents");
        meta.extents.pop();

        meta.extents.push((1, 2, vec![ranges[0]]));
        assert!(!meta.native_eligible(), "another construction method");
        meta.extents.pop();

        meta.extents.push((1, 0, vec![(usize::MAX - 3, 8)]));
        assert!(
            !meta.native_eligible(),
            "an extent past the end of the file"
        );
    }

    /// The committed fixture is the yuv one with its item cut into two extents.
    ///
    /// The extents are joined here, so the fixture is this reader's and comes out
    /// as the yuv its samples are: the same picture, through the same decoder, as
    /// the file it was cut from. Before the join it was described as the r,g,b the
    /// `image` decoder produces and handed to that decoder.
    #[test]
    fn a_split_item_fixture_is_read_as_the_yuv_it_holds() {
        let path = &crate::fixture("avif-split-extents.avif");
        let info = crate::decoder::probe(path, true, false).expect("the container describes it");
        assert_eq!((info.width, info.height), (64, 48));
        assert_eq!(info.format, PixelFormat::Yuv420P8);
        assert!(claimed(path), "the extents are joined here");
        let decoded =
            crate::decoder::decode(&info, Demand::ALL).expect("the decoder joins the extents");
        // The reader hands out its own planes now, so the picture is the yuv the
        // container states rather than one interleaved buffer.
        let Pixels::Planar { planes, .. } = decoded.pixels else {
            panic!("the direct reader hands out its own planes");
        };
        assert_eq!(planes.len(), 3);
        assert_eq!(planes[0].len(), 64 * 48, "the luma plane is the page");
        assert_eq!(planes[1].len(), 32 * 24, "and the chroma is subsampled");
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

    #[test]
    fn a_colour_fixture_is_probed_as_the_yuv_it_holds() {
        for (name, format, color_type) in [
            ("avif-yuv420p.avif", PixelFormat::Yuv420P8, ColorType::Rgb8),
            ("avif-yuv422p.avif", PixelFormat::Yuv422P8, ColorType::Rgb8),
            (
                "avif-yuv444p10.avif",
                PixelFormat::Yuv444P10,
                ColorType::Rgb16,
            ),
        ] {
            let path = crate::fixture(name);
            let info = image_info_at(&path, true).expect("the container describes it");
            assert_eq!(info.format, format, "{name}");
            assert_eq!(info.color_type, color_type, "{name}");
            assert!(claimed(&path), "{name}");
            // The codes of the bitstream, which no `colr` box repeats here.
            assert_eq!(
                info.cicp,
                Some(Cicp {
                    primaries: 1,
                    transfer: 13,
                    matrix: 6,
                    full_range: true,
                }),
                "{name}"
            );
            assert!(!info.has_icc_profile, "{name}");
            // Every one of them states a chroma sample position of zero, which
            // is the code for "unknown".
            assert_eq!(info.chroma_location, None, "{name}");
            assert_eq!(info.transform, Transform::IDENTITY, "{name}");
        }
    }

    /// A twelve bit subsampled page is the yuv planes it holds, at the depth and
    /// the sampling the container states.
    ///
    /// The two fixtures are encoded from the y4m sources
    /// `tests/make-alpha-fixtures.py` writes, which is the only `avifenc` input
    /// that is already yuv: a png would be converted, so the planes would be the
    /// encoder's arithmetic rather than ones the fixture states. `-q 100` is
    /// libavif's lossless setting, so the samples come back exactly as written,
    /// which is what lets this pin them -- and what says a twelve bit sample
    /// arrives at twelve bits rather than left aligned in a sixteen bit word.
    #[test]
    fn a_twelve_bit_subsampled_page_is_handed_out_as_its_own_planes() {
        // The luma runs 0..47 along the row and the two chroma planes are 100 and
        // 300 alternating, so a plane that was swapped, shifted or subsampled the
        // wrong way is a different picture.
        let luma: Vec<u16> = (0..48).collect();
        let chroma = |offset: u16, width: usize, count: usize| -> Vec<u16> {
            (0..count)
                .map(|at| offset + 100 * (((at % width) + (at / width)) % 2) as u16)
                .collect()
        };
        for (name, format, chroma_size) in [
            ("avif-yuv420p12.avif", PixelFormat::Yuv420P12, (4, 3)),
            ("avif-yuv422p12.avif", PixelFormat::Yuv422P12, (4, 6)),
        ] {
            let path = crate::fixture(name);
            let info = image_info_at(&path, true).expect("the container describes it");
            assert_eq!((info.width, info.height), (8, 6), "{name}");
            assert_eq!(info.format, format, "{name}");
            assert_eq!(info.color_type, ColorType::Rgb16, "{name}");
            assert_eq!(
                info.cicp,
                Some(Cicp {
                    primaries: 1,
                    transfer: 13,
                    matrix: 6,
                    full_range: false,
                }),
                "{name}"
            );

            let decoded = decode(&info, Demand::ALL).expect("the item is decoded");
            let Pixels::Planar { planes, alpha } = decoded.pixels else {
                panic!("a yuv page is handed out as planes");
            };
            assert!(alpha.is_none(), "{name}");
            assert_eq!(planes.len(), 3, "{name}");
            // The planes are the sizes the format implies, which for a
            // subsampled one is half the picture rounded up.
            let (chroma_width, chroma_height) = chroma_size;
            assert_eq!(
                planes.iter().map(Vec::len).collect::<Vec<_>>(),
                vec![
                    8 * 6 * 2,
                    chroma_width * chroma_height * 2,
                    chroma_width * chroma_height * 2
                ],
                "{name}"
            );
            let samples = |plane: &[u8]| -> Vec<u16> {
                plane
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|bytes| u16::from_ne_bytes(*bytes))
                    .collect()
            };
            assert_eq!(samples(&planes[0]), luma, "{name}: the luma plane");
            assert_eq!(
                samples(&planes[1]),
                chroma(100, chroma_width, chroma_width * chroma_height),
                "{name}: the first chroma plane"
            );
            assert_eq!(
                samples(&planes[2]),
                chroma(300, chroma_width, chroma_width * chroma_height),
                "{name}: the second chroma plane"
            );
        }
    }

    #[test]
    fn a_yuv_fixture_with_an_alpha_item_is_probed_as_the_page_and_its_alpha() {
        let path = &crate::fixture("alpha-yuv420p.avif");
        let info = image_info_at(path, true).expect("the container describes it");
        assert_eq!((info.width, info.height), (4, 4));
        assert_eq!(info.format, PixelFormat::Yuv420P8);
        assert_eq!(info.color_type, ColorType::Rgba8);
        assert!(claimed(path));
        assert_eq!(alpha_channel(info.color_type), Some(3));
        // The alpha item is decoded into the gray format of the same depth.
        assert_eq!(info.format.alpha_format(), PixelFormat::Gray8);
    }

    #[test]
    fn a_fixture_that_states_the_identity_keeps_the_rgb_it_holds() {
        // Both of these state bt.2020 primaries with the identity matrix, whose
        // samples are r,g,b, so neither is handed out as yuv.
        for name in ["cicp-rgb8.avif", "alpha-rgba8.avif"] {
            let path = crate::fixture(name);
            let info = image_info_at(&path, true).expect("the container describes it");
            assert_eq!(info.format, PixelFormat::Rgb8, "{name}");
            // This module claims the file either way and hands it to libheif,
            // which reads the r,g,b planes; the hand-off has to produce the
            // picture. That it is the same picture the `image` decoder read is
            // `heif`'s own test, which compares the planes of every r,g,b
            // container the two decoders can both read.
            assert!(claimed(&path), "{name}");
            let decoded =
                decode(&info, Demand::ALL).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(decoded.format, PixelFormat::Rgb8, "{name}");
            // The colour of the container is still stated for a file that keeps
            // the r,g,b path.
            let (primaries, transfer) = if name.starts_with("cicp") {
                (9, 18)
            } else {
                (1, 13)
            };
            assert_eq!(
                info.cicp
                    .map(|cicp| (cicp.primaries, cicp.transfer, cicp.matrix)),
                Some((primaries, transfer, 0)),
                "{name}"
            );
        }
    }

    #[test]
    fn a_monochrome_fixture_keeps_its_gray_format() {
        let path = &crate::fixture("mono-alpha.avif");
        let info = image_info_at(path, true).expect("the container describes it");
        assert_eq!(info.format, PixelFormat::Gray8);
        // The item holds one sample per pixel plus an alpha plane, which is
        // what libheif reports for it: `La8`, not the `Rgba8` the `image`
        // decoder named. That decoder's avif hook always reported four channels
        // whatever the file held, so a one plane picture with alpha arrived
        // spelled as r,g,b,a. This is the property change the migration to
        // libheif brings, and it is written down in CHANGELOG.md.
        assert_eq!(info.color_type, ColorType::La8);
        assert_eq!(info.original_color_type, SourceColorType::La8);
        assert_eq!(alpha_channel(info.color_type), Some(1));
        // This module claims it and hands it to libheif, which reads the one
        // plane and its alpha; the hand-off has to be the same picture.
        assert!(claimed(path));
        let decoded = decode(&info, Demand::ALL).expect("libheif reads it");
        assert_eq!(decoded.format, PixelFormat::Gray8);
        let Pixels::Planar { alpha, .. } = &decoded.pixels else {
            panic!("libheif hands out planes");
        };
        assert!(alpha.is_some(), "the alpha plane came too");
    }

    #[test]
    fn another_container_is_not_described_here() {
        assert!(image_info_at(&crate::fixture("alpha-rgba8.heic"), true).is_none());
        assert!(image_info_at(&crate::fixture("alpha-rgba8.jxl"), true).is_none());
        assert!(image_info_at(&crate::fixture("nowhere.avif"), true).is_none());
    }

    #[test]
    fn a_probed_fixture_decodes_into_the_planes_its_format_describes() {
        let path = &crate::fixture("avif-yuv420p.avif");
        let info = image_info_at(path, true).expect("the container describes it");
        let decoded = decode(&info, Demand::ALL).expect("the item is decoded");
        let Pixels::Planar { planes, alpha } = decoded.pixels else {
            panic!("a yuv page is handed out as planes");
        };
        assert_eq!(decoded.format, PixelFormat::Yuv420P8);
        assert_eq!(
            planes.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![64 * 48, 32 * 24, 32 * 24]
        );
        // The fixture has no alpha item, and the first sample of the page is not
        // zero, so a plane that was never written shows up here.
        assert!(alpha.is_none());
        assert_ne!(planes[0][0], 0);
    }

    #[test]
    fn the_planes_of_an_alpha_fixture_are_the_ones_its_source_holds() {
        let path = &crate::fixture("alpha-yuv420p.avif");
        let info = image_info_at(path, true).expect("the container describes it");
        let decoded = decode(&info, Demand::ALL).expect("the item is decoded");
        let Pixels::Planar { planes, alpha } = decoded.pixels else {
            panic!("a yuv page is handed out as planes");
        };
        assert_eq!(decoded.format, PixelFormat::Yuv420P8);
        // The source is neutral, so its four rows are the whole luma plane and
        // both chroma planes are the midpoint.
        assert_eq!(
            planes[0],
            [
                0, 0, 0, 0, 72, 72, 72, 72, 144, 144, 144, 144, 216, 216, 216, 216
            ]
        );
        assert_eq!(planes[1], [128, 128, 128, 128]);
        assert_eq!(planes[2], [128, 128, 128, 128]);
        // Its alpha is one step per column, which the encoder writes losslessly.
        assert_eq!(
            alpha.expect("the container holds an alpha item"),
            [
                0, 85, 170, 255, 0, 85, 170, 255, 0, 85, 170, 255, 0, 85, 170, 255
            ]
        );
    }

    /// A call that hands out no alpha clip does not read the alpha item, which is
    /// a coded item of its own, and its colour planes are the ones the same file
    /// gives a call that does want it.
    #[test]
    fn a_colour_only_decode_does_not_read_the_alpha_item() {
        let path = &crate::fixture("alpha-yuv420p.avif");
        let info = image_info_at(path, true).expect("the container describes it");
        let wanted = decode(&info, Demand::ALL).expect("the item is decoded");
        let Pixels::Planar {
            planes: wanted_planes,
            alpha: Some(wanted_alpha),
        } = wanted.pixels
        else {
            panic!("the container holds an alpha item");
        };

        let colour_only = decode(&info, Demand::COLOR).expect("the item is decoded");
        let Pixels::Planar { planes, alpha } = colour_only.pixels else {
            panic!("a yuv page is handed out as planes");
        };
        assert!(alpha.is_none(), "the alpha plane was not asked for");
        assert_eq!(planes, wanted_planes, "the colour planes are the same");
        // And the alpha it did not read is the one the other decode produced.
        assert_eq!(wanted_alpha.len(), 16);
    }

    /// The decision the demand makes, on the committed fixture: a colour-only
    /// read of a file whose alpha item holds no picture reads it, and a read that
    /// hands out the alpha clip still fails on that item.
    #[test]
    fn a_colour_only_decode_reads_a_file_whose_alpha_item_is_broken() {
        let path = &crate::fixture("avif-broken-alpha.avif");
        let info = image_info_at(path, true).expect("the container describes it");
        assert_eq!((info.width, info.height), (64, 48));
        assert_eq!(info.format, PixelFormat::Yuv420P8);
        // The file states an alpha item, so the colour type says it has one.
        assert_eq!(alpha_channel(info.color_type), Some(3));

        let colour_only = decode(&info, Demand::COLOR).expect("the colour item is decoded");
        let Pixels::Planar { planes, alpha } = colour_only.pixels else {
            panic!("a yuv page is handed out as planes");
        };
        assert!(alpha.is_none());
        // The same picture the file this one was cut from holds, which is the
        // check that the colour item is the one that was copied in.
        let source = &crate::fixture("avif-yuv420p.avif");
        let source_info = image_info_at(source, true).expect("the container describes it");
        let Pixels::Planar {
            planes: source_planes,
            ..
        } = decode(&source_info, Demand::COLOR)
            .expect("the item is decoded")
            .pixels
        else {
            panic!("a yuv page is handed out as planes");
        };
        assert_eq!(planes, source_planes);

        let error = decode(&info, Demand::ALL).expect_err("the alpha item holds no picture");
        assert!(
            error.to_string().contains("the item holds no picture"),
            "{error}"
        );
    }

    /// A decoder whose answers are written out in advance, so the loop that
    /// decides an item holds no picture can be driven without a coded item.
    ///
    /// A call the script does not describe panics: a loop that asked for more
    /// than the case allows would otherwise spin, and a test that hangs is a
    /// worse failure than one that panics.
    struct Scripted {
        initial: Submission,
        pictures: VecDeque<std::result::Result<u8, dav1d::Error>>,
        submissions: VecDeque<std::result::Result<Submission, dav1d::Error>>,
    }

    impl Scripted {
        fn new(
            initial: Submission,
            pictures: impl IntoIterator<Item = std::result::Result<u8, dav1d::Error>>,
            submissions: impl IntoIterator<Item = std::result::Result<Submission, dav1d::Error>>,
        ) -> Self {
            Self {
                initial,
                pictures: pictures.into_iter().collect(),
                submissions: submissions.into_iter().collect(),
            }
        }

        /// Runs the loop over a scripted decoder and reports what it answered.
        fn run(&mut self) -> Result<u8> {
            take_picture(self, b"item", Path::new("scripted.avif"))
        }
    }

    impl ItemDecoder for Scripted {
        type Picture = u8;

        fn submit(&mut self, _coded: &[u8]) -> std::result::Result<Submission, dav1d::Error> {
            Ok(self.initial)
        }

        fn next_picture(&mut self) -> std::result::Result<u8, dav1d::Error> {
            self.pictures
                .pop_front()
                .expect("the loop asked for a picture the case does not describe")
        }

        fn submit_pending(&mut self) -> std::result::Result<Submission, dav1d::Error> {
            self.submissions
                .pop_front()
                .expect("the loop submitted pending input the case does not describe")
        }
    }

    #[test]
    fn a_picture_that_is_ready_is_handed_back() {
        let mut decoder = Scripted::new(Submission::Complete, [Ok(7)], []);
        assert_eq!(decoder.run().expect("the picture is handed back"), 7);
    }

    #[test]
    fn input_the_decoder_kept_is_submitted_again_before_the_picture() {
        // The decoder takes part of the item and has nothing to hand over until
        // it has been drained, and only then produces the picture: the initial
        // backpressure the loop has to drain and resubmit.
        let mut decoder = Scripted::new(
            Submission::Pending,
            [Err(dav1d::Error::Again), Ok(9)],
            [Ok(Submission::Complete)],
        );
        assert_eq!(decoder.run().expect("the picture is handed back"), 9);
    }

    #[test]
    fn an_item_that_holds_no_picture_is_an_error() {
        // The decoder has all of the item and answers that it has no picture.
        // The script has a second `Again` to spare: asking a third time is not
        // how the loop decides, so it must not ask.
        let mut decoder = Scripted::new(
            Submission::Complete,
            [Err(dav1d::Error::Again), Err(dav1d::Error::Again)],
            [],
        );
        let error = decoder
            .run()
            .expect_err("an item without a picture is an error");
        assert!(
            error.to_string().contains("the item holds no picture"),
            "{error}"
        );
        assert_eq!(
            decoder.pictures.len(),
            1,
            "the loop asked for a second picture"
        );
    }

    #[test]
    fn a_decoder_that_stops_making_progress_is_an_error() {
        // It refuses input while reporting that it has no output to drain, so
        // neither direction can move and no further call would help.
        let mut decoder = Scripted::new(
            Submission::Pending,
            [Err(dav1d::Error::Again)],
            [Ok(Submission::Pending)],
        );
        let error = decoder
            .run()
            .expect_err("a decoder that cannot progress is an error");
        assert!(
            error.to_string().contains("stopped making progress"),
            "{error}"
        );
    }

    #[test]
    fn a_decode_error_is_reported_as_it_is() {
        let mut decoder = Scripted::new(
            Submission::Complete,
            [Err(dav1d::Error::UnsupportedBitstream)],
            [],
        );
        let error = decoder.run().expect_err("a decoder error is an error");
        assert!(
            error.to_string().contains("Unsupported bitstream"),
            "{error}"
        );
    }

    /// The coded payload of an avif fixture, as the decoder is handed it.
    fn fixture_payload(path: &Path) -> Vec<u8> {
        let mut file = Source::from_path(path)
            .open_reader()
            .expect("the fixture opens");
        let file_len = file_length(&mut file).expect("the fixture has a length");
        let boxes = leading_boxes(&mut file).expect("the boxes are read");
        let meta = Meta::read(&boxes, file_len).expect("the item boxes are walked");
        read_ranges(
            &mut file,
            file_len as u64,
            &meta.primary_ranges(usize::MAX).expect("located"),
        )
        .expect("the item is read")
    }

    /// A coded payload cut down to its sequence header, which states an image
    /// without coding a frame of it.
    fn sequence_header_only(coded: &[u8]) -> Vec<u8> {
        let body = sequence_header_payload(coded).expect("the fixture states a sequence header");
        let start = body.as_ptr() as usize - coded.as_ptr() as usize;
        coded[..start + body.len()].to_vec()
    }

    /// The shapes of item that hold no frame, which is what used to make this
    /// loop run forever: the decoder answers `Again` and no further call changes
    /// its mind.
    ///
    /// These drive the real decoder rather than the scripted one, so a change
    /// that ends the loop on a condition dav1d does not actually produce shows
    /// up here. `tests/readalpha.vpy` asks the same question of the committed
    /// fixture in a child process with a timeout, because a regression in this
    /// loop hangs its caller rather than failing it.
    #[test]
    fn an_item_that_states_no_frame_ends_with_an_error() {
        // A real sequence header, from a fixture that codes a frame after it,
        // rather than a header this test made up: a bitstream dav1d rejects
        // would be an error for another reason than the one under test.
        let coded = fixture_payload(&crate::fixture("avif-yuv420p.avif"));
        let info = info("no-picture.avif", PixelFormat::Yuv444P8, ColorType::Rgb8);
        for (name, payload) in [
            ("an empty payload", Vec::new()),
            ("a temporal delimiter alone", vec![0x12, 0x00]),
            (
                "a sequence header without a frame",
                sequence_header_only(&coded),
            ),
        ] {
            let error = decode_item(&payload, &info).expect_err(name);
            assert!(
                error.to_string().contains("no-picture.avif"),
                "{name}: {error}"
            );
        }
    }

    /// A valid item still hands its picture back with the low-latency settings
    /// the loop asks for, and it does so on the first call: the synchronous
    /// decode is what lets an `Again` mean "no picture" rather than "not yet".
    #[test]
    fn a_valid_item_hands_its_picture_back_on_the_first_call() {
        let path = &crate::fixture("avif-yuv420p.avif");
        let info = image_info_at(path, true).expect("the container describes it");
        let picture = decode_item(&fixture_payload(path), &info).expect("the item is decoded");
        assert_eq!(
            (picture.width(), picture.height()),
            (info.width, info.height)
        );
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

    /// The container-transform fixtures, as the code and the two sizes each
    /// states. The displayed size is the stored one with a transposing code
    /// swapped, and `apply_rotation=False` has to hand the stored picture back.
    #[test]
    fn a_container_transform_fixture_is_probed_with_its_code() {
        for (name, code, stored, shown) in [
            (
                "orientation-avif-none.avif",
                Orientation::NoTransforms,
                (4, 3),
                (4, 3),
            ),
            (
                "orientation-avif-irot-1.avif",
                Orientation::Rotate270,
                (4, 3),
                (3, 4),
            ),
            (
                "orientation-avif-irot-2.avif",
                Orientation::Rotate180,
                (4, 3),
                (4, 3),
            ),
            (
                "orientation-avif-irot-3.avif",
                Orientation::Rotate90,
                (4, 3),
                (3, 4),
            ),
            (
                "orientation-avif-imir-0.avif",
                Orientation::FlipVertical,
                (4, 3),
                (4, 3),
            ),
            (
                "orientation-avif-imir-1.avif",
                Orientation::FlipHorizontal,
                (4, 3),
                (4, 3),
            ),
            (
                "orientation-avif-irot-1-imir-0.avif",
                Orientation::Rotate90FlipH,
                (4, 3),
                (3, 4),
            ),
            (
                "orientation-avif-irot-1-imir-1.avif",
                Orientation::Rotate270FlipH,
                (4, 3),
                (3, 4),
            ),
            (
                "orientation-avif-rgb-irot-1.avif",
                Orientation::Rotate270,
                (4, 3),
                (3, 4),
            ),
            (
                "orientation-avif-mono-irot-1.avif",
                Orientation::Rotate270,
                (3, 2),
                (2, 3),
            ),
        ] {
            let path = crate::fixture(name);
            let shown_info = image_info_at(&path, true).expect("the container describes it");
            assert_eq!(shown_info.orientation, code, "{name}");
            // The stored picture is handed over with the transform that reaches
            // the shown one beside it.
            assert_eq!((shown_info.width, shown_info.height), stored, "{name}");
            assert_eq!(
                shown_info.transform,
                Transform::from_orientation(code),
                "{name}"
            );
            assert_eq!(
                (shown_info.output_width(), shown_info.output_height()),
                shown,
                "{name}"
            );

            let stored_info = image_info_at(&path, false).expect("the container describes it");
            assert_eq!(stored_info.orientation, code, "{name}");
            assert_eq!(
                (stored_info.output_width(), stored_info.output_height()),
                stored,
                "{name}"
            );
            assert_eq!(stored_info.transform, Transform::IDENTITY, "{name}");
        }
    }

    /// The decoder hands the stored picture over and the transform beside it,
    /// which is what the frame writer rearranges: this module never rotates a
    /// sample itself. The fixtures' distinct samples make the stored plane
    /// visible in order.
    #[test]
    fn a_rotated_avif_decodes_its_stored_picture_and_carries_the_transform() {
        for (name, code) in [
            ("orientation-avif-irot-1.avif", Orientation::Rotate270),
            ("orientation-avif-irot-3.avif", Orientation::Rotate90),
            (
                "orientation-avif-irot-1-imir-0.avif",
                Orientation::Rotate90FlipH,
            ),
        ] {
            let path = crate::fixture(name);
            let info = image_info_at(&path, true).expect("the container describes it");
            assert_eq!(info.transform, Transform::from_orientation(code), "{name}");
            let decoded = decode(&info, Demand::ALL).expect("the item is decoded");
            assert_eq!(decoded.transform, info.transform, "{name}");
            let Pixels::Planar { planes, .. } = decoded.pixels else {
                panic!("a yuv page is handed out as planes");
            };
            assert_eq!(planes[0], (7..=18).collect::<Vec<u8>>(), "{name}");
        }
    }

    /// A picture that is not rotated is the same frame with or without the
    /// policy, which is what says the change did not move an unrotated file.
    #[test]
    fn an_unrotated_container_is_unchanged_by_the_rotation_policy() {
        let path = &crate::fixture("orientation-avif-none.avif");
        let shown = image_info_at(path, true).expect("the container describes it");
        let stored = image_info_at(path, false).expect("the container describes it");
        assert_eq!(shown.transform, Transform::IDENTITY);
        assert_eq!(stored.transform, Transform::IDENTITY);
        assert_eq!((shown.width, shown.height), (stored.width, stored.height));
    }

    /// The committed fixture end to end: it is described from its container as
    /// the 4:4:4 page it states, and a frame request on it fails instead of
    /// never returning.
    #[test]
    fn the_no_picture_fixture_is_described_and_then_ends_with_an_error() {
        let path = &crate::fixture("avif-no-picture.avif");
        let info = image_info_at(path, true).expect("the container describes it");
        assert_eq!((info.width, info.height), (3, 2));
        assert_eq!(info.format, PixelFormat::Yuv444P8);
        assert!(claimed(path));
        let error = decode(&info, Demand::ALL).expect_err("an item without a picture is an error");
        assert!(
            error.to_string().contains("the item holds no picture"),
            "{error}"
        );
    }
}
