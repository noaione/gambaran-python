//! Image handle: lazy decode, metadata and high-level operations.

use std::{
    borrow::Cow,
    num::NonZeroUsize,
    sync::{Arc, OnceLock},
};

use gambaran_dasar::{
    animation::{Rate, Segment},
    color::{ChromaLocation, Cicp},
    decoder::{Demand, ProbeOptions, Source, orientation_size},
    error::{ImgSeqError, Result},
    exif::reset_orientation,
    identify::Format,
    layout::SourceColorType,
    pixel::{ColorFamily, SampleType, alpha_channel},
    raster::{Picture, Raster, native_subsampling},
    threads,
    upsample::site_of,
};
use gambaran_kerangka::decoder::probe_segment_source_with;
use gambaran_operasi::{
    convert::{self, Layout, Space, Target},
    icc, resize, tone,
};
use moxcms::{InterpolationMethod, RenderingIntent};

use crate::{family, profile::Profile};

/// How an image is opened.
#[derive(Clone, Debug)]
pub struct OpenOptions {
    /// Apply the file's orientation and mirroring to the pixels.
    pub apply_orientation: bool,
    /// Threads a decode or operation may use.
    pub threads: NonZeroUsize,
    /// Refuse pictures with more pixels than this.
    pub max_pixels: Option<u64>,
    /// Keep what a truncated PNG or raw file still holds.
    pub allow_truncated: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            apply_orientation: true,
            threads: default_threads(),
            max_pixels: None,
            allow_truncated: false,
        }
    }
}

fn default_threads() -> NonZeroUsize {
    let cores = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    cores.min(NonZeroUsize::new(threads::MAX).unwrap_or(NonZeroUsize::MIN))
}

fn check_pixels(width: u32, height: u32, max_pixels: Option<u64>) -> Result<()> {
    if max_pixels.is_some_and(|limit| u64::from(width) * u64::from(height) > limit) {
        return Err(ImgSeqError::new(format!(
            "{width}x{height} is more pixels than max_pixels allows"
        )));
    }
    Ok(())
}

/// Where a file image came from.
#[derive(Clone)]
pub(crate) struct Origin {
    pub(crate) segment: Segment,
    pub(crate) index: usize,
    /// Whether the pixels no longer need the file's orientation applied.
    pub(crate) upright: bool,
}

/// The layout and shared plane handles of a decoded image.
pub type PlaneHandles = (Layout, Vec<Arc<Raster>>, Option<Arc<Raster>>);

/// Decoded pixels held by an image.
struct Loaded {
    planes: Vec<Arc<Raster>>,
    palette: Option<Arc<Raster>>,
    cicp: Option<Cicp>,
    site: (f64, f64),
}

impl Loaded {
    fn new(
        planes: Vec<Raster>,
        palette: Option<Raster>,
        cicp: Option<Cicp>,
        site: (f64, f64),
    ) -> Self {
        Self {
            planes: planes.into_iter().map(Arc::new).collect(),
            palette: palette.map(Arc::new),
            cicp,
            site,
        }
    }
}

/// An opened or in-memory image. Pixels are decoded on first use and never
/// change afterwards.
#[derive(Clone)]
pub struct Image {
    pub(crate) origin: Option<Origin>,
    pub(crate) threads: NonZeroUsize,
    pub(crate) icc: Option<Arc<[u8]>>,
    pub(crate) converted: Option<Layout>,
    pub(crate) size: Option<(u32, u32)>,
    loaded: Arc<OnceLock<Loaded>>,
}

/// Opens an image from a path or bytes. Only the header is read.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the source cannot be probed or is refused by
/// `max_pixels`.
pub fn open(source: Source, options: OpenOptions) -> Result<Image> {
    if options.threads.get() > threads::MAX {
        return Err(ImgSeqError::new(format!(
            "threads is 1 to {}",
            threads::MAX
        )));
    }
    let probe = ProbeOptions {
        apply_rotation: options.apply_orientation,
        export_icc_profile: true,
        export_exif: true,
    };
    let mut segment = probe_segment_source_with(source, Rate::from_fps(1000, 1), probe)?;
    check_pixels(segment.info.width, segment.info.height, options.max_pixels)?;
    segment.info.extra.max_pixels = options.max_pixels;
    segment.info.extra.allow_truncated = options.allow_truncated;
    if options.allow_truncated {
        gambaran_kerangka::truncated::pad(&mut segment.info)?;
    }
    Ok(Image::new(
        segment,
        0,
        options.apply_orientation,
        options.threads,
    ))
}

impl Image {
    pub(crate) fn new(
        segment: Segment,
        index: usize,
        upright: bool,
        threads: NonZeroUsize,
    ) -> Self {
        let icc = segment.info.icc_profile.clone();
        Self {
            origin: Some(Origin {
                segment,
                index,
                upright,
            }),
            threads,
            icc,
            converted: None,
            size: None,
            loaded: Arc::new(OnceLock::new()),
        }
    }

    /// What the file holds, as its header states it.
    fn file_layout(origin: &Origin) -> Layout {
        let info = &origin.segment.info;
        let space = if is_cmyk(info.original_color_type) {
            Space::Cmyk
        } else if info.original_color_type == SourceColorType::Palette && !origin.segment.animated {
            // Animation frames are composed, and the canvas has no palette.
            Space::Palette
        } else {
            match info.format.color_family() {
                ColorFamily::Yuv => Space::Yuv,
                ColorFamily::Gray => Space::Gray,
                ColorFamily::Rgb => Space::Rgb,
            }
        };
        let sample = if space == Space::Palette {
            SampleType::Integer
        } else {
            info.format.sample_type()
        };
        let depth = match space {
            Space::Palette => 8,
            _ => info.format.bits_per_sample() as u8,
        };
        let mut sub = (0, 0);
        if space == Space::Yuv {
            sub = native_subsampling(info.format, info.width, info.height);
            if info.transform.transposes() {
                sub = (sub.1, sub.0);
            }
        }
        Layout {
            space,
            alpha: alpha_channel(info.color_type).is_some(),
            depth,
            sample,
            sub,
            cicp: info.cicp,
            site: info.transform.site(site_of(
                info.chroma_location.unwrap_or(ChromaLocation::Left),
            )),
        }
    }

    /// Whether the values are light, as a float file's are.
    pub(crate) fn float_file(&self) -> bool {
        self.origin
            .as_ref()
            .is_some_and(|o| o.segment.info.format.sample_type() == SampleType::Float)
    }

    /// The layout the image's current pixels have.
    #[must_use]
    pub fn layout(&self) -> Layout {
        match (self.converted, &self.origin) {
            (Some(layout), _) => layout,
            (None, Some(origin)) => Self::file_layout(origin),
            (None, None) => unreachable!("an image made in memory states its layout"),
        }
    }

    /// Number of stored samples per pixel.
    pub(crate) fn count(&self) -> usize {
        let layout = self.layout();
        let colour = match layout.space {
            Space::Palette => return 1,
            Space::Gray => 1,
            Space::Rgb | Space::Yuv | Space::Lab | Space::Xyz => 3,
            Space::Cmyk => 4,
        };
        colour + usize::from(layout.alpha)
    }

    fn decode(&self) -> Result<Picture> {
        // Only a file is ever decoded: what is made in memory starts loaded.
        let Some(origin) = &self.origin else {
            return Err(ImgSeqError::new("there is no file to decode"));
        };
        let info = &origin.segment.info;
        let space = Self::file_layout(origin).space;
        let demand = if matches!(space, Space::Palette | Space::Cmyk) {
            Demand::RAW
        } else {
            Demand::ALL
        };
        let decoded = match origin.segment.decoder() {
            Some(decoder) => decoder.presentation(origin.index)?,
            None => {
                let demand = Demand {
                    packed: true,
                    ..demand
                };
                gambaran_kerangka::decode(info, demand)?
            }
        };
        let picture = Picture::native(decoded, info.cicp, info.chroma_location)?;
        // The header is what the caller has already been told.
        let planes = if space == Space::Yuv { self.count() } else { 1 };
        let matches = picture.planes.len() == planes
            && picture.palette.is_some() == (space == Space::Palette)
            && picture.planes.first().is_some_and(|first| {
                (first.width, first.height) == origin.segment.output_size()
                    && (space == Space::Yuv || first.channels == self.count())
            });
        if !matches {
            return Err(ImgSeqError::new(format!(
                "image '{}' did not decode as what its header states",
                info.label_path().display()
            )));
        }
        Ok(picture)
    }

    /// The file decoded no larger than a thumbnail of `to` needs, when nothing
    /// has been decoded yet and the format can do it.
    fn reduced(&self, to: (u32, u32)) -> Option<(Layout, Picture)> {
        let origin = self.origin.as_ref()?;
        if self.loaded.get().is_some()
            || self.converted.is_some()
            || self.size.is_some()
            || origin.segment.decoder().is_some()
        {
            return None;
        }
        let info = &origin.segment.info;
        let layout = Self::file_layout(origin);
        let demand = Demand {
            packed: true,
            ..if layout.space == Space::Cmyk {
                Demand::RAW
            } else {
                Demand::ALL
            }
        };
        // Twice the size asked for leaves the kernel something to work with.
        let double = |side: u32| side.saturating_mul(2);
        let minimum = orientation_size(info.transform, double(to.0), double(to.1));
        threads::with(Some(self.threads), || {
            let decoded = gambaran_kerangka::decode_reduced(info, demand, minimum)?;
            let mut sub = (0, 0);
            if layout.space == Space::Yuv {
                sub = native_subsampling(info.format, decoded.width, decoded.height);
                if info.transform.transposes() {
                    sub = (sub.1, sub.0);
                }
            }
            let picture = Picture::native(decoded, info.cicp, info.chroma_location).ok()?;
            let layout = Layout {
                sub,
                cicp: picture.cicp.or(layout.cicp),
                site: picture.site,
                ..layout
            };
            Some((layout, picture))
        })
    }

    fn loaded(&self) -> Result<&Loaded> {
        if let Some(loaded) = self.loaded.get() {
            return Ok(loaded);
        }
        let picture = threads::with(Some(self.threads), || self.decode())?;
        let loaded = Loaded::new(picture.planes, picture.palette, picture.cicp, picture.site);
        Ok(self.loaded.get_or_init(|| loaded))
    }

    /// The decoded pixels and what they are.
    pub(crate) fn pixels(&self) -> Result<(Layout, Vec<&Raster>, Option<&Raster>)> {
        let loaded = self.loaded()?;
        let layout = Layout {
            cicp: loaded.cicp.or(self.layout().cicp),
            site: loaded.site,
            ..self.layout()
        };
        let planes = loaded.planes.iter().map(Arc::as_ref).collect();
        let palette = loaded.palette.as_deref();
        Ok((layout, planes, palette))
    }

    /// The decoded pixels as shared handles, for wrappers that need owned
    /// views.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the image cannot be decoded.
    pub fn plane_handles(&self) -> Result<PlaneHandles> {
        let loaded = self.loaded()?;
        let layout = Layout {
            cicp: loaded.cicp.or(self.layout().cicp),
            site: loaded.site,
            ..self.layout()
        };
        Ok((layout, loaded.planes.clone(), loaded.palette.clone()))
    }

    /// A new image made from this one's pixels.
    pub(crate) fn derived(
        &self,
        layout: Layout,
        planes: Vec<Raster>,
        icc: Option<Arc<[u8]>>,
    ) -> Result<Self> {
        self.derived_with(layout, planes, None, icc)
    }

    /// [`Image::derived`], with the colour table of a palette image.
    pub(crate) fn derived_with(
        &self,
        layout: Layout,
        planes: Vec<Raster>,
        palette: Option<Raster>,
        icc: Option<Arc<[u8]>>,
    ) -> Result<Self> {
        let mut made = Self::made(layout, planes, palette, icc, self.threads)?;
        made.origin.clone_from(&self.origin);
        Ok(made)
    }

    /// An image of pixels that have no file behind them.
    pub(crate) fn made(
        layout: Layout,
        planes: Vec<Raster>,
        palette: Option<Raster>,
        icc: Option<Arc<[u8]>>,
        threads: NonZeroUsize,
    ) -> Result<Self> {
        let size = planes.first().map(|first| (first.width, first.height));
        let loaded = Loaded::new(planes, palette, layout.cicp, layout.site);
        Ok(Self {
            origin: None,
            threads,
            icc,
            converted: Some(layout),
            size,
            loaded: Arc::new(OnceLock::from(loaded)),
        })
    }

    /// These pixels moved through `pipeline`.
    pub(crate) fn transformed(
        &self,
        target: &Profile,
        pipeline: impl FnOnce(Layout) -> Result<Arc<icc::Pipeline>>,
    ) -> Result<Self> {
        let (layout, planes, palette) = self.pixels()?;
        let threads = self.threads.get();
        let (layout, raster) = {
            let (layout, raster) = interleaved(layout, &planes, palette)?;
            let moved = pipeline(layout)?.apply(&raster, layout.space, layout.alpha, threads)?;
            let layout = Layout {
                space: icc::space_of(&target.inner)?,
                cicp: None,
                ..layout
            };
            (layout, moved)
        };
        self.derived(layout, vec![raster], Some(Arc::clone(&target.bytes)))
    }

    /// Options for a resize with `kernel`.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when `kernel` is not a known name.
    pub fn resize_options(&self, kernel: &str, linear: bool) -> Result<resize::Options> {
        Ok(resize::Options {
            kernel: resize::kernel(kernel)
                .ok_or_else(|| ImgSeqError::new(format!("unknown kernel {kernel:?}")))?,
            linear,
            light: self.float_file(),
            threads: self.threads.get(),
        })
    }

    /// Hands the whole file this image came from to `read`.
    pub(crate) fn read_file<T>(&self, read: impl FnOnce(&[u8]) -> Option<T>) -> Result<Option<T>> {
        let Some(origin) = &self.origin else {
            return Ok(None);
        };
        let source = &origin.segment.info.source;
        Ok(match source {
            Source::Path(path) => read(&std::fs::read(path)?),
            Source::Bytes { data, .. } => read(data),
        })
    }

    /// The image's size in pixels.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        let file = || self.origin.as_ref().map(|o| o.segment.output_size());
        self.size.or_else(file).unwrap_or_default()
    }

    /// Width in pixels after orientation.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.size().0
    }

    /// Height in pixels after orientation.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.size().1
    }

    /// Threads this image may use.
    #[must_use]
    pub fn threads(&self) -> NonZeroUsize {
        self.threads
    }

    /// The Pillow-style mode name.
    #[must_use]
    pub fn mode(&self) -> &'static str {
        let layout = self.layout();
        match (layout.space, layout.alpha) {
            (Space::Palette, _) => "P",
            (Space::Gray, false) => match (layout.depth, layout.sample) {
                (_, SampleType::Float) => "F",
                (32, SampleType::Signed) => "I;32S",
                (32, SampleType::Integer) => "I;32",
                (_, SampleType::Signed) => "I;16S",
                (1 | 2 | 4 | 8, SampleType::Integer) => "L",
                _ => "I;16",
            },
            (Space::Gray, true) => "LA",
            (Space::Rgb, false) => "RGB",
            (Space::Rgb, true) => "RGBA",
            (Space::Cmyk, false) => "CMYK",
            (Space::Cmyk, true) => "CMYKA",
            (Space::Lab, false) => "LAB",
            (Space::Lab, true) => "LABA",
            (Space::Xyz, false) => "XYZ",
            (Space::Xyz, true) => "XYZA",
            (Space::Yuv, false) => "YUV",
            (Space::Yuv, true) => "YUVA",
        }
    }

    /// Number of channel planes the image layout has.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.count()
    }

    /// "4:2:0", "4:2:2", "4:4:0" or "4:4:4" for YUV, otherwise None.
    #[must_use]
    pub fn subsampling(&self) -> Option<&'static str> {
        let layout = self.layout();
        let name = match layout.sub {
            (1, 1) => "4:2:0",
            (1, 0) => "4:2:2",
            (0, 1) => "4:4:0",
            _ => "4:4:4",
        };
        (layout.space == Space::Yuv).then_some(name)
    }

    /// `(across, down)`: where chroma sample 0 sits on the luma grid.
    #[must_use]
    pub fn chroma_site(&self) -> Option<(f64, f64)> {
        let layout = self.layout();
        if layout.space != Space::Yuv || layout.sub == (0, 0) {
            return None;
        }
        let axis = |sub, site| if sub == 0 { 0.0 } else { site };
        Some((
            axis(layout.sub.0, layout.site.0),
            axis(layout.sub.1, layout.site.1),
        ))
    }

    /// The H.273 color codes the image states, if any.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when decoding is needed to read them.
    pub fn cicp(&self) -> Result<Option<Cicp>> {
        let layout = self.layout();
        let mut cicp = layout.cicp;
        if self.converted.is_none() && layout.space == Space::Yuv && cicp.is_none() {
            cicp = self.loaded()?.cicp;
        }
        Ok(cicp)
    }

    /// Bits per sample.
    #[must_use]
    pub fn bit_depth(&self) -> u8 {
        self.layout().depth
    }

    /// Whether samples are floating point.
    #[must_use]
    pub fn is_float(&self) -> bool {
        self.layout().sample == SampleType::Float
    }

    /// Whether the values are linear light, as a float file's are.
    #[must_use]
    pub fn is_light(&self) -> bool {
        self.float_file()
    }

    /// The ICC profile that describes these pixels, if there is one.
    #[must_use]
    pub fn icc_profile(&self) -> Option<Arc<[u8]>> {
        self.icc.clone()
    }

    /// The embedded ICC profile, parsed.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the profile cannot be read.
    pub fn profile(&self) -> Result<Option<Profile>> {
        self.icc.clone().map(Profile::read).transpose()
    }

    /// The same pixels, said to be in `profile` (or in none).
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the profile is for another kind of pixels.
    pub fn with_profile(&self, profile: Option<&Profile>) -> Result<Self> {
        if let Some(profile) = profile {
            let space = icc::space_of(&profile.inner)?;
            if family(space) != family(self.layout().space) {
                return Err(ImgSeqError::new(
                    "the profile is for another kind of pixels than the image holds",
                ));
            }
        }
        Ok(Self {
            origin: self.origin.clone(),
            threads: self.threads,
            icc: profile.map(|profile| Arc::clone(&profile.bytes)),
            converted: self.converted,
            size: self.size,
            loaded: Arc::clone(&self.loaded),
        })
    }

    /// EXIF, with the orientation tag reset when the pixels are already upright.
    #[must_use]
    pub fn exif(&self) -> Option<Vec<u8>> {
        let origin = self.origin.as_ref()?;
        let mut exif = origin.segment.info.exif.as_ref()?.to_vec();
        if origin.upright {
            reset_orientation(&mut exif);
        }
        Some(exif)
    }

    /// The file's DPI, if stated.
    #[must_use]
    pub fn dpi(&self) -> Option<(f64, f64)> {
        self.origin.as_ref()?.segment.info.dpi
    }

    /// The EXIF orientation code the file states (1 is upright).
    #[must_use]
    pub fn orientation(&self) -> u8 {
        self.origin
            .as_ref()
            .map_or(1, |o| o.segment.info.orientation.to_exif())
    }

    /// The content-identified format of the file this image was opened from, if
    /// it was identified. Derived and in-memory images have none.
    #[must_use]
    pub fn format(&self) -> Option<Format> {
        if self.converted.is_some() {
            return None;
        }
        self.origin.as_ref()?.segment.info.route
    }

    /// The file or bytes this image was opened from, if the pixels have not been
    /// edited since opening.
    #[must_use]
    pub fn source(&self) -> Option<&Source> {
        if self.converted.is_some() {
            return None;
        }
        Some(&self.origin.as_ref()?.segment.info.source)
    }

    /// Whether this image still represents the unmodified source file: opened
    /// from a file or byte buffer, on its first frame, without pixel edits or a
    /// replaced ICC profile.
    #[must_use]
    pub fn is_original(&self) -> bool {
        if self.converted.is_some() {
            return false;
        }
        let Some(origin) = self.origin.as_ref() else {
            return false;
        };
        if origin.index != 0 {
            return false;
        }
        match (&self.icc, &origin.segment.info.icc_profile) {
            (None, None) => true,
            (Some(now), Some(file)) => Arc::ptr_eq(now, file),
            _ => false,
        }
    }

    /// Number of frames/pages in the file.
    #[must_use]
    pub fn n_frames(&self) -> usize {
        match (&self.converted, &self.origin) {
            (None, Some(origin)) => match origin.segment.info.extra.pages {
                0 => origin.segment.presentations.len(),
                pages => pages,
            },
            _ => 1,
        }
    }

    /// Whether this is an animated file image.
    #[must_use]
    pub fn is_animated(&self) -> bool {
        self.converted.is_none() && self.origin.as_ref().is_some_and(|o| o.segment.animated)
    }

    /// Times an animation repeats (0 is forever), if the file says.
    #[must_use]
    pub fn loop_count(&self) -> Option<u32> {
        self.origin.as_ref()?.segment.loop_count
    }

    /// Seconds this frame is shown, or None for a still image.
    #[must_use]
    pub fn duration(&self) -> Option<f64> {
        let origin = self.origin.as_ref()?;
        let ticks = origin.segment.presentations.get(origin.index)?.duration?;
        let rate = origin.segment.rate;
        Some(ticks as f64 * rate.den as f64 / rate.num as f64)
    }

    /// Frame or page `index` of the image, as an image of its own.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the index is outside the image or a page
    /// cannot be described.
    pub fn frame(&self, index: usize) -> Result<Self> {
        if index >= self.n_frames() {
            return Err(ImgSeqError::new("frame index out of range"));
        }
        match &self.origin {
            #[cfg(feature = "tiff")]
            Some(origin) if self.converted.is_none() && origin.segment.info.extra.pages > 0 => {
                let info = gambaran_kerangka::formats::tiff::page_info(
                    &origin.segment.info,
                    index,
                    origin.upright,
                )?;
                check_pixels(info.width, info.height, info.extra.max_pixels)?;
                Ok(Self::new(
                    Segment::still(info),
                    0,
                    origin.upright,
                    self.threads,
                ))
            }
            Some(origin) if self.converted.is_none() => Ok(Self::new(
                origin.segment.clone(),
                index,
                origin.upright,
                self.threads,
            )),
            _ => Ok(self.clone()),
        }
    }

    /// The brightest the file says it gets, in cd/m².
    #[must_use]
    pub fn content_peak(&self) -> Option<f32> {
        self.origin.as_ref()?.segment.info.extra.content_peak
    }

    /// Bits per index a palette file stored: 1, 2, 4 or 8.
    #[must_use]
    pub fn palette_bit_depth(&self) -> Option<u8> {
        if self.layout().space != Space::Palette {
            return None;
        }
        let bits = |origin: &Origin| origin.segment.info.extra.palette_bits;
        Some(self.origin.as_ref().and_then(bits).unwrap_or(8))
    }

    /// The colour table of a palette image.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when decoding is needed to read it.
    pub fn palette(&self) -> Result<Option<Arc<Raster>>> {
        if self.layout().space != Space::Palette {
            return Ok(None);
        }
        Ok(self.loaded()?.palette.clone())
    }

    /// Whether the image has an alpha channel.
    #[must_use]
    pub fn has_alpha(&self) -> bool {
        self.layout().alpha
    }

    /// Forces the pixels to decode now.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the image cannot be decoded.
    pub fn load(&self) -> Result<()> {
        self.loaded()?;
        Ok(())
    }

    /// Every plane's samples, one after another.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the image cannot be decoded.
    pub fn tobytes(&self) -> Result<Vec<u8>> {
        let loaded = self.loaded()?;
        let length: usize = loaded.planes.iter().map(|plane| plane.data.len()).sum();
        let mut out = Vec::with_capacity(length);
        for plane in &loaded.planes {
            out.extend_from_slice(&plane.data);
        }
        Ok(out)
    }

    /// A new image holding these pixels as `target`.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the conversion fails.
    pub fn convert(&self, target: Target) -> Result<Self> {
        if target.weights.is_some_and(|weights| {
            target.space != Some(Space::Gray) || !weights.iter().all(|weight| weight.is_finite())
        }) {
            return Err(ImgSeqError::new(
                "weights are three numbers, for converting to \"L\", \"LA\" or \"F\"",
            ));
        }
        let (layout, planes, palette) = self.pixels()?;
        let (layout, planes) = convert::convert(layout, &planes, palette, target)?;
        let kept = family(self.layout().space) == family(layout.space);
        let icc = self.icc.clone().filter(|_| kept);
        self.derived(layout, planes, icc)
    }

    /// Resizes to `to` with `options`.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the resize fails.
    pub fn resize(&self, to: (u32, u32), options: resize::Options) -> Result<Self> {
        crate::check_size(to)?;
        let (layout, planes, palette) = self.pixels()?;
        let (layout, planes) = if layout.space == Space::Palette {
            let (layout, planes) = convert::convert(layout, &planes, palette, Target::default())?;
            let planes: Vec<&Raster> = planes.iter().collect();
            resize::resize(layout, &planes, to, options)?
        } else {
            resize::resize(layout, &planes, to, options)?
        };
        self.derived(layout, planes, self.icc.clone())
    }

    /// A smaller copy fitting inside `size`, as gray or RGB. Never enlarges.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the resize fails.
    pub fn thumbnail(
        &self,
        size: (u32, u32),
        options: resize::Options,
        crop: bool,
    ) -> Result<Self> {
        crate::check_size(size)?;
        let (width, height) = (self.width(), self.height());
        let across = f64::from(size.0) / f64::from(width);
        let down = f64::from(size.1) / f64::from(height);
        let by = if crop {
            across.max(down)
        } else {
            across.min(down)
        }
        .min(1.0);
        let side = |length: u32| (f64::from(length) * by).round().max(1.0) as u32;
        let to = (side(width), side(height));
        // Averaging light needs every pixel, not what a codec scaled in gamma.
        let reduced = if options.linear {
            None
        } else {
            self.reduced(to)
        };
        let (layout, planes, palette) = match &reduced {
            Some((layout, picture)) => (
                *layout,
                picture.planes.iter().collect(),
                picture.palette.as_ref(),
            ),
            None => self.pixels()?,
        };
        let embedded = self.icc.as_deref();
        let (layout, raster, icc) =
            thumbnail_image(layout, &planes, palette, embedded, to, options)?;
        let kept = (raster.width.min(size.0), raster.height.min(size.1));
        let raster = if kept == (raster.width, raster.height) {
            raster
        } else {
            resize::centre(&raster, kept)
        };
        self.derived(layout, vec![raster], icc)
    }

    /// HDR (PQ, HLG or linear float) brought into an SDR RGB `target`.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the source or settings cannot be mapped.
    pub fn tonemap(
        &self,
        target: &Profile,
        input: Option<&Profile>,
        settings: tone::Settings<'_>,
    ) -> Result<Self> {
        if icc::space_of(&target.inner)? != Space::Rgb {
            return Err(ImgSeqError::new("tonemap() needs an RGB target profile"));
        }
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if ![
            settings.content_peak,
            settings.display_peak,
            settings.exposure,
        ]
        .into_iter()
        .all(positive)
        {
            return Err(ImgSeqError::new(
                "content_peak, display_peak and exposure are positive numbers",
            ));
        }
        if !matches!(settings.space, "rgb" | "yrg" | "jzazbz") {
            return Err(ImgSeqError::new(format!(
                "unknown space {:?}",
                settings.space
            )));
        }
        if settings.look.is_some() && settings.method != "agx-custom" {
            return Err(ImgSeqError::new("look is for \"agx-custom\""));
        }
        let (layout, planes, palette) = self.pixels()?;
        if layout.sample == SampleType::Signed
            || (layout.sample == SampleType::Integer && layout.depth == 32)
        {
            return Err(ImgSeqError::new(
                "tonemap() takes unsigned integer or float samples",
            ));
        }
        let embedded = self.icc.as_deref();
        let float_file = self.float_file();
        let threads = self.threads.get();
        let options = icc::Options {
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            interpolation: InterpolationMethod::Tetrahedral,
            high_precision: true,
            fixed_point: false,
            use_cicp: true,
            extended_range: false,
        };
        let (layout, raster) = {
            let (mut layout, raster) = interleaved(layout, &planes, palette)?;
            let mut raster = raster.into_owned();
            let source = match input {
                Some(source) => source.inner.clone(),
                // The file's codes come before a profile that, for HDR, is
                // only a fallback for readers that do not know them.
                None => match (
                    embedded,
                    icc::assumed(layout.space, layout.cicp, float_file),
                ) {
                    (_, Ok(coded)) if tone::transfer_of(&coded).is_some() => coded,
                    (Some(bytes), _) => icc::parse(bytes)?,
                    (None, coded) => coded?,
                },
            };
            if layout.space != Space::Rgb {
                let wanted = Target {
                    space: Some(Space::Rgb),
                    ..Target::default()
                };
                let (made, mut planes) = convert::convert(layout, &[&raster], None, wanted)?;
                (layout, raster) = (made, planes.remove(0));
            }
            let light = tone::map(&raster, &source, &target.inner, settings, threads)?;
            let coded = tone::encode(&light, &target.inner, options, layout.alpha, threads)?;
            // Float comes out as 16 bits, the rest at the depth it had.
            let wanted = Target {
                depth: Some(if layout.depth == 32 { 16 } else { layout.depth }),
                ..Target::default()
            };
            let floats = Layout {
                depth: 32,
                sample: SampleType::Float,
                cicp: None,
                ..layout
            };
            let (layout, mut planes) = convert::convert(floats, &[&coded], None, wanted)?;
            let mapped = planes.remove(0);
            (layout, mapped)
        };
        self.derived(layout, vec![raster], Some(Arc::clone(&target.bytes)))
    }

    /// A new image with these pixels moved into another ICC profile.
    ///
    /// # Errors
    ///
    /// Returns [`ImgSeqError`] when the transform cannot be made or applied.
    pub fn icc_transform(
        &self,
        target: &Profile,
        input: Option<&Profile>,
        options: icc::Options,
    ) -> Result<Self> {
        let source_layout = self.layout();
        if source_layout.sample == SampleType::Signed
            || (source_layout.sample == SampleType::Integer && source_layout.depth == 32)
        {
            return Err(ImgSeqError::new(
                "icc_transform() takes unsigned integer or float samples",
            ));
        }
        let given = input.map(|profile| profile.inner.clone());
        let embedded = self.icc.as_deref();
        let float_file = self.float_file();
        let target_inner = target.inner.clone();
        self.transformed(target, move |layout| {
            let source = match &given {
                Some(source) => source.clone(),
                None => match embedded {
                    Some(bytes) => icc::parse(bytes)?,
                    None => icc::assumed(layout.space, layout.cicp, float_file)?,
                },
            };
            icc::Pipeline::new(source, target_inner, options).map(Arc::new)
        })
    }
}

/// One interleaved raster: YUV and palettes become RGB, the rest is as it is.
pub(crate) fn interleaved<'a>(
    layout: Layout,
    planes: &[&'a Raster],
    palette: Option<&Raster>,
) -> Result<(Layout, Cow<'a, Raster>)> {
    if matches!(layout.space, Space::Yuv | Space::Palette) {
        let (layout, mut made) = convert::convert(layout, planes, palette, Target::default())?;
        return Ok((layout, Cow::Owned(made.remove(0))));
    }
    let first = planes
        .first()
        .ok_or_else(|| ImgSeqError::new("an image has no pixels"))?;
    Ok((layout, Cow::Borrowed(first)))
}

/// A thumbnail's layout, pixels and the profile that now describes them.
type Thumbnail = (Layout, Raster, Option<Arc<[u8]>>);

/// Resizes to `to` as gray or RGB, in sRGB if the source says it is not.
fn thumbnail_image(
    layout: Layout,
    planes: &[&Raster],
    palette: Option<&Raster>,
    embedded: Option<&[u8]>,
    to: (u32, u32),
    options: resize::Options,
) -> Result<Thumbnail> {
    let (mut layout, raster) = interleaved(layout, planes, palette)?;
    let mut raster = raster.into_owned();
    // A thumbnail is for looking at: a broken profile, or one for other pixels,
    // is ignored rather than refused.
    let mut embedded = embedded
        .and_then(|bytes| icc::parse(bytes).ok())
        .filter(|profile| icc::space_of(profile).is_ok_and(|space| space == layout.space));
    if layout.space == Space::Cmyk && embedded.is_none() {
        let target = Target {
            space: Some(Space::Rgb),
            ..Target::default()
        };
        let (made, mut planes) = convert::convert(layout, &[&raster], None, target)?;
        (layout, raster) = (made, planes.remove(0));
    }
    let late = matches!(layout.space, Space::Gray | Space::Rgb);
    // Inks, Lab and XYZ are converted before filtering, the rest after, on fewer
    // pixels.
    let manage = embedded.is_some() || !late || !icc::is_srgb(layout.cicp);
    if late {
        let (made, mut planes) = resize::resize(layout, &[&raster], to, options)?;
        (layout, raster) = (made, planes.remove(0));
    }
    let mut bytes = None;
    if manage {
        let source = match embedded.take() {
            Some(source) => source,
            None => icc::assumed(layout.space, layout.cicp, options.light)?,
        };
        let space = if layout.space == Space::Gray {
            Space::Gray
        } else {
            Space::Rgb
        };
        let name = if space == Space::Gray { "gray" } else { "srgb" };
        let target =
            icc::builtin(name).ok_or_else(|| ImgSeqError::new("the sRGB profile is missing"))?;
        let encoded = icc::encode(&target)?;
        let pipeline = icc::Pipeline::new(source, target, icc::Options::default())?;
        raster = pipeline.apply(&raster, layout.space, layout.alpha, options.threads)?;
        bytes = Some(Arc::from(encoded));
        layout = Layout {
            space,
            cicp: None,
            ..layout
        };
    }
    if !late {
        let (made, mut planes) = resize::resize(layout, &[&raster], to, options)?;
        (layout, raster) = (made, planes.remove(0));
    }
    Ok((layout, raster, bytes))
}

fn is_cmyk(source: SourceColorType) -> bool {
    matches!(source, SourceColorType::Cmyk8 | SourceColorType::Cmyk16)
}
