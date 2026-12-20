//! AVIF image sequences, decoded with dav1d.
//!
//! A sequence stores its pictures in a track rather than as items. The sample
//! tables, read by [`super::sequence`], say where each one is and how long it is
//! shown; alpha is a second track of its own.
//!
//! The decoder is a forward cursor, so a backward request starts again from the
//! first sample.
//!
//! HEIC sequences share the container and are handed to [`super::heif`].

use std::{
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
};

use crate::{
    decoder::{DecodeTimings, DecodedImage, ImageInfo, InputReader, Pixels, Source, image_error},
    error::{ImgSeqError, Result},
    formats::avif::{
        Coded, alpha_plane, arrange, coded_from, coded_plane, new_decoder, take_picture,
    },
};

use super::sequence::{Crop, TrackTiming};
use super::{AnimationDecoder, AnimationSource, Presentation, Rate, SegmentInfo};

/// Describes a sequence's timeline without decoding it.
///
/// Returns `None` for a file that is not a sequence, which leaves it on the
/// still-image path.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file is a sequence whose timeline or sample
/// tables cannot be read.
pub fn segment_info(
    mut info: ImageInfo,
    fps: Rate,
    file: &mut InputReader,
) -> Result<Option<SegmentInfo>> {
    let label = info.label_path();
    let Some(sequence) = super::sequence::read(file, label)? else {
        return Ok(None);
    };
    if sequence.timing.samples() < 2 {
        return Ok(None);
    }
    if info.route != Some(crate::formats::identify::Format::Avif) {
        #[cfg(feature = "heif")]
        return super::heif::segment_info(info, fps, sequence).map(Some);
        #[cfg(not(feature = "heif"))]
        return Ok(None);
    }
    let presentations = presentations(&sequence.timing, false, label)?;
    if sequence.samples.len() < presentations.len()
        || sequence
            .alpha
            .as_ref()
            .is_some_and(|alpha| alpha.len() < presentations.len())
    {
        return Err(image_error(
            "probe",
            label,
            "the sample tables are incomplete",
        ));
    }
    if let Some(crop) = sequence.crop {
        info.width = crop.width;
        info.height = crop.height;
    }
    let source = std::sync::Arc::new(AnimationSource::new(
        info.source.clone(),
        Box::new(AvifSource {
            source: info.source.clone(),
            info: info.clone(),
            crop: sequence.crop,
            samples: sequence.samples,
            alpha: sequence.alpha,
            pass: None,
            next: 0,
        }),
    ));
    Ok(Some(SegmentInfo {
        info,
        // The sample table counts ticks of the track's own timescale, and that
        // is the rate the presentations stay in.
        rate: Rate::new(i64::from(sequence.timing.timescale), 1),
        presentations,
        decoder: source,
        fps,
        loop_count: None,
    }))
}

/// Turns a track's sample durations and composition offsets into presentations.
///
/// A sample's presentation time is its decode time -- the sum of the durations
/// before it -- plus its composition offset, and a track that states none is
/// presented where it was decoded. A time that lands before zero is clamped
/// rather than wrapped: a version zero box states its offsets unsigned, and
/// reading one as the difference it stands for is exactly what a subtraction
/// gets wrong.
///
/// Each presentation is held until the next one starts, so the offsets decide
/// the holds as well as the instants; the last is held to the end of the track,
/// which is the decode time after it.
///
/// `reordered` is for a decoder that hands pictures out in the order they are
/// shown: the instants are sorted and counted from the first. Without it, a
/// track whose offsets put a sample before the one before it is refused, as
/// there is nowhere to put such a presentation.
pub(super) fn presentations(
    timing: &TrackTiming,
    reordered: bool,
    path: &Path,
) -> Result<Vec<Presentation>> {
    let mut instants = Vec::with_capacity(timing.durations.len());
    let mut decode = 0i64;
    let mut last = 0i64;
    for (index, &duration) in timing.durations.iter().enumerate() {
        let offset = timing.offsets.get(index).copied().unwrap_or(0);
        let instant = decode
            .checked_add(offset)
            .ok_or_else(|| {
                ImgSeqError::new(format!("the timeline of '{}' overflows", path.display()))
            })?
            .max(0);
        if instant < last && !reordered {
            return Err(ImgSeqError::new(format!(
                "the composition offsets of '{}' put sample {index} before the one before it",
                path.display()
            )));
        }
        last = instant;
        instants.push(instant);
        decode = decode.checked_add(i64::from(duration)).ok_or_else(|| {
            ImgSeqError::new(format!("the timeline of '{}' overflows", path.display()))
        })?;
    }
    if reordered {
        instants.sort_unstable();
        // The offsets delay every picture by the same amount to make room.
        let first = instants.first().copied().unwrap_or(0);
        instants.iter_mut().for_each(|instant| *instant -= first);
    }
    // The decode time after the last sample is where the track ends, and that is
    // what holds the last presentation for its own duration.
    let end = decode;
    // An edit list can end the track before its media does: a presentation that
    // starts at or after the end is not shown at all, and the one the end falls
    // inside is held only to it.
    let shown = timing.shown.map_or(end, |ticks| ticks.min(end));
    let mut presentations = Vec::with_capacity(instants.len());
    for (index, &instant) in instants.iter().enumerate() {
        if instant >= shown {
            break;
        }
        let next = instants.get(index + 1).copied().unwrap_or(end).min(shown);
        presentations.push(Presentation {
            timestamp: instant,
            duration: Some(next - instant),
        });
    }
    Ok(presentations)
}

/// One pass over the tracks.
struct Pass {
    file: InputReader,
    colour: dav1d::Decoder,
    alpha: dav1d::Decoder,
}

struct AvifSource {
    source: Source,
    info: ImageInfo,
    crop: Option<Crop>,
    samples: Vec<Range<u64>>,
    alpha: Option<Vec<Range<u64>>>,
    pass: Option<Pass>,
    next: usize,
}

/// Decodes sample `range` and cuts it to the aperture.
fn sample(
    file: &mut InputReader,
    decoder: &mut dav1d::Decoder,
    range: &Range<u64>,
    crop: Option<Crop>,
    info: &ImageInfo,
) -> Result<Coded> {
    let label = info.label_path();
    // The range was checked against the file's length when the table was read.
    let mut data =
        vec![0; usize::try_from(range.end - range.start).map_err(ImgSeqError::from_display)?];
    file.seek(SeekFrom::Start(range.start))
        .and_then(|_| file.read_exact(&mut data))
        .map_err(|error| image_error("read", label, error))?;
    let picture = coded_from(&take_picture(decoder, &data, label)?)?;
    let Some(crop) = crop else {
        if (picture.width, picture.height) != (info.width as usize, info.height as usize) {
            return Err(image_error(
                "decode",
                label,
                "the sequence changed its size",
            ));
        }
        return Ok(picture);
    };
    cut(picture, crop, label)
}

/// Cuts the clean aperture out of a coded picture.
pub(super) fn cut(picture: Coded, crop: Crop, path: &Path) -> Result<Coded> {
    let (x, y) = (crop.x as usize, crop.y as usize);
    let (width, height) = (crop.width as usize, crop.height as usize);
    let (across, down) = coded_plane(picture.layout, 1, 2, 2);
    if x.saturating_add(width) > picture.width
        || y.saturating_add(height) > picture.height
        // An aperture starting between two chroma samples has no exact cut.
        || x % (2 / across) != 0
        || y % (2 / down) != 0
    {
        return Err(image_error(
            "decode",
            path,
            "the clean aperture cannot be applied",
        ));
    }
    let bytes = if picture.depth > 8 { 2 } else { 1 };
    let planes = picture
        .planes
        .iter()
        .enumerate()
        .map(|(index, plane)| {
            let stride =
                coded_plane(picture.layout, index, picture.width, picture.height).0 * bytes;
            let (left, top) = coded_plane(picture.layout, index, x, y);
            let (columns, rows) = coded_plane(picture.layout, index, width, height);
            plane
                .chunks_exact(stride)
                .skip(top)
                .take(rows)
                .flat_map(|row| &row[left * bytes..(left + columns) * bytes])
                .copied()
                .collect()
        })
        .collect();
    Ok(Coded {
        width,
        height,
        planes,
        ..picture
    })
}

impl AnimationDecoder for AvifSource {
    fn seek(&mut self, index: usize) -> Result<()> {
        if index < self.next {
            self.pass = None;
            self.next = 0;
        }
        Ok(())
    }

    fn next_presentation(&mut self) -> Result<DecodedImage> {
        let label = self.source.label_path();
        if self.pass.is_none() {
            self.pass = Some(Pass {
                file: self.source.open_reader()?,
                colour: new_decoder(label)?,
                alpha: new_decoder(label)?,
            });
        }
        let (Some(pass), Some(range)) = (self.pass.as_mut(), self.samples.get(self.next)) else {
            return Err(image_error(
                "decode",
                label,
                "the sequence has no more samples",
            ));
        };
        let colour = sample(
            &mut pass.file,
            &mut pass.colour,
            range,
            self.crop,
            &self.info,
        )?;
        let planes = arrange(colour, &self.info)?;
        // Alpha pictures can depend on earlier ones, so the track is decoded in
        // step even for a caller that will drop it.
        let alpha = match self.alpha.as_ref().and_then(|alpha| alpha.get(self.next)) {
            Some(range) => {
                let picture = sample(
                    &mut pass.file,
                    &mut pass.alpha,
                    range,
                    self.crop,
                    &self.info,
                )?;
                Some(alpha_plane(picture, &self.info)?)
            }
            None => None,
        };
        self.next += 1;
        Ok(DecodedImage {
            width: self.info.width,
            height: self.info.height,
            format: self.info.format,
            transform: self.info.transform,
            pixels: Pixels::Planar { planes, alpha },
            timings: DecodeTimings::default(),
            cicp: None,
        })
    }
}
