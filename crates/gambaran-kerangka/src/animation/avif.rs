//! AVIF image sequences, decoded with dav1d.
//!
//! A sequence stores its pictures in a track rather than as items. The sample
//! tables, read by [`super::sequence`], say where each one is and how long it is
//! shown; alpha is a second track of its own.
//!
//! The decoder is a forward cursor, so a backward request starts again from the
//! first sample.
//!
//! HEIC sequences share the container parser in [`super::sequence`] and have
//! their own adapter in [`super::heif`].

use std::{
    io::{Read, Seek, SeekFrom},
    ops::Range,
};

use crate::{
    decoder::{DecodeTimings, DecodedImage, ImageInfo, InputReader, Pixels, Source, image_error},
    error::{ImgSeqError, Result},
    formats::{
        Crop,
        avif::{coded_from, new_decoder, take_picture},
        coded::{Coded, alpha_plane, arrange, cut},
    },
};

use super::sequence::presentations;
use super::{AnimationDecoder, AnimationSource, Rate, SegmentInfo};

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
