//! HEIC image sequences, decoded with `hpvcd`.
//!
//! The container parser is [`super::sequence`]'s; the pictures are HEVC, whose
//! decoder takes them in decode order and gives them back in the order they are
//! shown, which with B pictures is not the same.
//!
//! The decoder cannot move between threads, so each track has a thread of its
//! own, which is only ever a frame ahead.

use std::{
    io::{Read, Seek, SeekFrom},
    ops::Range,
    sync::mpsc::{Receiver, SyncSender, sync_channel},
};

use hpvcd::{ChromaFormat, SampleBuf, VideoDecoder, VideoFrame};

use crate::{
    decoder::{DecodeTimings, DecodedImage, ImageInfo, InputReader, Pixels, Source, image_error},
    error::{ImgSeqError, Result},
    formats::coded::{Coded, PlanarLayout, alpha_plane, arrange},
};

use super::sequence::{Crop, cut, presentations};
use super::{AnimationDecoder, AnimationSource, Rate, SegmentInfo};

type Frames = Receiver<Result<VideoFrame>>;

/// One track: where its samples are, and its `hvcC`.
#[derive(Clone)]
struct Track {
    samples: Vec<Range<u64>>,
    config: Vec<u8>,
}

/// The NAL units of an `hvcC`, and the width of the length before each one in a
/// sample.
fn parameter_sets(config: &[u8]) -> Option<(usize, Vec<&[u8]>)> {
    let length = usize::from(config.get(21)? & 3) + 1;
    let mut units = Vec::new();
    let mut at = 23;
    for _ in 0..*config.get(22)? {
        let count = u16::from_be_bytes([*config.get(at + 1)?, *config.get(at + 2)?]);
        at += 3;
        for _ in 0..count {
            let size = usize::from(u16::from_be_bytes([*config.get(at)?, *config.get(at + 1)?]));
            units.push(config.get(at + 2..at + 2 + size)?);
            at += 2 + size;
        }
    }
    Some((length, units))
}

fn feed(decoder: &mut VideoDecoder, unit: &[u8]) -> Result<()> {
    let Some(&first) = unit.first() else {
        return Ok(());
    };
    decoder
        .process_nal((first >> 1) & 0x3f, unit)
        .map_err(ImgSeqError::from_display)
}

/// Decodes a track into `out` until it ends or nobody is listening.
fn run(
    source: &Source,
    track: &Track,
    threads: Option<usize>,
    out: &SyncSender<Result<VideoFrame>>,
) -> Result<()> {
    let broken = || ImgSeqError::new("the sequence has a broken sample or configuration");
    let mut file = source.open_reader()?;
    let mut decoder = threads.map_or_else(VideoDecoder::new, VideoDecoder::with_threads);
    let (length, units) = parameter_sets(&track.config).ok_or_else(broken)?;
    for unit in units {
        feed(&mut decoder, unit)?;
    }
    for range in &track.samples {
        // The range was checked against the file's length when the table was read.
        let mut data =
            vec![0; usize::try_from(range.end - range.start).map_err(ImgSeqError::from_display)?];
        file.seek(SeekFrom::Start(range.start))
            .and_then(|_| file.read_exact(&mut data))
            .map_err(ImgSeqError::from_display)?;
        let mut rest = data.as_slice();
        while !rest.is_empty() {
            let (size, tail) = rest.split_at_checked(length).ok_or_else(broken)?;
            let size = size.iter().fold(0, |size, &b| size << 8 | usize::from(b));
            let (unit, tail) = tail.split_at_checked(size).ok_or_else(broken)?;
            feed(&mut decoder, unit)?;
            rest = tail;
        }
        decoder.flush().map_err(ImgSeqError::from_display)?;
        for frame in decoder.take_frames(false) {
            if out.send(Ok(frame)).is_err() {
                return Ok(());
            }
        }
    }
    for frame in decoder.take_frames(true) {
        if out.send(Ok(frame)).is_err() {
            break;
        }
    }
    Ok(())
}

fn start(source: Source, track: Track) -> Frames {
    let threads = gambaran_dasar::threads::requested();
    let (out, frames) = sync_channel(1);
    std::thread::spawn(move || {
        if let Err(error) = run(&source, &track, threads, &out) {
            let _ = out.send(Err(error));
        }
    });
    frames
}

/// The next frame of a track, cut to the aperture.
fn take(frames: &Frames, crop: Option<Crop>, info: &ImageInfo) -> Result<Coded> {
    let label = info.label_path();
    // A closed channel is a track that ran out, or a decoder that panicked.
    let frame = frames
        .recv()
        .map_err(|_| image_error("decode", label, "the sequence ended early"))?
        .map_err(|error| image_error("decode", label, error))?;
    let yuv = frame.to_yuv();
    let layout = match yuv.chroma {
        ChromaFormat::Yuv420 => PlanarLayout::I420,
        ChromaFormat::Yuv422 => PlanarLayout::I422,
        ChromaFormat::Yuv444 => PlanarLayout::I444,
        _ => PlanarLayout::I400,
    };
    let bytes = |plane: SampleBuf| match plane {
        SampleBuf::U8(samples) => samples,
        SampleBuf::U16(samples) => samples.into_iter().flat_map(u16::to_ne_bytes).collect(),
    };
    let mut planes = vec![bytes(yuv.y)];
    if layout != PlanarLayout::I400 {
        planes.extend([bytes(yuv.cb), bytes(yuv.cr)]);
    }
    let picture = Coded {
        width: yuv.width,
        height: yuv.height,
        layout,
        depth: usize::from(yuv.bit_depth),
        planes,
    };
    match crop {
        Some(crop) => cut(picture, crop, label),
        None if (picture.width, picture.height) == (info.width as usize, info.height as usize) => {
            Ok(picture)
        }
        None => Err(image_error(
            "decode",
            label,
            "the sequence changed its size",
        )),
    }
}

struct HeifSource {
    source: Source,
    info: ImageInfo,
    crop: Option<Crop>,
    colour: Track,
    alpha: Option<Track>,
    /// The colour and alpha decoders of the pass through the file under way.
    pass: Option<(Frames, Option<Frames>)>,
    next: usize,
}

impl AnimationDecoder for HeifSource {
    fn seek(&mut self, index: usize) -> Result<()> {
        if index < self.next {
            self.pass = None;
            self.next = 0;
        }
        Ok(())
    }

    fn next_presentation(&mut self) -> Result<DecodedImage> {
        let (colour, alpha) = self.pass.get_or_insert_with(|| {
            (
                start(self.source.clone(), self.colour.clone()),
                self.alpha
                    .clone()
                    .map(|track| start(self.source.clone(), track)),
            )
        });
        let planes = arrange(take(colour, self.crop, &self.info)?, &self.info)?;
        let alpha = match alpha {
            Some(frames) => Some(alpha_plane(
                take(frames, self.crop, &self.info)?,
                &self.info,
            )?),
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

/// Describes a HEIC sequence's timeline without decoding it.
///
/// Returns `None` for a file that is not a sequence, which leaves it on the
/// still-image path.
///
/// # Errors
///
/// Returns [`ImgSeqError`] when the file is a sequence whose timeline or sample
/// tables cannot be read.
pub(crate) fn segment_info(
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
    let incomplete = || image_error("probe", label, "the sample tables are incomplete");
    // Pictures come out in the order they are shown, whatever order they are in.
    let presentations = presentations(&sequence.timing, true, label)?;
    let track = |samples: Vec<Range<u64>>, config: Option<Vec<u8>>| match config {
        Some(config) if samples.len() >= presentations.len() => Ok(Track { samples, config }),
        _ => Err(incomplete()),
    };
    let colour = track(sequence.samples, sequence.config)?;
    // The still picture says whether there is alpha.
    let alpha = match crate::pixel::alpha_channel(info.color_type) {
        Some(_) => Some(track(
            sequence.alpha.ok_or_else(incomplete)?,
            sequence.alpha_config,
        )?),
        None => None,
    };
    if let Some(crop) = sequence.crop {
        info.width = crop.width;
        info.height = crop.height;
    }
    let source = std::sync::Arc::new(AnimationSource::new(
        info.source.clone(),
        Box::new(HeifSource {
            source: info.source.clone(),
            info: info.clone(),
            crop: sequence.crop,
            colour,
            alpha,
            pass: None,
            next: 0,
        }),
    ));
    Ok(Some(SegmentInfo {
        info,
        rate: Rate::new(i64::from(sequence.timing.timescale), 1),
        presentations,
        decoder: source,
        fps,
        loop_count: None,
    }))
}
