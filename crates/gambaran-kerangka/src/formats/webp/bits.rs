//! WebP bitstreams read on their own, for animation rectangles and TIFF strips.

use wpd::api::{Decoder as WpdDecoder, Options as WpdOptions};
use wpd::image::Format as WpdFormat;

/// Decodes one animation rectangle's payload into interleaved RGBA.
///
/// The payload is an `ANMF` frame's own chunks -- an optional `ALPH` followed
/// by `VP8` or `VP8L` -- with no RIFF wrapper, because the wrapper belongs to
/// the whole animation. [`raw_input`] is the slice of it wpd reads, and RGBA
/// is always asked for, because the canvas the rectangle is drawn onto is
/// RGBA whatever the frame itself carries.
///
/// The rectangle the `ANMF` header states bounds the decode, so a bitstream
/// asking for more than the container says is refused before anything that
/// size is allocated rather than after.
///
/// # Errors
///
/// Returns a message naming what was refused, for the caller to qualify with
/// the path it was reading.
#[cfg_attr(not(feature = "webp"), allow(dead_code))]
pub(crate) fn decode_rectangle(
    payload: &[u8],
    width: u32,
    height: u32,
) -> std::result::Result<(u32, u32, Vec<u8>), String> {
    decode_into_buffer(
        raw_input(payload)?,
        WpdFormat::Rgba,
        4,
        width.saturating_mul(height),
    )
}

/// The slice of an animation rectangle's payload that wpd reads as input.
///
/// A frame's payload is a chunk sequence, and wpd takes two of its shapes
/// directly: a frame that carries alpha is its `ALPH` chunk followed by the
/// coding chunk, headers and padding included, and a frame without one is the
/// coding chunk's *body*, because a bare `VP8` or `VP8L` bitstream is what its
/// simple path expects. Handing the second shape over with its own chunk header
/// was reproduced as `not a WebP file` while the body decodes, and that is the
/// adaptation libwebp's own reader did not need: it accepted the sequence
/// either way.
fn raw_input(payload: &[u8]) -> std::result::Result<&[u8], String> {
    if payload.starts_with(b"ALPH") {
        return Ok(payload);
    }
    let coding = payload
        .get(..4)
        .ok_or_else(|| "the frame holds no bitstream".to_string())?;
    if coding != b"VP8 " && coding != b"VP8L" {
        return Err("the frame is not a webp bitstream".to_string());
    }
    let size = payload
        .get(4..8)
        .and_then(|size| <[u8; 4]>::try_from(size).ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| "the frame's chunk header is truncated".to_string())?;
    payload
        .get(8..8usize.saturating_add(size as usize))
        .ok_or_else(|| "the frame's bitstream runs past its chunk".to_string())
}

/// Decodes one standalone webp bitstream into interleaved rows.
///
/// A tiff strip holds a whole bitstream of its own, with no container around
/// it, so this is a still from wpd's point of view. The channel count is the
/// page's: three samples ask for rgb and four for rgba, which is what gives a
/// strip that carries alpha somewhere to put it. `limit` is the pixel count of
/// the page the strip belongs to, so a bitstream that asks for more than the
/// page can hold is refused before anything that size is allocated.
///
/// # Errors
///
/// Returns a message naming what was refused, for the caller to qualify with
/// the path it was reading.
#[cfg_attr(not(feature = "tiff"), allow(dead_code))]
pub(crate) fn decode_packed(
    data: &[u8],
    channels: usize,
    limit: u32,
) -> std::result::Result<(u32, u32, Vec<u8>), String> {
    let format = match channels {
        3 => WpdFormat::Rgb,
        4 => WpdFormat::Rgba,
        other => {
            return Err(format!(
                "a webp strip of {other} channels is not a layout this reader has"
            ));
        }
    };
    decode_into_buffer(data, format, channels, limit)
}

/// Decodes one webp bitstream into an interleaved buffer of `channels` samples
/// a pixel.
///
/// Both callers are one picture out of one bitstream -- an animation rectangle
/// and a tiff strip -- so the walk from the decoder to an owned buffer is the
/// same one twice: a decoder of one internal thread, the format the caller
/// asked for, the picture it read, and that picture's rows copied out.
fn decode_into_buffer(
    data: &[u8],
    format: WpdFormat,
    channels: usize,
    limit: u32,
) -> std::result::Result<(u32, u32, Vec<u8>), String> {
    let mut decoder = WpdDecoder::new();
    decoder
        .set_options(WpdOptions {
            // One internal thread, as the still path sets: the plugin's
            // parallelism is the lookahead pool, and wpd's automatic setting
            // would give every worker a pool of its own.
            n_threads: gambaran_dasar::threads::requested().unwrap_or(1) as _,
            frame_size_limit: limit,
            ..WpdOptions::default()
        })
        .map_err(|error| error.to_string())?;
    decoder
        .set_format(format)
        .map_err(|error| error.to_string())?;
    decoder
        .open_borrowed(data)
        .map_err(|error| error.to_string())?;
    let picture = decoder
        .next_frame()
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "the bitstream holds no picture".to_string())?;
    let width =
        u32::try_from(picture.width()).map_err(|_| "the picture states no size".to_string())?;
    let height =
        u32::try_from(picture.height()).map_err(|_| "the picture states no size".to_string())?;
    let row = usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(channels))
        .ok_or_else(|| "the picture is too wide to decode".to_string())?;
    let size = usize::try_from(height)
        .ok()
        .and_then(|height| row.checked_mul(height))
        .ok_or_else(|| "the picture is too large to decode".to_string())?;
    let mut buffer = vec![0u8; size];
    for (index, source) in picture.rows_of(0).enumerate() {
        let Some(target) = buffer.get_mut(index * row..index * row + row) else {
            break;
        };
        let copied = row.min(source.len());
        target[..copied].copy_from_slice(&source[..copied]);
    }
    Ok((width, height, buffer))
}
