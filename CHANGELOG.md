# changelog

## [Unreleased]

- first version: `gambaran.open`, lazy decoding, animation frames and the buffer protocol.
- pixels keep the file's layout (YUV planes, CMYK, palette); `Image.convert()`
  gives gray or RGB.
- the decoder crates moved here from `vs-imageseqs`. `libheif` is gone: HEIC is
  decoded by `hpvcd` and every AVIF by `dav1d`.
- no longer supported compared with `libheif`: animated HEIC, AV1 inside HEIC and
  HEIC above 12 bits.
