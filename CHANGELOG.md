# changelog

## [Unreleased]

## [0.0.2] - 2026-12-08

### Build

- properly build for cp312 ABI3 minimum

## [0.0.1] - 2026-12-08

- first version: `gambaran.open`, lazy decoding, animation frames and the buffer protocol.
- pixels keep the file's layout (YUV planes, CMYK, palette).
- `Image.convert(mode, bit_depth=, subsampling=, matrix=, full_range=)` converts
  between gray, RGB, CMYK and YUV; float gray is mode `F`.
- `Image.resize`, `Image.thumbnail` and `Image.icc_transform`.
- `Profile`, to read, build and change ICC profiles; `Image.profile` and
  `Image.with_profile`.
- `Transform`, a colour transform made once and applied to many images, with
  black point compensation and moxcms's options.
- `LAB` and `XYZ` modes from `icc_transform`.
- `Image.hasalpha`.
- `Image.chroma_site`, and `YuvLayout` in `gambaran-dasar` for other extensions
  to read YUV images.
- fixed: `Image.dpi` was None for a JPEG that states it only in its JFIF header.
- `Image.with_planes`, to put processed samples back, YUV included, without
  losing the layout or metadata.
- `Image.with_palette`, to change a palette's colours and keep its indices.
- `Image.convert` changes the depth or alpha of `LAB` and `XYZ` images.
- every page of a multi-page TIFF, by `Image.n_frames` and `Image.frame`.
- HEIC image sequences.
- compressed and tiled palette TIFFs.
- TIFF with fax G3, Zstandard or LZMA, tiled LZW, planar tiles, and compressed
  or tiled YCbCr.
- fixed: TIFF with a reversed bit order (`FillOrder=2`) decoded to wrong pixels.
- fixed: TIFF with associated alpha handed out premultiplied colour.
- half float TIFF. signed and 32 bit integer pages are refused when opened.
- `from_array`, `new`, `merge` and `join`; `Image.crop`, `rot`, `flip`, `lut`,
  `histogram`, `extrema`, `channel`, `flatten`, `paste` and `embed`.
- the `area` kernel is now the exact area average.
- `Image.median`, `Image.quantize`, `Image.palette_bit_depth` and
  `convert(weights=)`.
- `Image.tonemap` for HDR, in `rgb`, `yrg` or `jzazbz`, and
  `Image.content_peak`.
- gain maps of JPEG, AVIF, HEIC and JPEG XL: `Image.gain_map` and
  `Image.apply_gain_map`.
- `open(max_pixels=)` and `open(allow_truncated=)`.
- `thumbnail` of an unread JPEG, WebP or JPEG 2000 file decodes it at reduced
  size, unless `linear=True`.
- decodes use every core; `open(..., threads=)` limits them.
- chroma is upsampled with spline36: in `convert()`, and in the planes of
  odd-sized pictures.
- the decoder crates moved here from `vs-imageseqs`. `libheif` is gone: HEIC is
  decoded by `hpvcd` and every AVIF by `dav1d`.
- no longer supported compared with `libheif`: AV1 inside HEIC and
  HEIC above 12 bits.
