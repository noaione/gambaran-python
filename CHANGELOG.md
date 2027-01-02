# changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/), and the
project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Cargo features:** `gambaran` and `gambaran-kerangka` gate each format behind a
  feature (`avif`, `bmp`, `dds`, `exr`, `farbfeld`, `gif`, `hdr`, `heif`, `icns`,
  `ico`, `jls`, `jp2`, `jpeg`, `jxl`, `jxr`, `pfm`, `png`, `pnm`, `qoi`, `tga`,
  `tiff` and `webp`), all enabled by default. Selecting a subset drops the
  decoders and optional dependencies it does not need; a file whose reader was
  left out reports that its reader is not compiled in. `ico` enables `bmp` and
  `png`, `icns` enables `png` and `jp2`, and `tga` enables `bmp`. `heif` and
  `avif` are independent and share the common ISO-BMFF parser. A container whose
  brand says HEIF but whose items are AV1/AV2 (or the reverse) is handed to the
  matching reader, or fails as that reader not being compiled in when it is off.
- **Rust API:** `gambaran` crate with lazy image loading, metadata, conversion,
  resizing, tone mapping, ICC transforms, gain maps and editing operations;
  `gambaran-operasi` holds the pure raster operations.
  - `Image::format()`, `Image::source()`, and `Image::is_original()` expose the
    content-identified format, the original file or byte source, and whether the
    image still matches that source (first frame, no pixel edits, and no
    replaced ICC profile). `Format` and `Source` are re-exported at the crate
    root.
- **Tests:** Rust integration coverage for the API, operations, formats, limits,
  tone mapping and gain maps.
- **TIFF:** CIE, ICC and ITU L\*a\*b\* (8- and 16-bit, with optional alpha)
  converted to sRGB; 3/5/6/7-bit gray, 9 to 15-bit gray/RGB/RGBA,
  heterogeneous `BitsPerSample` such as RGB565, and 24- and 64-bit float
  samples; old-style LSB LZW, CCITT RLEW (`32771`), raw Deflate without a
  zlib header, TIFF 6.0 OldJPEG tables and interchange streams, sparse
  chunks, inferred missing strip/tile byte counts, unspecified `ExtraSamples`
  dropped, odd-dimension and extra YCbCr subsamplings (converted to RGB),
  horizontal predictors over sub-byte samples, predictors on uncompressed
  pages ignored, and 8-bit low-byte `ColorMap` palettes.

### Fixes

- **HDR**: Fix possible overflowing when decoding some images

### Changed

- **Crates:** the pyo3 bindings move to `gambaran-python` (Python package and
  import stay `gambaran`), and `crates/gambaran` is now the Rust API.
- **OpenEXR:** decoding uses `rusty_exr` instead of `exr`, and probing reads only
  the header prefix instead of the whole file.

### Performance

- **DDS:** DXT1, DXT3 and DXT5 decode straight into the output scanlines with
  AArch64 NEON and x86\_64 SSSE3 kernels, scoped multithreading on surfaces of
  1 MP and larger, and partial file reads that skip trailing mipmaps and extra
  surfaces; large DXT1/DXT3/DXT5 surfaces decode about 6x to 8x faster on one
  thread and 8x to 17x faster with multithreading.
- **OpenEXR:** PIZ decoding is about 1.63x faster than with `exr`.
- **TGA:** uncompressed and RLE rasters decode straight into the output buffer
  instead of an intermediate copy, reading large RGB/RGBA images about 1.2x to
  2.2x faster than `zune-tga` and long-run RLE about 10x faster.
- **HDR:** the raster is written straight into one interleaved RGB f32 buffer,
  and the per-scanline component planes are reused; large flat and RLE pictures
  decode about 7x faster than before and 2.2x to 2.6x faster than `zune-hdr`.
- **TIFF:** custom reusable LZW and 13-bit LUT CCITT fax decoders, reusable
  Deflate state with raw deflate and `zune-inflate` for horizontal-predictor
  streams, in-place byte-order and predictor passes, direct-into-buffer
  strip decoding and scoped multithreaded band decoding (faster than
  `zune-tiff` across single- and multi-threaded reads).
- **Resizing:** `linear=True` no longer makes three float copies of the image.
  `area` and the other kernels of our own go through it a few lines at a time,
  and pic-scale's get a single copy. On an M4, halving a 52 MP gray page with
  `area` fell from 135 to 54 ms on one thread and from 106 to 11 ms on eight.

### Build

- `exr` is replaced by `rusty_exr`; licence notices collect from
  `crates/gambaran-python`.
- Bump `zune-core`, `zune-jpeg` and `zune-png` to `9c159d7`.
- Drop `hayro-ccitt` (replaced by our own CCITT fax decoder) and depend on
  `zune-inflate` directly from the pinned `zune-image` revision.
- Bump `lzma-rust2` to `0.27.0` and `pure_jpegls` to `4.1.0`.
- Bump `hpvcd` to `0.3.10` and `pic-scale` to `0.7.18`, which pulls `novtb`
  `0.2.1` and `pxfm` `0.2.2`.
- Bump `tealdust` to `0.1.9`
- Bump `jxl` to specific git pin to improve lossless decoding.
- AVIF drives `dav1d-sys` directly instead of wrapping `dav1d`, allocating decoded
  pictures into the reader's own planes; the AVIF and AV2 readers share
  `formats/avif`.
- Enable more `moxcms` features.
- Disable default features on the decoder dependencies and list only the
  features they use (`std` for `half` and `weezl`, `part2` and `legacy-decode`
  for `pure_jpegls`, `asm` and `threads` for `wpd`); `pure_jpegls` no longer
  builds its encoder.

## [0.0.3] - 2026-12-17

### Added

- **Modes:** `I;16`, `I;16S`, `I;32` and `I;32S`, unsigned and signed 16 and
  32-bit gray, so `from_array`, `new`, `merge`, `convert`, resizing, filters and
  the buffer protocol keep integer samples instead of clamping them. `I` is
  accepted as another name for `I;32S`, and 32-bit unsigned `RGB`/`RGBA` keep
  their `uint32` samples with `bit_depth == 32` and `is_float == False`.
- **TIFF:** signed 16-bit gray pages, signed or unsigned 32-bit gray pages and
  unsigned 32-bit RGB pages, including LERC `I16`/`I32`; one, two and four-bit gray keeps its own width
  instead of being scaled to eight; three-bit palettes; and half-float
  gray+alpha, widened exactly.
- **JPEG:** enabled sequential and progressive arithmetic-coded JPEG decoding via
  `zune-jpeg`'s `arith` feature, and lossless Huffman-coded 8-bit gray and RGB.
- **TIFF:** the container is read by this tree over `gamut-ifd`. Strips and tiles
  decode here for uncompressed, LZW, Deflate, LZMA, Zstandard, PackBits, CCITT
  G3/G4, JPEG, JPEG 2000, LERC and WebP, including planar pages, palettes, YCbCr at
  4:2:0/4:2:2/4:4:4, horizontal and floating predictors, reversed bit order,
  16-bit and 32-bit float samples, and BigTIFF. JPEG 2000-in-TIFF and libtiff's
  LZMA header are new.
- **GIF:** the container and its LZW stream are read here: global and local
  palettes, transparency, interlacing, disposal, timing, loop count and the ICC
  application extension.
- **PFM:** Portable Float Map `PF`/`Pf` files, in either byte order, read as
  32-bit float gray or RGB.
- **ICNS:** Apple icon files, taking the largest PNG or JPEG 2000 element at
  its own mode and the legacy 32-bit ARGB elements.
- **ICO:** DIB payloads at 16, 24 and palette depths, and PNG payloads in their
  own mode rather than forced to RGBA8.
- **JPEG XR:** 16- and 32-bit fixed-point gray samples, as `I;16S` and `I;32S`.
- **OpenEXR:** `UINT` channels are handed out as unsigned 32-bit gray, RGB or
  RGBA instead of being converted to float.
- **JPEG-LS:** lossless `.jls` stills through `pure_jpegls`, in 8- and 16-bit
  gray and RGB.
- **JPEG XR:** `.jxr`, `.wdp` and `.hdp` stills through `openreadout-jpegxr`,
  in 8- and 16-bit and float gray, gray+alpha, RGB and RGBA.
- `Image.drop_alpha`, to remove the alpha channel and keep everything else.
- **Resize:** the kernels `sinc`, `sincfast`, `jinc`, `parzen`, `cosine`,
  `lanczossharp` and `mks2021`, written here to match ImageMagick; `area` now
  uses `threads` too, and both run vectorised passes.
- **Resize:** 8-bit gray, RGB and four-channel-without-alpha pictures resize in
  integers (NEON on aarch64), about 3 to 5 times faster again; within one level of
  the float result.
- `Image.min_filter` and `Image.max_filter`, up to 255 wide; a 3x3 on 12 MP RGB
  takes 8 ms where Pillow's `MinFilter` takes 1.5 s.
- `Image.blur`: exact Gaussian, box and stack blurs on `libblur`, with colour
  weighed by alpha.
- `Image.filter`, convolution with any odd kernel on 8-bit, 16-bit and float
  images, on `libblur`; 4 to 11 times faster than Pillow's `ImageFilter.Kernel`.
- `allow_truncated` also covers farbfeld, binary netpbm, and uncompressed BMP and
  TGA: the rows a cut-off file lacks read as zero.

### Changed

- **Convert:** RGB to gray defaults to BT.709 weights `(0.2126, 0.7152, 0.0722)`,
  the primaries of sRGB, where it used Pillow's BT.601 ones. Pass
  `weights=(0.299, 0.587, 0.114)` for the old values.
- **TIFF:** JPEG strips decode through the same `zune-jpeg` revision as standalone
  JPEG, which moves them closer to libjpeg-turbo: at most one level of difference
  where the old `tiff` crate differed by up to four.

### Performance

- **TIFF:** on a release build with 2048x2048 pages, LZW fell from 37.1 to
  31.1 ms, tiled planar LZW from 35.4 to 27.2 ms, YCbCr from 8.0 to 2.1 ms, CMYK
  from 63.7 to 37.7 ms, and JPEG from 13.7 to 8.9 ms. Deflate, PackBits and CCITT
  G3 are no slower than the reader they replace.
- **GIF:** a 20-frame 512x512 animation decodes in 11.5 ms where the old reader
  took 17.2 ms; a 1024x1024 still in 4.1 ms from 6.6 ms; an animation probe in
  0.09 ms from 0.18 ms.

### Build

- **HEIC**: Bump hpvcd to `0.3.8` which contains the alpha bugfix
- **JPEG**: Bump zune-jpeg and core
- **Resize**: Bump `pic-scale` to `0.7.17`
- **Decoders:** `gamut-ifd` 3.0.0 and `half` replace the `tiff` crate; `gif` is
  gone and `weezl` is 0.2.1. `tiff_plain.rs` is deleted.

## [0.0.2] - 2026-12-08

### Build

- **Wheels:** run separate `maturin` builds for `3.12`, `3.14t`, and `3.15` on
  Linux, macOS, and Windows so `cp312-abi3` covers CPython 3.12+ instead of
  falling back to `cp312-cp312`.
- **CI:** validate release wheels on CPython 3.13 alongside `3.12`, `3.14t`, and
  `3.15`, and cache `vcpkg` / pinned `dav1d` native builds.

## [0.0.1] - 2026-12-08

Initial release.

### Added

- **Core loading & buffers:** `gambaran.open` with lazy decoding, zero-copy
  read-only buffer protocol output, `max_pixels` safety limit,
  `allow_truncated` for partial PNGs, configurable decoder `threads`, native
  layout preservation (YUV planes with `chroma_site`, CMYK, palette), and
  `ImageLayout` / `YuvLayout` in `gambaran-dasar` for external Rust extensions.
- **Formats & animations:** PNG/APNG, JPEG, JPEG XL, WebP, GIF, TIFF (multi-page
  via `n_frames`/`frame`, half-float, fax G3, Zstandard, LZMA, tiled LZW,
  planar tiles, compressed/tiled palettes, and compressed/tiled YCbCr), AVIF via
  `dav1d`, HEIC stills and sequences via `hpvcd`, JPEG 2000, OpenEXR, Radiance
  HDR, BMP, ICO, TGA, DDS, PNM, farbfeld, and QOI.
- **Conversion, resizing & editing:** `Image.convert` (gray/`F`, RGB, CMYK,
  YUV, `LAB`/`XYZ` depth and alpha, custom luma `weights`), `Image.resize` (with
  exact `area` averaging), `Image.thumbnail` (reduced-size decoding for JPEG,
  WebP, and JPEG 2000 unless `linear=True`), spline36 chroma upsampling,
  `from_array`, `new`, `merge`, `join`, `crop`, `rot`, `flip`, `lut`,
  `histogram`, `extrema`, `channel`, `hasalpha`, `flatten`, `paste`, `embed`,
  `median`, `quantize`, `palette_bit_depth`, `with_planes`, and `with_palette`.
- **Colour management & HDR:** `Image.icc_transform`, reusable `Transform`,
  `Profile` (`Image.profile`, `Image.with_profile`), `LAB`/`XYZ` modes,
  `Image.tonemap` (`rgb`, `yrg`, `jzazbz`) with `content_peak`, and ISO
  21496-1 / Ultra HDR gain maps (`Image.gain_map`, `Image.apply_gain_map`) for
  JPEG, AVIF, HEIC, and JPEG XL.

### Fixed

- Read `Image.dpi` when a JPEG only states density in its JFIF header.
- Decode TIFFs with reversed bit order (`FillOrder=2`) accurately and divide
  associated alpha out of colour channels.

### Notes

- 16-bit unsigned grayscale now reports `I;16` rather than `L`; `bit_depth`
  still states the width, and `L` keeps its 8-bit and `bit_depth=32` (float)
  behavior.
- Decoder crates migrated from `vs-imageseqs`, replacing `libheif` with `hpvcd`
  for HEIC and `dav1d` for all AVIF decoding; AV1 inside HEIC and HEIC depths
  above 12 bits are not supported.
