# implementation notes

what is left to build, and why. the list came from two projects surveyed on
2026-12-07, `nao-manga-rls` (Pillow, `wand`) and `post-processor` (libvips). what
they need for reading and pixel work is in; the README says how to use it.

## left out

### resizing kernels

not wanted for now. `nmanga` keeps `wand` for these.

- kernel parameters (`--param-a`, `--param-b`: support, blur, cubic B and C,
  Kaiser beta, lobes). `pic-scale` has no public way to set them.
- `sinc`, `sincfast`, plain `jinc`, `parzen`, `cosine`, `lanczossharp`.
- `mks2021`, which `post-processor` uses for e-reader upscaling.
- a shared kernel name is not a shared result: none were compared with
  ImageMagick.

`pic-scale`'s `box` spans twice the scale, so it is not an average; our `area`
is. report it upstream.

### tone mapping

`gainforge` 0.5.2 offers more than we pass on:

- its Yrg working space tints neutral gray and its JzAzBz one puts curves made
  for light onto a perceptual lightness. both are worth reporting; until then
  mapping is in linear RGB only, with no `space` argument.
- its 8-bit mappers come out far darker than the others, so 8-bit pictures are
  mapped at 16 bits.
- its BT.2408 curve reads 1.0 as the content peak while its PQ and HLG tables do
  not scale to that. `tone.rs` corrects with the exposure: check this when
  updating.
- custom AgX looks and filmic spline parameters have no arguments here.

### gain maps

- Apple's own HEIC gain map, from before ISO 21496-1, is not read.
- the alternate ICC profile of a JPEG XL `jhgm` box is not decoded, so a map made
  in alternate colours applies in the picture's.
- there is no way to make one; `lukisan` writes `jhgm`.

### smaller

- reduced-size decoding is for JPEG, WebP and JPEG 2000. progressive JPEG gains
  much less than baseline.
- `allow_truncated` is for PNG stills, not animations or other formats.

## saving

gambaran does not encode. checked against `lukisan`'s sources on 2026-12-07, it
has what the two projects write: PNG compression level, row filter and palettes
at 1, 2, 4 and 8 bits; JPEG quality, progressive search and no JFIF marker; JPEG
XL lossless, distance, quality, effort, threads and JPEG transcoding; WebP
quality; AVIF at 10 bits with `tune=iq`.

one gap on its side: `lukisan.gambaran.encode_png` refuses `P` images, so they go
through `lukisan.png.encode` with `format="indexed"`.

## not ours

- metadata: reading, writing and stripping EXIF and XMP is
  [prasasti-gambar](https://github.com/noaione/prasasti-gambar)'s. we pass on
  only what the decode already reads (profile, EXIF, dpi, orientation, HDR peak
  and gain map numbers).
- levels, posterize, gray shades and deblur are
  [genga-panel](https://github.com/noaione/genga-python)'s.
- PDF handling (`pymupdf`, `pikepdf`, `pdfimages`), model inference (torch, ONNX
  Runtime), FFT and signal processing (numpy, scipy), VapourSynth, `oxipng` and
  `jpegtran`.
