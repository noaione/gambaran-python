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

only `gainforge`'s curves are used (0.5.2 here); the pipeline around them is in
`tone.rs`. its own is not, and these are worth reporting upstream:

- luminance weights come from the D50 adapted profile matrix.
- the Yrg working space tints neutral gray, and the JzAzBz one puts curves made
  for light onto a perceptual lightness.
- the 8-bit mappers come out far darker than the others.
- the BT.2408 curve reads 1.0 as the content peak while the PQ and HLG tables do
  not scale to that.

the three spaces were compared with `colour-science` on random colours, to about
one 8-bit code. how much colourfulness `jzazbz` keeps as highlights dim is our
own choice: it falls with lightness.

filmic spline runs on its default parameters.

### gain maps

only ISO 21496-1 and the Ultra HDR XMP are read, not Apple's earlier HEIC gain
map. making one is `lukisan`'s side.

### smaller

- reduced-size decoding is for JPEG, WebP and JPEG 2000. progressive JPEG gains
  much less than baseline.
- `allow_truncated` is for PNG stills and the raw formats (farbfeld, binary
  netpbm, uncompressed BMP and TGA), not animations or other formats. QOI and
  run-length coding have no length to pad to; GIF, APNG and TIFF would need to
  keep the pages read before the cut instead.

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
