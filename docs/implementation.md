# implementation notes

what is left to build, and why. the list came from two projects surveyed on
2026-12-07, `nao-manga-rls` (Pillow, `wand`) and `post-processor` (libvips). what
they need for reading and pixel work is in; the README says how to use it.

## left out

### resizing kernels

kernel parameters (`--param-a`, `--param-b`: support, blur, cubic B and C,
Kaiser beta, lobes) are skipped: `pic-scale` has no public way to set them. keep
it for the far future. our own kernels (`kernels.rs`) could take them, but
`nmanga` keeps `wand` for that for now.

`sinc`, `sincfast`, `jinc`, `parzen`, `cosine`, `lanczossharp` and `mks2021` are
ours, in `kernels.rs`, run by the same separable pass as `area`. each was fitted
to the table `magick -filter X -define filter:verbose=true` prints, to its six
digits, and a whole picture agrees with ImageMagick 7.1.2 to one level at
upscales and downscales, in 8-bit RGB and gray and 16-bit gray; alpha matches
apart from colour under near-transparent pixels. `tests/test_kernels.py` holds
fixed values and, when `magick` is installed, compares live.

- `sincfast` is `sinc`: ImageMagick's polynomial agrees with it to a millionth.
- `jinc` is the separable `J1(pi x) / x`, cut at its third zero, as
  ImageMagick's plain `Jinc` is. the `ewa-*` and `lanczosN-jinc` kernels stay
  `pic-scale`'s.
- `J1` is its power series: no table of approximation constants.
- taps past an edge are dropped and the rest renormalised, as ImageMagick and
  Pillow do. `pic-scale` repeats the edge instead.
- a same-size resize is returned as it is, for every kernel. ImageMagick filters
  it, which only changes the result for kernels that do not pass through their
  samples (`jinc`, `lanczossharp`, `parzen`, `mks2021`).
- 8-bit gray, RGB and RGBA-less pictures (`fixed.rs`) go through integers: `i16`
  weights with 14 fractional bits, a first pass that reads the bytes and keeps
  `i16` with 6, a second that narrows, so the picture moves at a quarter of the
  f32 bytes. the result is within one level of the f32 path and of ImageMagick,
  and a flat area stays flat exactly. aarch64 has NEON for the sums
  (`std::arch`, bit for bit what the portable code gives, tested); x86-64 has
  only what the compiler makes of the portable code with AVX2 as the baseline,
  and that was never run here, only built. alpha, 16-bit, f32 and linear-light
  resizes still use the f32 lanes.
- 4000x3000 RGB to half, Apple M4: `sinc` 5.4 ms on ten threads and 27 ms on
  one, `area` 5 and 21 ms, `mks2021` 7 and 34 ms; `pic-scale`'s `lanczos3`
  is 2.3 and 8 ms, so it is still about 2.5x ahead per tap on one thread. the
  vertical pass is most of what is left. RGBA (about 15 ms for `sinc`) is the
  next thing to move onto the integer path.
- a persistent thread pool was tried and dropped: 15% on small pictures, nothing
  on large ones, and it does not survive `fork()` (Python's `multiprocessing`).
- still not here: `lanczos2sharp`, `lanczosradius` and the other ImageMagick
  names that are one of these with other parameters.

a shared kernel name is still not a shared result for `pic-scale`'s: its
`lanczos3` differs from ImageMagick's `Lanczos` by up to 29 levels (mean 0.3) on
a noisy test picture at 2x, worst at the border. the cause was not looked for.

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
