# implementation notes

what to build next, from what two real projects use. surveyed on 2026-12-07:

- `nao-manga-rls` (`nmanga`): Pillow, with `wand` and `cykooz.resizer` for
  resizing and `jixelli` for JPEG and JPEG XL.
- `post-processor`: libvips through `pyvips`, with numpy and `jixel`.

the goal is that both can drop Pillow and libvips for reading and pixel work.

## where gambaran stands

done: open and probe, native layouts, `convert`, `resize`, `thumbnail`,
`icc_transform`, `Profile`, `Transform`, `with_profile`, `hasalpha`, frames,
EXIF, dpi, orientation, buffer protocol.

the largest hole: **an image can only come from a file.** there is no way to make
one from an array or a blank canvas, and none of crop, paste or lookup tables.

## fix first: `box` and `area` are not averages

`pic-scale`'s `box` and `area` both span twice the scale. measured against the
exact block mean on noise:

| factor | gambaran `area`, mean / max error | Pillow `BOX` |
| ---: | ---: | ---: |
| 2 | 28.9 / 122 | 0.50 / 1 |
| 4 | 14.4 / 68 | 0.32 / 1 |
| 16 | 3.6 / 16 | 0.26 / 1 |

0.7.15 is the latest release. `post-processor` relies on true area averaging
twice (`shrink`, and its own copy of OpenCV's `INTER_AREA` in `imaging.py`), and
`nmanga` offers `box`.

do: write our own area average for `area` (a short separable pass), keep `box` as
`pic-scale` has it, and report it upstream. check: within 1 of Pillow `BOX` at
integer and fractional factors, for every sample type.

## what `nmanga` uses

| Pillow | used for | gambaran today |
| --- | --- | --- |
| `Image.open`, `load` | everywhere | `gambaran.open`, `load` |
| `convert("L"/"RGB"/"RGBA"/"LA")` | everywhere (52 `convert` calls) | `convert`; `L` matches Pillow exactly (BT.601) |
| `np.asarray` | ML, deblur, analysis | buffer protocol |
| `Image.fromarray`, `frombytes`, `new`, `merge` | ML output, blank pages, spreads | **missing** |
| `save` (PNG, JPEG, quality) | everywhere | lukisan, see below |
| `crop` | margins, spread splitting | **missing** |
| `paste`, with a mask | spreads, epub overlays | **missing** |
| `point(lut)` | levels, posterize, sRGB to linear | **missing** (linear: `resize(linear=True)`) |
| `histogram`, `getextrema` | auto level, epub diff, gray detection | **missing** |
| `filter(MedianFilter(3))` | auto level | **missing** |
| `quantize` (fixed palette, none or Floyd-Steinberg) | posterize, dither, restoring `P` | **missing** |
| `getpalette`, `putpalette` | `P` pages | `palette` reads; no writing |
| `getchannel("A")`, `getbands` | alpha handling around ML | **missing** (`hasalpha`, `channels`) |
| `resize` (`BICUBIC`, `LANCZOS`) | alpha, epub diff | `resize("catmull-rom")`, `resize("lanczos3")` |
| `ImageOps.exif_transpose` | deblur | `open(apply_orientation=True)`, the default |
| `ImageOps.grayscale` | one template | `convert("L")` |
| `ImageChops.difference` | epub diff, gray detection | numpy |
| `ImageEnhance.Contrast`, `ImageMath` | one template, linear resize | a lookup table, or numpy |
| `getpixel`, `putpixel` | one template | numpy |
| `MAX_IMAGE_PIXELS` | 10 modules | no pixel limit found in the readers (not tested) |

### resizing in `nmanga`

`resizer.py` offers Pillow, `cykooz.resizer` and ImageMagick (`wand`) kernels,
and resizes `L` pages in linear light when shrinking, which is
`resize(linear=True)`.

- have a name here: nearest, bilinear (`linear`), bicubic and catmull-rom,
  mitchell, gaussian, lanczos (`lanczos3`), hamming, hanning, hermite, blackman,
  quadratic (`quadric`), kaiser, welsh (`welch`), bohman, bartlett, lagrange
  (`lagrange2`, `lagrange3`), robidoux, robidoux sharp, spline.
- missing: `sinc`, `sincfast`, plain `jinc`, `parzen`, `cosine`, `lanczossharp`.
- missing: **kernel parameters** (`--param-a`, `--param-b`: support, blur,
  cubic B and C, Kaiser beta, lobes). `pic-scale` has no public way to set them.
- a shared name is not a shared result. none of these were compared with
  ImageMagick.

do: decide whether `nmanga` keeps `wand` for the tunable kernels. if not, we need
our own separable resampler that takes a kernel and its parameters, which would
also cover `area` above.

## what `post-processor` uses

| libvips | used for | gambaran today |
| --- | --- | --- |
| `new_from_buffer`, `new_from_file` | loading | `open` |
| `fail_on="none"` | tolerate damaged pages | a truncated JPEG decodes, a truncated PNG raises |
| `new_from_array`, `new_from_memory` | ML output, PDF pixmaps, LUTs | **missing** |
| `black`, `insert`, `embed(extend="mirror")` | side by side pages, tile padding | **missing** |
| `crop` | halves, margins, tiles | **missing** |
| `rot("d90"/"d270")` | e-reader spreads | **missing** |
| `img[0]`, `img[0:3]`, `bandjoin`, `.bands` | channels, alpha | **missing** (`channels`) |
| `premultiply`, `unpremultiply` | around resize and ML | `resize` does it itself |
| `flatten(background)` | spread detection | **missing** |
| `maplut`, `identity` | levels, posterize, e-ink | **missing** |
| `hist_find`, `stats`, `min`, `max`, `getpoint` | levels, posterize, gray checks | **missing** |
| `median(3)` | levels | **missing** |
| `recomb` | luma with exact weights | **missing** (`convert("L")` is BT.601 only) |
| `cast`, `rint`, `floor`, arithmetic, `relational` | gray math, detection | `convert(bit_depth=...)`, numpy |
| `colourspace("srgb"/"b-w")` | mode changes, CMYK | `convert` |
| `colourspace("scrgb")` | linear gray resize | `resize(linear=True)` |
| `resize(kernel="lanczos3"/"mitchell"/"linear"/"cubic")` | downscaling | `resize` |
| `resize(kernel="mks2021")` | e-reader upscaling | **missing** in `pic-scale` |
| `shrink(16, 16)` | tint detection | `area`, once fixed |
| `thumbnail(path, w, height=h)` | web previews | `thumbnail`, but decodes the whole page |
| `icc_transform("srgb", embedded=True)` | non-sRGB pages | `icc_transform("srgb")` |
| `get("icc-profile-data")`, `remove` | profile checks | `profile.description`, `with_profile(None)` |
| `get("exif-data"/"xmp-data"/"orientation")` | JXL metadata | `exif`, `orientation`; XMP is prasasti-gambar's |
| `get("n-pages")`, `get_fields` | page info | `n_frames` |
| `palette`, `bits-per-sample` | rewrite `P` PNGs as they were | `P` opens, but reports 8 bits for a 2-bit file |
| `pngsave`, `webpsave`, `heifsave` | output | lukisan, see below |
| `concurrency_set`, `cache_set_max` | pool workers | `open(threads=...)`; there is no cache |

## work, in order

names follow Pillow where `nmanga` has the call and vips where only vips does.
images stay immutable: everything returns a new one.

### 1. making and cutting images

```python
gambaran.from_array(array, mode=None, *, bit_depth=None, profile=None)
gambaran.new("L", (width, height), color=255, bit_depth=8)
image.crop((left, top, right, bottom))
image.rot(90)  # clockwise; 180, 270
image.flip("horizontal")
```

- `from_array` takes any C-contiguous buffer of u8, u16 or f32, so numpy stays
  optional. it copies.
- an image made this way has no file behind it. `Image` holds a `Segment` today,
  so its header fields have to become optional first. this is the main refactor.
- rotating subsampled YUV swaps the subsampling, as orientation already does.

### 2. tables and statistics

```python
image.lut(table)  # 256 entries (1 << depth), or one table per channel
image.histogram()  # counts per channel
image.extrema()  # (low, high) per channel
```

these cover levels, posterize, e-ink and gray detection in both projects. release
the GIL; both projects call them from thread or process pools.

### 3. channels and composition

```python
image.channel(0)  # or "A"
gambaran.merge([r, g, b], "RGB")
image.flatten(background=255)
image.paste(other, (x, y), mask=None)
gambaran.join([left, right], direction="horizontal", background=255)
image.embed(x, y, width, height, extend="mirror")
```

### 4. filters and palettes

```python
image.median(3)
image.quantize(palette, dither="floyd-steinberg")  # or dither=None
image.quantize(colors=16)
image.convert("L", weights=(0.2126, 0.7152, 0.0722))
```

- `quantize` is what first lets `convert` produce `P`.
- keep the source bit depth of a palette file, so it can be written back.
- check `median` and Floyd-Steinberg against Pillow pixel for pixel: auto level
  thresholds were tuned on Pillow's output.

### 5. smaller gaps

- `thumbnail` decoding at reduced size: JPEG scaling, JPEG 2000 resolution levels
  and WebP scaling. this is most of why libvips is fast at previews.
- a tolerant mode for truncated files, if a damaged PNG page should still load.
- a pixel limit for untrusted input.

### 6. HDR tone mapping

[gainforge](https://github.com/awxkee/gainforge) 0.5.2. read from its source, not
yet built here.

- BSD-3-Clause OR Apache-2.0. uses `moxcms` 0.9.2, the version we have, and needs
  Rust 1.93 (we require 1.95).
- methods: tuned Reinhard, ITU-R BT.2408, filmic, ACES, Reinhard, extended
  Reinhard, Reinhard-Jodie, clamp, filmic spline, AgX (`agx`, `punchy`,
  `golden`, custom).
- working spaces: linear RGB, Yrg, JzAzBz (slow). each takes an exposure and
  gamut clipping; JzAzBz also the content peak.
- inputs: RGB and RGBA at 8, 10, 12, 14 and 16 bits, out at the same depth. float
  goes through `tonemap_linearized_lane`. gray and YUV need `convert` first.
- it takes the curve from the profile's CICP tag. our profiles from file colour
  codes and the `*-pq` and `*-hlg` built-ins carry one.
- it assumes SDR white at 203 nits.

proposed:

```python
image.tonemap(
    "srgb",
    method="bt2408",
    content_peak=1000,
    display_peak=203,
    space="rgb",
    exposure=1.0,
)
```

it belongs beside `icc_transform`, since it takes the same source profile rules.
needed with it:

- PQ and HLG fixtures, and a reference to compare with (libplacebo or FFmpeg).
- content light levels (`cLLi`, `mDCv`, `clli`), which no reader takes yet, to
  default `content_peak`.

gain maps (Ultra HDR JPEG, ISO 21496-1 in AVIF, HEIC and JPEG XL) are a separate
and larger job. `gainforge` applies them and parses the metadata (its `uhdr`
feature adds `serde` and `quick-xml`), but our readers do not extract the map.

## saving

gambaran does not encode; the README hands buffers to lukisan. what the two
projects write, to check against lukisan (not checked):

- PNG with a compression level, a row filter choice, and palette images at 1, 2,
  4 and 8 bits.
- JPEG with quality and progressive search, no JFIF marker (`nmanga`).
- JPEG XL: lossless, distance, quality, effort, threads, JPEG transcoding.
- WebP with quality; AVIF at 10 bits with `tune=iq` and effort.
- ICC, EXIF, XMP and orientation carried over.

## not ours

metadata: reading, writing and stripping EXIF and XMP is
[prasasti-gambar](https://github.com/noaione/prasasti-gambar)'s. we pass on only
what the decode already reads (profile, EXIF, dpi, orientation).

PDF handling (`pymupdf`, `pikepdf`, `pdfimages`), model inference (torch, ONNX
Runtime), FFT and signal processing (numpy, scipy), VapourSynth, `exiftool`,
`oxipng` and `jpegtran`.
