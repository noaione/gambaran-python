# gambaran

fast image loading for Python. pixels come out as ordinary read-only buffers, so
NumPy, `lukisan` and anything else that speaks the buffer protocol can use them
without a copy.

## quickstart

```python
import numpy as np

import gambaran

image = gambaran.open("page.png")  # a path or bytes; only the header is read
print(image.size, image.mode, image.bit_depth)

if image.mode in ("YUV", "YUVA"):
    planes = [np.asarray(plane) for plane in image.planes]  # Y, U, V and any alpha
else:
    pixels = np.asarray(image)  # decodes now; read-only

rgb = np.asarray(image.convert())  # gray or RGB(A), whatever the file holds
floats = np.asarray(image.convert(bit_depth=32))  # same, 0.0 to 1.0

for index in range(image.n_frames):
    frame = image.frame(index)
    print(frame.duration, len(frame.tobytes()))
```

the pages of a multi-page TIFF are counted and read the same way. each page has
its own size and mode, no `duration`, and `is_animated` stays false.

## modes

pixels come out the way the file holds them until you ask for something else.

| mode | what you get |
| --- | --- |
| `L`, `LA`, `RGB`, `RGBA` | one `(height, width, channels)` buffer |
| `F` | float gray, `(height, width)` |
| `CMYK`, `CMYKA` | the inks, 0 meaning none (JPEG, TIFF) |
| `P` | `(height, width)` indices and `image.palette` (PNG, GIF, BMP, TGA, TIFF, JPEG 2000) |
| `YUV`, `YUVA` | `image.planes`, plus `image.subsampling` and `image.cicp` (AVIF, HEIC, lossy WebP, YCbCr TIFF, JPEG 2000) |

- `planes` stay subsampled, except that an odd size is upsampled to 4:4:4.
  converting out of YUV upsamples any chroma. both use spline36.
- JPEG is handed out as RGB, as is a TIFF whose YCbCr matrix has no standard
  code. animation frames of palette and WebP files are composed into RGBA.
- above 8 bits the samples are `uint16` with the value in the low bits
  (a 10-bit white is 1023). float images are `float32`.
- the file's orientation is applied unless you pass `apply_orientation=False`.
  `exif` is adjusted to match, so saving it does not rotate twice.
- `icc_profile`, `exif` and `dpi` are passed through. the profile is applied
  only when you ask (`icc_transform`, `thumbnail`); `convert()` between gray,
  RGB and CMYK drops it.
- for anything more with metadata (XMP, JPEG XL and HEIF EXIF, writing,
  stripping), use [prasasti-gambar](https://github.com/noaione/prasasti-gambar).
- failures raise `gambaran.DecodeError`; file system errors raise `OSError`.
- for input you do not trust, `open(source, max_pixels=100_000_000)` refuses a
  larger picture before decoding it. `allow_truncated=True` loads what a cut-off
  PNG still holds.

## converting

`convert()` returns a new image. what you leave out is kept from the source.

```python
image.convert()  # gray or RGB(A), whatever the file holds
image.convert("RGB", bit_depth=16)
image.convert("F")  # float gray; bit_depth=32 makes any mode float
image.convert("CMYK")
image.convert("YUV", subsampling="4:2:0", bit_depth=10, matrix="bt709", full_range=False)
```

- modes: `L`, `LA`, `F`, `RGB`, `RGBA`, `CMYK`, `CMYKA`, `YUV`, `YUVA`. not `P`,
  which needs a palette chosen first.
- depths: 8, 10, 12, 16 and 32 (float, integer white at 1.0). YUV is 8, 10 or 12.
- `matrix` is `bt601`, `bt709` or `bt2020`. YUV to YUV with the same matrix does
  not go through RGB.
- an odd width or height cannot be subsampled and stays 4:4:4.
- CMYK is converted with a plain formula, without a profile.
- chroma is upsampled with spline36 and downsampled by averaging.

## resizing

```python
image.resize((800, 600))
image.hasalpha()  # as in vips
image.resize(scale=0.5, kernel="spline36")
image.resize((800, 600), linear=True)  # filter light, not encoded values
image.thumbnail((256, 256))  # fits inside, never enlarges
image.thumbnail((256, 256), crop=True)  # fills the box
```

- every mode and depth resizes, and keeps its layout: YUV planes stay planes and
  CMYK stays CMYK. a palette is expanded to RGB(A) first.
- kernels: every one `pic-scale` has, under its own name, `lanczos3` by default:
  `bilinear`, `nearest`, `cubic`, `mitchell-netravalli`, `catmull-rom`,
  `hermite`, `bspline`, `hann`, `bicubic`, `hamming`, `hanning`, `ewa-
  hanning`, `blackman`, `ewa-blackman`, `welch`, `quadric`, `ewa-quadric`,
  `gaussian`, `sphinx`, `bartlett`, `robidoux`, `ewa-robidoux`, `robidoux-
  sharp`, `ewa-robidoux-sharp`, `spline16`, `spline36`, `spline64`, `kaiser`,
  `bartlett-hann`, `box`, `bohman`, `lanczos2`, `lanczos3`, `lanczos4`,
  `lanczos5`, `lanczos6`, `lanczos2-jinc`, `lanczos3-jinc`, `lanczos4-jinc`,
  `lanczos5-jinc`, `lanczos6-jinc`, `ewa-lanczos3`, `ginseng`, `ewa-ginseng`,
  `ewa-lanczos-sharp`, `ewa-lanczos4-sharpest`, `ewa-lanczos-soft`, `haasn-
  soft`, `lagrange2`, `lagrange3`, `ewa-mitchell-netravalli`, `ewa-catmull-
  rom`, `area`.
  `linear` and `mitchell` also work.
- `area` is the exact area average. `box` is `pic-scale`'s own, whose window
  spans twice the scale, so it blurs more than Pillow's `BOX`.
- alpha is premultiplied while filtering, except in YUV planes and CMYK.
- `linear=True` uses the file's sRGB, PQ or HLG curve. it does nothing for CMYK.
- `thumbnail` returns gray or RGB(A), converted to sRGB if the file is in
  something else. it decodes the whole picture first.

## making and editing images

every operation returns a new image; none changes one.

```python
page = gambaran.open("page.png")
canvas = gambaran.new("L", (page.width * 2, page.height), 255)
canvas = canvas.paste(page, (page.width, 0))

array = gambaran.from_array(model_output)  # uint8, uint16 or float32
trimmed = page.crop((10, 10, page.width - 10, page.height - 10))
levels = page.convert("L").lut([min(255, v * 5 // 4) for v in range(256)])
```

| call | what it does |
| --- | --- |
| `gambaran.from_array(array, mode=None)` | an image of an array's samples, copied. `"P"` takes a `palette`. |
| `image.with_planes(planes)` | the same image with other samples, one array per plane; layout and metadata are kept. |
| `gambaran.new(mode, size, color=None)` | one colour, black when not given. |
| `gambaran.merge(images, mode)` | single channel images as the channels of one. |
| `gambaran.join(images, direction="horizontal")` | side by side or stacked, gray widening to colour. |
| `crop(box)`, `rot(angle)`, `flip(direction)` | `box` is `(left, top, right, bottom)`, angles are clockwise. |
| `lut(table)` | levels, curves, posterize. one table skips alpha. |
| `histogram()`, `extrema()` | as Pillow's `histogram` and `getextrema`. |
| `channel(which)` | an index or a letter such as `"A"` or `"K"`. |
| `flatten(background=None)` | alpha laid over a colour, white by default. |
| `paste(other, position, mask=None)` | `other` over this image, in this image's mode. |
| `embed(x, y, width, height, extend=...)` | a larger canvas, as in vips: `"mirror"`, `"copy"`, `"repeat"` and more. |
| `median(size=3)` | edges repeated, as Pillow's `MedianFilter`. |
| `quantize(palette=None, colors=None)` | a `"P"` image, Floyd-Steinberg unless `dither=None`. |
| `convert("L", weights=(r, g, b))` | other luma weights than Pillow's BT.601. |

`crop`, `rot`, `flip`, `histogram` and `extrema` work on pixels as they are, so
YUV stays YUV and a palette stays indices. the rest expand those to RGB first. a
crop between chroma samples makes the picture 4:4:4.

### levels and posterize

[`genga-panel`](https://github.com/noaione/genga-python) does the manga page
work: auto levels, gray shades, posterize and deblur. images and YUV planes go
straight in, and `from_array` takes what comes back.

```python
from genga_panel import levels, peaks, posterize

page = gambaran.open("page.png").convert("L")
leveled = levels.apply(page, stats=peaks.analyze(page), auto_gamma=True)
reduced = gambaran.from_array(posterize.apply(leveled, bits=4))
```

## colour management

```python
image.icc_transform("srgb")
image.icc_transform("display-p3", intent="perceptual")
image.icc_transform(Path("printer.icc").read_bytes())
cmyk.icc_transform("srgb", input_profile=Path("coated.icc").read_bytes())
```

- a profile is a name, the bytes of an ICC file or a `gambaran.Profile`.
- built in: `srgb`, `display-p3`, `display-p3-pq`, `dci-p3`, `adobe-rgb`,
  `prophoto`, `bt2020`, `bt2020-pq`, `bt2020-hlg`, `aces2065-1`, `acescg`,
  `lab` and `gray`.
- pixels are read as `input_profile`, else the embedded profile, else what the
  file's CICP codes say, else sRGB (linear for float files). CMYK, Lab and XYZ
  need a profile.
- the mode follows the target profile, depth and alpha stay, and the new profile
  is what `icc_profile` returns. Lab and XYZ profiles give `LAB(A)` and
  `XYZ(A)`, which resize but only convert through `icc_transform`.
- XYZ is linear, so keep it at 16 bits or float: 8 bits lose the shadows.
- [moxcms](https://github.com/awxkee/moxcms) does the maths, resizing is
  [pic-scale](https://github.com/awxkee/pic-scale).

options, shared by `icc_transform` and `Transform`:

| option | default | |
| --- | --- | --- |
| `intent` | `"relative"` | or `perceptual`, `saturation`, `absolute` |
| `black_point_compensation` | `False` | as in LittleCMS; ignored for `absolute` |
| `interpolation` | `"tetrahedral"` | or `linear`, `pyramid`, `prism`, for table profiles |
| `high_precision` | `False` | finer table weights |
| `fixed_point` | `True` | faster integer maths |
| `use_cicp` | `True` | use a profile's colour codes for its curve |
| `extended_range` | `False` | keep float values outside 0 to 1 between matrix profiles |

for many images, build the transform once:

```python
to_p3 = gambaran.Transform("srgb", "display-p3", intent="perceptual")
results = [to_p3.apply(image) for image in images]
```

`apply` reads every image as the source profile, whatever the image says. there
is no HDR tone mapping, and no support for profiles of 5 or more inks, which
`moxcms` cannot convert.

### profiles

```python
profile = image.profile or gambaran.Profile("srgb")
profile.primaries, profile.white_point, profile.transfer  # xy pairs and the curve
mine = gambaran.Profile.rgb(
    ((0.68, 0.32), (0.265, 0.69), (0.15, 0.06)), white_point="d65", transfer=2.2
)
gambaran.Profile.gray(1.8)
brighter = profile.replace(transfer=2.0, description="mine")

image.icc_transform(mine)  # convert the pixels into it
image.with_profile(mine)  # say the pixels already are in it
Path("mine.icc").write_bytes(mine.tobytes())
```

- primaries are three xy pairs or a name: `srgb`, `bt709`, `bt470m`, `bt470bg`,
  `bt601`, `smpte240`, `film`, `bt2020`, `xyz`, `smpte431`, `dci-p3`,
  `display-p3`, `smpte432`, `ebu3213`, `adobe-rgb`, `prophoto`, `aces2065-1`,
  `acescg`. a white point is an xy pair, `"d65"` or `"d50"`.
- a transfer is a name (`bt709`, `bt470m`, `bt470bg`, `bt601`, `smpte240`,
  `linear`, `log100`, `log100-sqrt10`, `iec61966-2-4`, `bt1361`, `srgb`,
  `bt2020-10`, `bt2020-12`, `pq`, `smpte428`, `hlg`), a gamma, the 1, 3, 4, 5 or
  7 terms of an ICC parametric curve, or a table of 8 or more linear values from
  0 to 1. `transfers=(red, green, blue)` gives each channel its own.
- `Profile.from_cicp(9, 16)` makes one from H.273 codes, and `profile.cicp`
  returns the codes a profile carries.
- profiles built from lookup tables (CMYK printers, for example) can be read and
  applied but not changed: rewriting them would not keep the tables intact.

## saving with lukisan

an interleaved image is a buffer `lukisan` can borrow without a copy:

```python
from lukisan import png

picture = gambaran.open("page.avif").convert()
data = png.encode(
    picture,
    picture.width,
    picture.height,
    format={"L": "gray", "LA": "graya", "RGB": "rgb", "RGBA": "rgba"}[picture.mode],
    bit_depth=8 if picture.bit_depth == 8 else 16,
    icc_profile=picture.icc_profile,
    exif=picture.exif,
)
```

samples of 10 and 12 bits keep their value, so pick an encoder format that says
so (`lukisan.jxl` has `rgb10` and `rgb12`); a 16-bit PNG would look dark.

a palette image goes in as its indices and its colours:

```python
page = gambaran.open("page.png").convert("L").quantize([0, 85, 170, 255])
data = png.encode(
    page, page.width, page.height,
    format="indexed", bit_depth=2, palette=bytes(page.palette),
)
```

## HDR

`tonemap()` brings PQ, HLG and linear float pictures into an SDR profile, by
[gainforge](https://github.com/awxkee/gainforge).

```python
image = gambaran.open("hdr.avif")
sdr = image.tonemap()  # ITU-R BT.2408 into sRGB
sdr = image.tonemap("display-p3", method="aces", exposure=1.2)
```

`content_peak` (cd/m²) defaults to what the file states (`image.content_peak`),
else 1000. float samples are light with 1.0 at SDR white, 203 cd/m², and come
out at 16 bits.

`space` is what the curve is given: `"rgb"` (the default) the linear channels,
`"yrg"` only the luminance, so the ratios between channels stay, and `"jzazbz"`
only the perceived lightness. some curves, `bt2408` among them, already work from
luminance, so `rgb` and `yrg` agree for those. `method="agx-custom"` takes `look={"slope": ..., "power":
..., "saturation": ..., "offset": ...}`.

### gain maps

Ultra HDR JPEG, and AVIF, HEIC and JPEG XL with an ISO 21496-1 gain map, open as
their base picture. the map is there when you ask.

```python
image = gambaran.open("photo.jpg")
image.gain_map  # None, or the map picture and its numbers
hdr = image.apply_gain_map()  # linear float, 1.0 is SDR white
hdr = image.apply_gain_map(headroom=2.0)  # for a display twice as bright
sdr = hdr.tonemap()
```

## threads

a decode uses every core by default (`threads=-1`). `gambaran.open(path,
threads=2)` limits it to a count from 1 to 256, which is worth doing when you
decode many images at once from your own threads.

JPEG XL, AVIF, HEIC and WebP follow it. OpenEXR uses its own pool and ignores
it. everything else is single-threaded.

## formats

PNG/APNG, JPEG, JPEG XL, WebP, GIF, TIFF, AVIF (AV1 and AV2), HEIC, JPEG 2000,
OpenEXR, Radiance HDR, BMP, ICO, TGA, DDS, PNM, farbfeld and QOI. animations:
APNG, GIF, WebP, JPEG XL, AVIF and HEIC sequences.

limits:

- HEIC is decoded by [hpvcd](https://github.com/awxkee/hpvcd), which is young.
  AV1 inside HEIC and depths above 12 bits are not supported.

## building from source

needs Rust 1.95 or newer, Python 3.12 or newer, [dav1d](https://code.videolan.org/videolan/dav1d)
discoverable through `pkg-config`, and `nasm` on x86-64. x86-64 builds require AVX2.

wheels bundle a pinned `dav1d`: `tools/build-dav1d.sh` builds it on Linux and
macOS, and `tools/setup-windows.ps1` installs it with vcpkg.

```console
uv venv .venv
uv pip install --python .venv maturin pytest numpy
cd crates/gambaran
../../.venv/bin/maturin develop --release
../../.venv/bin/python -m pytest -q
```

## using gambaran images from another extension

enable the `python` feature of `gambaran-dasar` and extract the layout, then
borrow the pixels from the same object. palette and YUV images are refused with a
message asking for `convert()`:

```rust
use gambaran_dasar::python::ImageLayout;

let layout: ImageLayout = image.extract()?;
let pixels = pyo3::buffer::PyBuffer::<u8>::get(&image)?;
```

## license

MPL-2.0.
