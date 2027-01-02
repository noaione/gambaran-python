# gambaran

![rust powered](https://img.shields.io/badge/_-rust_powered-%23F74C00?logo=rust&labelColor=%23000)
![python minimum](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fnoaione%2Fgambaran-python%2Frefs%2Fheads%2Fmaster%2Fcrates%2Fgambaran%2Fpyproject.toml)
![version](https://img.shields.io/endpoint?url=https%3A%2F%2Fpypi.serik.at%2Fapi%2Fbadges%2Fversion%2Fgambaran)
[![License](https://img.shields.io/github/license/noaione/gambaran-python)](https://github.com/noaione/gambaran-python/blob/master/LICENSE)
[![CI](https://github.com/noaione/gambaran-python/actions/workflows/ci.yml/badge.svg)](https://github.com/noaione/gambaran-python/actions/workflows/ci.yml)

fast image loading, conversion, resizing, and colour management for Python.
pixels are exposed as read-only buffers, so NumPy, `goresan`, `lukisan`, and
anything else speaking the buffer protocol can borrow them without a copy.

> **serik.at image toolkit**
>
> part of the `serik.at image toolkit`:
> - [gambaran](https://github.com/noaione/gambaran-python) *(this project)* — image decoding, conversion, resizing, colour management, and HDR mapping
> - [goresan](https://github.com/noaione/goresan-python) — manga page analysis, filtering, and optional Vulkan acceleration
> - [pemulih-gambar-rt](https://github.com/noaione/pemulih-gambar-rt) — upscaling and restoration inference with CUDA/HIP/Vulkan backends
> - [cetak-buku](https://github.com/noaione/cetak-buku) — EPUB pages to images, for manga and novels
> - [lukisan](https://github.com/noaione/lukisan-python) — still-image encoding, optimization, and SSIMULACRA2 scoring
> - [prasasti-gambar](https://github.com/noaione/prasasti-gambar) — (*experimental*) exiftool-like image metadata reader and writer in pure Rust

## installation

`gambaran` requires Python 3.12 or newer (including free-threaded CPython 3.14t
and 3.15+) and is published to the [serik.at package index](https://pypi.serik.at/simple/):

```sh
pip install --index-url https://pypi.serik.at/simple/ gambaran
```

prebuilt wheels are provided for Linux `x86_64` (glibc and musl), macOS `arm64`,
and Windows `x64`.

## quickstart

```python
import numpy as np
import gambaran

image = gambaran.open("page.png")  # path or bytes; reads header only
print(image.size, image.mode, image.bit_depth)

if image.mode in ("YUV", "YUVA"):
    planes = [np.asarray(p) for p in image.planes]  # Y, U, V (+ alpha)
else:
    pixels = np.asarray(image)  # decodes on access; read-only

rgb = np.asarray(image.convert())  # gray or RGB(A), matching source
floats = np.asarray(image.convert(bit_depth=32))  # 0.0 to 1.0

for i in range(image.n_frames):
    frame = image.frame(i)
    print(frame.duration, len(frame.tobytes()))
```

multi-page TIFFs iterate through `n_frames` and `frame(i)` the same way, with
per-page size and mode, no `duration`, and `is_animated=False`.

## formats and modes

**formats:** PNG/APNG, JPEG, JPEG-LS, JPEG XR, JPEG XL, WebP, GIF, TIFF, AVIF (AV1 and AV2), HEIC,
JPEG 2000, OpenEXR, Radiance HDR, BMP, ICO (PNG or DIB), ICNS (PNG or JPEG 2000), TGA, DDS, PNM/PFM, farbfeld, and QOI.
animations: APNG, GIF, WebP, JPEG XL, AVIF, and HEIC sequences. HEIC uses
[hpvcd](https://github.com/awxkee/hpvcd) for HEVC items, with depths up to 12
bits; AV1/AV2 items in a HEIC container go through the AVIF reader.

**threads:** decoding uses all cores by default (`threads=-1`); pass `threads=1..256`
to `open()` for JXL, AVIF, HEIC, and WebP (OpenEXR uses its own pool).

pixels keep the file's layout until you call `convert()`:

| mode | layout |
| --- | --- |
| `L`, `LA`, `RGB`, `RGBA` | `(height, width, channels)` buffer; `L` may carry `bit_depth` 1, 2 or 4 |
| `I;16`, `I;16S`, `I;32`, `I;32S` | unsigned or signed 16/32-bit gray |
| `F` | float gray, `(height, width)` |
| `CMYK`, `CMYKA` | inks, 0 meaning none (JPEG, TIFF) |
| `P` | `(height, width)` indices and `image.palette` |
| `YUV`, `YUVA` | `image.planes`, `image.subsampling`, `image.chroma_site`, and `image.cicp` |

- `planes` keep source subsampling (odd sizes upsample to 4:4:4); converting out
  of YUV upsamples chroma via spline36.
- JPEG and non-standard YCbCr TIFFs decode to RGB; animated palette and WebP
  frames compose to RGBA.
- >8-bit unsigned integers are `uint16` or `uint32`; signed samples are `int16`
  or `int32`. 32-bit unsigned RGB/RGBA keep `uint32` with `bit_depth == 32` and
  `is_float == False`. Low-bit depths keep their value in the low bits (10-bit
  white = `1023`); floats are `float32`.
- orientation is applied by default (`apply_orientation=False` to skip), with
  `exif` updated to match.
- `icc_profile`, `exif`, and `dpi` pass through untouched; for full metadata
  editing (XMP, writing, stripping), use [prasasti-gambar](https://github.com/noaione/prasasti-gambar).
- failures raise `gambaran.DecodeError` (I/O raises `OSError`). pass
  `max_pixels` to guard untrusted inputs, or `allow_truncated=True` for partial PNGs.

## converting and resizing

```python
image.convert()  # gray or RGB(A), matching source
image.convert("RGB", bit_depth=16)
image.convert("F")  # float gray; bit_depth=32 makes any mode float
image.convert("YUV", subsampling="4:2:0", bit_depth=10, matrix="bt709", full_range=False)

image.resize((800, 600))
image.resize(scale=0.5, kernel="spline36", linear=True)
image.thumbnail((256, 256), crop=False)  # fits box without enlarging; outputs sRGB/gray
```

- **converting:** supports `L`, `LA`, `F`, `RGB`, `RGBA`, `CMYK`, `CMYKA`, `YUV`,
  `YUVA` (for `P`, use `quantize()`). depths are `8`, `10`, `12`, `16`, and `32`
  (float, white at `1.0`); YUV supports `8`, `10`, `12` with `bt601`/`bt709`/`bt2020`.
  YUV-to-YUV with the same matrix skips RGB, odd dimensions stay 4:4:4, and CMYK
  converts via plain formula without a profile.
- **resizing:** preserves mode and layout (YUV stays planar, CMYK stays CMYK; `P`
  expands to RGB(A)). exposes every [pic-scale](https://github.com/awxkee/pic-scale)
  kernel (`lanczos3` default; `linear` and `mitchell` aliases work) plus exact
  `area` averaging (`pic-scale`'s `box` spans 2x scale) and `sinc`, `sincfast`,
  `jinc`, `parzen`, `cosine`, `lanczossharp` and `mks2021` of our own, which
  follow ImageMagick. premultiplies alpha
  except in YUV and CMYKA; `linear=True` uses the file's sRGB, PQ, or HLG curve.

## editing

every operation returns a new immutable `Image`:

```python
canvas = gambaran.new("L", (page.width * 2, page.height), 255).paste(page, (page.width, 0))
img = gambaran.from_array(model_output)  # uint8, uint16, int16, uint32, int32, or float32
```

| call | summary |
| --- | --- |
| `from_array(array, mode=None)` / `new(mode, size, color=None)` | create from array (`palette` for `"P"`) or solid colour |
| `with_planes(planes)` | replace sample planes while keeping layout and metadata |
| `with_palette(palette)` | replace a `"P"` image's colours, keeping its indices |
| `merge(images, mode)` / `join(images, direction="horizontal")` | combine channels or stack images |
| `crop(box)`, `rot(angle)`, `flip(direction)` | zero-conversion on native pixels (mid-chroma crop becomes 4:4:4) |
| `paste(other, pos, mask=None)`, `embed(...)`, `flatten(bg=None)`, `drop_alpha()` | composite, pad (`mirror`/`copy`/`repeat`), or remove alpha |
| `lut(table)`, `median(size=3)`, `quantize(...)` | tone tables, median filter, palette quantization |
| `min_filter(size=3)`, `max_filter(size=3)` | erosion and dilation per channel |
| `blur(radius, method="gaussian")` | Gaussian, box or stack blur, alpha-aware |
| `filter(kernel, scale, offset, edge)` | convolution with any odd kernel, as `ImageFilter.Kernel` (rows read top down) |
| `channel(which)`, `histogram()`, `extrema()` | extract channel (`"A"`, `"K"`, index) and stats |

## colour management and HDR

ICC transforms run via [moxcms](https://github.com/awxkee/moxcms) and HDR tone
mapping via [gainforge](https://github.com/awxkee/gainforge). built-in profiles:
`srgb`, `display-p3`, `display-p3-pq`, `dci-p3`, `adobe-rgb`, `prophoto`,
`bt2020`, `bt2020-pq`, `bt2020-hlg`, `aces2065-1`, `acescg`, `lab`, and `gray`.

```python
image.icc_transform("display-p3", intent="perceptual", black_point_compensation=True)

# reuse a transform across many images
to_p3 = gambaran.Transform("srgb", "display-p3", intent="perceptual")
results = [to_p3.apply(img) for img in images]

# inspect, build, or attach profiles
mine = gambaran.Profile.rgb("display-p3", white_point="d65", transfer=2.2)
image.with_profile(mine)

# HDR tone mapping and ISO 21496-1 / Ultra HDR gain maps
sdr = gambaran.open("hdr.avif").tonemap("display-p3", method="aces", exposure=1.2)
photo = gambaran.open("photo.jpg")
if photo.gain_map is not None:
    sdr = photo.apply_gain_map(headroom=2.0).tonemap()
```

- source profiles resolve from `input_profile` -> embedded `icc_profile` ->
  CICP -> sRGB (linear for float files). CMYK, Lab, and XYZ require a profile.
- `icc_transform` and `Transform` accept `intent`, `black_point_compensation`,
  `interpolation`, `high_precision`, `fixed_point`, `use_cicp`, and `extended_range`.
- LUT profiles (e.g. CMYK printers) can be read and applied, not modified or
  rebuilt; 5+ ink profiles are unsupported.
- `tonemap()` maps PQ, HLG, and linear float light (`1.0` = 203 cd/m²) to 16-bit
  SDR using `space` `"rgb"`, `"yrg"`, or `"jzazbz"`.

## using with `goresan` and `lukisan`

`gambaran` images pass directly into `goresan` filters and `lukisan` encoders
without copying pixel buffers:

```python
import gambaran
from goresan import levels, peaks, posterize
from lukisan import png

page = gambaran.open("page.png").convert("L")
leveled = levels.apply(page, stats=peaks.analyze(page), auto_gamma=True)
reduced = posterize.apply(leveled, bits=4)

data = png.encode(
    reduced,
    reduced.width,
    reduced.height,
    format="gray",
    bit_depth=8,
    icc_profile=reduced.icc_profile,
)
```

for 10- and 12-bit images, pick an encoder format that matches the bit depth
(such as `lukisan.jxl` with `rgb10`/`rgb12`); a 16-bit PNG expects full 16-bit
range.

## building from source

requires Rust 1.95+, Python 3.12+, [dav1d](https://code.videolan.org/videolan/dav1d)
discoverable via `pkg-config` (the default features include `avif` and `heif`),
and `nasm` on x86-64 (x86-64 builds require AVX2).
`tools/build-dav1d.sh` (Linux/macOS) and `tools/setup-windows.ps1` (Windows)
provide the pinned `dav1d`.

```sh
uv venv .venv --python 3.12
uv pip install --python .venv maturin pytest numpy
cd crates/gambaran-python
../../.venv/bin/maturin develop --release
../../.venv/bin/python -m pytest -q
```

## cargo features

the `gambaran` and `gambaran-kerangka` crates enable every format by default, and
each format has its own cargo feature: `avif`, `bmp`, `dds`, `exr`, `farbfeld`, `gif`, `hdr`, `heif`, `icns`, `ico`, `jls`, `jp2`, `jpeg`, `jxl`, `jxr`, `pfm`, `png`, `pnm`, `qoi`, `tga`, `tiff`, and `webp`.

some formats pull in the readers their payloads use: `ico` enables `bmp` and
`png`, `icns` enables `png` and `jp2`, and `tga` enables `bmp`. `heif` and `avif`
are independent, and share their ISO-BMFF container parsing without enabling each
other. `tiff` brings the crates its strips decode with (JPEG, JPEG 2000, LERC and
WebP) without enabling those standalone formats. `avif` is the only feature that
needs the native `dav1d` library.

```toml
gambaran = { version = "...", default-features = false, features = ["png", "jpeg"] }
```

the Python package always builds with every format.

## rust extension interop

enable the `python` feature on `gambaran-dasar` to extract `ImageLayout` and
borrow pixels from a `gambaran.Image` (rejects `P` and `YUV`). for `YUV`,
extract `YuvLayout` and borrow each of `image.planes`:

```rust
use gambaran_dasar::python::ImageLayout;

let layout: ImageLayout = image.extract()?;
let pixels = pyo3::buffer::PyBuffer::<u8>::get(&image)?;
```

## license

licensed under [MPL-2.0](https://github.com/noaione/gambaran-python/blob/master/LICENSE).

wheels contain [dav1d](https://code.videolan.org/videolan/dav1d) (BSD-2-Clause)
and Rust crates under permissive licences. their notices are in
`crates/gambaran-python/licenses/`, and in every wheel's `.dist-info/licenses/`.
