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
floats = np.asarray(image.convert(float32=True))  # same, 0.0 to 1.0

for index in range(image.n_frames):
    frame = image.frame(index)
    print(frame.duration, len(frame.tobytes()))
```

## modes

pixels come out the way the file holds them. `image.convert()` is the only thing
that changes that, giving `L`, `LA`, `RGB` or `RGBA`. with `float32=True` the
samples are `float32` with integer white at 1.0; files that are already float
(EXR, Radiance HDR, float TIFF) keep their values.

| mode | what you get |
| --- | --- |
| `L`, `LA`, `RGB`, `RGBA` | one `(height, width, channels)` buffer |
| `CMYK`, `CMYKA` | the inks, 0 meaning none (JPEG, TIFF) |
| `P` | `(height, width)` indices and `image.palette` (PNG, GIF, BMP, TGA, TIFF, JPEG 2000) |
| `YUV`, `YUVA` | `image.planes`, plus `image.subsampling` and `image.cicp` (AVIF, HEIC, lossy WebP, YCbCr TIFF, JPEG 2000) |

- a subsampled picture with an odd size is upsampled to 4:4:4 with spline36,
  both in `planes` and in `convert()`. even sizes stay subsampled.
- JPEG is handed out as RGB, as is a TIFF whose YCbCr matrix has no standard
  code. animation frames of palette and WebP files are composed into RGBA.
- above 8 bits the samples are `uint16` with the value in the low bits
  (a 10-bit white is 1023). float images are `float32`.
- the file's orientation is applied unless you pass `apply_orientation=False`.
  `exif` is adjusted to match, so saving it does not rotate twice.
- `icc_profile`, `exif` and `dpi` are passed through. the profile is **not**
  applied, and `convert()` of CMYK ignores it and drops it.
- failures raise `gambaran.DecodeError`; file system errors raise `OSError`.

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

## formats

PNG/APNG, JPEG, JPEG XL, WebP, GIF, TIFF, AVIF (AV1 and AV2), HEIC, JPEG 2000,
OpenEXR, Radiance HDR, BMP, ICO, TGA, DDS, PNM, farbfeld and QOI. animations:
APNG, GIF, WebP, JPEG XL and AVIF.

limits:

- HEIC is decoded by [hpvcd](https://github.com/awxkee/hpvcd), which is young.
  animated HEIC, AV1 inside HEIC and depths above 12 bits are not supported.
- image resizing and ICC colour management are not implemented yet.

## building from source

needs Rust 1.95 or newer, Python 3.12 or newer, [dav1d](https://code.videolan.org/videolan/dav1d)
discoverable through `pkg-config`, and `nasm` on x86-64. x86-64 builds require AVX2.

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
