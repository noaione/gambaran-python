# gambaran

fast image loading for Python. pixels come out as ordinary read-only buffers, so
NumPy, `lukisan` and anything else that speaks the buffer protocol can use them
without a copy.

## quickstart

```python
import numpy as np

import gambaran

image = gambaran.open("page.avif")  # a path or bytes; only the header is read
print(image.size, image.mode, image.bit_depth)

pixels = np.asarray(image.load())  # decodes now; (height, width, channels), read-only

for index in range(image.n_frames):
    frame = image.frame(index)
    print(frame.duration, len(frame.tobytes()))
```

- modes are `L`, `LA`, `RGB` and `RGBA`. YUV, CMYK and palette files are converted.
- above 8 bits the samples are `uint16` with the value in the low bits
  (a 10-bit white is 1023). float images are `float32`.
- the file's orientation is applied unless you pass `apply_orientation=False`.
- `icc_profile` and `exif` are returned as bytes. the profile is **not** applied.
- failures raise `gambaran.DecodeError`; file system errors raise `OSError`.
- call `image.load()` before `np.asarray(image)` on untrusted files: if decoding
  fails inside the buffer export, NumPy hides the error and returns an object array.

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
borrow the pixels from the same object:

```rust
use gambaran_dasar::python::ImageLayout;

let layout: ImageLayout = image.extract()?;
let pixels = pyo3::buffer::PyBuffer::<u8>::get(&image)?;
```

## license

MPL-2.0.
