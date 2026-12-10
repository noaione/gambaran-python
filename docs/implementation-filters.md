# implementation: filters

what could be added next to `median` and `quantize` in `filter.rs`, and what
stays out. written on 2026-12-10; nothing here is built yet.

## where the line is

`goresan` owns `deblur` (Richardson-Lucy deconvolution and an edge-masked
unsharp mask, from `nimages`). its Gaussian is a private part of that and of
spread detection, tuned to match references (Pillow's pass order, scipy's mirror
mode), so it is not a general blur and is not reused here.

so, before building anything that sharpens or blurs:

- **sharpen and deblur: not ours.** `unsharp_mask` and anything that restores
  detail is `goresan.deblur`'s. do not add them.
- **plain blur: ours, if `goresan` does not want it.** a Gaussian or box blur is
  a general image operation, like `median`, and `goresan` does not export one.
  check with `goresan` first, in case it plans a public `blur`; if so, only
  call it from here.
- **convolution: ours.** `goresan` has no use for an arbitrary kernel.

## libblur

[`libblur`](https://github.com/awxkee/libblur) (awxkee, 0.24.3) covers most of
this. from its docs.rs index, not yet tried here:

- blurs: exact `gaussian_blur`, `gaussian_box_blur` (three box passes),
  `fast_gaussian`, `stack_blur`, `box_blur`, `tent_blur`, `median_blur`,
  `motion_blur`, bilateral (exact and fast).
- convolution: `filter_2d`, `filter_2d_rgb`, `filter_2d_rgba`, separable
  `filter_1d_exact`, and with the `fft` feature `filter_2d_fft` for large
  non-separable kernels.
- edge operators: `sobel`, `laplacian`.
- `u8`, `u16` and `f32` entry points; planar, 3- and 4-channel interleaved.
  `f16` needs nightly, so it stays off.
- edge modes: `Clamp`, `Wrap`, `Reflect`, `Reflect101`, `Constant` (filters
  only).
- Apache-2.0 OR BSD-3-Clause, rust 1.89 (we are on 1.95), rayon always on.
  features: keep the defaults, add `fft` only if a kernel needs it.

things to settle before depending on it:

- **linear light.** libblur assumes linearised data and offers
  `TransferFunction` helpers. `Pillow` and `vips` blur the encoded values, so
  that is the default here too; linear is an option, and only for sRGB-like
  data. whether float values are linear follows the file, so do not guess.
- **alpha.** 4-channel input must be premultiplied. images are straight alpha (`resize.rs`
  premultiplies for the same reason), so premultiply, filter, then divide.
- **layouts.** pictures stay in their file's layout up to Python. filters take
  `Raster`s, so YUV, CMYK and palette images are converted or refused as
  `median` does. do not filter indexed pixels.
- **threads.** libblur schedules on rayon, while `median` takes the caller's
  `threads`. use `ThreadingPolicy::Fixed(threads)` so `threads=` means the same
  everywhere, and check that it does not oversubscribe next to the decoders.
- **README drift.** its README shows calls that are gone from 0.24.3 (a
  `GaussianPreciseLevel`). read docs.rs, not the README.
- **results.** compare against Pillow's `GaussianBlur` (which is a box
  approximation, not an exact Gaussian) and `scipy.ndimage` on random images
  before saying any name matches. a shared name is not a shared result.

## to add

in this order, each its own commit:

1. `Image.filter(kernel, scale=1.0, offset=0.0, edge="reflect")`: a 3x3, 5x5 or
   any odd-sized kernel, as `ImageFilter.Kernel` does, on `filter_2d`. separable
   kernels (a 1D pair) take `filter_1d_exact`, which is much faster.
2. `Image.blur(radius, method="gaussian")`, only after the `goresan` check
   above. methods: `gaussian`, `box`, `stack`. leave out `fast_gaussian` and
   `tent` until someone asks.
3. `Image.edges()` on `sobel` and `laplacian`, if a use turns up.

then, not libblur:

- **min and max filters** (erode, dilate): libblur has no morphology. these are
  `median`'s loop with a different reduce, so extend `filter.rs` instead of a
  new dependency. separable for rectangular windows.
- **bilateral**: libblur has it. low priority, slow, and denoising belongs to
  whoever needs it.

## left out

- sharpen, unsharp mask, deblur: `goresan`.
- motion blur and lens/bokeh kernels: no one asked, and `lens_kernel` returns a
  kernel only.
- `f16`: nightly.
- `fft` for everything: `zaft` adds a dependency tree for kernels above about
  31x31, which nothing here needs.
- other awxkee crates were looked at for this: `fast_transpose` (transpose and
  flip, not read; whether `rot` needs it, or free angles, is open),
  `pic-scale`, `moxcms` and `gainforge` (already in use). nothing for
  morphology, dithering or affine transforms was seen on the first page of his
  repositories; the second page was not read.
