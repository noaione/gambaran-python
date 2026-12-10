# implementation: filters

what could be added next to `median` and `quantize` in `filter.rs`, and what
stays out. written on 2026-12-10; `filter`, `blur`, `min_filter` and
`max_filter` are built, the rest is not.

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

## built

- `Image.filter(kernel, scale, offset, edge)` on `filter_2d`: 8-bit on the bytes,
  everything else on `f32`. it is a plain correlation, row 0 over the pixels
  above. Pillow's `ImageFilter.Kernel` reads the rows bottom to top (checked at
  3x3 and 5x5 on Pillow 13), so a kernel written for it needs its rows reversed.
  alpha is filtered like any channel, as in Pillow. 12 MP RGB, 3x3: 59 ms in
  Pillow, 13 ms on one thread and 5 ms on ten; 5x5: 135, 28 and 8 ms.
- `Image.blur(radius, method)` with `gaussian` (exact, sigma), `box` and
  `stack`. colour is weighed by alpha first. the Gaussian matches a numpy sum
  with libblur's window within one level. its cost is linear in sigma (12 MP RGB:
  29 ms at 2 and 418 ms at 30 on one thread, Pillow's box approximation is
  131 ms at any radius), so `stack` is the choice for large radii: 17 ms at any
  radius, about a Gaussian of half its radius (mean 1 to 2 levels off).
- left out of `blur` after measuring: libblur's `gaussian_box_blur` (three box
  passes, what Pillow does) is 10 levels off on average at sigma 1 to 2, where
  Pillow's own is under 1, and slower than the exact one below sigma 5.
- libblur 0.24.3's `box_blur` is wrong along the seams between its threads, up
  to 15 levels and doubled on flat pictures, so `box` runs on one thread (13 ms
  for 12 MP). `gaussian_blur`, `stack_blur` and `filter_2d` give the same bytes
  on one and ten threads. recheck `box` when libblur is bumped.
- `Image.min_filter(size)` and `max_filter(size)`: two passes of whole shifted
  lines compared elementwise, on the bytes for 8-bit. 12 MP RGB 3x3 takes 8 ms
  on one thread (Pillow: 1460 ms), 31x31 takes 33 ms. the cost is linear in
  `size`, capped at 255; van Herk's scheme would make it flat if that matters.
- not done: a separable pair for `filter` (`filter_1d_exact`); `blur` has an
  edge mode of clamp only; the edge modes libblur offers apply to `filter`.

## still to add

1. `Image.edges()` on `sobel` and `laplacian`, if a use turns up.
2. a separable form of `filter`, if big kernels turn up.

then, not libblur:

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
